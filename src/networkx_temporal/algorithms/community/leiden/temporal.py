from os import environ
from types import SimpleNamespace
from typing import List, Optional, Union
import logging as log

import numpy as np
import scipy.sparse as sp

from ...gpu import _NX_GPU_AUTOCONFIG
from ....typing import StaticGraph, TemporalGraph, Literal
from ....utils import is_static_graph, is_temporal_graph, to_supra_adjacency_matrix

_EPS = 1e-6
_BUDGET = 1 << 22

_DEVICE = "gpu" if _NX_GPU_AUTOCONFIG else "cpu"

# Kernel for node-to-community connections: SpGEMM (default) or, if disabled, sort-based.
_USE_SPGEMM = environ.get("USE_SPGEMM", "1").lower() in ("1", "true")


def leiden_communities_temporal(
    graph: Union[TemporalGraph, StaticGraph, sp.spmatrix],
    offsets: Optional[List[int]] = None,
    *,
    gamma: float = 1.0,
    weight: Optional[str] = "weight",
    interslice_weight: Optional[float] = 1.0,
    n_iterations: int = -1,
    max_levels: int = 500,
    max_sweeps: int = 100,
    refine: bool = True,
    afterburner: bool = True,
    seed: Optional[int] = None,
    device: Literal["cpu", "gpu"] = _DEVICE,
) -> Union[List[int], List[List[int]]]:
    """ Parallel Leiden for temporal community detection.
    Optimizes :func:`~networkx_temporal.algorithms.modularity_multislice`, or
    :func:`~networkx_temporal.algorithms.modularity` for static graphs.
    Assumes symmetric adjacencies with non-negative weights.

    Employs `NumPy <https://numpy.org/>`__ and `SciPy <https://scipy.org/>`__ if ``device='cpu'``,
    or `CuPy <https://cupy.dev/>`__ if ``device='gpu'`` (AMD/NVIDIA). Allows passing a sparse
    adjacency matrix, static NetworkX graph, or :func:`~networkx_temporal.classes.TemporalGraph`
    as input ``graph``.

    Returned communities are connected in the supra-graph (through intra-slice edges and/or
    inter-slice couplings). Within each level, the partition kept after local moving is the best
    one seen across sweeps, avoiding synchronous sweeps that lower the objective. Each iteration
    restarts from the original supra-graph with the communities found so far, avoiding negative
    gains.

    The ``afterburner`` filter for synchronous sweeps is adapted from Jet [2]_ for temporal
    settings, which evaluates local moves in advance with respect to an increase in multislice
    modularity.

    Connections between nodes and communities are computed by a sparse matrix product (SpGEMM).
    Setting ``USE_SPGEMM=0`` on the environment on import employs a sort-based reduction instead,
    with sort buffers bounded by blocks of rows.

    .. [2] Gilbert, M. S. et al. (2024).
       Jet: Multilevel Graph Partitioning on Graphics Processing Units.
       SIAM Journal on Scientific Computing, 46(5).

    :param object graph: A :class:`~networkx_temporal.classes.TemporalGraph`, static NetworkX
        graph object, or adjacency or supra-adjacency sparse matrix object (SciPy/CuPy).
    :param offsets: Optional list of node offsets for each slice. Allows passing a pre-computed
        supra-adjacency SciPy (CPU) or CuPy (GPU) sparse matrix as ``graph``, in which case ignores
        ``weight`` and ``interslice_weight``, as the matrix is already constructed. Optional.
    :param gamma: Resolution parameter :math:`\\gamma = 1` (default).
        Controls the size of communities, where higher values lead to smaller communities.
    :param weight: Edge attribute key used to compute edge weights (default: ``'weight'``). If
        ``None``, all edge weights are considered as ``1``.
    :param interslice_weight: Inter-slice coupling strength for temporal graphs. Default: ``1.0``.
        Only sequential slices are coupled.
    :param n_iterations: Maximum number of iterations of the algorithm.
        Iterations after the first let node copies grouped into super-nodes during coarsening
        switch communities. Default: ``-1`` (iterates until multislice modularity is not improved).
        Note that a positive value only caps the number of iterations; it may still stop earlier
        if no increase is observed.
    :param max_levels: Maximum coarsening levels per iteration. Default: ``500``.
    :param max_sweeps: Maximum sweeps per phase, per level. Default: ``100``.
        Used for parallelized local moving and refinement phases.
    :param refine: Whether to run the refinement phase of Leiden. Default is ``True``.
        If ``False``, yields a 2-step Louvain-like algorithm without internal connectivity
        guarantees for detected communities.
    :param afterburner: Whether to filter the synchronous moves of each local moving sweep by
        re-evaluating every move as if the moves ranked ahead of it had already happened, which
        prevents oscillations. Default is ``True``. If ``False``, only reciprocal swaps between
        two communities are removed, which typically requires more sweeps and increases runtime.
    :param seed: Seed for the tie-breaking order of the afterburner's move ranking; has no
        effect if ``afterburner=False``. Results are deterministic on CPU; on GPU, the order of
        floating-point atomic additions may vary, so results can differ slightly across runs.
    :param str device: Device to use for computation. Available choices:

        - ``'cpu'``: Uses NumPy and SciPy sparse.

        - ``'gpu'``: Uses CuPy and CuPy sparse.
    """
    xp, xpx, xsp, to_host = _resolve_pathway(device)

    if n_iterations == 0:
        raise ValueError("Argument `n_iterations` must be positive, or negative to iterate "
                         "until the objective no longer improves.")

    salt = 0 if seed is None else int(_mix32(np.uint64(seed & 0xFFFFFFFF), np))

    def scale_cols(M, coef):
        """ Folds a per-column factor into a CSR matrix's values.
        """
        out = M.copy()
        out.data = out.data * coef[M.indices]
        return out

    def make_level(adj, D):
        """ Per-level buffers shared by every sweep of a level: the row expansions
        of ``D`` and ``adj``, the row blocks of ``adj``, the scaled degree matrix
        and its self term. Allocated once per level.
        """
        n = adj.shape[0]
        d_rows = xp.repeat(xp.arange(D.shape[0], dtype=xp.int64),
                           xp.diff(D.indptr).astype(xp.int64))
        Dc = scale_cols(D, coef)  # gamma/(2*m_t)
        return SimpleNamespace(
            n=n, adj=adj, D=D, Dc=Dc, d_rows=d_rows,
            diag=adj.diagonal(),  # Self-loop contributions.
            idx=xp.arange(n, dtype=xp.int64),
            adj_rows=xp.repeat(xp.arange(n, dtype=xp.int64),
                               xp.diff(adj.indptr).astype(xp.int64)),
            # Row-aligned nonzero offsets (host), only used by the sort-based kernel.
            blocks=None if _USE_SPGEMM else _row_blocks(adj, _BUDGET),
            keys_D=_csr_keys(D, n_slices, d_rows),
            # One entry per row holds at level 0, where every supra-node lives in a
            # single slice; hoisted so the fast-path in _row_dot does not cost a
            # device sync on every sweep.
            simple=D.nnz == D.shape[0] and bool((xp.diff(D.indptr) == 1).all()),
            self_null=self_dot_scaled(Dc, D, d_rows),  # sum_t Dc[i,t] * D[i,t].
        )

    def connections(adj, labels, n, rows, blocks):
        """ Node-to-label connection triples ``(row, col, data)`` of ``adj @ P``, where
        ``P`` is the one-hot matrix of ``labels``. Kernel is set by ``USE_SPGEMM``;
        ``rows`` and ``blocks`` are only used by the sort-based one. Callers must not
        rely on column order within a row, which SciPy's product leaves unsorted.
        """
        if not _USE_SPGEMM:
            return _relabel_reduce(adj, labels, n, rows, blocks)
        P = xsp.csr_matrix((xp.ones(n, dtype=adj.dtype), labels,
                            xp.arange(n + 1, dtype=xp.int64)), shape=(n, n))
        S = (adj @ P).tocoo()
        return S.row, S.col, S.data

    def volumes(lv, labels, k):
        """ Per-label per-slice volume as a sparse ``(k, n_slices)`` matrix.
        Re-rows the degree matrix ``D`` through ``labels`` - via the per-level
        hoisted row map ``d_rows`` - and canonicalizes with a single COO->CSR
        sort, replacing the ``one_hot_T @ D`` SpGEMM plus its transpose/sort.
        ``_csr_keys`` and ``self_dot_scaled`` both assume sorted, deduplicated
        indices, so the canonicalization is required.
        """
        V = xsp.coo_matrix((lv.D.data, (labels[lv.d_rows], lv.D.indices)),
                           shape=(k, n_slices)).tocsr()
        V.sum_duplicates()
        V.sort_indices()
        return V

    def relabel(labels, bound):
        """ Relabel to a contiguous 0..k-1 range. Sort-free and sync-free:
        the label range is bounded by ``bound``, so a presence mask plus prefix
        sum replaces ``xp.unique``'s sort and its output-size host round-trip.
        """
        present = xp.zeros(bound, dtype=xp.int64)
        present[labels] = 1
        return (xp.cumsum(present) - 1)[labels]

    def self_dot_scaled(Ms, M, rows):
        """ Per-row inner product :math:`\\sum_t M_s[i, t] \\, M[i, t]` where ``Ms``
        is ``M`` with a per-column factor already folded in (shared sparsity).
        Pure elementwise product plus a segment sum, so no gather, no expansion,
        no budget chunking. ``rows`` is ``M``'s row expansion, passed pre-computed
        so it is shared with the other per-row kernels on the same matrix.
        """
        out = xp.zeros(M.shape[0], dtype=xp.float64)
        if M.nnz == 0:
            return out
        xpx.scatter_add(out, rows, (Ms.data * M.data).astype(xp.float64))
        return out

    def argmax_label(n, node, cand, gain):
        """ Best gain per node and the label attaining it. Ties within the gain
        threshold resolve to the largest label, through a float64 scatter-max
        (exact below 2**53), so the choice is deterministic on both devices.
        """
        best = xp.full(n, -xp.inf, dtype=xp.float64)
        xpx.scatter_max(best, node, gain)
        winner = gain >= best[node] - epsilon
        target = xp.full(n, -1.0, dtype=xp.float64)
        xpx.scatter_max(target, node[winner], cand[winner].astype(xp.float64))
        return best, target.astype(xp.int64)

    def evaluate(lv, comm):
        """ Supra product and volumes for ``comm``, plus its objective.

        Returns ``(volume, keys_vol, node, cand, conn, own, q)`` where ``conn`` has
        self-loops removed on own pairs and ``q`` is the unnormalized multislice
        quality :math:`\\sum_c [W_c - \\sum_s \\beta_s V_{cs}^2]`, kept on device.
        """
        volume = volumes(lv, comm, lv.n)
        v_rows = xp.repeat(lv.idx, xp.diff(volume.indptr).astype(xp.int64))
        keys_vol = _csr_keys(volume, n_slices, v_rows)

        node, cand, conn = connections(lv.adj, comm, lv.n, lv.adj_rows, lv.blocks)
        own = cand == comm[node]
        q = xp.sum(conn * own, dtype=xp.float64) - xp.sum(
            self_dot_scaled(scale_cols(volume, coef), volume, v_rows))
        conn = conn - own * lv.diag[node]         # Remove self-loop contributions.
        return volume, keys_vol, node, cand, conn, own, q

    def quality(lv, comm):
        """ Unnormalized multislice quality of ``comm`` on a level, without the supra
        product: same-community entries of ``adj`` (self-loops included) minus the
        per-slice null term. Aggregation preserves it, so on any level it equals the
        level-0 quality of the composed partition. Kept on device.
        """
        same = comm[lv.adj_rows] == comm[lv.adj.indices]
        volume = volumes(lv, comm, lv.n)
        v_rows = xp.repeat(lv.idx, xp.diff(volume.indptr).astype(xp.int64))
        return xp.sum(lv.adj.data[same], dtype=xp.float64) - xp.sum(
            self_dot_scaled(scale_cols(volume, coef), volume, v_rows))

    def move(lv, comm):
        """ Local moving phase: synchronous sweeps, filtered by the afterburner (or,
        if disabled, by removing reciprocal swaps).

        Labels are kept in [0, n) without relabeling between sweeps (targets are
        existing labels). The best partition seen is tracked on device (no sync),
        and returned instead of the last one if a sweep lowered the objective.
        Returns ``(comm, state, sweeps)``; ``state`` is the ``evaluate`` output for
        ``comm`` when still valid (reused by refinement), else ``None``.
        """
        n = lv.n
        comm = comm.copy()
        best_q, best_comm = xp.asarray(-xp.inf), comm
        last_is_best, state, sweeps = True, None, 0
        for sweeps in range(max_sweeps + 1):
            state = evaluate(lv, comm)
            volume, keys_vol, node, cand, conn, own, q = state
            last_is_best = q > best_q
            best_comm = xp.where(last_is_best, comm, best_comm)
            best_q = xp.maximum(q, best_q)

            if sweeps == max_sweeps:
                break

            null = _row_dot(lv.Dc, volume, keys_vol, node, cand, n_slices, lv.simple)
            null = null - own * lv.self_null[node]
            gain = conn - null
            best, target = argmax_label(n, node, cand, gain)

            # Gain of not moving, for every node: the null term against the rest
            # of its community, plus its connection to it. Nodes without an own
            # pair (no self-loop, no neighbour left in their community) keep the
            # negative null term instead of defaulting to zero.
            stay = -(_row_dot(lv.Dc, volume, keys_vol, lv.idx, comm, n_slices, lv.simple)
                     - lv.self_null)
            conn_own = xp.zeros(n, dtype=xp.float64)
            conn_own[node[own]] = conn[own]       # At most one own pair per node.
            stay = stay + conn_own

            delta = best - stay
            moving = xp.nonzero((target >= 0) & (target != comm) & (delta > epsilon))[0]
            if afterburner:
                movers = burn(lv, comm, target, delta, moving)
            else:
                movers = drop_swaps(moving, comm[moving], target[moving], n)

            # Single explicit convergence sync per sweep.
            if movers.shape[0] == 0:
                break
            comm[movers] = target[movers]

        if log.getLogger().isEnabledFor(log.DEBUG):
            log.debug("Local moving: %d sweep(s), quality %.6f", sweeps, float(best_q))
        if not bool(last_is_best):
            return best_comm, None, sweeps
        return comm, state, sweeps

    def refinement(lv, comm, state):
        """ Refinement phase: singletons merge along intra-community edges into
        well-connected parts. Returns the contiguous part labels and sweep count.

        Every part stays connected: a merge follows an edge into a part whose
        members cannot leave in the same sweep (non-singletons never move, and a
        singleton that is the target of a surviving merge is anchored).
        """
        n = lv.n
        if state is None:
            state = evaluate(lv, comm)
        vol_comm, keys_comm, rn, rc, rconn, rown, _ = state

        conn_comm = xp.zeros(n, dtype=xp.float32)
        conn_comm[rn[rown]] = rconn[rown]  # One own pair per node; no atomics.

        # Check if each node is well-connected to the rest of its community.
        null_node = _row_dot(lv.Dc, vol_comm, keys_comm, lv.idx, comm, n_slices, lv.simple)
        node_ok = (conn_comm - (null_node - lv.self_null)) >= -epsilon

        # Intra-community adjacency: refinement only ever merges within a
        # community, so cross-community entries (edges and couplings) are dropped
        # once per level. Sort-free: the mask preserves CSR order and the new
        # indptr is the mask's prefix sum read at the old row boundaries.
        keep = comm[lv.adj_rows] == comm[lv.adj.indices]
        csum = xp.concatenate((xp.zeros(1, dtype=xp.int64),
                               xp.cumsum(keep, dtype=xp.int64)))
        adj_in = xsp.csr_matrix(
            (lv.adj.data[keep], lv.adj.indices[keep], csum[lv.adj.indptr]),
            shape=lv.adj.shape)
        # Row expansion and row blocks of adj_in, shared by every refinement sweep.
        # The mask preserves CSR order, so the kept entries of adj_rows are its rows.
        rows_in = blocks_in = None
        if not _USE_SPGEMM:
            rows_in, blocks_in = lv.adj_rows[keep], _row_blocks(adj_in, _BUDGET)

        # Parts only ever absorb singletons from their own community, and a part
        # label is always the id of one of its members, so the label -> community
        # map is comm itself throughout the loop.
        part = xp.arange(n, dtype=xp.int64)
        sweeps = 0
        for sweeps in range(1, max_sweeps + 1):
            vol_sub = volumes(lv, part, n)
            sub_rows = xp.repeat(lv.idx, xp.diff(vol_sub.indptr).astype(xp.int64))
            keys_sub = _csr_keys(vol_sub, n_slices, sub_rows)
            vol_sub_c = scale_cols(vol_sub, coef)
            size = xp.bincount(part, minlength=n)

            node, cand, conn = connections(adj_in, part, n, rows_in, blocks_in)

            # Check if each part is well-connected to the rest of its community:
            # with adj_in, total - internal is the cut E(q, c \ q). Uses float64
            # (a large part is sum of entries; cut is a difference of two sums).
            internal = xp.zeros(n, dtype=xp.float64)
            own_sub = cand == part[node]
            xpx.scatter_add(internal, cand[own_sub], conn[own_sub])
            total = xp.zeros(n, dtype=xp.float64)
            xpx.scatter_add(total, part[node], conn)
            null_sub = xp.zeros(n, dtype=xp.float64)
            xpx.scatter_add(null_sub, part, null_node)
            sub_ok = ((total - internal) - (
                null_sub - self_dot_scaled(vol_sub_c, vol_sub, sub_rows)
            )) >= -epsilon

            # Only singleton, well-connected nodes merge along an edge into a
            # well-connected target; candidates are within the node's community
            # by construction of adj_in.
            eligible = (node_ok & (size[part] == 1))[node] \
                & (cand != part[node]) & sub_ok[cand] & (conn > 0)
            if not bool(eligible.any()):
                break

            node, cand, conn = node[eligible], cand[eligible], conn[eligible]
            gain = conn - _row_dot(lv.Dc, vol_sub, keys_sub, node, cand, n_slices, lv.simple)
            positive = gain >= -epsilon
            if not bool(positive.any()):
                break
            node, cand, gain = node[positive], cand[positive], gain[positive]

            _, target = argmax_label(n, node, cand, gain)
            moving = xp.nonzero(target >= 0)[0]
            movers = drop_swaps(moving, part[moving], target[moving], n)

            # Anchor rule: a singleton that a surviving merge targets stays put,
            # so the part it anchors cannot lose the node its joiners connect to.
            targeted = xp.zeros(n, dtype=bool)
            targeted[target[movers]] = True
            movers = movers[~targeted[movers]]
            if movers.shape[0] == 0:
                break
            part[movers] = target[movers]
        return relabel(part, n), sweeps

    def drop_swaps(idx, source, dest, n_labels):
        """ Mask out reciprocal moves ``a -> b`` / ``b -> a``, keeping the one from
        the lower into the higher label. Used by refinement, where two singletons
        would otherwise merge into each other and swap labels, and by local moving
        when ``afterburner=False``. Plain ``sort`` instead of ``unique``:
        ``searchsorted`` tolerates duplicates.
        """
        if idx.shape[0] == 0:
            return idx
        keys = xp.sort(source * xp.int64(n_labels) + dest)
        reverse = dest * xp.int64(n_labels) + source
        pos = xp.clip(xp.searchsorted(keys, reverse), 0, keys.shape[0] - 1)
        return idx[~((keys[pos] == reverse) & (source > dest))]

    def burn(lv, comm, target, delta, moving):
        """ Symmetry breaking for synchronous moves: emulates an ordered traversal
        (adapted from Jet's afterburner mechanism: Gilbert et al., 2024, doi:10.1137/23M1559129),
        with the multislice pair term :math:`w'(u,v) = A_{uv} - \\sum_s \\beta_s D_{us} D_{vs}`.

        Candidate moves are ranked by gain (largest first). Ties are ranked by a seeded hash of
        node ID. Each node mover ``v`` re-evaluates its gain as if every mover ``u``, ranked ahead
        of it, had already moved:

        - ``u`` leaves ``v``'s community:  ``+w'``  (staying is worth less);
        - ``u`` enters ``v``'s target:     ``+w'``  (the target gained ``u``);
        - ``u`` leaves ``v``'s target:     ``-w'``  (the target lost ``u``);
        - ``u`` enters ``v``'s community:  ``-w'``  (staying is worth more).

        The edge part of ``w'`` only exists for adjacent pairs and is read off ``adj``. The null
        part exists for every pair sharing a slice; for the first two cases it is summed over *all*
        movers ahead (adjacent or not) by grouped prefix sums of per-slice volume in rank order.
        Without it, nodes whose two best communities tie on edges herd into the smaller one and
        back again on the next sweep, and the phase runs into the sweep cap. For the last two cases
        the null part is only applied to adjacent pairs (errs on the side of cancelling a move).

        A move survives if its corrected gain is still above the gain threshold. Coupled copies
        share no null term, so ``w' = omega > 0``: copies moving to the same community reinforce
        each other, and a copy chasing the label its temporal neighbour is vacating is cancelled.
        The correction assumes every mover ahead does move, so it is a heuristic; keep-best in
        ``move`` covers the remaining cases.
        """
        m = moving.shape[0]
        if m == 0:
            return moving

        tie = _mix32(_mix32(moving.astype(xp.uint64), xp) ^ xp.uint64(salt), xp)
        order = xp.lexsort(xp.stack((tie.astype(xp.float64), -delta[moving])))
        rank = xp.full(lv.n, lv.n, dtype=xp.int64)    # Non-movers rank last.
        rank[moving[order]] = xp.arange(m, dtype=xp.int64)
        corrected = delta.copy()

        # Adjacent pairs: edges (v, u) between movers with u ahead of v. Self-loops
        # drop out. Same source/target: edge weight only (null handled below).
        # Crossing cases: full pair term, edge minus null.
        v, u = lv.adj_rows, lv.adj.indices
        keep = (rank[u] < rank[v]) & (rank[v] < lv.n)
        v, u = v[keep], u[keep].astype(xp.int64)
        w = lv.adj.data[keep].astype(xp.float64)
        cv, tv, cu, tu = comm[v], target[v], comm[u], target[u]
        same = (cv == cu).astype(xp.float64) + (tv == tu)
        cross = (tv == cu).astype(xp.float64) + (cv == tu)
        pair_null = _row_dot(lv.Dc, lv.D, lv.keys_D, v, u, n_slices, lv.simple)
        xpx.scatter_add(corrected, v, same * w - cross * (w - pair_null))

        # All pairs, null part: for each mover, the per-slice volume of movers
        # ahead of it with the same target (co-arrivals) or the same community
        # (co-leavers). One entry per nonzero of the movers' rows of D, sorted by
        # (label, slice, rank); an exclusive prefix sum within each (label, slice)
        # group gives the volume ahead, located by binary search on the group key.
        counts = xp.diff(lv.D.indptr).astype(xp.int64)[moving]
        e = xp.repeat(xp.arange(m, dtype=xp.int64), counts)
        pos = xp.repeat(lv.D.indptr[moving].astype(xp.int64), counts) + (
            xp.arange(e.shape[0], dtype=xp.int64)
            - xp.repeat(xp.cumsum(counts) - counts, counts))
        node_e = moving[e]
        slice_e = lv.D.indices[pos].astype(xp.int64)
        vol_e = lv.D.data[pos].astype(xp.float64)
        scaled_e = lv.Dc.data[pos].astype(xp.float64)
        rank_e = rank[node_e]
        for labels in (target, comm):
            group = labels[node_e] * xp.int64(n_slices) + slice_e
            o = xp.lexsort(xp.stack((rank_e, group)))
            group, vol = group[o], vol_e[o]
            ahead = xp.cumsum(vol) - vol
            ahead = ahead - ahead[xp.searchsorted(group, group, side="left")]
            xpx.scatter_add(corrected, node_e[o], -scaled_e[o] * ahead)

        return moving[corrected[moving] > epsilon]

    # Build supra-adjacency matrix on device...
    adj = graph
    if is_static_graph(graph) or is_temporal_graph(graph):
        if graph.is_directed():
            raise NotImplementedError("Directed graphs are not currently supported.")
        log.debug("Building supra-adjacency matrix...")
        adj, offsets = to_supra_adjacency_matrix(
            graph,
            weight=weight,
            interslice_weight=interslice_weight,
            return_offsets=True,
            device=device,
        )
        log.debug("Supra-adjacency matrix built: %d nodes, %d edges.", adj.shape[0], adj.nnz)

    # ...or assume graph is already a sparse CuPy (GPU) or SciPy (CPU) CSR matrix.
    n_nodes = adj.shape[0]
    if offsets is None:
        offsets = [0]

    bounds = [int(o) for o in offsets]
    if not bounds or bounds[0] != 0:
        bounds = [0] + bounds
    if bounds[-1] != n_nodes:
        bounds = bounds + [n_nodes]

    n_slices = len(bounds) - 1
    if n_nodes == 0:
        return [] if is_static_graph(graph) else [[] for _ in range(n_slices)]

    # Slice membership, intra-slice degrees and per-slice, single-pass, deterministic.
    bounds_dev = xp.asarray(bounds, dtype=xp.int64)
    slice_of = xp.searchsorted(bounds_dev[1:], xp.arange(n_nodes, dtype=xp.int64),
                               side="right")

    # Per-nonzero slice id: slice boundaries in row space map to nonzero-space
    # boundaries through indptr, since rows are grouped by slice at level 0.
    nnz_bounds = adj.indptr[bounds_dev].astype(xp.int64)
    slice_of_nnz = xp.searchsorted(nnz_bounds[1:],
                                   xp.arange(adj.nnz, dtype=xp.int64),
                                   side="right")

    # Deterministic per-row reduction: the same cuSPARSE primitive the loop
    # used, applied once to the masked matrix instead of T times to submatrices.
    # ``masked`` aliases adj's index arrays; it is read-only and local.
    masked = xsp.csr_matrix(
        (adj.data * (slice_of[adj.indices] == slice_of_nnz), adj.indices, adj.indptr),
        shape=adj.shape)
    degree = xp.asarray(masked.sum(axis=1)).ravel().astype(xp.float32)
    n_intra = int(xp.count_nonzero(masked.data))
    del masked, slice_of_nnz

    # Deterministic per-slice totals: slices are contiguous, so a float64
    # prefix sum differenced at the bounds replaces T separate reductions
    # (and is more accurate than float32 per-slice sums at large m_t).
    cs = xp.concatenate((xp.zeros(1, xp.float64),
                         xp.cumsum(degree, dtype=xp.float64)))
    denom = xp.maximum(cs[bounds_dev[1:]] - cs[bounds_dev[:-1]],
                       1e-12).astype(xp.float32)  # 2*m_t

    # Gain thresholds relative to the mean intra-slice edge weight (1 if unweighted);
    # this makes the threshold relative on weighted graphs, avoiding matrix rescaling.
    epsilon = _EPS * (float(cs[-1]) / n_intra if n_intra else 1.0)

    # D[i, t] = intra-slice degree of node i in slice t (absent if not present).
    # Exactly one entry per row at level 0; aggregation takes unions of member
    # rows, so the nonzero count never grows.
    D = xsp.csr_matrix(
        (degree, slice_of, xp.arange(n_nodes + 1, dtype=xp.int64)),
        shape=(n_nodes, n_slices))
    coef = xp.float32(gamma) / denom              # gamma / (2*m_t)

    # Level-0 matrices, kept across iterations: every iteration restarts from them.
    adj0, D0 = adj, D
    two_mu = float(xp.sum(adj0.data, dtype=xp.float64))  # Normalizes the objective (2 mu).

    labels = xp.arange(n_nodes, dtype=xp.int64)   # First iteration starts from singletons.
    best_q, it = -float("inf"), 0
    while n_iterations < 0 or it < n_iterations:
        it += 1
        adj, D, lv = adj0, D0, None
        compose = xp.arange(n_nodes, dtype=xp.int64)  # Original node -> super-node.
        comm = relabel(labels, n_nodes)               # Community of each super-node.

        levels = 0
        for levels in range(1, max_levels + 1):
            lv = make_level(adj, D)
            n = lv.n

            # Local moving phase, parallelized on the GPU.
            comm, state, sweeps = move(lv, comm)

            # Connectivity pass: split every community into its connected components
            # on this level's graph. Super-nodes are connected sets of node copies
            # (refined parts are), so these are components of the supra-graph too.
            # Splitting never lowers the objective: no edges run between components,
            # only non-negative null terms are removed. One sync for the count.
            root = _split_components(adj, comm, lv.adj_rows)
            n_split = int(xp.count_nonzero(root == lv.idx)
                          - xp.count_nonzero(xp.bincount(comm, minlength=n)))
            if n_split:
                comm, state = root, None              # Cached product is stale.

            # Refinement phase, parallelized on the GPU.
            if refine:
                part, r_sweeps = refinement(lv, comm, state)
            else:
                comm = relabel(comm, n)
                part, r_sweeps = comm.copy(), 0
            log.debug("Leiden iteration %d, level %d/%d: %d moving sweep(s), %d split(s), "
                      "%d refinement sweep(s).", it, levels, max_levels, sweeps, n_split, r_sweeps)

            n_parts = int(part.max()) + 1
            if n_parts == n:
                break

            # Aggregate (contract by reduce_by_key) the refined partition,
            # the next level's communities from the non-refined one.
            seed_part = xp.zeros(n_parts, dtype=xp.int64)
            seed_part[part] = comm
            coo = adj.tocoo()
            adj = xsp.coo_matrix(
                (coo.data, (part[coo.row], part[coo.col])), shape=(n_parts, n_parts)).tocsr()

            # Update the per-slice null model for the next level.
            D = volumes(lv, part, n_parts)
            compose = part[compose]
            comm = relabel(seed_part, n)
            log.debug("Leiden iteration %d, level %d/%d coarsening done: %d super-nodes.",
                      it, levels, max_levels, n_parts)

        # Objective of this iteration's partition, on the last level's (small) graph,
        # which equals its level-0 value. One sync per iteration. Never lower than the
        # previous iteration's, up to rounding: keep-best starts from it, and neither
        # splitting nor aggregation lowers it.
        if lv is None or lv.adj is not adj:
            lv = make_level(adj, D)
        q = float(quality(lv, comm)) / (two_mu if two_mu > 0 else 1.0)
        log.info("Leiden iteration %d finished after %d/%d levels: Q = %.5f.",
                  it, levels, max_levels, q)

        # NOTE: Q is normalized, so here we use _EPS instead of rescaled `epsilon`.
        improved = q > best_q + _EPS
        if q > best_q:
            labels, best_q = comm[compose], q
        if not improved:
            break

    log.info("Leiden finished after %d iterations: Q = %.5f.", it, q)

    labels = to_host(relabel(labels, n_nodes)).astype(int).tolist()
    if is_static_graph(graph):
        return labels

    return [labels[start:end] for start, end in zip(bounds, bounds[1:])]


def _mix32(x, xp):
    """ MurmurHash3's 32-bit finalizer, elementwise on ``uint64``: a bijection on
    32-bit values that scatters consecutive inputs. Explicit ``uint64`` constants
    keep the arithmetic unsigned on NumPy 1.x, NumPy 2.x and CuPy alike.
    """
    m = xp.uint64(0xFFFFFFFF)
    x = x & m
    x = ((x ^ (x >> xp.uint64(16))) * xp.uint64(0x85EBCA6B)) & m
    x = ((x ^ (x >> xp.uint64(13))) * xp.uint64(0xC2B2AE35)) & m
    return x ^ (x >> xp.uint64(16))


def _split_components(adj, labels, rows=None):
    """ Component id per node of ``adj`` restricted to same-label entries.
    NOTE: Requires a symmetric ``adj``.

    Min-label propagation with pointer jumping: each sweep hooks every node to
    the smallest root among its same-label neighbours, then shortcuts
    ``root[root]``. Roots only decrease and never leave a component, so the fixed
    point is the smallest node id of each component, and nodes sharing an output
    value are connected through same-label edges by construction.

    One host sync per sweep; the scatter-min runs in float64
    (exact below 2**53) as integer atomics are not available for int64.
    """
    xp, xpx = _module_of(adj.data)
    n = adj.shape[0]
    if rows is None:
        rows = xp.repeat(xp.arange(n, dtype=xp.int64),
                         xp.diff(adj.indptr).astype(xp.int64))
    cols = adj.indices
    keep = (labels[rows] == labels[cols]) & (adj.data != 0)
    rows, cols = rows[keep], cols[keep]

    root = xp.arange(n, dtype=xp.int64)
    while True:
        new = root.astype(xp.float64)
        xpx.scatter_min(new, rows, root[cols].astype(xp.float64))
        new = new.astype(xp.int64)
        new = new[new]
        if bool((new == root).all()):
            return root
        root = new


def _row_blocks(adj, budget):
    """ Nonzero offsets that cut a CSR matrix into blocks of whole rows of about
    ``budget`` nonzeros each. A row longer than ``budget`` forms its own block.

    Depends only on the sparsity pattern, so it is computed once per matrix (one
    host transfer of ``nnz / budget`` offsets).
    """
    nnz = int(adj.nnz)
    if nnz <= budget:
        return [0, nnz]
    xp, _ = _module_of(adj.data)
    cuts = xp.arange(budget, nnz, budget, dtype=xp.int64)
    starts = adj.indptr[xp.searchsorted(adj.indptr, cuts, side="right") - 1]
    return sorted({0, nnz, *(int(s) for s in starts.tolist())})


def _relabel_reduce(adj, labels, n_labels, rows, blocks):
    """ Node-to-label connection triples ``(row, col, data)`` of ``adj @ P``, where
    ``P`` is the one-hot matrix of ``labels``, without forming ``P`` or an SpGEMM.

    Each nonzero ``(i, j, w)`` of ``adj`` contributes ``w`` to ``(i, labels[j])``, so
    the product is a relabeling of the column indices followed by a reduce-by-key on
    ``i * n_labels + labels[j]``. Blocks of whole rows (``blocks``, from ``_row_blocks``)
    keep every key within one block, so sort buffers scale with the block, not with
    ``nnz(adj)``. Sums are scattered into buffers of ``nnz(adj)`` entries (an upper
    bound on the output) at an offset kept on device: blocks add no host syncs, and one
    sync reads the output size. ``rows`` is the row expansion of ``adj``.

    Single call site so a future distributed backend is a substitution rather than a rewrite
    of the move and refinement phases. Output is (sorted by row, then label, no duplicates),
    with the index and value dtypes of the former cuSPARSE product (int32 when shape allows).

    NOTE: Duplicates are summed with ``scatter_add``, so on GPU the order of
    floating-point additions within a (row, label) pair may vary across runs.
    """
    xp, xpx = _module_of(adj.data)
    nnz = int(adj.nnz)
    idx = np.int32 if max(adj.shape[0], n_labels) <= np.iinfo(np.int32).max else np.int64
    row = xp.empty(nnz, dtype=idx)
    col = xp.empty(nnz, dtype=idx)
    val = xp.zeros(nnz, dtype=adj.data.dtype)
    if nnz == 0:
        return row, col, val

    k = xp.int64(n_labels)
    base = xp.zeros(1, dtype=xp.int64)  # Output offset of the current block, on device.

    for lo, hi in zip(blocks[:-1], blocks[1:]):
        key = rows[lo:hi] * k
        key += labels[adj.indices[lo:hi]]
        order = xp.argsort(key)
        key = key[order]

        # Output slot of each entry: block offset plus the number of key changes before it.
        dest = xp.concatenate((base, base + xp.cumsum(key[1:] != key[:-1], dtype=xp.int64)))
        xpx.scatter_add(val, dest, adj.data[lo:hi][order])
        r, c = xp.divmod(key, k)

        row[dest] = r  # Duplicates in ``dest`` write identical values.
        col[dest] = c
        base = dest[-1:] + 1

    total = int(base[0])
    return row[:total], col[:total], val[:total]


def _csr_keys(M, n_cols, rows=None):
    """ Globally sorted ``row * n_cols + col`` coordinate keys of a CSR matrix.

    Valid only for canonical CSR (indices sorted within each row, no duplicates),
    which makes random access by coordinate a single binary search. Callers must
    have run ``sum_duplicates`` and ``sort_indices`` on any SpGEMM output first;
    an unsorted matrix yields wrong values rather than an error; ``rows`` may be
    passed pre-computed to share row expansion with other matrix per-row kernels.
    """
    xp, _ = _module_of(M.data)
    if rows is None:
        rows = xp.repeat(xp.arange(M.shape[0], dtype=xp.int64),
                         xp.diff(M.indptr).astype(xp.int64))
    return rows * xp.int64(n_cols) + M.indices.astype(xp.int64)


def _gather(keys, data, query):
    """ ``M[row, col]`` for coordinate keys, zero where the entry is absent.
    """
    xp, _ = _module_of(data)
    if keys.shape[0] == 0:
        return xp.zeros(query.shape[0], dtype=data.dtype)
    pos = xp.clip(xp.searchsorted(keys, query), 0, keys.shape[0] - 1)
    return xp.where(keys[pos] == query, data[pos], data.dtype.type(0))


def _row_dot(A, B, keys_B, rows_a, rows_b, n_cols, one_per_row=None):
    """ Per-pair sparse row inner product :math:`\\sum_t A[a_e, t] \\, B[b_e, t]`.

    Cap on the expansion buffer of a single ``_row_dot`` block in entries by _BUDGET.
    The sampled product expands over one factor's nonzeros, so an unchunked call
    transiently allocates up to ``n_slices * nnz(adj @ P)`` - measurably several
    times the connection matrix itself once coarsening makes the degree matrix
    multi-slice. Chunking bounds that at a fixed cost in host round-trips
    (``expansion / _BUDGET`` per call, single digits in practice).

    ``one_per_row`` is passed explicitly at every call site to avoid the
    ``(diff(indptr) == 1).all()`` device sync; the ``None`` auto-detect is kept
    only as a fallback and short-circuits host-side on ``nnz != n_rows``.
    """
    xp, xpx = _module_of(A.data)
    m = rows_a.shape[0]
    out = xp.zeros(m, dtype=xp.float64)
    if m == 0 or A.nnz == 0 or B.nnz == 0:
        return out

    # Fast path: exactly one nonzero per row (the level-0 degree matrix). Pure
    # gather, no expansion and no reduction, so no chunking is needed either.
    if one_per_row is None:
        one_per_row = A.nnz == A.shape[0] and bool((xp.diff(A.indptr) == 1).all())
    if one_per_row:
        cols = A.indices.astype(xp.int64)[rows_a]
        return (A.data[rows_a] * _gather(
            keys_B, B.data, rows_b * xp.int64(n_cols) + cols)).astype(xp.float64)

    indptr = A.indptr.astype(xp.int64)
    counts = xp.diff(indptr)[rows_a]
    ends = xp.cumsum(counts)
    total = int(ends[-1])
    if total == 0:
        return out

    lo, base = 0, 0
    while lo < m:
        if total - base <= _BUDGET:
            # Common case: no second sync.
            hi, blk_total = m, total - base
        else:
            # Largest block whose expansion stays within budget; at least one pair.
            hi = max(int(xp.searchsorted(ends, base + _BUDGET, side="right")), lo + 1)
            blk_total = int(ends[hi - 1]) - base
        blk_counts = counts[lo:hi]

        # Ragged range: for each pair e, walk the nonzeros of row rows_a[e].
        e = xp.repeat(xp.arange(lo, hi, dtype=xp.int64), blk_counts)
        head = xp.repeat(xp.cumsum(blk_counts) - blk_counts, blk_counts)
        pos = xp.repeat(indptr[rows_a[lo:hi]], blk_counts) \
            + (xp.arange(blk_total, dtype=xp.int64) - head)
        cols = A.indices[pos].astype(xp.int64)

        xpx.scatter_add(out, e, (A.data[pos] * _gather(
            keys_B, B.data, rows_b[e] * xp.int64(n_cols) + cols)).astype(xp.float64))
        lo, base = hi, base + blk_total
    return out


class _ScatterCPU:
    """ NumPy stand-ins for ``cupyx.scatter_add``, ``scatter_max`` and ``scatter_min``,
    with the same in-place ``(out, index, values)`` signature. Unbuffered ``ufunc.at``,
    which accumulates in ``out.dtype`` like with GPU's atomics (i.e., float64). Unlike
    the GPU, on CPU the order of updates is fixed, so sums are reproducible across runs.

    NOTE: Vectorized from NumPy 1.25 onwards; on older versions ``ufunc.at`` is slower.
    """
    scatter_add = staticmethod(np.add.at)
    scatter_max = staticmethod(np.maximum.at)
    scatter_min = staticmethod(np.minimum.at)


def _resolve_pathway(device):
    """ Resolves ``device`` into ``(xp, xpx, xsp, to_host)``: the array module,
    the scatter-reduction namespace, the sparse module and the device-to-host
    copy. On ``'cpu'`` these are NumPy, :class:`_ScatterCPU`, ``scipy.sparse``
    and ``np.asarray``, so the caller's code is unchanged across devices.
    """
    if device == "cpu":
        import scipy.sparse as sp
        return np, _ScatterCPU, sp, np.asarray
    if device == "gpu":
        try:
            import cupy as cp
            import cupyx as cpx
            import cupyx.scipy.sparse as csp
        except ImportError as e:
            raise ImportError(
                "The `cupy` package is required for GPU computation. Available from PyPI/conda: "
                "`pip install cupy-cuda12x` (for CUDA 12) or `conda install -c conda-forge cupy`."
            ) from e
        return cp, cpx, csp, cp.asnumpy
    raise ValueError(f"Unsupported device: '{device}', expects 'cpu' or 'gpu'.")


def _module_of(array):
    """ ``(xp, xpx)`` pair matching the device ``array`` lives on, so the
    module-level kernels follow their inputs instead of taking a device flag.
    """
    if isinstance(array, np.ndarray):
        return np, _ScatterCPU
    import cupy as cp
    import cupyx as cpx
    return cp, cpx