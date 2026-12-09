from typing import Optional, Tuple

import numpy as np

from .poisson import _block_members, _self_loop_rate


def sample_bernoulli_edges(
    W: np.ndarray,
    comm: np.ndarray,
    a: Optional[np.ndarray],
    b: Optional[np.ndarray],
    directed: bool,
    selfloops: bool,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """ Samples edge lists with independent Bernoulli edges of probability
    ``min(1, Lambda[i, j])``, with ``Lambda[i, j] = W[z_i, z_j] * a_i * b_j``, per node pair:
    ordered pairs ``i != j`` if directed, unordered pairs ``i < j`` otherwise; self-loops, if
    allowed, with probability ``min(1, Lambda[i, i])`` if directed and
    ``min(1, Lambda[i, i] / 2)`` otherwise.

    Nodes are grouped by community and by weight up to a factor of two, so that a single bound
    ``q >= min(1, Lambda[i, j])`` holds for all pairs between two groups. Candidate pairs are
    drawn independently with probability ``q`` by geometric skipping and accepted with
    probability ``min(1, Lambda[i, j]) / q >= 1/4`` (thinning), which yields exact,
    independent Bernoulli edges in :math:`O(n + m + g^2)` expected time for ``g`` groups.
    """
    n = comm.size
    a = np.ones(n) if a is None else a
    b = np.ones(n) if b is None else b

    # Groups of nodes with positive weight: same community, weights within a factor of two.
    src_nodes, src_start, src_size, src_block, src_wmax = _weight_groups(comm, a)
    dst_nodes, dst_start, dst_size, dst_block, dst_wmax = (
        (src_nodes, src_start, src_size, src_block, src_wmax) if not directed
        else _weight_groups(comm, b))

    # Group pairs with their bound q and number of node pairs (each unordered pair once if
    # undirected: pairs between distinct groups g < h, plus pairs within a group).
    g, h = np.meshgrid(np.arange(src_size.size), np.arange(dst_size.size), indexing="ij")
    g, h = g.ravel(), h.ravel()
    if not directed:
        g, h = g[g <= h], h[g <= h]
    q = np.minimum(1.0, W[src_block[g], dst_block[h]] * src_wmax[g] * dst_wmax[h])
    g, h, q = g[q > 0], h[q > 0], q[q > 0]

    # Candidate positions among each group pair's node pairs, then nodes and thinning.
    pair, pos = _bernoulli_positions(q, src_size[g] * dst_size[h], rng)
    gp, hp = g[pair], h[pair]
    src = src_nodes[src_start[gp] + pos // dst_size[hp]]
    dst = dst_nodes[dst_start[hp] + pos % dst_size[hp]]
    p = np.minimum(1.0, W[comm[src], comm[dst]] * a[src] * b[dst])
    keep = rng.random(src.size) * q[pair] < p

    # Undirected: keep each pair within a group once (i < j), drop self-pairs (sampled below).
    # Directed: self-pairs are drawn with probability min(1, Lambda[i, i]), kept if allowed.
    if not directed:
        keep &= (gp != hp) | (src < dst)
    elif not selfloops:
        keep &= src != dst

    src, dst = src[keep], dst[keep]

    if not directed and selfloops:
        loops = np.flatnonzero(
            rng.random(n) < np.minimum(1.0, _self_loop_rate(W, comm, a, b, directed)))
        src, dst = np.concatenate([src, loops]), np.concatenate([dst, loops])

    return src, dst


def _clipped_fraction(
    W: np.ndarray,
    comm: np.ndarray,
    a: Optional[np.ndarray],
    b: Optional[np.ndarray],
    directed: bool,
) -> float:
    """ Approximate fraction of expected edges lost by capping Bernoulli probabilities at one,
    ``sum(max(0, Lambda - 1)) / sum(Lambda)`` over ordered node pairs, computed per block
    pair from sorted weights without forming ``Lambda``.
    """
    if a is None:
        return 0.0  # Without degrees, probabilities are entries of B in [0, 1].

    k = W.shape[0]
    members = _block_members(comm, k)
    total = float(np.sum(W * np.outer(np.bincount(comm, weights=a, minlength=k),
                                      np.bincount(comm, weights=b, minlength=k))))
    if total <= 0:
        return 0.0

    excess = 0.0
    for r in range(k):
        ar = a[members[r]]
        if ar.size == 0:
            continue
        for s in range(k):
            bs = np.sort(b[members[s]])[::-1]
            if bs.size == 0 or W[r, s] * ar.max() * bs[0] <= 1:
                continue
            # For each source i, targets with b_j >= 1 / (W a_i) have Lambda >= 1.
            cum = np.concatenate([[0.0], np.cumsum(bs)])
            with np.errstate(divide="ignore"):
                cnt = np.searchsorted(-bs, -1.0 / (W[r, s] * ar), side="right")
            excess += float(np.sum(W[r, s] * ar * cum[cnt] - cnt))

    return excess / total


def _weight_groups(
    comm: np.ndarray,
    w: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """ Groups nodes with positive weight by community and by ``floor(log2(w))``, so weights
    within a group differ by less than a factor of two. Returns the grouped node indices and,
    per group, its start offset, size, community, and largest weight.
    """
    nodes = np.flatnonzero(w > 0)
    level = np.floor(np.log2(w[nodes])).astype(np.int64)
    order = np.lexsort((nodes, level, comm[nodes]))
    nodes, level = nodes[order], level[order]

    new = np.ones(nodes.size, dtype=bool)
    new[1:] = (comm[nodes][1:] != comm[nodes][:-1]) | (level[1:] != level[:-1])
    start = np.flatnonzero(new)
    size = np.diff(np.append(start, nodes.size))
    wmax = np.maximum.reduceat(w[nodes], start) if nodes.size else np.zeros(0)
    return nodes, start, size, comm[nodes[start]], wmax


def _bernoulli_positions(
    q: np.ndarray,
    N: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """ For each segment ``s``, selects every position in ``[0, N[s])`` independently with
    probability ``q[s]`` by geometric skipping, vectorized across segments. Returns the
    segment and position of each selected entry.
    """
    seg_out, pos_out = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]
    seg = np.arange(q.size)
    last = np.full(q.size, -1, dtype=np.int64)

    while seg.size:
        qs, Ns, ls = q[seg], N[seg], last[seg]
        remaining = Ns - ls - 1
        # Gaps drawn per segment: expected count plus slack, at most the positions remaining.
        mean = remaining * qs
        L = np.minimum(np.ceil(mean + 4 * np.sqrt(mean) + 4).astype(np.int64), remaining)

        rep = np.repeat(np.arange(seg.size), L)
        gaps = rng.geometric(qs[rep])
        start = np.cumsum(L) - L
        cs = np.cumsum(gaps)
        pos = ls[rep] + cs - np.repeat(cs[start] - gaps[start], L)

        valid = pos < Ns[rep]
        seg_out.append(seg[rep[valid]])
        pos_out.append(pos[valid])

        # Segments whose last draw has not reached the end continue from there.
        end = pos[start + L - 1]
        cont = end < Ns - 1
        last[seg[cont]] = end[cont]
        seg = seg[cont]

    return np.concatenate(seg_out), np.concatenate(pos_out)
