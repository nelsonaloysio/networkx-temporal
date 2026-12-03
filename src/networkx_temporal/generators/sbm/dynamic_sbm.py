from typing import List, Optional, Union
from warnings import warn

import networkx as nx
import numpy as np
import scipy.sparse as sp

from ..generators import transition_node_memberships
from ...classes.factory import empty_graph
from ...typing import Literal, TemporalGraph, StaticGraph

try:
    from networkx import from_scipy_sparse_array
except ImportError:
    from networkx import from_scipy_sparse_matrix as from_scipy_sparse_array

DISTRIBUTION = Literal["poisson", "bernoulli"]
DISTRIBUTIONS = list(DISTRIBUTION.__args__)


def dynamic_stochastic_block_model(
    B: List[List[float]],
    z: List[int],
    d: Optional[List[int]] = None,
    d_out: Optional[List[int]] = None,
    t: Optional[int] = 1,
    transition_matrix: Optional[List[float]] = None,
    fix_transition_prob: Optional[bool] = False,
    directed: Optional[bool] = False,
    multigraph: Optional[bool] = True,
    isolates: Optional[bool] = True,
    selfloops: Optional[bool] = False,
    create_using: Optional[Union[TemporalGraph, StaticGraph]] = None,
    distribution: DISTRIBUTION = "poisson",
    sparse: Optional[bool] = None,
    seed: Optional[int] = None,
) -> TemporalGraph:
    """ Generates a dynamic stochastic block model graph.
    Returns a :class:`~networkx_temporal.classes.TemporalGraph` object.

    This model is based on a dynamic SBM model [1]_, where nodes are assigned to communities
    that may transition over time, and edges are generated based on community memberships
    at each snapshot. Transitions are modeled as a Markov process, where the community
    membership of node :math:`i` at time :math:`t+1`, denoted by :math:`z^{(t+1)}_i`, depends
    only on its membership at time :math:`t`, i.e.,

    .. math::

        P(z_i^{(t+1)}) = \\tau({z_i^{(t)}}),

    where :math:`\\boldsymbol{\\tau}` is the transition matrix with the same shape of the
    block matrix :math:`\\mathbf{B}`. Adjacencies :math:`\\mathbf{A}^{(t)}` at snapshot :math:`t`
    are sampled from a Poisson (default) or Bernoulli (if ``distribution='bernoulli'``)
    distribution considering the temporal communities :math:`\\mathbf{z}^{(t)}`,
    with expected adjacencies given by

    .. math::

        P(
        \\mathbf{A}^{(t)} \\vert \\mathbf{B}, \\mathbf{z}^{(t)}, \\mathbf{d}, \\mathbf{d_{out}}) =
        \\mathbf{\\Theta_{out}} \\; \\mathbf{C} \\; \\mathbf{B} \\;
        \\mathbf{C}^\\text{T} \\; \\mathbf{\\Theta_{in}},

    where :math:`\\mathbf{C}` is the :math:`n \\times k` community assignment matrix and
    :math:`\\mathbf{\\Theta}` are diagonal matrices of degree-correction factors given by the
    inverse square root of the sum of expected node degrees.
    Degree correction factors are computed based on the expected degree vectors, which are
    fixed over time (for all snapshots), instead of based on the actual degree of nodes at each
    snapshot.

    Under the Poisson model, edge multiplicities are drawn as counts, yielding a multigraph;
    set ``multigraph=False`` to collapse counts to a binary adjacency. Note that the Bernoulli
    model and ``min(Poisson, 1)`` are *not* equivalent at non-vanishing density: collapsing
    Poisson counts yields :math:`\\text{Bernoulli}(1 - e^{-\\lambda})`, not
    :math:`\\text{Bernoulli}(\\lambda)`. For a true simple SBM graph in the dense regime,
    use ``distribution='bernoulli'`` and ensure that the block matrix :math:`\\mathbf{B}` has
    entries in :math:`[0, 1]`.

    If ``fix_transition_prob=True``, node community transition probabilities are fixed
    based on their initial memberships at :math:`t=0` for all :math:`t>0` snapshots; otherwise,
    considering their most recent memberships.
    For details on the generative model, see the
    :func:`~networkx_temporal.generators.stochastic_block_model` function.

    .. seealso::

        - The `graph-tool <https://graph-tool.skewed.de>`__ library for efficient
          implementations of stochastic block models for graph generation and inference, with
          features such as hierarchical community structures.
        - The `tadc-sbm <https://pypi.org/project/tadc-sbm/>`__ library for the generation
          of time-varying, attributed, degree-corrected stochastic block model graphs, using
          graph-tool as the computational backend.

    .. rubric:: Example

    To generate a dynamic SBM with :math:`k=4` communities of :math:`n=8` nodes each, :math:`p=0.8`
    within-community edge probabilities, :math:`t=4` snapshots, :math:`\\eta=0.9` temporal
    community stability, and expected node degree distribution following a Zipf (power-law)
    with exponent :math:`\\alpha=2`:

    .. code-block:: python

        >>> import networkx_temporal as tx
        >>>
        >>> n = 8          # Nodes per community.
        >>> k = 4          # Number of communities.
        >>> t = 4          # Number of temporal snapshots.
        >>> p = 0.8        # Within-community edge probability.
        >>> eta = 0.9      # Stability of community memberships.
        >>> alpha = 2      # Exponent for degree distribution (Zipf).
        >>>
        >>> B = tx.generate_block_matrix(k, p)
        >>> z = tx.generate_community_vector(n, k)
        >>> d = tx.generate_degree_vector([n]*k, max_degree=n, alpha=alpha, seed=0)
        >>> tau = tx.generate_transition_matrix(k, eta)
        >>>
        >>> TG = tx.generators.dynamic_sbm(
        ...     B=B, z=z, d=d, t=t,
        ...     transition_matrix=tau,
        ...     fix_transition_prob=False,
        ...     seed=0
        ... )
        >>> print(TG)

        TemporalMultiGraph (t=4) with 32 nodes and 97 edges

    Interaction times are stored in the edge attribute ``time``. To inspect how community sizes
    changed over time, we may iterate over snapshots and the node attribute ``community``:

    .. code-block:: python

        >>> community = tx.get_node_attributes(TG, "community", index=False)
        >>> for t, G in enumerate(TG):
        ...     clusters = [len([i for i in community[t] if i == c]) for c in set(community[t])]
        ...     print(f"t={t}: {G.order()} nodes, {G.size()} edges, {clusters} community sizes")

        t=0: 32 nodes, 33 edges, [8, 8, 8, 8] community sizes
        t=1: 32 nodes, 28 edges, [9, 8, 9, 6] community sizes
        t=2: 32 nodes, 15 edges, [9, 9, 9, 5] community sizes
        t=3: 32 nodes, 21 edges, [11, 8, 7, 6] community sizes

    Let's plot the resulting temporal graph, coloring nodes and edges by community memberships.
    We observe that few nodes transition between communities over time as :math:`\\eta=0.9`, while
    most edges remain within communities and node degree distribution remains similar over time:

    .. code-block:: python

        >>> import matplotlib.pyplot as plt
        >>> colors = plt.cm.tab10.colors
        >>>
        >>> community = [[x for n, x in G.nodes(data="community")] for G in TG]
        >>>
        >>> node_colors = [[colors[x] for n, x in G.nodes(data="community")] for G in TG]
        >>>
        >>> edge_colors = [[colors[community[t][u]] if community[t][u] == community[t][v]
        ...                else "gray" for u, v in G.edges()] for t, G in enumerate(TG)]
        >>>
        >>> tx.draw(TG, figsize=(9, 2.5), layout="circular",
        ...         labels=True, node_size=120, font_size=9,
        ...         temporal_node_color=node_colors,
        ...         temporal_edge_color=edge_colors)

    .. image:: ../../assets/figure/generators/dynamic_stochastic_block_model.png
       :align: center

    .. [1] Amir Ghasemian et al. (2016).
        Detectability Thresholds and Optimal Algorithms for Community Structure in Dynamic
        Networks. doi: `10.1103/PhysRevX.6.031005 <https://doi.org/10.1103/PhysRevX.6.031005>`__

    :param B: Block matrix with edge probabilities (Bernoulli) or rates (Poisson).
    :param z: Community vector assigning nodes to clusters.
    :param d: Vector of expected node degrees.
        For directed graphs, this sets the in-degree vector.
    :param d_out: Expected node out-degrees vector (for asymmetric directed graphs).
        For directed graphs, if unset, out-degrees default to the in-degree vector ``d``.
        For undirected graphs, this parameter is ignored.
    :param t: Number of snapshots to generate.
    :param transition_matrix: Transition matrix used for snapshots.
        If unset, nodes do not transition communities over time.
    :param fix_transition_prob: If ``True``, node transition probabilities refer
        to the ground truth probabilities in every snapshot. Default is ``False``.
    :param directed: Whether edges are directed. Defaults to ``False``.
    :param multigraph: Allows parallel edges. Defaults to ``True``.
    :param isolates: Allows isolated nodes. Default is ``True``.
        If ``False``, isolates are removed from each snapshot; remaining nodes keep their
        indices, matching positions in ``z`` and ``d``.
    :param selfloops: Allows self-loops. Default is ``False``.
    :param object create_using: Static or :class:`~networkx_temporal.classes.TemporalGraph` to use
        as constructor. Optional. Does not allow setting ``directed`` and ``multigraph`` if passed.
    :param str distribution: Edge sampling distribution, either ``'poisson'`` (default) or
        ``'bernoulli'``. Poisson yields edge counts (a multigraph); Bernoulli yields a
        simple graph and requires ``B`` entries in ``[0, 1]``.
    :param sparse: Whether to build each snapshot from a sparse adjacency matrix. Only used if
        ``distribution='bernoulli'``; Poisson snapshots are always sampled as edge lists in
        :math:`O(n + m)` time and memory. Deprecated and will be removed in future versions.
    :param seed: Random number generator state.

    :note: Alias to :func:`~networkx_temporal.generators.dynamic_sbm`.
    """
    if t is not None and (type(t) != int or t < 1):
        raise ValueError("Number of snapshots `t` must be a positive integer.")
    if sparse is not None:
        warn("Parameter `sparse` is deprecated and will be removed in future versions.",
             DeprecationWarning)

    if create_using is not None and (directed is not None or multigraph is not None):
        raise ValueError("Argument `create_using` is exclusive with `multigraph` and `directed`.")
    if type(create_using) is type:
        create_using = create_using()

    if create_using is not None:
        directed = create_using.is_directed()
        multigraph = create_using.is_multigraph()
    if multigraph is None:
        multigraph = True
    if directed is None:
        directed = True if d_out is not None else False

    create_using = getattr(nx, f"{'Multi' if multigraph else ''}{'Di' if directed else ''}Graph")
    if d_out is not None and not directed:
        raise ValueError("Argument `d_out` requires a `directed` graph or `create_using` if set.")

    # Block matrix as a dense float array (k x k, always small).
    B = B.toarray() if sp.issparse(B) else np.asarray(B, dtype=float)
    if B.ndim != 2 or B.shape[0] != B.shape[1]:
        raise ValueError("Block matrix `B` must be square.")

    if distribution == "poisson":
        if np.any(B < 0):
            raise ValueError("Block matrix `B` must be non-negative for Poisson.")
    elif distribution == "bernoulli":
        if np.any(B < 0) or np.any(B > 1):
            raise ValueError("Block matrix `B` must have probabilities in [0, 1] for Bernoulli.")
    else:
        raise ValueError(f"Invalid distribution '{distribution}'. Must be one of {DISTRIBUTIONS}.")

    communities = z
    if len(z) < 1:
        raise ValueError("Community vector `z` must have at least one node.")
    if any(c < 0 or c >= len(B) for c in z):
        raise ValueError("Community vector `z` contains invalid community indices.")

    tau = transition_matrix
    if tau is not None and (len(tau) != len(B) or len(tau[0]) != len(B[0])):
        raise ValueError("Transition matrix `tau` must match block matrix `B` shape.")
    if tau is not None:
        tau_values = np.asarray(tau)
        if np.any(tau_values < 0):
            raise ValueError("Transition matrix `tau` must be nonnegative.")
        row_sums = tau_values.sum(axis=1)
        if not np.allclose(row_sums, 1):
            raise ValueError("Transition matrix `tau` rows must sum to 1.")

    deg = d
    if d is not None and (len(z) != len(d) or (d_out is not None and len(d) != len(d_out))):
        raise ValueError("Communities `z` length differs from degree vectors `d` or `d_out`.")

    # Node in- and out-degree vectors.
    if deg is not None:
        if directed:
            d_in = np.array(deg)
            if d_out is None:
                d_out = d_in.copy()
        else:
            d_in = d_out = np.array(deg)
        theta_in = d_in / np.sqrt(np.sum(d_in))
        theta_out = d_out / np.sqrt(np.sum(d_out))

    TG = empty_graph(directed=directed, multigraph=multigraph)
    seeds = np.random.SeedSequence(seed).spawn(t or 1)

    for ti, ss in enumerate(seeds):
        edge_seed, transition_seed = ss.spawn(2)
        rng = np.random.default_rng(edge_seed)

        # Transition nodes to communities based on current or initial memberships.
        if ti > 0 and tau is not None:
            communities = transition_node_memberships(
                communities=z if fix_transition_prob else communities,
                transition_matrix=tau,
                seed=transition_seed,
            )

        comm = np.asarray(communities)

        # Target number of edges for the degree-corrected model.
        if deg is not None:
            total_target_edges = float(np.sum(d_out)) if directed else float(np.sum(d_in)) / 2.0
        else:
            total_target_edges = None

        if distribution == "poisson":
            # Sparse sampler: O(n + m) time and memory, same distribution as a dense draw.
            src, dst = _sample_poisson_edges(
                B, comm,
                a=theta_out if deg is not None else None,
                b=theta_in if deg is not None else None,
                directed=directed,
                selfloops=selfloops,
                total_target_edges=total_target_edges,
                rng=rng,
            )
            # Simple graphs collapse parallel edges on insertion.
            G = create_using()
            G.add_nodes_from(range(comm.size))
            G.add_edges_from(zip(src.tolist(), dst.tolist()), weight=1)

        elif distribution == "bernoulli":
            # Dense sampler: O(n^2) per snapshot, as Bernoulli edges do not split by block.
            # Probability matrix P[i, j] = B[z_i, z_j]; since C is one-hot, C · B · C^T is a
            # block gather (avoids forming C explicitly).
            P = B[np.ix_(comm, comm)]

            # Remove self-loops if specified.
            if not selfloops:
                np.fill_diagonal(P, 0.0)
            # Take upper triangle for undirected graphs (one draw per unordered pair).
            if not directed:
                P = np.triu(P)
            # Degree-correction factors (fixed expected degrees, not per-snapshot degrees).
            if deg is not None:
                P *= theta_out[:, None]
                P *= theta_in[None, :]

            # Rescale so the expected edge count matches the target degree sum.
            if total_target_edges is not None:
                total_expected_edges = float(P.sum())
                P *= 0.0 if total_expected_edges <= 0 else (
                    total_target_edges / total_expected_edges)

            np.clip(P, 0.0, 1.0, out=P)
            A = rng.binomial(1, P)

            # Build the snapshot graph from the adjacency matrix.
            if sparse:
                # NOTE: CSR from dense array stores no explicit zeros.
                A = sp.csr_matrix(A)
                G = from_scipy_sparse_array(A, parallel_edges=False, create_using=create_using)
            else:
                G = nx.from_numpy_array(A, parallel_edges=False, create_using=create_using)
        nx.set_node_attributes(
            G,
            {n: int(comm[n]) for n in G.nodes()},
            "community"
        )
        nx.set_edge_attributes(G, ti, "time")
        if not isolates:
            G.remove_nodes_from(list(nx.isolates(G)))
        TG.append(G)

    return TG


def _sample_poisson_edges(
    W: np.ndarray,
    comm: np.ndarray,
    a: Optional[np.ndarray],
    b: Optional[np.ndarray],
    directed: bool,
    selfloops: bool,
    total_target_edges: Optional[float],
    rng: np.random.Generator,
):
    """ Samples edge lists with independent Poisson counts of rate ``W[z_i, z_j] * a_i * b_j``
    per node pair: ordered pairs ``i != j`` if directed, unordered pairs ``i < j`` otherwise,
    and ``i == j`` if self-loops are allowed. If ``total_target_edges`` is set, rates are
    rescaled so the expected number of edges matches it.

    By Poisson splitting, drawing one count per block pair ``(r, s)`` with rate
    ``W[r, s] * sum(a[r]) * sum(b[s])`` and assigning each edge endpoints in proportion to
    ``a`` and ``b`` is equivalent to drawing every node pair independently, in
    :math:`O(n + m + k^2)` time and memory instead of :math:`O(n^2)`.
    """
    n, k = comm.size, W.shape[0]
    a = np.ones(n) if a is None else np.asarray(a, dtype=float)
    b = np.ones(n) if b is None else np.asarray(b, dtype=float)

    # Node weight totals per block, and per-node self-pair rates.
    A = np.bincount(comm, weights=a, minlength=k)
    Bw = np.bincount(comm, weights=b, minlength=k)
    self_rate = W[comm, comm] * a * b

    # Expected counts per block pair. Undirected: one draw per unordered block pair, and half
    # the rate within blocks, as ordered draws visit each unordered node pair twice.
    # Nodes grouped by block, computed once for both endpoint draws.
    node_order = np.argsort(comm, kind="stable")
    node_bounds = np.searchsorted(comm[node_order], np.arange(k + 1))
    members = [node_order[node_bounds[r]:node_bounds[r + 1]] for r in range(k)]

    rate = W * np.outer(A, Bw)
    if not directed:
        rate = np.triu(rate)
        rate[np.diag_indices(k)] /= 2.0

    # Expected edges: self-pairs drawn within blocks are always discarded if undirected
    # (self-loops are drawn separately with full rate), and if directed only without self-loops.
    total = rate.sum()
    if not directed:
        total += self_rate.sum() * (1.0 if selfloops else 0.0) - self_rate.sum() / 2.0
    elif not selfloops:
        total -= self_rate.sum()

    if total_target_edges is not None:
        scale = 0.0 if total <= 0 else total_target_edges / total
        rate *= scale
        self_rate *= scale

    # Number of edges per block pair, then source and target blocks for every edge.
    M = rng.poisson(rate)
    r, s = np.nonzero(M)
    counts = M[r, s]
    src = _draw_nodes(np.repeat(r, counts), members, a, rng)
    dst = _draw_nodes(np.repeat(s, counts), members, b, rng)

    # Discard self-pairs drawn within blocks (undirected: always; directed: if not allowed).
    if not directed or not selfloops:
        keep = src != dst
        src, dst = src[keep], dst[keep]

    # Undirected self-loops, with the same rate as the diagonal of a dense draw.
    if not directed and selfloops:
        loops = np.repeat(np.arange(n), rng.poisson(self_rate))
        src, dst = np.concatenate([src, loops]), np.concatenate([dst, loops])

    return src, dst


def _draw_nodes(
    blocks: np.ndarray,
    members: List[np.ndarray],
    w: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """ Draws one node per entry of ``blocks``, among that block's ``members``, in
    proportion to their weights ``w`` (inverse-CDF sampling). """
    out = np.empty(blocks.size, dtype=np.int64)
    order = np.argsort(blocks, kind="stable")
    bounds = np.searchsorted(blocks[order], np.arange(len(members) + 1))

    for r, nodes in enumerate(members):
        lo, hi = bounds[r], bounds[r + 1]
        if hi == lo:
            continue
        # Nodes with zero weight never receive edges.
        nodes = nodes[w[nodes] > 0]
        cdf = np.cumsum(w[nodes])
        x = rng.random(hi - lo) * cdf[-1]
        j = np.minimum(np.searchsorted(cdf, x, side="right"), nodes.size - 1)
        out[order[lo:hi]] = nodes[j]

    return out


def dynamic_sbm(*args, **kwargs) -> TemporalGraph:
    return dynamic_stochastic_block_model(*args, **kwargs)
dynamic_sbm.__doc__ = dynamic_stochastic_block_model.__doc__ + "\n:meta private:"
