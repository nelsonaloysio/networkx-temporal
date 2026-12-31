from typing import List, Optional, Tuple, Union
from warnings import warn

import networkx as nx
import numpy as np
import scipy.sparse as sp

from .bernoulli import sample_bernoulli_edges, _clipped_fraction
from .poisson import sample_poisson_edges
from ...classes import empty_graph, EventList
from ..generators import transition_node_memberships
from ...typing import Literal, TemporalGraph, StaticGraph
from ...utils import _is_int

_DISTRIBUTION = Literal["poisson", "bernoulli"]
_DISTRIBUTIONS = list(_DISTRIBUTION.__args__)

# Fraction of expected edges lost to Bernoulli probabilities above one before warning.
_CLIP_WARN_THRESHOLD = 0.01


def dynamic_stochastic_block_model(
    B: List[List[float]],
    z: List[int],
    d: Optional[List[float]] = None,
    d_out: Optional[List[float]] = None,
    t: Optional[int] = 1,
    transition_matrix: Optional[List[float]] = None,
    fix_transition_prob: bool = False,
    directed: Optional[bool] = None,
    multigraph: Optional[bool] = None,
    isolates: bool = True,
    selfloops: bool = False,
    create_using: Optional[Union[TemporalGraph, StaticGraph]] = None,
    distribution: _DISTRIBUTION = "poisson",
    as_events: bool = False,
    sparse: Optional[bool] = None,
    seed: Optional[int] = None,
) -> Union[TemporalGraph, EventList]:
    """ Generates a dynamic stochastic block model graph.
    Returns a :class:`~networkx_temporal.classes.TemporalGraph` object, or edge events and
    their node attributes if ``as_events=True``.

    This model is based on a dynamic SBM [1]_, where nodes are assigned to communities that may
    transition over time, and edges are generated based on community memberships at each
    snapshot. Transitions are modeled as a Markov process, where the community membership of
    node :math:`i` at time :math:`t+1`, denoted by :math:`z^{(t+1)}_i`, depends only on its
    membership at time :math:`t`, i.e.,

    .. math::

        P(z_i^{(t+1)} = s \\mid z_i^{(t)} = r) = \\tau_{rs},

    where :math:`\\boldsymbol{\\tau}` is the transition matrix, with the same shape as the block
    matrix :math:`\\mathbf{B}`. If the argument ``fix_transition_prob=True`` is passed, memberships
    at every snapshot :math:`t>0` are drawn from the initial memberships instead of the most recent
    ones, i.e., :math:`P(z_i^{(t)} = s) = \\tau({z_i^{(0)} s})` instead.

    Adjacencies :math:`\\mathbf{A}^{(t)}` at snapshot :math:`t` are sampled independently per node
    pair from a Poisson (default) or Bernoulli (if ``distribution='bernoulli'``) distribution,
    with expected adjacency

    .. math::

        \\mathbb{E}[\\mathbf{A}^{(t)}] = \\boldsymbol{\\Lambda}^{(t)} =
        \\mathbf{\\Theta}^{(t)}_{out} \\; \\mathbf{C}^{(t)} \\; \\mathbf{\\Omega}^{(t)} \\;
        \\mathbf{C}^{(t)\\text{T}} \\; \\mathbf{\\Theta}^{(t)}_{in},

    where :math:`\\mathbf{C}^{(t)}` is the :math:`n \\times k` community assignment matrix at
    snapshot :math:`t`, after transitions. Degree-correction factors are recomputed per
    snapshot for the current memberships, so expected degrees stay fixed over time even as
    community sizes change. Affinities between communities (blocks) depend only on
    :math:`\\mathbf{B}`. For details on the generative model, see
    :func:`~networkx_temporal.generators.stochastic_block_model`.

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
    most edges remain within communities and expected node degrees remain fixed over time:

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

    .. versionchanged:: 1.5



        - Bernoulli sampling yields simple graphs, with self-loops :math:`lambda_ii/2` if undirected.
        - Uses ``numpy.random.default_rng``; outputs differ for a same ``seed``, including snapshots
          ``t > 0`` of a sequence versus ``seed=n+t``.

    :param B: Block matrix with edge probabilities (Bernoulli) or rates (Poisson) between
        communities. Must be symmetric for undirected graphs. If ``d`` is set, only relative
        affinities matter, not its scale.
    :param z: Community vector assigning nodes to communities, with indices in
        ``[0, k)`` for a :math:`k \\times k` block matrix. Sets memberships at :math:`t=0`.
    :param d: Vector of expected node degrees.
        For directed graphs, this sets the in-degree vector.
    :param d_out: Expected node out-degrees vector (for asymmetric directed graphs).
        If only one of ``d`` or ``d_out`` is set, the other defaults to it. If their sums
        differ, in-degrees are rescaled to the out-degree sum.
        Requires a directed graph; if set, ``directed`` defaults to ``True``.
    :param t: Number of snapshots to generate.
    :param transition_matrix: Matrix of shape :math:`k \\times k`, with rows summing
        to one: entry :math:`(r, s)` is the probability of a node moving from community
        :math:`r` to :math:`s` between snapshots. If unset, memberships are fixed.
    :param fix_transition_prob: If ``True``, memberships at every snapshot :math:`t>0` are drawn
        from the initial memberships ``z`` instead of the most recent ones. Only used if
        ``transition_matrix`` is set. Default is ``False``.
    :param directed: Whether edges are directed. Defaults to ``False``, or to ``True`` if
        ``d_out`` is set.
    :param multigraph: Allows parallel edges. Defaults to ``True``.
    :param isolates: Allows isolated nodes (without any connections). Default is ``True``.
        If ``False``, isolates are removed from each snapshot; remaining nodes keep their
        indices, matching positions in ``z`` and ``d``.
    :param selfloops: Allows self-loops. Default is ``False``.
    :param object create_using: Static or :class:`~networkx_temporal.classes.TemporalGraph` to use
        as constructor. Optional. Does not allow setting ``directed`` and ``multigraph`` if passed.
    :param str distribution: Edge sampling distribution, either ``'poisson'`` (default) or
        ``'bernoulli'``. Poisson yields edge counts (a multigraph); Bernoulli yields
        simple graphs, and requires ``B`` entries in ``[0, 1]`` if no degrees are set.
    :param as_events: If ``True``, returns a
        :class:`~networkx_temporal.classes.EventList` instead of a temporal graph,
        Edges match the graph returned, including parallel edges merged if ``multigraph=False``.
        If ``True``, ``isolates`` has no effect. Default is ``False``.
    :param seed: Integer seed for reproducibility. Optional.

    :note: Alias to :func:`~networkx_temporal.generators.dynamic_sbm`.
    """
    if t is not None:
        if not _is_int(t):
            raise TypeError("Number of snapshots `t` must be a positive integer.")
        if t < 1:
            raise ValueError("Number of snapshots `t` must be a positive integer.")
    if create_using is not None and (directed is not None or multigraph is not None):
        raise ValueError("Argument `create_using` is exclusive with `multigraph` and `directed`.")
    if sparse is not None:
        warn("Parameter `sparse` is deprecated and will be removed in future versions.",
            DeprecationWarning)

    if isinstance(create_using, type):
        create_using = create_using()
    if create_using is not None:
        directed = create_using.is_directed()
        multigraph = create_using.is_multigraph()

    if multigraph is None:
        multigraph = True
    if directed is None:
        directed = d_out is not None

    create_using = getattr(nx, f"{'Multi' if multigraph else ''}{'Di' if directed else ''}Graph")

    if d_out is not None and not directed:
        raise ValueError("Argument `d_out` requires a directed graph.")

    # Block matrix as a dense float array (k x k, always small).
    B = B.toarray() if sp.issparse(B) else np.asarray(B, dtype=float)
    if B.ndim != 2 or B.shape[0] != B.shape[1]:
        raise ValueError("Block matrix `B` must be square.")
    if not directed and not np.allclose(B, B.T):
        raise ValueError("Block matrix `B` must be symmetric for undirected graphs.")

    if distribution not in _DISTRIBUTIONS:
        raise ValueError(f"Invalid distribution '{distribution}'. Must be one of {_DISTRIBUTIONS}.")
    if np.any(B < 0):
        raise ValueError("Block matrix `B` must be non-negative.")
    if distribution == "bernoulli" and d is None and d_out is None and np.any(B > 1):
        raise ValueError("Block matrix `B` must have probabilities in [0, 1] for Bernoulli.")

    communities = z
    z_values = np.asarray(z)
    if z_values.ndim != 1 or z_values.size < 1:
        raise ValueError("Community vector `z` must have at least one node.")
    if not np.issubdtype(z_values.dtype, np.integer):
        raise ValueError("Community vector `z` must contain integer community indices.")
    if np.any(z_values < 0) or np.any(z_values >= len(B)):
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

    # Node in- and out-degree vectors; if only one is set, the other defaults to it.
    d_in = None if d is None else np.asarray(d, dtype=float)
    d_out = None if d_out is None else np.asarray(d_out, dtype=float)
    d_in = d_out if d_in is None else d_in
    d_out = d_in if d_out is None else d_out

    if d_in is not None:
        if d_in.shape != z_values.shape or d_out.shape != z_values.shape:
            raise ValueError("Communities `z` length differs from degree vectors `d` or `d_out`.")
        if np.any(d_in < 0) or np.any(d_out < 0):
            raise ValueError("Degree vectors `d` and `d_out` must be non-negative.")
        if not np.isclose(d_in.sum(), d_out.sum()):
            warn("Sums of in-degrees `d` and out-degrees `d_out` differ; rescaling in-degrees "
                 "to match the out-degree sum, as each edge adds one to both.")
            d_in = d_in * (d_out.sum() / d_in.sum())

    if d_out is not None:
        m = d_out.sum() / (1 if directed else 2)
    else:
        s = np.bincount(z_values, minlength=len(B))
        m = (s @ B @ s - (0 if selfloops else np.diag(B) @ s)) / (1 if directed else 2)
    if m > 1e7:
        warn(f"Expects ~{m:,.0f} edges per snapshot (~{m*550/1e9:.0f} GB as a NetworkX graph).")

    TG = None if as_events else empty_graph(create_using=create_using)
    seeds = np.random.SeedSequence(seed).spawn(t or 1)

    # Edge-list output: int32 if node indices and snapshots fit, else int64.
    dtype = np.int32 if max(z_values.size, len(seeds)) <= np.iinfo(np.int32).max else np.int64
    edges, node_ids, memberships = [], [], []

    clipped = 0.0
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

        # Expected adjacency factors, Lambda[i, j] = W[z_i, z_j] * a_i * b_j.
        W, a, b = _expected_adjacency(B, comm, d_out, d_in, directed=directed, selfloops=selfloops)

        if distribution == "poisson":
            src, dst = sample_poisson_edges(W, comm, a, b, directed, selfloops, rng)
        else:
            src, dst = sample_bernoulli_edges(W, comm, a, b, directed, selfloops, rng)
            clipped = max(clipped, _clipped_fraction(W, comm, a, b, directed))
            if clipped > _CLIP_WARN_THRESHOLD:
                warn(f"Bernoulli probabilities exceeded one for some node pairs, losing up to "
                      f"{100 * clipped:.1f}% of expected edges in a snapshot; expected degrees of "
                      f"high-degree nodes differ from `d`. Consider lowering the largest degrees.")

        if as_events:
            # Merge parallel edges as a simple graph would. NOTE: Only for Poisson.
            if not multigraph and distribution == "poisson":
                # Get node pairs, unordered (``u <= v``) if undirected, sorted by ``(u, v)``.
                if not directed:
                    src, dst = np.minimum(src, dst), np.maximum(src, dst)
                key = np.unique(src.astype(np.int64) * comm.size + dst)
                src, dst = key // comm.size, key % comm.size
            # Builds an ``m x 3`` array with one row ``(u, v, t)`` per edge.
            E = np.empty((src.size, 3), dtype=dtype)
            E[:, 0], E[:, 1], E[:, 2] = src, dst, ti
            edges.append(E)
            # Nodes in the snapshot: all, or those with edges if not keeping isolates.
            nodes = np.arange(comm.size) if isolates else np.union1d(src, dst)
            node_ids.append(nodes.astype(dtype, copy=False))
            memberships.append(comm[nodes])
            continue

        G = TG.add_snapshot()
        G.add_nodes_from((i, {"community": c}) for i, c in enumerate(comm.tolist()))
        G.add_edges_from(zip(src.tolist(), dst.tolist()), weight=1, time=ti)
        if not isolates:
            G.remove_nodes_from(list(nx.isolates(G)))

    if as_events:
        events = edges[0] if len(edges) == 1 else np.concatenate(edges)
        node_attrs = {
            t: {"community": comm.tolist(), "_index": nodes.tolist()}
            for t, (nodes, comm) in enumerate(zip(node_ids, memberships))
        }
        node_attrs["_name"] = list(range(z_values.size))
        return EventList(map(tuple, events.tolist()), node_attrs)

    return TG


def _expected_adjacency(
    B: np.ndarray,
    comm: np.ndarray,
    d_out: Optional[np.ndarray],
    d_in: Optional[np.ndarray],
    directed: bool,
    selfloops: bool,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """ Returns factors ``(W, a, b)`` of the expected adjacency
    ``Lambda[i, j] = W[z_i, z_j] * a_i * b_j`` for the current community memberships.

    Without degrees, ``W = B`` and ``a = b = None`` (unit weights). With degrees,
    ``a_i = d_out_i / D_out[z_i]`` and ``b_i = d_in_i / D_in[z_i]`` sum to one within each
    community, and ``W = diag(x) B diag(y)`` is balanced so that each community's expected
    out- and in-degree sums match ``D_out`` and ``D_in``, discounting excluded self-pairs.
    """
    if d_out is None:
        return B, None, None

    k = B.shape[0]
    D_out = np.bincount(comm, weights=d_out, minlength=k)
    D_in = np.bincount(comm, weights=d_in, minlength=k)
    a = np.divide(d_out, D_out[comm], out=np.zeros_like(d_out), where=D_out[comm] > 0)
    b = np.divide(d_in, D_in[comm], out=np.zeros_like(d_in), where=D_in[comm] > 0)

    # Without self-loops, a fraction Q_r of each community's internal rate falls on self-pairs.
    E = B.copy()
    if not selfloops:
        Q = np.bincount(comm, weights=a * b, minlength=k)
        E[np.diag_indices(k)] *= 1.0 - Q

    x, y = _balance(E, D_out, D_in, directed=directed)
    return x[:, None] * B * y[None, :], a, b


def _balance(
    E: np.ndarray,
    row_sums: np.ndarray,
    col_sums: np.ndarray,
    directed: bool,
    tol: float = 1e-10,
    max_iter: int = 10000,
) -> Tuple[np.ndarray, np.ndarray]:
    """ Finds non-negative scalings ``x`` and ``y`` such that ``diag(x) E diag(y)`` has the
    given row and column sums (Sinkhorn-Knopp), with ``x = y`` if undirected (symmetric
    scaling with geometric-mean updates). Raises an error if the zero pattern of ``E`` does not
    admit a solution.
    """
    rows, cols = row_sums > 0, col_sums > 0
    x, y = rows.astype(float), cols.astype(float)

    for _ in range(max_iter):
        Ey = E @ y
        if np.any(Ey[rows] <= 0):
            break
        if directed:
            x = np.divide(row_sums, Ey, out=np.zeros_like(x), where=rows)
            Ex = E.T @ x
            if np.any(Ex[cols] <= 0):
                break
            y = np.divide(col_sums, Ex, out=np.zeros_like(y), where=cols)
        else:
            x = y = np.sqrt(np.divide(x * row_sums, Ey, out=np.zeros_like(x), where=rows))

        r = x * (E @ y)
        c = y * (E.T @ x)
        err = max(np.max(np.abs(r[rows] / row_sums[rows] - 1), initial=0),
                  np.max(np.abs(c[cols] / col_sums[cols] - 1), initial=0))
        if err < tol:
            return x, y

    raise ValueError(
        "Expected degrees `d` cannot be matched with the zero pattern of block matrix `B` for the "
        "current community memberships (communities with positive degree sum but no connections)."
    )


def dynamic_sbm(*args, **kwargs) -> TemporalGraph:
    return dynamic_stochastic_block_model(*args, **kwargs)
dynamic_sbm.__doc__ = dynamic_stochastic_block_model.__doc__ + "\n:meta private:"
