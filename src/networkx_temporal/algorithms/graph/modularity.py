from collections.abc import Mapping
from typing import List, Optional, Union
from warnings import warn

import networkx as nx
import numpy as np
import scipy.sparse as sp

from ...typing import StaticGraph, TemporalGraph
from ...utils import (
    map_attr_to_nodes,
    is_static_graph,
    is_temporal_graph,
    partition_nodes,
    to_scipy,
    _is_number,
)


def modularity(
    graph: Union[TemporalGraph, StaticGraph],
    communities: Union[str, list, dict],
    weight: Optional[str] = "weight",
    resolution: Optional[float] = 1.0,
    spectral: bool = False,
    sparse: bool = True,
) -> Union[float, List[float]]:
    """ Returns the modularity of a graph.

    Modularity [10]_ measures the fraction of edges in a graph that fall within communities,
    compared to their expected number in a random graph with the same degree sequence.
    Higher values may indicate more internal connections than expected by chance.
    It is commonly defined as:

    .. math::

        Q =
        \\frac{1}{m} \\sum_{(i,j) \\in V^2}
        \\left[ A_{ij} - \\gamma \\frac{d_i^{out} \\, d_j^{in}}{M} \\right]
        \\delta(c_i, c_j),

    where
    :math:`m` is the number of edges in the graph (:math:`2m` if undirected),
    :math:`(i,j) \\in V^2` are node pairs,
    :math:`\\mathbf{A}` is the adjacency matrix,
    :math:`d` are node in/out-degrees,
    :math:`c` are their communities,
    and :math:`\\gamma = 1` (default) is the resolution parameter [6]_,
    where smaller values favor larger communities (including :math:`\gamma < 0`).

    This can be reduced to a summation over communities, which is more efficient to compute:

    .. math::

        Q = \\sum_{c \\in C} \\left[ \\frac{L_c}{m} - \\gamma
        \\frac{d_c^{out} \\, d_c^{in}}{m} \\right],

    where :math:`L_c` is total within-community edges,
    :math:`d_c` is the sum of node in/out-degrees within community :math:`c`,
    :math:`C` is the set of communities,
    and :math:`\\gamma` is the resolution parameter.
    If ``spectral=True``, modularity is computed using
    :func:`~networkx_temporal.algorithms.modularity_spectral`, with
    support to dynamic memberships.

    .. seealso::

        The :func:`~networkx_temporal.algorithms.modularity_multislice` function for a temporal
        generalization of the metric.

    .. [10] A. Clauset, M. E. J. Newman, C. Moore (2004). Finding community structure in very
        large networks. Phys. Rev. E 70.6 (2004).
        doi: `10.1103/PhysRevE.70.066111 <https://doi.org/10.1103/PhysRevE.70.066111>`__.

    :param object graph: A :class:`~networkx_temporal.classes.TemporalGraph`
        or static NetworkX graph object.
    :param communities: String (node attribute key), list of community assignments,
        or dict mapping node to community.
    :param resolution: Resolution parameter :math:`\\gamma = 1` (default).
        Controls the size of communities, where higher values lead to smaller communities.
    :param weight: The edge attribute key used to compute edge weights (default: ``'weight'``).
        If ``None``, all edge weights are considered as ``1``.
    :param spectral: Whether to use the spectral method to compute modularity.
        If ``False``, use `NetworkX modularity
        <https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.community.quality.modularity.html>`__
        (default).
    :param sparse: Deprecated; always builds sparse matrices.
    """
    resolution = 1 if resolution is None else resolution

    if not is_static_graph(graph) and not is_temporal_graph(graph):
        raise TypeError("Input must be a temporal or static NetworkX graph.")
    if not _is_number(resolution):
        raise TypeError("Expected a numeric value as `resolution`.")
    if weight is not None and not isinstance(weight, str):
        raise TypeError("Expected a string as `weight`.")
    if sparse is not True:
        warn("Parameter `sparse` of `modularity` is deprecated and will be removed in a future "
             "release.", DeprecationWarning, stacklevel=2)

    if spectral:
        kwargs = {"resolution": resolution, "directed": graph.is_directed()}
        assignments = communities
        if isinstance(communities, (str, Mapping)):
            # Map to (n,) array or (n, k) matrix, per snapshot if temporal.
            assignments = map_attr_to_nodes(graph, communities, index=False)
        # Edge weights are applied when building the matrices (one per snapshot if temporal).
        adj = to_scipy(graph, weight=weight)
        if is_static_graph(graph):
            return modularity_spectral(adj, assignments, **kwargs)
        return [modularity_spectral(A, z, **kwargs) for A, z in zip(adj, assignments)]

    else:
        fnc = nx.algorithms.community.quality.modularity
        kwargs = {"weight": weight, "resolution": resolution}
        assignments = partition_nodes(graph, communities, index=False)

    if is_static_graph(graph):
        return fnc(graph, assignments, **kwargs)

    return [fnc(g, z, **kwargs) for g, z in zip(graph, assignments)]


def modularity_multislice(
    TG: TemporalGraph,
    communities: Union[list, str, dict],
    resolution: Optional[float] = 1.0,
    interslice_weight: Optional[float] = 1.0,
    weight: Optional[str] = "weight",
    spectral: bool = False,
) -> float:
    """ Returns the MS-modularity of a temporal graph.

    Multislice modularity [11]_ is a generalization of the metric for multiplex graphs, where each
    layer corresponds to a temporal graph snapshot. Temporal node copies are connected across time
    by interlayer edges ("couplings"), as in an `unrolled graph
    <../examples/convert.html#unrolled-temporal-graph>`__, so the expected fraction of intra-layer
    edges is adjusted to account for these added connections. Formally, it may be defined as:

    .. math::

        Q_\\mathrm{MS} =
        \\frac{1}{2\\mu}
        \\sum_{i,j,s,r}
        \\left[
            \\left(
                A_{ij}^{(s)} - \\gamma \\frac{k_i^{out,(s)} \\, k_j^{in,(s)}}{m^{(s)}}
            \\right)
            \\delta_{sr}
            + \\delta_{ij}\\,\\omega_{j}^{(sr)}
        \\right]
        \\delta(c_i^{(s)}, c_j^{(r)}),

    where
    :math:`s, r` are graph snapshot indices (slices/layers),
    :math:`i, j` are nodes,
    :math:`\\mathbf{A}^{(s)}` is the adjacency matrix of snapshot :math:`s`,
    :math:`k_i^{out,(s)}` and :math:`k_i^{in,(s)}` the (weighted) out- and in-degrees of node
    :math:`i` in snapshot :math:`s` (both equal to its degree :math:`k_i^{(s)}` if undirected),
    :math:`c_i^{(s)}` the community of node :math:`i` in snapshot :math:`s`,
    and :math:`\\delta` the Kronecker delta.
    Additional terms :math:`\\gamma = 1` and :math:`\\omega = 1` (defaults) are
    the community resolution and the interlayer edge weight.
    The normalization term
    :math:`2\\mu = \\sum_{j,r} \\left( k_j^{out,(r)} + \\sum_s \\omega_j^{(sr)} \\right)`
    is the sum of all intra- and inter-layer edge weights in this matrix, i.e.,
    a :func:`~networkx_temporal.utils.to_supra_adjacency_matrix` with
    ``interslice_couple='shared'`` and
    ``interslice_directed=TG.is_directed()`` built from ``TG``.

    .. note::

        Couplings :math:`\\omega_{j}^{(sr)} = \\omega` connect copies of node :math:`j` in
        sequential snapshots :math:`s` and :math:`r`, either in both directions
        (:math:`(r = s \\pm 1)` if undirected, or only forward in time :math:`(r = s + 1)`
        if directed.


    .. [11] P. J. Mucha et al. (2010). Community Structure in Time-Dependent,
       Multiscale, and Multiplex Networks. Science, 328, 876--878.
       doi: `10.1126/science.1184819 <https://doi.org/10.1126/science.1184819>`__.

    .. versionchanged:: 1.5

        Couplings are counted once, instead of twice, in directed graphs.

    :param object TG: A :class:`~networkx_temporal.classes.TemporalGraph` object.
    :param communities: String (node attribute name), list of community assignments,
        or list of such lists (for temporal graphs).
    :param resolution: Resolution parameter :math:`\\gamma = 1` (default).
        Controls the size of communities, where higher values lead to smaller communities.
    :param interslice_weight: The interlayer edge weight. Default is ``1``.
    :param weight: The edge attribute key used to compute edge weights (default: ``'weight'``).
        If ``None``, all edge weights are considered as ``1``.
    :param spectral: Whether to use the spectral method to compute intra-slice modularity.
        If ``False`` (default), use `NetworkX modularity
        <https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.community.quality.modularity.html>`__.
    """
    resolution = 1 if resolution is None else resolution
    interslice_weight = 1 if interslice_weight is None else interslice_weight

    if not is_temporal_graph(TG):
        raise TypeError(f"Expects a temporal graph object, received: {type(TG)}.")

    labels = map_attr_to_nodes(TG, communities)

    # Intra-slice terms: since Q^(s) = (1 / sum_ij A_ij^(s)) * sum_ij [A_ij^(s) - null] delta,
    # rescaling each Q^(s) by sum_ij A_ij^(s) (2m if undirected, m if directed) recovers the
    # unnormalized intra-slice sum. Slices without edges contribute nothing and are skipped.
    intra, total = 0.0, 0.0
    for t, G in enumerate(TG):
        m = G.size(weight=weight) * (1 if G.is_directed() else 2)
        if m == 0:
            continue
        q = modularity(G, labels[t],
                       weight=weight, resolution=resolution, spectral=spectral)
        intra += q * m
        total += m

    # Inter-slice node couplings in consecutive snapshots,
    # counted once if directed (s -> s+1) or twice if undirected.
    couplings, coupled = 0, 0
    for t in range(len(TG) - 1):
        for node in set(TG[t]) & set(TG[t + 1]):
            couplings += 1
            coupled += labels[t][node] == labels[t + 1][node]

    omega = interslice_weight * (1 if TG.is_directed() else 2)
    return (intra + omega * coupled) / (total + omega * couplings)


def modularity_spectral(
    adj: Union[np.ndarray, sp.spmatrix],
    communities: object,
    resolution: Optional[float] = 1.0,
    directed: Optional[bool] = None,
    weight: bool = True,
    gamma: Optional[float] = None,
) -> float:
    """ Returns the modularity of a graph spectrum. Expects a dense or sparse ``adj``
    matrix from :func:`~networkx_temporal.utils.to_numpy` or
    :func:`~networkx_temporal.utils.to_scipy`, respectively.
    Supports mixed-membership (soft) assignments.

    The spectral modularity [12]_ for a matrix of community assignments :math:`\\mathbf{C}` is
    computed as

    .. math::

        \\mathcal{Q} = \\frac{1}{M} \\operatorname{Tr}
        \\left( \\mathbf{C}^\\text{T} \\mathbf{B} \\mathbf{C} \\right),
        \\quad \\text{with} \\quad
        \\mathbf{B} = \\mathbf{A} - \\gamma
        \\frac{\\mathbf{d_{out}} \\, \\mathbf{d_{in}}^\\text{T}}{M},

    where
    :math:`M = \\sum_{ij} A_{ij}` is the total edge weight
    (:math:`2m` for undirected and :math:`m` for directed graphs),
    :math:`\\operatorname{Tr}` is the trace operator (sum of diagonal elements),
    :math:`\\mathbf{A}` is the input adjacency matrix,
    :math:`\\mathbf{B}` is the modularity matrix,
    :math:`\\mathbf{C}` is the :math:`n \\times k` community assignment matrix
    with :math:`n` as the number of nodes and :math:`k` the number of communities,
    :math:`\\mathbf{d_{in}}` and :math:`\\mathbf{d_{out}}` are the node in- and out-degree vectors,
    and :math:`\\gamma = 1` (default) is the resolution parameter, where larger values lead to
    smaller communities.

    .. [12] Newman, M. E. J. (2006). Modularity and community structure in networks.
       Proceedings of the National Academy of Sciences, 103(23), 8577-8582.

    .. versionchanged:: 1.5

        Argument ``weight`` must be a boolean; ``False`` binarizes edges.

    .. deprecated:: 1.5 Argument ``gamma`` deprecated in favor of ``resolution``.

    :param adj: Square adjacency matrix. Accepts dense (NumPy) or sparse (SciPy) matrices.
    :param communities: Community assignment matrix with shape ``(n_nodes, k_communities)``,
        or a vector of length ``n_nodes`` with community labels.
    :param resolution: Resolution parameter :math:`\\gamma = 1` (default).
        Controls the size of communities, where higher values lead to smaller communities.
    :param directed: Whether ``adj`` is a directed graph. If ``False``, the matrix is
        symmetrized with :math:`\\max(\\mathbf{A}, \\mathbf{A}^\\text{T})`, as in
        ``to_undirected()`` when reciprocal edge weights are equal, and self-loops are
        counted twice, following NetworkX. If ``None`` (default), it is inferred from
        whether ``adj`` is symmetric.
    :param weight: Whether to consider edge weights. If ``False``, nonzero entries are binarized
        to ``1``, so parallel edges in multigraphs count only once. Default is ``True``.
    :param gamma: Deprecated in favor of ``resolution``.
    """
    if is_static_graph(adj) or is_temporal_graph(adj):
        raise TypeError(f"Expected a dense or sparse adjacency matrix, got {type(adj)}.")
    if not isinstance(weight, (bool, np.bool_)):
        raise TypeError("Argument `weight` must be a boolean.")
    if gamma is not None:
        warn("Parameter `gamma` for `modularity_spectral` is deprecated in favor of `resolution` "
             "and will be removed in a future release.", DeprecationWarning, stacklevel=2)
        if resolution not in (None, 1.0, gamma):
            raise ValueError("Received conflicting values for `resolution` and `gamma`.")
        resolution = gamma

    resolution = 1.0 if resolution is None else resolution

    adj = adj if sp.issparse(adj) else np.asarray(adj)
    n_nodes = adj.shape[0]
    if adj.ndim != 2 or adj.shape[1] != n_nodes:
        raise ValueError(f"Expected a square adjacency matrix, got shape {adj.shape}.")
    if not weight:
        # New matrix; input is left unchanged.
        adj = (adj != 0).astype(float)
    if directed is None:
        # Infer from symmetry.
        directed = (adj != adj.T).nnz > 0 if sp.issparse(adj) else not np.array_equal(adj, adj.T)
    if not directed:
        # Symmetrize as DiGraph.to_undirected (exact if reciprocal weights match), and count
        # self-loops twice in degrees and within-community weight (NetworkX convention).
        adj = adj.maximum(adj.T) if sp.issparse(adj) else np.maximum(adj, adj.T)
        adj = adj + (sp.diags(adj.diagonal(), dtype=adj.dtype)
                     if sp.issparse(adj) else np.diag(np.diag(adj)))

    # Total edge weight: 2m if undirected (symmetric), m if directed.
    total = adj.sum()
    if total == 0:
        raise ValueError("Modularity is undefined for graphs without edges.")

    # Community assignment matrix C (n_nodes, k_communities).
    communities = np.asarray(communities)
    if communities.shape[0] != n_nodes:
        raise ValueError(f"Expected {n_nodes} community assignments, got {communities.shape[0]}.")
    if communities.ndim == 1:  # hard labels of any hashable type
        _, labels = np.unique(communities, return_inverse=True)
        C = sp.csr_matrix((np.ones(n_nodes), (np.arange(n_nodes), labels)))
    elif communities.ndim == 2:  # hard (one-hot) or soft assignments
        C = sp.csr_matrix(communities, dtype=float)
    else:
        raise ValueError("Expected a vector or matrix of community assignments.")

    # Q = Tr(C^T B C) / M, with B = A - gamma * d_out d_in^T / M; the dense n x n null model
    # is never built, since Tr(C^T d_out d_in^T C) = (C^T d_out) . (C^T d_in).
    d_out = np.asarray(adj.sum(axis=1)).ravel()
    d_in = np.asarray(adj.sum(axis=0)).ravel()
    intra = C.multiply(adj @ C).sum()
    null = (C.T @ d_out) @ (C.T @ d_in)

    return float((intra - resolution * null / total) / total)


def multislice_modularity(*args, **kwargs):
    """ Deprecated alias of :func:`modularity_multislice`.

    .. deprecated:: 1.5

        Deprecated in favor of :func:`~networkx_temporal.algorithms.modularity_multislice`.

    :meta private:
    """
    warn("Function `multislice_modularity` is deprecated in favor of `modularity_multislice` "
         "and will be removed in a future release.", DeprecationWarning, stacklevel=2)
    return modularity_multislice(*args, **kwargs)


def spectral_modularity(*args, **kwargs):
    """ Deprecated alias of :func:`modularity_spectral`.

    .. deprecated:: 1.5

        Deprecated in favor of :func:`~networkx_temporal.algorithms.modularity_spectral`.

    :meta private:
    """
    warn("Function `spectral_modularity` is deprecated in favor of `modularity_spectral` "
         "and will be removed in a future release.", DeprecationWarning, stacklevel=2)
    if not args and "adj" not in kwargs:
        kwargs["adj"] = kwargs.pop("A", None)  # Accept previous argument.
    return modularity_spectral(*args, **kwargs)
