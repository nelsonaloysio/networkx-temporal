from numbers import Number
from typing import Any, Optional, Union

from ...typing import TemporalGraph, StaticGraph, Literal
from ...utils import is_static_graph


def degree(
    TG: Union[TemporalGraph, StaticGraph],
    nbunch: Optional[Any] = None,
    weight: Optional[str] = None
) -> Union[dict, int]:
    """ Returns node degrees.
    Defined [4]_ for temporal graphs as the degree sum over time:

    .. math::

        \\text{deg}(i) =
        \\sum_{G \\in \\mathcal{G}}
        \\sum_{j \\in \\mathcal{N}(i)} \\mathbf{A}_{ij} + \\mathbf{A}_{ji},

    where :math:`i` is a node,
    :math:`j` is a node in the neighborhood :math:`\\mathcal{N}(i)`,
    :math:`G` is a snapshot in the temporal graph :math:`\\mathcal{G}`,
    and :math:`\\mathbf{A}` is the adjacency matrix, optionally weighted by an edge-level
    ``weight`` attribute. For multigraphs, edge weights are parallel edge counts, unless ``weight=False``.

    .. [4] Kim, H. & Anderson, R. (2012). Temporal node centrality in complex networks.
       Physical Review E, 85(2). doi: `10.1103/PhysRevE.85.026107
       <https://doi.org/10.1103/PhysRevE.85.026107>`__

    .. versionchanged:: 1.5 Returns ``None`` for a node not in any snapshot (was ``{}``).

    :param object TG: A :class:`~networkx_temporal.classes.TemporalGraph` or static NetworkX graph
        object.
    :param nbunch: One or more nodes to return. Optional.
    :param weight: Edge attribute key to consider. Optional.

    :note: Aliases:
        :func:`~networkx_temporal.algorithms.degree`
        and :func:`~networkx_temporal.classes.TemporalGraph.total_degree`.
    """
    return _degree(TG, degree="degree", nbunch=nbunch, weight=weight)

def in_degree(
    TG: Union[TemporalGraph, StaticGraph],
    nbunch: Optional[Any] = None,
    weight: Optional[str] = None
) -> Union[dict, int]:
    """ Returns node in-degrees.
    Defined [4]_ for temporal graphs as the in-degree sum over time:

    .. math::

        \\text{deg}_{\\text{in}}(i) =
        \\sum_{G \\in \\mathcal{G}} \\sum_{j \\in \\mathcal{N}(i)} \\mathbf{A}_{ji},

    where :math:`i` is a node,
    :math:`j` is a node in the neighborhood :math:`\\mathcal{N}(i)`,
    :math:`G` is a snapshot in the temporal graph :math:`\\mathcal{G}`,
    and :math:`\\mathbf{A}` is the adjacency matrix, optionally weighted by an edge-level
    ``weight`` attribute. For multigraphs, edge weights are parallel edge counts, unless ``weight=False``.

    .. versionchanged:: 1.5 Returns ``None`` for a node not in any snapshot (was ``{}``).

    :param object TG: A :class:`~networkx_temporal.classes.TemporalGraph` or static NetworkX graph
        object.
    :param nbunch: One or more nodes to return. Optional.
    :param weight: Edge attribute key to consider. Optional.

    :note: Aliases:
        :func:`~networkx_temporal.algorithms.in_degree`
        and :func:`~networkx_temporal.classes.TemporalGraph.total_in_degree`.
    """
    return _degree(TG, degree="in_degree", nbunch=nbunch, weight=weight)

def out_degree(
    TG: Union[TemporalGraph, StaticGraph],
    nbunch: Optional[Any] = None,
    weight: Optional[str] = None
) -> Union[dict, int]:
    """ Returns node out-degrees.
    Defined [4]_ for temporal graphs as the out-degree sum over time:

    .. math::

        \\text{deg}_{\\text{out}}(i) =
        \\sum_{G \\in \\mathcal{G}} \\sum_{j \\in \\mathcal{N}(i)} \\mathbf{A}_{ij},

    where :math:`i` is a node,
    :math:`j` is a node in the neighborhood :math:`\\mathcal{N}(i)`,
    :math:`G` is a snapshot in the temporal graph :math:`\\mathcal{G}`,
    and :math:`\\mathbf{A}` is the adjacency matrix, optionally weighted by an edge-level
    ``weight`` attribute. For multigraphs, edge weights are parallel edge counts, unless ``weight=False``.

    .. versionchanged:: 1.5 Returns ``None`` for a node not in any snapshot (was ``{}``).

    :param object TG: A :class:`~networkx_temporal.classes.TemporalGraph` or static NetworkX graph
        object.
    :param nbunch: One or more nodes to return. Optional.
    :param weight: Edge attribute key to consider. Optional.

    :note: Aliases:
        :func:`~networkx_temporal.algorithms.out_degree`
        and :func:`~networkx_temporal.classes.TemporalGraph.total_out_degree`.
    """
    return _degree(TG, degree="out_degree", nbunch=nbunch, weight=weight)


def degree_centrality(
    TG: Union[TemporalGraph, StaticGraph],
    nbunch: Optional[Any] = None,
) -> Union[dict, int]:
    """ Returns node degree centralities.
    Defined [4]_ as the fraction of connected nodes, i.e.,

    .. math::

        c_{\\text{deg}}(i) =
        \\frac{\\sum_{G \\in \\mathcal{G}}
        \\sum_{j \\in \\mathcal{N}(i)} \\mathbf{A}_{ij} + \\mathbf{A}_{ji}}
        {|\\mathcal{V}|},

    where
    :math:`c_{\\text{deg}}(i)` is the degree centrality of node :math:`i`,
    :math:`G` is a snapshot in the temporal graph :math:`\\mathcal{G}`,
    :math:`j` is a node in the neighborhood :math:`\\mathcal{N}(i)`,
    :math:`\\mathbf{A}` is the adjacency matrix,
    and :math:`|\\mathcal{V}|` is the order of the graph :math:`\\mathcal{G}`.
    Note that this function does not consider node copies or edge weights in the adjacency matrix.

    :param object TG: A :class:`~networkx_temporal.classes.TemporalGraph` or static NetworkX graph
        object.
    :param nbunch: One or more nodes to return. Optional.
    """
    return _degree_centrality(TG, degree="degree", nbunch=nbunch)

def in_degree_centrality(
    TG: Union[TemporalGraph, StaticGraph],
    nbunch: Optional[Any] = None,
) -> Union[dict, int]:
    """ Returns node in-degree centralities.
    Defined [4]_ as the fraction of connected nodes, i.e.,

    .. math::

        c_{\\text{in}}(i) =
        \\frac{\\sum_{G \\in \\mathcal{G}} \\sum_{j \\in \\mathcal{N}(i)} \\mathbf{A}_{ji}}
        {|\\mathcal{V}|},

    where
    :math:`c_{\\text{in}}(i)` is the degree centrality of node :math:`i`,
    :math:`G` is a snapshot in the temporal graph :math:`\\mathcal{G}`,
    :math:`j` is a node in the neighborhood :math:`\\mathcal{N}(i)`,
    :math:`\\mathbf{A}` is the adjacency matrix,
    and :math:`|\\mathcal{V}|` is the order of the graph :math:`\\mathcal{G}`.
    Note that this function does not consider node copies or edge weights in the adjacency matrix.

    :param object TG: A :class:`~networkx_temporal.classes.TemporalGraph` or static NetworkX graph
        object.
    :param nbunch: One or more nodes to return. Optional.
    """
    return _degree_centrality(TG, degree="in_degree", nbunch=nbunch)

def out_degree_centrality(
    TG: Union[TemporalGraph, StaticGraph],
    nbunch: Optional[Any] = None,
) -> Union[dict, int]:
    """ Returns node out-degree centralities.
    Defined [4]_ as the fraction of connected nodes, i.e.,

    .. math::

        c_{\\text{out}}(i) =
        \\frac{\\sum_{G \\in \\mathcal{G}} \\sum_{j \\in \\mathcal{N}(i)} \\mathbf{A}_{ij}}
        {|\\mathcal{V}|},

    where
    :math:`c_{\\text{out}}(i)` is the degree centrality of node :math:`i`,
    :math:`G` is a snapshot in the temporal graph :math:`\\mathcal{G}`,
    :math:`j` is a node in the neighborhood :math:`\\mathcal{N}(i)`,
    :math:`\\mathbf{A}` is the adjacency matrix,
    and :math:`|\\mathcal{V}|` is the order of the graph :math:`\\mathcal{G}`.
    Note that this function does not consider node copies or edge weights in the adjacency matrix.

    :param object TG: A :class:`~networkx_temporal.classes.TemporalGraph` or static NetworkX graph
        object.
    :param nbunch: One or more nodes to return. Optional.
    """
    return _degree_centrality(TG, degree="out_degree", nbunch=nbunch)


def _degree(
    TG: Union[TemporalGraph, StaticGraph],
    degree: Literal["degree", "in_degree", "out_degree"],
    nbunch: Optional[Any] = None,
    weight: Optional[str] = None,
) -> Union[dict, int]:

    if degree not in ("degree", "in_degree", "out_degree"):
        raise ValueError(f"Argument `degree` not in ('degree', 'in_degree', 'out_degree').")

    degrees = getattr(TG, degree)(nbunch=nbunch, weight=weight)
    if is_static_graph(TG):
        return degrees  # As in NetworkX: a number for a single node, or a degree view.

    # Single node: sum over snapshots where it exists, or None if it exists in none.
    if nbunch is not None and degrees and all(d is None or isinstance(d, Number) for d in degrees):
        present = [d for d in degrees if d is not None]
        return sum(present) if present else None

    degree_sum = {}
    for deg in degrees:
        for n, d in (deg or ()):
            degree_sum[n] = degree_sum.get(n, 0) + d

    return degree_sum

def _degree_centrality(
    TG: Union[TemporalGraph, StaticGraph],
    degree: Literal["degree", "in_degree", "out_degree"],
    nbunch: Optional[Any] = None,
    weight: Optional[str] = None,
) -> Union[dict, float]:

    graphs = [TG] if is_static_graph(TG) else TG

    degrees = _degree(TG, degree=degree, nbunch=nbunch, weight=weight)

    order = len({
        node
        for G in graphs
        for node in G.nodes()
    })

    if degrees is None:
        return None  # Single node not in any snapshot of a temporal graph.
    if order <= 1:
        # Graphs with at most one node have centrality 1, as in NetworkX.
        return 1 if isinstance(degrees, Number) else {node: 1 for node in dict(degrees)}

    if isinstance(degrees, Number):
        return degrees / (order - 1)

    return {
        node: d / (order - 1)
        for node, d in dict(degrees).items()  # Degree view if static graph.
    }
