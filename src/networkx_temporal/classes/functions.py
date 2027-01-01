from collections.abc import Iterable, Iterator
from typing import Any, List, Optional, Union

import networkx as nx
from networkx import NetworkXError

from ..typing import Literal, StaticGraph, TemporalGraph
from ..utils import is_static_graph, is_temporal_graph, _is_ordered_iterable

HOW = {all: "all", any: "any"}


def temporal_graph(
    t: Optional[int] = None,
    directed: Optional[bool] = None,
    multigraph: Optional[bool] = None,
    create_using: Optional[Union[TemporalGraph, StaticGraph]] = None,
) -> TemporalGraph:
    """ Returns a temporal graph with ``t`` snapshots. Similar to
    `empty_graph <https://networkx.org/documentation/stable/reference/generated/networkx.generators.classic.empty_graph.html>`__
    from NetworkX.

    This is a factory function for temporal graphs. It returns a
    :class:`~networkx_temporal.classes.TemporalGraph`,
    :class:`~networkx_temporal.classes.TemporalDiGraph`,
    :class:`~networkx_temporal.classes.TemporalMultiGraph`, or
    :class:`~networkx_temporal.classes.TemporalMultiDiGraph`
    object, depending on the choice of parameters.

    .. rubric:: Example

    Creating a temporal directed multigraph with a single snapshot:

    .. code-block:: python

        >>> import networkx_temporal as tx
        >>>
        >>> TG = tx.temporal_graph(directed=True, multigraph=True)
        >>> print(TG)

        TemporalMultiDiGraph (t=0) with 0 nodes and 0 edges

    .. hint::

        Setting ``t`` as greater than ``1`` initializes a list of NetworkX graph objects, each
        representing a snapshot in time. Unless dynamic node attributes are required, it is
        recommended to use the :func:`~networkx_temporal.classes.TemporalGraph.slice` method
        instead, allowing to create less resource-demanding graph `views
        <https://networkx.org/documentation/stable/reference/classes/generated/networkx.classes.graphviews.subgraph_view.html>`__
        on the fly.

    :param int t: Number of snapshots to initialize. Optional. Default is ``1``.
    :param directed: If ``True``, inherits a
        `DiGraph <https://networkx.org/documentation/stable/reference/classes/digraph.html>`__.
        Defaults to ``False``.
    :param multigraph: If ``True``, inherits a
        `MultiGraph <https://networkx.org/documentation/stable/reference/classes/multigraph.html>`__.
        Defaults to ``True``.
    :param object create_using: Static or :class:`~networkx_temporal.classes.TemporalGraph` to use
        as constructor. Optional. Does not allow setting ``directed`` and ``multigraph`` if passed.
    """
    if create_using is not None and (directed is not None or multigraph is not None):
        raise ValueError("Argument `create_using` is exclusive with `multigraph` and `directed`.")
    if isinstance(create_using, type):
        create_using = create_using()

    if create_using is not None:
        directed = create_using.is_directed()
        multigraph = create_using.is_multigraph()
    if multigraph is None:
        multigraph = True

    from . import TemporalGraph, TemporalDiGraph, TemporalMultiGraph, TemporalMultiDiGraph
    return locals()[f"Temporal{'Multi' if multigraph else ''}{'Di' if directed else ''}Graph"](t=t)

def empty_graph(
    directed: Optional[bool] = None,
    multigraph: Optional[bool] = None,
    create_using: Optional[Union[TemporalGraph, StaticGraph]] = None,
) -> TemporalGraph:
    """ Returns a temporal graph with zero snapshots. Similar to
    `empty_graph <https://networkx.org/documentation/stable/reference/generated/networkx.generators.classic.empty_graph.html>`__
    from NetworkX.

    This function is a wrapper around :func:`~networkx_temporal.classes.temporal_graph` with
    ``t=0`` initialized snapshots.

    .. rubric:: Example

    Creating an empty temporal directed multigraph, without snapshots:

    .. code-block:: python

        >>> import networkx_temporal as tx
        >>>
        >>> TG = tx.empty_graph(directed=True, multigraph=True)
        >>> print(TG)

        TemporalMultiDiGraph (t=0) with 0 nodes and 0 edges

    :param directed: If ``True``, inherits a
        `DiGraph <https://networkx.org/documentation/stable/reference/classes/digraph.html>`__.
        Defaults to ``False``.
    :param multigraph: If ``True``, inherits a
        `MultiGraph <https://networkx.org/documentation/stable/reference/classes/multigraph.html>`__.
        Defaults to ``True``.
    :param object create_using: Static or :class:`~networkx_temporal.classes.TemporalGraph` to use
        as constructor. Optional. Does not allow setting ``directed`` and ``multigraph`` if passed.
    """
    return temporal_graph(t=0, directed=directed, multigraph=multigraph, create_using=create_using)


def compose(
    G1: Union[TemporalGraph, StaticGraph],
    G2: Union[TemporalGraph, StaticGraph],
) -> Union[TemporalGraph, StaticGraph]:
    """ Returns the union of two graphs.
    For temporal graphs, the snapshots of each graph are concatenated in order,
    so that the resulting object contains both input snapshots.

    :param object G1: :class:`~networkx_temporal.classes.TemporalGraph`
        or static NetworkX graph object.
    :param object G2: :class:`~networkx_temporal.classes.TemporalGraph`
        or static NetworkX graph object.
    """
    return compose_all([G1, G2])

def compose_all(
    graphs: Union[List[TemporalGraph], List[StaticGraph]],
) -> Union[TemporalGraph, StaticGraph]:
    """ Returns the union of multiple graphs.
    For temporal graphs, the snapshots of each graph are concatenated in order,
    so that the resulting object contains all input snapshots.

    :param object graphs: A list of :class:`~networkx_temporal.classes.TemporalGraph`
        or static NetworkX graph objects.
    """
    if not _is_ordered_iterable(graphs) or is_static_graph(graphs) or is_temporal_graph(graphs):
        raise TypeError(f"Argument `graphs` must be a list of graphs, received: {type(graphs)}.")

    graphs = list(graphs)
    if len(graphs) == 0:
        raise ValueError("Argument `graphs` must contain at least one graph.")

    static = all(is_static_graph(g) for g in graphs)
    temporal = all(is_temporal_graph(g) for g in graphs)
    if static is False and temporal is False:
        raise NetworkXError("All inputs must be either temporal or static NetworkX graphs.")

    all_digraph = all(g.is_directed() for g in graphs)
    any_digraph = any(g.is_directed() for g in graphs)
    if any_digraph and not all_digraph:
        raise NetworkXError("All inputs must be either directed or undirected graphs.")

    all_multigraph = all(g.is_multigraph() for g in graphs)
    any_multigraph = any(g.is_multigraph() for g in graphs)
    if any_multigraph and not all_multigraph:
        raise NetworkXError("All inputs must be either multigraph or non-multigraph objects.")

    if static:
        return nx.compose_all([g for g in graphs])

    TG = graphs[0].__class__(t=0)
    for temporal_graph in graphs:
        TG.add_snapshots_from(temporal_graph.graphs)

    return TG


def create_empty_copy(
    graph: Union[TemporalGraph, StaticGraph],
) -> Union[TemporalGraph, StaticGraph]:
    """ Returns a copy of ``graph`` without edge data.

    :param object graph: :class:`~networkx_temporal.classes.TemporalGraph`
        or static NetworkX graph object.
    """
    if not is_temporal_graph(graph) and not is_static_graph(graph):
        raise TypeError("Input must be a temporal or static NetworkX graph.")
    if is_static_graph(graph):
        return nx.create_empty_copy(graph)
    TG = graph.__class__(t=0)
    for g in graph:
        TG.append(nx.create_empty_copy(g))
    return TG


def relabel_nodes(
    graph: Union[TemporalGraph, StaticGraph],
    mapping: Union[dict, list],
    copy: bool = True,
) -> Union[TemporalGraph, StaticGraph]:
    """ Relabels nodes of a graph according to a mapping.

    :param object graph: :class:`~networkx_temporal.classes.TemporalGraph`
        or static NetworkX graph object.
    :param mapping: A dictionary or list defining the node relabeling.
    :param copy: Whether to return a new graph object (default) or modify
        the input graph in place.
    """
    if not is_temporal_graph(graph) and not is_static_graph(graph):
        raise TypeError("Input must be a temporal or static NetworkX graph.")
    if is_static_graph(graph):
        return nx.relabel_nodes(graph, mapping, copy=copy)
    TG = graph.copy()
    TG.graphs = [nx.relabel_nodes(g, mapping, copy=copy) for g in graph.graphs]
    return TG


def set_edge_attributes(
    graph: Union[TemporalGraph, StaticGraph],
    values: Any,
    name: str,
) -> Union[TemporalGraph, StaticGraph]:
    """ Sets edge attributes for a graph.

    :param object graph: :class:`~networkx_temporal.classes.TemporalGraph`
        or static NetworkX graph object.
    :param values: Edge attribute data. Can be a single scalar or dictionary
        (applied to all snapshots), or a list of such values (one per snapshot).
    :param name: The edge attribute key.
    """
    if not is_temporal_graph(graph) and not is_static_graph(graph):
        raise TypeError("Input must be a temporal or static NetworkX graph.")

    if is_static_graph(graph):
        nx.set_edge_attributes(graph, name=name, values=values)
        return graph

    for t, g in enumerate(graph):
        nx.set_edge_attributes(
            g, name=name, values=values[t] if _is_oredered_iterable(values) else values)

    return graph


def set_node_attributes(
    graph: Union[TemporalGraph, StaticGraph],
    values: Any,
    name: str,
) -> Union[TemporalGraph, StaticGraph]:
    """ Sets node attributes for a graph.

    :param object graph: :class:`~networkx_temporal.classes.TemporalGraph`
        or static NetworkX graph object.
    :param values: Node attribute data. Can be a single scalar or dictionary
        (applied to all snapshots), or a list of such values (one per snapshot).
    :param name: The node attribute key.
    """
    if not is_temporal_graph(graph) and not is_static_graph(graph):
        raise TypeError("Input must be a temporal or static NetworkX graph.")

    if is_static_graph(graph):
        nx.set_node_attributes(graph, name=name, values=values)
        return graph

    for t, g in enumerate(graph):
        nx.set_node_attributes(
            g, name=name, values=values[t] if _is_oredered_iterable(values) else values)

    return graph


def subgraph(TG: TemporalGraph, nodes: list) -> TemporalGraph:
    """ Returns a subgraph view with the specified nodes.

    :param nodes: A list of nodes to include in the subgraph.
    """
    return _copy(TG, [G.subgraph(nodes) for G in TG])


def edge_subgraph(TG: TemporalGraph, edges: list) -> TemporalGraph:
    """ Returns a subgraph view with the specified edges.

    :param edges: A list of edges to include in the subgraph.
    """
    return _copy(TG, [G.edge_subgraph(edges) for G in TG])


def all_neighbors(TG: TemporalGraph, node: Any) -> Iterator:
    """ Returns iterator of all neighbors per snapshot. Does not consider edge direction.

    :param TG: :class:`~networkx_temporal.classes.TemporalGraph` object.
    :param node: Node to get neighbors for.

    :note: Available both as a function and as a method from
        :class:`~networkx_temporal.classes.TemporalGraph` objects.
    """
    yield from {nbr for G in TG if G.has_node(node) for nbr in nx.all_neighbors(G, node)}


def neighbors(TG: TemporalGraph, node: Any) -> Iterator:
    """ Returns iterator of node neighbors per snapshot. Considers edge direction.

    :param TG: :class:`~networkx_temporal.classes.TemporalGraph` object.
    :param node: Node to get neighbors for.

    :note: Available both as a function and as a method from
        :class:`~networkx_temporal.classes.TemporalGraph` objects.
    """
    yield from {nbr for G in TG if G.has_node(node) for nbr in G.neighbors(node)}


def isolates(
    graph: Union[TemporalGraph, StaticGraph],
    how: Optional[Literal["any", "all"]] = None,
) -> Iterator:
    """ Returns iterator of nodes without edges.

    If a static graph, calls
    `isolates <https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.isolate.isolates.html>`__
    from NetworkX.
    If a temporal graph, returns by default an iterator with a list of isolates per snapshots;
    if ``how='any'``, returns a single sequence of isolates in at least one snapshots;
    or if ``how='all'``, returns a single sequence of isolates in all snapshots.

    .. rubric:: Example

    .. code-block:: python

        >>> import networkx_temporal as tx
        >>>
        >>> TG = tx.temporal_graph(3, multigraph=False)
        >>>
        >>> TG[0].add_edge(1, 2)
        >>> TG[1].add_nodes_from([5, 9])
        >>> TG[2].add_edge(5, 6)
        >>> TG[2].add_node(9)

    .. code-block:: python

        >>> list(tx.isolates(TG))

        [[], [5, 9], [9]]

    .. code-block:: python

        >>> list(tx.isolates(TG, "any"))
        [5, 9]

    .. code-block:: python

        >>> list(tx.isolates(TG, "all"))
        [9]

    :param object graph: :class:`~networkx_temporal.classes.TemporalGraph`
        or static NetworkX graph object.
    :param how: How to combine snapshots of a temporal graph. If ``None`` (default), returns a
        list of isolates per snapshot. If ``"any"``, returns nodes that are isolates in at least
        one snapshot. If ``"all"``, returns nodes that have no edges in any snapshot where they
        are present. Ignored for static graphs. Optional.
    """
    how = HOW.get(how, how)
    if how not in (None, "any", "all"):
        raise ValueError("Argument `how` of `isolates` expects either None, 'any', or 'all'.")
    if is_static_graph(graph):
        yield from nx.isolates(graph)
    elif how is None:
        yield from (list(nx.isolates(G)) for G in graph)
    elif how == "any":
        yield from dict.fromkeys(n for G in graph for n in nx.isolates(G))
    elif how == "all":
        connected = {n for G in graph for n in G if G.degree(n) > 0}
        yield from dict.fromkeys(n for G in graph for n in nx.isolates(G) if n not in connected)


def from_multigraph(graph: Union[TemporalGraph, StaticGraph]) -> Union[TemporalGraph, StaticGraph]:
    """ Returns a graph from a multigraph object. Similar to
    :func:`~networkx_temporal.classes.to_multigraph`.

    Parallel (multiple) edges among nodes are converted to single edges, with a ``weight``
    attribute storing their total occurrences. If the attribute exists, the sum of its
    values is stored instead.

    .. rubric:: Example

    Converting a static multigraph to a graph, summing the weights of parallel edges:

    .. code-block:: python

        >>> import networkx as nx
        >>> from networkx_temporal import from_multigraph
        >>>
        >>> G = nx.MultiGraph()
        >>> G.add_edge(1, 2, weight=2)
        >>> G.add_edge(1, 2, weight=3)
        >>>
        >>> H = from_multigraph(G)
        >>> print(H.edges(data=True))

        [(1, 2, {'weight': 5})]

    .. attention::

        Converting a multigraph to a graph object may result in data loss: multiple pairwise
        edges are merged, with later attributes other than ``weight`` taking
        precedence over earlier ones.

    :param object graph: :class:`~networkx_temporal.classes.TemporalGraph`
        or static NetworkX graph object.
    """
    from . import TemporalGraph, TemporalDiGraph

    if not is_temporal_graph(graph) and not is_static_graph(graph):
        raise TypeError("Input must be a temporal or static NetworkX graph.")

    if not graph.is_multigraph():
        return graph

    if is_static_graph(graph):
        H = nx.DiGraph() if graph.is_directed() else nx.Graph()
        H.graph = graph.graph.copy()
        H.add_nodes_from(graph.nodes(data=True))
        H.add_edges_from(graph.edges(data=True))
        # Aggregate weights of parallel edges.
        weight = {}
        for u, v, w in graph.edges(data="weight", default=1):
            weight[(u, v)] = weight.get((u, v), 0) + w
        if any(w > 1 for w in weight.values()):
            nx.set_edge_attributes(H, weight, "weight")
        return H

    return _copy(
        graph,
        [from_multigraph(H) for H in graph],
        TemporalDiGraph if graph.is_directed() else TemporalGraph,
    )


def to_multigraph(graph: Union[TemporalGraph, StaticGraph]) -> Union[TemporalGraph, StaticGraph]:
    """ Returns a multigraph from a graph object. Similar to
    :func:`~networkx_temporal.classes.from_multigraph`.

    A multigraph is a graph that allows multiple (parallel) edges between pairwise nodes.

    .. attention::

        This function does not duplicate edges with a ``weight`` attribute larger than one, but
        simply converts the graph to a multigraph format, allowing for parallel edges to be added.

    :param object graph: :class:`~networkx_temporal.classes.TemporalGraph`
        or static NetworkX graph object.
    """
    from . import TemporalMultiGraph, TemporalMultiDiGraph

    if not is_temporal_graph(graph) and not is_static_graph(graph):
        raise TypeError("Argument `graph` must be either a temporal or NetworkX graph object.")

    if graph.is_multigraph():
        return graph

    if is_static_graph(graph):
        H = nx.MultiDiGraph() if graph.is_directed() else nx.MultiGraph()
        H.graph = graph.graph.copy()
        H.add_nodes_from(graph.nodes(data=True))
        H.add_edges_from(graph.edges(data=True))
        return H

    return _copy(
        graph,
        [to_multigraph(H) for H in graph],
        TemporalMultiDiGraph if graph.is_directed() else TemporalMultiGraph,
    )


def _copy(
    self: TemporalGraph, graphs: List[StaticGraph], cls: Optional[type] = None
) -> TemporalGraph:
    """ Returns a temporal graph of class ``cls``.
    """
    TG = (cls or self.__class__)(t=0)
    for key, value in self.__dict__.items():
        TG.__dict__.setdefault(key, value)
    TG.graphs = graphs
    TG._graph = self.graph.copy()
    TG.index = self.index
    return TG


def _degree(
    self: TemporalGraph,
    degree: Literal["degree", "in_degree", "out_degree"],
    nbunch: Any = None,
    weight: Optional[str] = None,
) -> list:
    """ Return the degree view of a temporal graph.
    """
    if degree not in ("degree", "in_degree", "out_degree"):
        raise ValueError("Argument `degree` not in ('degree', 'in_degree', 'out_degree').")

    # A single node if it is a node of any snapshot; otherwise, an iterable of nodes.
    single = nbunch is not None and any(nbunch in G for G in self)
    if nbunch is not None and not single:
        if not isinstance(nbunch, Iterable):
            return [None] * len(self)  # Not a node of any snapshot.
        nbunch = list(nbunch)

    # A number for a node in `G`, a view for many nodes, or None for a node not in `G`.
    return [
        None if single and nbunch not in G else getattr(G, degree)(nbunch, weight=weight)
        for G in self
    ]


def _edge_subgraph(G: StaticGraph, edgelist: list) -> StaticGraph:
    """ Builds a standalone copy of ``G.edge_subgraph(edges)`` from edge list.
    """
    H = G.__class__()
    H.graph.update(G.graph)

    directed, multigraph = G.is_directed(), G.is_multigraph()

    Gnode, Gadj = G._node, G._adj
    Hnode, Hsucc = H._node, H._adj

    Hpred = H._pred if directed else Hsucc

    # Equivalent to ``G.edge_subgraph(edgelist).copy()``, avoids iterating views
    # that scan the whole graph (``O(|E|)`` per snapshot instead of ``O(|E_t|)``)
    for e in edgelist:
        for n in e[:2]:
            if n not in Hnode:
                Hnode[n] = Gnode[n].copy()
                Hsucc[n] = {}
                if directed:
                    Hpred[n] = {}

    # Fills the adjacency dictionaries directly as in ``nx.Graph.copy``, skips
    # per-edge checks of ``add_edges_from``; attr dictionaries are shallow copies.
    if multigraph:
        for u, v, k in edgelist:
            keydict = Hsucc[u].get(v)
            if keydict is None:
                keydict = Hsucc[u][v] = Hpred[v][u] = {}
            keydict[k] = Gadj[u][v][k].copy()
    else:
        for u, v in edgelist:
            Hsucc[u][v] = Hpred[v][u] = Gadj[u][v].copy()

    return H
