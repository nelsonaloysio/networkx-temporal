import json
from collections.abc import Mapping
from typing import Optional, Union
from warnings import warn

import networkx as nx

from .snapshots import from_snapshots
from ..typing import Literal, StaticGraph, TemporalGraph, TemporalMultiGraph
from ..utils import _is_int, _is_iterable
from ..utils.convert import convert
from ..utils.convert.convert import _FORMAT



def from_unrolled(UTG: StaticGraph, delta: None = None) -> TemporalMultiGraph:
    """ Returns :class:`~networkx_temporal.classes.TemporaMultilGraph` from an unrolled graph.

    Unrolled graphs are a static representation of temporal networks, where each node is suffixed
    with its temporal index (e.g., ``'a_0'``) and inter-slice edges are added to connect copies of
    the same node at different time steps (e.g., ``'a_0'`` and ``'a_1'``), resulting in increased
    order and size.

    Edges :math:`(u_{t}, v_{t+\\delta})` are mapped to their original time step :math:`t`, that of
    their earlier node, as in :func:`~networkx_temporal.transform.to_unrolled`. Nodes are mapped
    to their own time step, except node copies (with attribute ``utg_copy``), and keep their
    attributes; node labels are returned as strings. Snapshots without nodes are returned as empty
    graphs, up to the number of snapshots and ``index`` labels stored as graph attributes by
    :func:`~networkx_temporal.transform.to_unrolled`, if any, also kept in files (e.g., GraphML).
    The temporal graph returned is always a multigraph.

    .. note::

        Multigraphs without parallel edges are read from GraphML files as graphs, with edge keys
        as attribute ``id``, unless ``force_multigraph=True`` is passed to
        :func:`~networkx_temporal.readwrite.read_graph`.
        GEXF files do not keep graph attributes, so snapshot counts and labels are not restored.

    .. rubric:: Example

    .. code-block:: python

        >>> import networkx_temporal as tx
        >>>
        >>> TG = tx.from_events([
        ...     ('a', 'b', 0),
        ...     ('c', 'b', 1),
        ...     ('a', 'c', 2),
        ...     ('d', 'c', 2),
        ...     ('d', 'e', 2),
        ...     ('f', 'e', 3),
        ...     ('f', 'a', 3),
        ...     ('f', 'b', 3)
        ... ])
        >>>
        >>> UTG = TG.to_unrolled()
        >>>
        >>> node_color = [
        ...     "tab:red" if int(n.split("_")[1]) == TG.index_node(n.split("_")[0])[0] else "#333"
        ...     for n in UTG.nodes()]
        >>>
        >>> tx.draw(UTG,
        ...         layout=tx.unrolled_layout,
        ...         labels={n: f"{n.split('_')[0]}$_{n.split('_')[1]}$" for n in UTG.nodes()},
        ...         node_color=node_color,
        ...         font_size=10,
        ...         title="Unrolled Temporal Graph",
        ...         connectionstyle="arc3,rad=0.25")

    .. image:: ../../assets/figure/transform/from_unrolled.png
       :align: center

    .. attention::

        As a static graph, unrolled graphs do not preserve graph-level temporal attributes.

    :param UTG: Unrolled temporal graph.
    :param delta: Deprecated, has no effect: edges are mapped to the time step of their earlier
        node.
    """
    if delta is not None:
        warn("Argument `delta` in `from_unrolled` is deprecated and has no effect, as it is not"
             " needed to restore time steps; it will be removed in a future release.",
             DeprecationWarning, stacklevel=2)

    temporal_nodes = {}
    temporal_edges = {}
    linked = set()

    def split(node: str) -> tuple:
        """ Returns original label and time step of a temporal node.
        """
        n, t = node.rsplit("_", 1)
        if not t.isdigit():
            raise ValueError(f"Unrolled temporal graph (UTG) contains non-temporal nodes ('{n}').")
        return n, int(t)

    # Map nodes to their time steps, except node copies, without attributes set by `to_unrolled`.
    for node, data in UTG.nodes(data=True):
        n, t = split(node)
        if not data.get("utg_copy", False):
            temporal_nodes.setdefault(t, []).append(
                (n, {k: v for k, v in data.items() if k not in ("utg_copy", "utg_node_index")})
            )

    # Use `keys` argument if graph is a multigraph, to preserve edge keys in the mapping.
    edge_kwargs = {"data": True, **({"keys": True} if UTG.is_multigraph() else {})}

    for edge in UTG.edges(**edge_kwargs):
        # Skip inter-slice edges among temporal node copies.
        if edge[-1].get("utg_coupling", False):
            continue

        (u, u_t), (v, v_t) = split(edge[0]), split(edge[1])

        # Time step of the edge `(u_t, v_{t+delta})` is that of its earlier node, as undirected
        # edges may be returned in either order.
        t = min(u_t, v_t)

        # Undirected edges with `delta` are linked both ways by `to_unrolled`, restored once.
        if u_t != v_t and not UTG.is_directed():
            pair = (t, abs(u_t - v_t), frozenset((u, v)), *edge[2:-1])
            if pair in linked:
                continue
            linked.add(pair)

        # Map edges to original time steps and node labels, keeping edge keys and data.
        temporal_edges.setdefault(t, []).append((u, v, *edge[2:]))

    # Number of snapshots and index labels (JSON) stored by `to_unrolled`, if any.
    index = UTG.graph.get("utg_index")
    index = None if index is None else json.loads(index)

    # Snapshots without nodes are kept as empty graphs, up to the last time step.
    graphs = [
        (nx.MultiDiGraph if UTG.is_directed() else nx.MultiGraph)()
        for _ in range(max(
            UTG.graph.get("utg_snapshots", 0),
            max(temporal_nodes, default=-1) + 1,
            max(temporal_edges, default=-1) + 1,
        ))
    ]
    for t, nodes in temporal_nodes.items():
        graphs[t].add_nodes_from(nodes)
    for t, edges in temporal_edges.items():
        graphs[t].add_edges_from(edges)

    TG = from_snapshots(graphs)

    if index is not None and len(index) == len(TG):
        TG.index = index

    return TG


def to_unrolled(
    TG: TemporalGraph,
    to: Optional[_FORMAT] = None,
    delta: Optional[Union[int, str]] = None,
    edge_couplings: bool = True,
    node_copies: Optional[Literal["all", "fill", "persist"]] = None,
    node_index: Optional[list] = None,
    node_attrs: Optional[Union[str, list, bool]] = None,
    edge_attrs: Optional[Union[str, list, bool]] = None,
) -> StaticGraph:
    """ Returns an unrolled temporal graph.

    An unrolled temporal graph is a single graph containing all nodes and edges in all
    snapshots, plus time-adjacent node copies and edge couplings which connect these copies.

    If ``delta`` is set, edges are added between temporal nodes in sequential time steps,
    :math:`(u_{t}, v_{t+\\delta})`, and also :math:`(v_{t}, u_{t+\\delta})` if undirected,
    resulting in time series representations [1]_ of temporal networks. As in [1]_, nodes in
    each snapshot have a temporal copy at its time step, even if their edges only reach later
    time steps, coupled to their next copies. For instance, ``delta=1`` and ``node_copies='all'``
    return the time-ordered graph [1]_ of a directed temporal graph (see example below).

    Attributes set by this function start with ``utg_``: ``utg_coupling`` on inter-slice edges,
    ``utg_copy`` on node copies, and ``utg_node_index``; besides graph attributes ``utg_delta``,
    ``utg_snapshots``, and ``utg_index`` (labels as a JSON string, if set). These are kept in files
    (e.g., GraphML) and used by :func:`~networkx_temporal.transform.from_unrolled` to restore
    the graph.

    .. rubric:: Example

    Time-ordered graph [1]_ from the example contacts in Table I of the reference, as a directed
    temporal graph, where the shortest path from ``'A'`` to ``'B'`` waits one time step at ``'A'``:

    .. code-block:: python

        >>> import networkx as nx
        >>> import networkx_temporal as tx
        >>>
        >>> TG = tx.temporal_graph(t=3, multigraph=False)
        >>>
        >>> TG[0].add_edges_from([("A", "C")])
        >>> TG[1].add_edges_from([("A", "D"), ("B", "D")])
        >>> TG[2].add_edges_from([("B", "D"), ("C", "D")])
        >>>
        >>> UTG = TG.to_directed().to_unrolled(delta=1, node_copies="all")
        >>> print(UTG)

        DiGraph named 'UnrolledTemporalGraph' with 16 nodes and 22 edges

        >>> print(nx.shortest_path(UTG, "A_0", "B_3"))

        ['A_0', 'A_1', 'D_2', 'B_3']

    .. seealso::

        The `Examples → Convert and transform → Unrolled temporal graph
        <../examples/convert.html#tg-utg>`__
        page for examples.

    .. [1] Kim, H. & Anderson, R. (2012). Temporal node centrality in complex networks.
        Physical Review E, 85(2). doi: `10.1103/PhysRevE.85.026107
        <https://doi.org/10.1103/PhysRevE.85.026107>`__

    :param TemporalGraph TG: Temporal graph object.
    :param str to: Package name to :func:`~networkx_temporal.classes.TemporalGraph.convert`
        the graph. Optional.
    :param delta: Time step between temporal nodes. Accepts an integer or a string
        with the edge-level attribute key name. Default: ``0``.
    :param edge_couplings: Add inter-slice edges among temporal nodes. Default: ``True``.
    :param node_copies: Control inter-slice couplings among temporal node copies. Optional.

        - ``'all'``: add temporal node copies to all snapshots.

        - ``'persist'``: add temporal node copies to all future snapshots.

        - ``'fill'``: add temporal node copies in between snapshots.

    :param node_index: Store node index from static graph as node-level attribute
        ``'utg_node_index'``. Optional.
    :param node_attrs: Node attributes to keep. If ``None`` (default) or ``False``, no node
        attributes are kept. If a string or list of strings, keeps the specified attributes.
        If ``True``, keeps all node attributes.
    :param edge_attrs: Edge attributes to keep. If ``None`` (default) or ``False``, no edge
        attributes are kept. If a string or list of strings, keeps the specified attributes.
        If ``True``, keeps all edge attributes.

    :note: Available both as a function and as a method from
        :class:`~networkx_temporal.classes.TemporalGraph` objects.
    """
    T = range(len(TG))
    delta = 0 if delta is None else delta
    node_copies = node_copies.lower() if isinstance(node_copies, str) else node_copies

    if not isinstance(delta, str):
        if not _is_int(delta):
            raise TypeError("Argument `delta` must be an integer or a string.")
        if delta < 0:
            raise ValueError("Argument `delta` must be a non-negative integer.")
    if node_copies not in (None, "all", "fill", "persist"):
        raise ValueError(
            "Argument `node_copies` not in ('all', 'fill', 'persist')."
        )
    if node_index is not None and len(node_index) != len(set(node_index)):
        raise ValueError(
            "Duplicated `node_index` values (are label types both strings and integers?)."
        )
    node_attrs = _attr_keys(node_attrs, "node_attrs")
    edge_attrs = _attr_keys(edge_attrs, "edge_attrs")

    UTG = TG.new_snapshot()

    if any(not isinstance(n, str) for G in TG for n in G):
        warn("Temporal graph has non-string nodes, which are converted to strings in unrolled "
             "graphs, and returned as such by `from_unrolled`.", stacklevel=2)

    # Nodes in all snapshots, including isolated ones.
    for t in T:
        UTG.add_nodes_from(
            (f"{n}_{t}", _select(data, node_attrs)) for n, data in TG[t].nodes(data=True)
        )
    order = len(UTG)

    # Edges keep their keys (if multigraph) and selected data, as recovered by `from_unrolled`.
    edge_kwargs = {"data": True, **({"keys": True} if TG.is_multigraph() else {})}
    d_max = 0 if isinstance(delta, str) else delta

    for t in T:
        for u, v, *key, data in TG[t].edges(**edge_kwargs):
            d = data.get(delta) if isinstance(delta, str) else delta
            # Missing attributes are returned as `None`, also failing the check.
            if not _is_int(d) or d < 0:
                raise ValueError(
                    f"Edge attribute `delta` ('{delta}') must be set on all edges, "
                    f"with non-negative integer values; received: {d}."
                )
            # Undirected edges link both nodes to the later time step, as in Kim & Anderson (2012).
            for u, v in ((u, v), (v, u)) if d and u != v and not TG.is_directed() else ((u, v),):
                UTG.add_edge(f"{u}_{t}", f"{v}_{t+d}", *key, **_select(data, edge_attrs))
            d_max = max(d_max, d)

    # Last time step for node copies and couplings.
    horizon = len(T) + d_max

    # Add inter-slice couplings among temporal nodes in all snapshots.
    if node_copies == "all":
        UTG.add_nodes_from([
            f"{n}_{t}"
            for t in range(horizon)
            for n in TG.temporal_nodes()
        ])

    # Add more couplings among node copies.
    elif node_copies in ("fill", "persist"):
        UTG_nodes = list(UTG.nodes())
        for node in UTG_nodes:
            node, t = node.rsplit("_", 1)
            if node_copies == "persist" or any(
                UTG.has_node(f"{node}_{j}") for j in range(int(t)+1, horizon)
            ):
                UTG.add_nodes_from([(f"{node}_{j}") for j in range(int(t)+1, horizon)])

    # Add inter-slice couplings among temporal nodes.
    if edge_couplings:
        UTG_nodes = list(UTG.nodes())
        for node in UTG_nodes:
            node, t = node.rsplit("_", 1)
            for j in range(int(t)+1, horizon):
                if UTG.has_node(f"{node}_{j}"):
                    # Edges among node copies (self-loops) are kept as such if not a multigraph.
                    if UTG.is_multigraph() or not UTG.has_edge(f"{node}_{t}", f"{node}_{j}"):
                        UTG.add_edge(f"{node}_{t}", f"{node}_{j}", utg_coupling=True)
                    break

    # Nodes added after those in snapshots (node copies, or targets of edges with `delta`).
    nx.set_node_attributes(UTG, {node: True for node in list(UTG)[order:]}, "utg_copy")

    # Add temporal node indices as attributes.
    if node_index:
        node_index = [str(v) for v in node_index]
        nx.set_node_attributes(
            UTG,
            {node: node_index.index(node.rsplit("_", 1)[0]) for node in UTG.nodes()},
            "utg_node_index"
        )

    # Set name and graph attributes to restore the temporal graph, as values supported in files.
    UTG.name = 'UnrolledTemporalGraph'
    UTG.graph["utg_delta"] = delta
    UTG.graph["utg_snapshots"] = len(TG)
    if not isinstance(TG.index, range):
        UTG.graph["utg_index"] = json.dumps(list(TG.index))

    # Convert graph object to desired format.
    if to:
        return convert(UTG, to)

    return UTG


def _attr_keys(attrs: Optional[Union[str, list, bool]], name: str) -> Union[bool, tuple]:
    """ Returns ``True`` to keep all attributes, or a tuple of attribute keys to keep.
    """
    if attrs is None or isinstance(attrs, bool):
        return attrs is True or ()
    if isinstance(attrs, str):
        return (attrs,)
    if _is_iterable(attrs) and not isinstance(attrs, Mapping):
        return tuple(attrs)
    raise TypeError(f"Argument `{name}` must be a string, list of strings, or boolean.")


def _select(data: dict, keys: Union[bool, tuple]) -> dict:
    """ Returns attributes in ``data`` to keep, as returned by :func:`_attr_keys`.
    """
    return data if keys is True else {k: data[k] for k in keys if k in data}
