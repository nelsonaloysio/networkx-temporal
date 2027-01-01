import json
from collections.abc import Mapping
from typing import Optional, Union
from warnings import warn

import networkx as nx

from .snapshots import from_snapshots
from ..typing import Literal, StaticGraph, TemporalGraph
from ..utils import _is_int, _is_iterable
from ..utils.convert import convert
from ..utils.convert.convert import _FORMAT



def from_unrolled(
    UTG: StaticGraph,
    delta: None = None,
    multigraph: Optional[bool] = None,
) -> TemporalGraph:
    """ Returns :class:`~networkx_temporal.classes.TemporalGraph` from an unrolled graph.

    Unrolled graphs are a static representation of temporal networks, where each node is suffixed
    with its temporal index (e.g., ``'a_0'``) and inter-slice edges are added to connect copies of
    the same node at different time steps (e.g., ``'a_0'`` and ``'a_1'``), resulting in increased
    order and size.

    Edges :math:`(u_{t}, v_{t+\\delta})` are mapped to their original time step :math:`t`, that of
    their earlier node, as in :func:`~networkx_temporal.transform.to_unrolled`. Nodes are mapped
    to their own time step, except temporal node copies (marked ``utg_copy=True``), and keep their
    attributes; node labels are returned as strings. Snapshots without nodes are returned as empty
    graphs, up to the number of snapshots and ``index`` labels stored as graph attributes by
    :func:`~networkx_temporal.transform.to_unrolled`, if any, also kept in files (e.g., GraphML).
    The temporal graph returned is a multigraph if ``UTG`` is one if ``multigraph`` is unset.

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

    .. versionchanged:: 1.5

        Internal attributes renamed starting with the prefix ``utg_``.

    .. deprecated:: 1.5

        Argument ``delta`` has no effect and will be removed; temporal data is still restored.

    :param UTG: Unrolled temporal graph.
    :param delta: Deprecated, has no effect: edges are mapped to the time step of their earlier
        node.
    :param multigraph: If ``True``, returns a multigraph; if ``False``, a graph, raising
        ``ValueError`` if ``UTG`` has parallel edges. Default: the type of ``UTG``.
    """
    if delta is not None:
        warn("Argument `delta` in `from_unrolled` is deprecated and has no effect; "
             "it will be removed in a future release.",
             DeprecationWarning, stacklevel=2)

    if multigraph is not None and not isinstance(multigraph, bool):
        raise TypeError("Argument `multigraph` must be a boolean or None.")

    multigraph = UTG.is_multigraph() if multigraph is None else multigraph
    # Edge keys are kept only if both the unrolled graph and the returned graph are multigraphs.
    keep_keys = multigraph and UTG.is_multigraph()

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

    # Graphs unrolled up to v1.4.5 mark couplings as `coupling`, but not node copies;
    # graph attributes alone do not tell them apart, as they are not kept in GEXF files.
    legacy = (
        "utg_snapshots" not in UTG.graph
        and not any(c for *_, c in UTG.edges(data="utg_coupling"))
        and any(c and u != v and split(u)[0] == split(v)[0]
                for u, v, c in UTG.edges(data="coupling"))
    )
    coupling = "coupling" if legacy else "utg_coupling"

    # Map nodes to their time steps, except node copies, without attributes set by `to_unrolled`.
    for node, data in UTG.nodes(data=True):
        n, t = split(node)
        if not legacy and not data.get("utg_copy", False):
            temporal_nodes.setdefault(t, []).append((n, _own_attrs(data)))

    # Use `keys` argument if graph is a multigraph, to preserve edge keys in the mapping.
    edge_kwargs = {"data": True, **({"keys": True} if UTG.is_multigraph() else {})}

    for edge in UTG.edges(**edge_kwargs):
        # Skip inter-slice edges among temporal node copies.
        if edge[-1].get(coupling, False):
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
        mapped = (u, v, *edge[2:]) if keep_keys else (u, v, edge[-1])
        temporal_edges.setdefault(t, []).append(mapped)

    # Nodes in edges without a copy at their time step take the attributes of the next one.
    if not legacy:
        horizon = 1 + max((split(node)[1] for node in UTG), default=-1)
        for t, edges in temporal_edges.items():
            found = {n for n, _ in temporal_nodes.get(t, ())}
            for n in {n for edge in edges for n in edge[:2]} - found:
                later = next(
                    (f"{n}_{s}" for s in range(t+1, horizon) if UTG.has_node(f"{n}_{s}")), None)
                if later is not None:
                    temporal_nodes.setdefault(t, []).append((n, _own_attrs(UTG.nodes[later])))

    # Number of snapshots and index labels (JSON) stored by `to_unrolled`, if any.
    index = UTG.graph.get("utg_index")
    index = None if index is None else json.loads(index)

    # Snapshots without nodes are kept as empty graphs, up to the last time step.
    factory = {
        (False, False): nx.Graph, (False, True): nx.DiGraph,
        (True, False): nx.MultiGraph, (True, True): nx.MultiDiGraph,
    }[(multigraph, UTG.is_directed())]
    graphs = [
        factory()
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
        if graphs[t].number_of_edges() != len(edges):
            raise ValueError(
                "Unrolled graph has parallel edges, but `multigraph=False` was specified; "
                "please consider setting `multigraph=True` or `None`."
            )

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
    method: Literal["edges", "time_ordered"] = "edges",
) -> StaticGraph:
    """ Returns an unrolled temporal graph.

    An unrolled temporal graph is a single graph containing all nodes and edges in all
    snapshots, plus time-adjacent node copies and edge couplings which connect these copies.
    By default, only nodes linked by edges are added, linking :math:`u_{t}` and
    :math:`v_{t+\\delta}`, with one edge if undirected. Set ``method='time_ordered'`` to add all
    nodes, as in [1]_.

    If ``delta`` is set, edges are added between temporal nodes in sequential time steps,
    resulting in time series representations of temporal networks. For instance, ``delta=1``,
    ``node_copies='all'``, and ``method='time_ordered'`` return the time-ordered graph [1]_, where
    undirected edges are also linked both ways, as :math:`(v_{t}, u_{t+\\delta})`.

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
        >>> UTG = TG.to_directed().to_unrolled(
        >>>     delta=1, node_copies="all", method="time_ordered")
        >>> print(UTG)

        DiGraph named 'UnrolledDiGraph' with 16 nodes and 22 edges

        >>> print(nx.shortest_path(UTG, "A_0", "B_3"))

        ['A_0', 'A_1', 'D_2', 'B_3']

    .. seealso::

        The `Examples → Convert and transform → Unrolled temporal graph
        <../examples/convert.html#tg-utg>`__
        page for examples.

    .. [1] Kim, H. & Anderson, R. (2012). Temporal node centrality in complex networks.
        Physical Review E, 85(2). doi: `10.1103/PhysRevE.85.026107
        <https://doi.org/10.1103/PhysRevE.85.026107>`__

    .. versionchanged:: 1.5

        Argument ``method``, including time-ordered graphs (Kim & Anderson, 2012);
        attributes renamed.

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
    :param method: Nodes and edges added from snapshots, before any ``node_copies``.

        - ``'time_ordered'``: add all nodes at the time step of their snapshots, and link
          undirected edges both ways if ``delta`` is set, as in [1]_.

        - ``'edges'``: add only nodes linked by edges, and link undirected edges once. Default.
          Isolated nodes are not added, so they are not restored by
          :func:`~networkx_temporal.transform.from_unrolled`. Attributes of nodes without a copy
          at the time step of their snapshots are kept on their next copy, if it is not in a
          snapshot itself, whose attributes are then used for both.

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

    if method not in ("time_ordered", "edges"):
        raise ValueError("Argument `method` not in ('time_ordered', 'edges').")

    if node_index is not None:
        # Labels as strings, as in the unrolled graph.
        node_index = [str(n) for n in node_index]
        if len(node_index) != len(set(node_index)):
            raise ValueError(
                "Duplicated `node_index` values (are label types both strings and integers?)."
            )

    node_attrs = _attr_keys(node_attrs, "node_attrs")
    edge_attrs = _attr_keys(edge_attrs, "edge_attrs")

    UTG = TG.new_snapshot()

    if any(not isinstance(n, str) for G in TG for n in G):
        warn("to_unrolled: non-string nodes such as integers are converted to strings in unrolled "
             "graphs, and returned as such by `from_unrolled`.", stacklevel=2)

    # Nodes in all snapshots, including isolated ones.
    nodes = {
        f"{n}_{t}": _select(data, node_attrs) for t in T for n, data in TG[t].nodes(data=True)
    }
    if method == "time_ordered":
        UTG.add_nodes_from(nodes)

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
            both = method == "time_ordered" and d and u != v and not TG.is_directed()
            for u, v in ((u, v), (v, u)) if both else ((u, v),):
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
        times = {}
        for node in UTG:
            node, t = node.rsplit("_", 1)
            times.setdefault(node, []).append(int(t))
        for node, ts in times.items():
            # From the first time step of each node, up to its last one ('fill') or all.
            stop = max(ts) + 1 if node_copies == "fill" else horizon
            UTG.add_nodes_from(f"{node}_{t}" for t in range(min(ts), stop))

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

    # Nodes linked by edges without a copy at their time step keep their data on the next one.
    if method == "edges" and node_attrs:
        for t in T:
            for n, data in TG[t].nodes(data=True):
                if UTG.has_node(f"{n}_{t}") or not TG[t].degree(n):
                    continue
                later = next(
                    (f"{n}_{s}" for s in range(t+1, horizon) if UTG.has_node(f"{n}_{s}")), None)
                if later is not None and later not in nodes:
                    UTG.nodes[later].update(_select(data, node_attrs))

    # Selected node data, and nodes not in snapshots (copies, or targets of edges with `delta`).
    nx.set_node_attributes(UTG, nodes)
    nx.set_node_attributes(UTG, {node: True for node in UTG if node not in nodes}, "utg_copy")

    # Add temporal node indices as attributes.
    if node_index:
        node_index = {n: i for i, n in enumerate(node_index)}
        labels = {node: node.rsplit("_", 1)[0] for node in UTG}
        missing = set(labels.values()) - set(node_index)
        if missing:
            raise ValueError(f"Nodes missing from `node_index`: {sorted(missing)}.")
        nx.set_node_attributes(UTG, {n: node_index[v] for n, v in labels.items()}, "utg_node_index")

    # Set name and graph attributes to restore the temporal graph, as values supported in files.
    if TG.name:
        UTG.name = f"{TG.name} (t={len(TG)})"
    else:
        is_directed = UTG.is_directed()
        is_multigraph = UTG.is_multigraph()
        UTG.name = f"Unrolled{'Multi' if is_multigraph else ''}{'Di' if is_directed else ''}Graph"

    UTG.graph["utg_delta"] = delta
    UTG.graph["utg_snapshots"] = len(TG)
    if not isinstance(TG.index, range):
        UTG.graph["utg_index"] = json.dumps(list(TG.index))

    # Convert graph object to desired format.
    if to:
        return convert(UTG, to)

    return UTG


def _own_attrs(data: dict) -> dict:
    """ Returns node attributes in ``data``, without those set by :func:`to_unrolled`.
    """
    return {k: v for k, v in data.items() if k not in ("utg_copy", "utg_node_index")}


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
