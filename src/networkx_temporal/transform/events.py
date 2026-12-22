from collections.abc import Iterable, Mapping
from itertools import repeat
from typing import Optional, TYPE_CHECKING, Union
from warnings import warn

import networkx as nx
import numpy as np

from ..typing import Literal, StaticGraph, TemporalGraph
from ..utils import (
    is_static_graph,
    _is_int,
    _is_float,
    _is_number,
    _is_iterable,
)

if TYPE_CHECKING:
    from ..classes import TemporalEvents

_DELTA = {"int": int, "float": float}


def from_events(
    events: Union[list, np.ndarray, "TemporalEvents"],
    directed: Optional[bool] = None,
    multigraph: Optional[bool] = None,
    as_view: bool = False,
    node_attrs: Optional[Mapping] = None,
    edge_attrs: Optional[Union[Mapping, list]] = None,
) -> TemporalGraph:
    """ Returns :class:`~networkx_temporal.classes.TemporalGraph` from edge-level events.
    Events are:

    - **3-tuples** (:math:`u, v, t`), where elements are the source node, target node, and time
      attribute;

    - **4-tuples** (:math:`u, v, t, \\delta`), where :math:`\\delta` is either an
      integer for edge addition (``1``) or deletion (``-1``) event, or a float defining the
      duration of the pairwise interaction (zero for a single snapshot).

    .. seealso::

        The `Convert and transform → Graph representations
        <../examples/convert.html#graph-representations>`__
        page for details and examples.

    :param events: List of 3-tuple or 4-tuple edge-level events, or an array with one row each.
        If a :class:`~networkx_temporal.classes.TemporalEvents`, as returned by
        :func:`~networkx_temporal.transform.to_events` with attributes, its node and edge
        attributes are used unless ``node_attrs`` or ``edge_attrs`` are passed.
    :param bool directed: If ``True``, returns as
        :class:`~networkx_temporal.classes.TemporalDiGraph` object.
    :param bool multigraph: If ``True`` (default), returns a `MultiGraph
        <https://networkx.org/documentation/stable/reference/classes/multigraph.html>`_.
    :param as_view: If ``True``, returns read-only `views
        <https://networkx.org/documentation/stable/reference/classes/generated/networkx.classes.graphviews.subgraph_view.html>`__
        of the original graph instead of independent copies. Defaults to ``False``.
    :param node_attrs: Node attributes to add to the temporal graph, as a dictionary per snapshot
        time, either in columns ``{t: {name: [values], '_index': [ids]}, '_name': [nodes]}``, or as
        ``{t: {node: attrs}}``, as returned by
        :func:`~networkx_temporal.transform.to_events` or read from disk, also adding nodes
        without edges (isolates) to their snapshots. Lists with one element per event are not
        accepted, as they lack isolates and changes of nodes without events of their own.

        Times and nodes must have the same type as in events. Attributes are either
        dictionaries or single values, the latter set as ``node_attr``. Times without any edges
        have no snapshot, so their attributes are skipped with a warning.
        See :func:`~networkx_temporal.transform.to_events` for an example of saving events and
        attributes to disk.
    :param edge_attrs: Edge attributes to add to the temporal graph, either in columns
        ``{name: [values]}`` with one value per event, as returned by
        :func:`~networkx_temporal.transform.to_events`, or as a list with one element per event:
        dictionaries, or single values set as ``edge_attr``. Each event's attributes are set on
        every snapshot it spans (``delta``), sharing mutable values between them; those of
        deletion events are not used.
    """
    from ..classes import TemporalEvents, from_multigraph, temporal_graph

    multigraph = True if multigraph is None else multigraph

    if isinstance(events, TemporalEvents):
        node_attrs = events.node_attrs if node_attrs is None else node_attrs
        edge_attrs = events.edge_attrs if edge_attrs is None else edge_attrs

    if isinstance(events, np.ndarray):
        events = events.tolist()

    if len(events) == 0:
        raise ValueError("Events must be a non-empty list of 3 or 4-tuples.")
    if len(events[0]) not in (3, 4):
        raise ValueError(f"Each event must have 3 or 4 elements, received: {len(events[0])}.")
    if len(events[0]) == 4 and not _is_number(events[0][-1]):
        raise TypeError("The fourth element of each event must be either an integer or a float.")
    if as_view and node_attrs:
        raise ValueError(
            "Argument `node_attrs` requires `as_view=False`: views share node attributes across "
            "snapshots, so setting them on one snapshot would overwrite all others."
        )

    node_names = None
    if node_attrs is not None:
        _check_node_attrs(node_attrs, events[0][2])
        # Node labels are stored once as ``'_name'``, besides the snapshot times.
        node_names = node_attrs.get("_name")
        node_attrs = {t: nodes for t, nodes in node_attrs.items() if t != "_name"}

    G = getattr(nx, f"Multi{'Di' if directed else ''}Graph")()
    # Attributes of each event, set on every edge it creates (each snapshot it spans).
    edge_data = _edge_data(edge_attrs, len(events))
    # Distinct edge times, one snapshot each after slicing.
    times = set()

    # (u, v, t)
    if len(events[0]) == 3:
        G.add_edges_from((u, v, {**data, "time": t}) for (u, v, t), data in zip(events, edge_data))
        times.update(e[2] for e in events)

    # (u, v, t, e), where e is an integer in (-1, 1)
    elif len(events[0]) == 4 and _is_int(events[0][-1]):
        # Trailing snapshots without changes have no events, but may have node attributes.
        t_max = 1 + max([*(e[2] for e in events), *(node_attrs or ())])
        # Time ranges [start, stop) with endpoints and attributes; a deletion ends the latest
        # range still open between the same nodes, so parallel edges are ended one at a time.
        ranges, open_ranges = [], {}
        for (u, v, t, e), data in zip(events, edge_data):
            pair = (u, v) if directed else frozenset((u, v))
            if e == 1:
                open_ranges.setdefault(pair, []).append(len(ranges))
                ranges.append([u, v, t, t_max, data])
            elif e == -1:
                if not open_ranges.get(pair):
                    raise ValueError(
                        f"Deletion event without a previous addition: {(u, v, t, e)}."
                    )
                ranges[open_ranges[pair].pop()][3] = t
            else:
                raise ValueError(f"Expected edge events to be either 1 or -1, received: {e}.")
        G.add_edges_from(
            (u, v, {**data, "time": t}) for u, v, start, stop, data in ranges
            for t in range(start, stop)
        )
        times.update(t for _, _, start, stop, _ in ranges for t in range(start, stop))

    # (u, v, t, e), where e is a (non-negative) float defining the duration of the interaction
    elif len(events[0]) == 4 and _is_float(events[0][-1]):
        spans = [(u, v, range(t, t + 1 + int(delta))) for u, v, t, delta in events]
        G.add_edges_from(
            (u, v, {**data, "time": t}) for (u, v, span), data in zip(spans, edge_data)
            for t in span
        )
        times.update(t for _, _, span in spans for t in span)

    TG = temporal_graph(directed=directed)
    TG.add_snapshot(G)
    TG = TG.slice(attr="time", as_view=as_view)

    if multigraph is False:
        # Check for duplicate edges before converting from multigraph to avoid data loss.
        TG = from_multigraph(TG)
        if G.size() != TG.size(copies=True):
            raise ValueError(
                "Events contain parallel edges, but `multigraph=False` was specified; please "
                "consider setting `multigraph=True` or removing duplicate events beforehand."
            )

    if node_attrs is not None:
        # Snapshot of each time value, as times without edges have no snapshot of their own.
        position = {t: i for i, t in enumerate(sorted(times))}
        attr_name, named = None, False
        for t, node_attr in node_attrs.items():
            if t not in position:
                continue
            node_attr = _node_rows(node_attr, node_names)
            H = TG[position[t]]
            # Nodes as strings, e.g., from JSON keys, would be added as new nodes.
            labels = {str(n) for n in H if not isinstance(n, str)}
            renamed = [n for n in node_attr if isinstance(n, str) and n in labels and n not in H]
            if renamed:
                raise TypeError(f"Nodes in `node_attrs` are strings, unlike in events: {renamed}. "
                                "JSON keys are always strings; see `to_events` for an example.")
            # Dictionaries of attributes, or single values set as `node_attr`.
            if not named and node_attr:
                first = next(iter(node_attr.values()))
                attr_name, named = (None if isinstance(first, Mapping) else "node_attr"), True
            H.add_nodes_from(node_attr)  # Isolates.
            nx.set_node_attributes(H, node_attr, attr_name)

    return TG


def _check_node_attrs(node_attrs: Mapping, time: object) -> None:
    """ Raises an exception if node attributes are not in the format ``{t: {node: attrs}}``, with
    times as strings only if so in events (``time``), as others would change the graph.
    """
    if not isinstance(node_attrs, Mapping) or not all(
        isinstance(nodes, Mapping) for t, nodes in node_attrs.items() if t != "_name"
    ):
        raise TypeError("Argument `node_attrs` must be a dictionary `{t: {node: attrs}}`, "
                        "as returned by `to_events`.")
    if any(isinstance(t, str) != isinstance(time, str) for t in node_attrs if t != "_name"):
        raise TypeError("Times in `node_attrs` must have the same type as in events. JSON keys are "
                        "always strings; see `to_events` for an example.")


def to_events(
    TG: Union[TemporalGraph, StaticGraph],
    delta: Optional[Literal["int", "float"]] = None,
    node_attrs: Optional[Union[str, list, bool]] = None,
    edge_attrs: Optional[Union[str, list, bool]] = None,
    isolates: bool = False,
) -> Union[list, "TemporalEvents"]:
    """ Returns edge-level events as a list of tuples, or as a
    :class:`~networkx_temporal.classes.TemporalEvents` with ``node_attrs`` and ``edge_attrs``
    attributes if either is set. Iterating over it and ``len()`` refer to events only.

    - **3-tuples** (:math:`u, v, t`), where elements are the source node, target node, and time
      attribute;

    - **4-tuples** (:math:`u, v, t, \\delta`), where :math:`\\delta` is either an
      integer for edge addition (``1``) or deletion (``-1``) event, or a float defining the
      duration of the interaction (zero for a single snapshot).

    .. attention::

        As events are edge-based, node isolates without self-loops are not part of events.
        Set ``isolates=True`` (or ``node_attrs``) to return the nodes of each snapshot, with their
        attributes, which :func:`~networkx_temporal.transform.from_events` restores.

        With ``delta``, events only occur when edges change, so changes of edge attributes
        alone are not represented: an edge keeps the attributes of its latest event. In
        multigraphs, parallel edges between the same nodes are matched between snapshots by
        their order. With ``delta='int'``, trailing snapshots without changes have no events,
        and are only restored if ``node_attrs`` are passed.

    .. rubric:: Example

    Events and their attributes can be saved to disk as JSON, along with the graph type, and
    read back with :func:`~networkx_temporal.transform.from_events`. Node attributes are
    saved once per snapshot, as columns with one value per node, isolates included:

    .. code-block:: python

        >>> import json
        >>>
        >>> ETG = TG.to_events(node_attrs=True, edge_attrs=True)
        >>>
        >>> with open("events.json", "w") as f:
        ...     json.dump({
        ...         "directed": TG.is_directed(),
        ...         "multigraph": TG.is_multigraph(),
        ...         "events": list(ETG),
        ...         "node_attrs": list(ETG.node_attrs.items()),
        ...         "edge_attrs": ETG.edge_attrs,
        ...     }, f)
        >>>
        >>> with open("events.json") as f:
        ...     data = json.load(f)
        >>>
        >>> TG = tx.from_events(data["events"], data["directed"], data["multigraph"],
        ...                     node_attrs=dict(data["node_attrs"]), edge_attrs=data["edge_attrs"])

    Node attributes are saved as ``[t, columns]`` pairs rather than as a dictionary, as JSON
    keys are always strings, which would turn integer times into strings. Nodes
    and attribute values must be JSON types (strings, numbers, booleans, None, lists or
    dictionaries; tuples are read back as lists). For large graphs, events may also be saved
    as tables, e.g., with :mod:`pandas`:
    ``pd.DataFrame(events, columns=["u", "v", "t"]).to_parquet("events.parquet")``.

    :param TemporalGraph TG: Temporal graph object.
    :param delta: Defines which additional parameter :math:`\\delta` should be returned.

        - If ``None``, returns events as 3-tuples. Default.

        - If ``'int'``, returns events as 4-tuples with an additional parameter representing
          edge addition (``1``) or deletion (``-1``) events.

        - If ``'float'``, returns events as 4-tuples with an additional parameter representing
          the duration of the pairwise interaction.

    :param node_attrs: Return node attributes as ``node_attrs`` of the result, in the format
        ``{t: {name: [values], '_index': [ids]}, '_name': [nodes]}``, with all nodes in each
        snapshot, isolates included, and one value per node in each column. Nodes are stored once
        as ``'_name'``, and ``'_index'`` has their positions in it for each snapshot. If ``None``
        (default), no node attributes are returned. If a string or list of strings, returns those
        attributes. If ``True``, returns all node attributes. Nodes that lack an attribute have
        ``None``, which :func:`~networkx_temporal.transform.from_events` reads back as no
        attribute.
        Columns are new lists, but mutable values (e.g., lists) are shared with the graph, as
        between snapshots of a sliced graph.
    :param edge_attrs: Return edge-event attributes as ``edge_attrs`` of the result, in columns
        ``{name: [values]}`` with one value per event, aligned with ``events``. If ``None``
        (default), no edge attributes are returned. If a string or list of strings, returns the
        specified edge attributes. If ``True``, returns all edge attributes. Events that lack an
        attribute have ``None``, which :func:`~networkx_temporal.transform.from_events` reads
        back as no attribute. Parallel edges in multigraphs yield one event each, with their own
        attributes. Deletion events (``delta='int'``) have ``None``, as the edge no longer
        exists.
    :param isolates: If ``True``, also returns the nodes of each snapshot as ``'_index'`` and
        ``'_name'`` in ``node_attrs`` of the result, so that isolates are restored by
        :func:`~networkx_temporal.transform.from_events`, even if no node attributes are
        requested. Always the case if ``node_attrs`` is set. Default is ``False``.
    :note: Available both as a function and as a method from
        :class:`~networkx_temporal.classes.TemporalGraph` objects.
    """
    from ..classes import TemporalEvents

    delta = _DELTA.get(delta, delta)
    events, edge_data = [], []

    def add(event: tuple, data: Optional[dict]) -> None:
        events.append(event)
        edge_data.append(data)

    if is_static_graph(TG):
        TG = [TG]  # Allows a single graph to be passed as input.

    if delta not in (None, int, float):
        raise TypeError(f"Argument `delta` must be either `int` or `float` if provided.")

    for name, attrs in (("node_attrs", node_attrs), ("edge_attrs", edge_attrs)):
        if attrs is not None and not (
            isinstance(attrs, (str, bool))
            or (_is_iterable(attrs) and not isinstance(attrs, Mapping))
        ):
            raise TypeError(f"Argument `{name}` must be a string, list of strings, or boolean.")

    node_attrs = None if node_attrs is False else node_attrs
    if node_attrs is not None and not isinstance(node_attrs, (str, bool)):
        node_attrs = list(node_attrs)

    edge_attrs = None if edge_attrs is False else edge_attrs
    if edge_attrs is not None and not isinstance(edge_attrs, (str, bool)):
        edge_attrs = list(edge_attrs)

    # Filtered (frozen) multigraphs produce inconsistent results. [networkx/networkx#7724]
    if any(G.is_multigraph() and nx.is_frozen(G) for G in TG):
        raise ValueError(
            "Frozen multigraphs are not supported; consider calling the `copy` method beforehand."
        )

    # 3-tuples of format: (u, v, t).
    if not delta:
        for t, G in enumerate(TG):
            for u, v, data in G.edges(data=True):
                add((u, v, t), data)

    # 4-tuples of format: (u, v, t, int_edge_addition_or_deletion).
    if delta == int:
        for u, v, data in TG[0].edges(data=True):
            add((u, v, 0, 1), data)
        for t in range(1, len(TG)):
            for u, v, data in _extra_edges(TG[t], TG[t-1]):
                add((u, v, t, 1), data)
            # Deleted edges, without attributes.
            for u, v, _ in _extra_edges(TG[t-1], TG[t]):
                add((u, v, t, -1), None)

    # 4-tuples of format: (u, v, t, float_edge_duration).
    if delta == float:
        for i in range(len(TG)):
            for k, (u, v, data) in _numbered_edges(TG[i]):
                if i == 0 or TG[i-1].number_of_edges(u, v) <= k:
                    j = i + 1
                    while j < len(TG) and TG[j].number_of_edges(u, v) > k:
                        j += 1
                    add((u, v, i, float(j - i - 1)), data)

    # Node attributes once per snapshot and node, isolates included.
    node_attr_view = None
    if node_attrs is not None or isolates:
        index = {}
        node_attr_view = {
            t: _node_columns(G, [] if node_attrs is None else node_attrs, index)
            for t, G in enumerate(TG)
        }
        node_attr_view["_name"] = list(index)

    if node_attr_view is None and edge_attrs is None:
        return events

    return TemporalEvents(
        events, node_attr_view, _columns(edge_data, edge_attrs) if edge_attrs is not None else None)


def _node_columns(G: StaticGraph, attrs: Union[str, list, bool], index: dict) -> dict:
    """ Returns node attributes ``attrs`` of ``G`` in columns. Nodes are returned as ``'_index'``,
    their positions in ``index``, where new nodes are added.
    """
    ids = [index.setdefault(n, len(index)) for n in G]
    return {**_columns([d for _, d in G.nodes(data=True)], attrs), "_index": ids}


def _columns(data: list, attrs: Union[str, list, bool]) -> dict:
    """ Returns attributes ``attrs`` of the dictionaries in ``data`` in columns, with ``None`` for
    those missing, or for entries that are ``None``. All attributes if ``attrs`` is ``True``.
    """
    if attrs is True:
        attrs = dict.fromkeys(k for d in data if d for k in d)
    elif isinstance(attrs, str):
        attrs = [attrs]
    return {k: [None if d is None else d.get(k) for d in data] for k in attrs}


def _node_rows(node_attrs: Mapping, nodes: Optional[list]) -> Mapping:
    """ Returns node attributes ``{node: attrs}`` from columns, where ``'_index'`` has positions
    in ``nodes``, without ``None`` values (nodes that lack an attribute), or as given if not in
    columns.
    """
    if "_index" not in node_attrs:
        return node_attrs
    if nodes is None:
        raise TypeError("Node attributes with `'_index'` require the nodes as `'_name'`.")
    names = [k for k in node_attrs if k != "_index"]
    return {
        nodes[j]: {k: node_attrs[k][i] for k in names if node_attrs[k][i] is not None}
        for i, j in enumerate(node_attrs["_index"])
    }


def _edge_data(edge_attrs: Optional[Union[Mapping, list]], n: int) -> Iterable[dict]:
    """ Returns edge attributes of the ``n`` events as dictionaries, from columns, or from a list
    with mappings as given or single values under the name ``edge_attr``; empty if unset.
    """
    if edge_attrs is None:
        return repeat({})
    if isinstance(edge_attrs, Mapping):  # In columns, without ``None`` values.
        if any(len(v) != n for v in edge_attrs.values()):
            raise ValueError("Argument `edge_attrs` must have one value per event.")
        return ({k: v[i] for k, v in edge_attrs.items() if v[i] is not None} for i in range(n))
    edge_attrs = list(edge_attrs)
    if len(edge_attrs) != n:
        raise ValueError("Argument `edge_attrs` must have one element per event.")
    return (dict(a) if isinstance(a, Mapping) else {"edge_attr": a} for a in edge_attrs)


def _numbered_edges(G: StaticGraph) -> Iterable[tuple]:
    """ Yields ``(k, (u, v, data))`` for each edge, where ``k`` counts previous edges between
    the same nodes (always zero in simple graphs).
    """
    count = {}
    for u, v, data in G.edges(data=True):
        pair = (u, v) if G.is_directed() else frozenset((u, v))
        k = count[pair] = count.get(pair, -1) + 1
        yield k, (u, v, data)


def _extra_edges(G: StaticGraph, H: StaticGraph) -> Iterable[tuple]:
    """ Yields edges ``(u, v, data)`` of ``G`` beyond the number of edges between the same
    nodes in ``H``: in simple graphs, the edges of ``G`` that are not in ``H``.
    """
    for k, (u, v, data) in _numbered_edges(G):
        if k >= H.number_of_edges(u, v):
            yield u, v, data
