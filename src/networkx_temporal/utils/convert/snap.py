from numbers import Integral, Real
from typing import Optional, Union

from ..types import is_temporal_graph
from ...typing import StaticGraph, TemporalGraph

# Casts values to the SNAP attribute type.
_CAST = {"Int": int, "Flt": float, "Str": str}


def to_snap(
    graph: Union[StaticGraph, TemporalGraph],
    node_id: Optional[str] = "id",
    node_attrs: Optional[Union[bool, list]] = True,
    edge_attrs: Optional[Union[bool, list]] = True,
):
    """ Convert from NetworkX to `SNAP <https://snap.stanford.edu/>`__.

    :param object graph: A :class:`~networkx_temporal.classes.TemporalGraph` or static NetworkX
        graph object.
    :param node_id: Attribute key to use as node identifier. Optional. Default is ``'id'``.
    :param node_attrs: Boolean or list of node attributes to include in the conversion.
        Optional. Default is ``True``.
    :param edge_attrs: Boolean or list of edge attributes to include in the conversion.
        Optional. Default is ``True``.

    :rtype: snap.TGraph
    """
    import snap

    if is_temporal_graph(graph):
        return [
            to_snap(g, node_id=node_id, node_attrs=node_attrs, edge_attrs=edge_attrs)
            for g in graph
        ]

    if not isinstance(node_id, str):
        raise TypeError(f"Node identifier must be a string, received: {type(node_id)}.")
    if node_attrs is not None and not isinstance(node_attrs, (bool, list)):
        raise TypeError(f"`node_attrs` expects a boolean or list, received: {type(node_attrs)}.")
    if edge_attrs is not None and not isinstance(edge_attrs, (bool, list)):
        raise TypeError(f"`edge_attrs` expects a boolean or list, received: {type(edge_attrs)}.")
    if isinstance(node_attrs, list) and node_id in node_attrs:
        raise ValueError(f"`node_id` ('{node_id}') cannot be included within `node_attrs`.")

    directed = graph.is_directed()
    multigraph = graph.is_multigraph()

    # Create new graph object.
    if node_id or node_attrs or edge_attrs or multigraph:
        H = snap.TNEANet.New()
    elif directed:
        H = snap.TNGraph.New()
    else:
        H = snap.TUNGraph.New()

    # Obtain node mapping and add nodes to graph.
    nodes = {n: i for i, n in enumerate(graph.nodes(data=False))}
    list(map(lambda n: H.AddNode(nodes[n]), graph.nodes(data=False)))

    # Add edges to graph (and reversed edges if necessary).
    for i, e in enumerate(graph.edges(data=False)):
        H.AddEdge(nodes[e[0]], nodes[e[1]], i)

    if not directed and (multigraph or node_attrs or edge_attrs):
        for i, e in enumerate(graph.edges(data=False)):
            H.AddEdge(nodes[e[1]], nodes[e[0]], i + graph.size())

    # Add node indices.
    if node_id:
        H.AddStrAttrN(node_id)
        for n in graph.nodes():
            H.AddStrAttrDatN(nodes[n], str(n), node_id)

    # Add node attributes, except for the one used as node identifier.
    if node_attrs:
        data = [(nodes[n], d) for n, d in graph.nodes(data=True)]
        types = _attr_types((d for _, d in data), node_attrs, exclude=node_id)
        for k, t in types.items():
            getattr(H, f"Add{t}AttrN")(k)
        for i, d in data:
            for k, v in d.items():
                if k in types:
                    getattr(H, f"Add{types[k]}AttrDatN")(i, _CAST[types[k]](v), k)

    # Add edge attributes (and to reversed edges if undirected).
    if edge_attrs:
        data = [d for *_, d in graph.edges(data=True)]
        types = _attr_types(data, edge_attrs)
        for k, t in types.items():
            getattr(H, f"Add{t}AttrE")(k)
        for offset in ((0,) if directed else (0, graph.size())):
            for i, d in enumerate(data):
                for k, v in d.items():
                    if k in types:
                        getattr(H, f"Add{types[k]}AttrDatE")(i + offset, _CAST[types[k]](v), k)

    return H


def _attr_types(data, attrs: Union[bool, list], exclude: Optional[str] = None) -> dict:
    """ Returns SNAP attribute type of each attribute in ``data``, given all their values:
    ``'Int'`` if all are integers, ``'Flt'`` if all are numbers, or ``'Str'`` otherwise.
    """
    types = {}
    for d in data:
        for k, v in d.items():
            if k != exclude and (attrs is True or k in attrs):
                t = "Int" if isinstance(v, Integral) else "Flt" if isinstance(v, Real) else "Str"
                t_ = types.get(k, t)
                types[k] = t if t == t_ else "Flt" if {t, t_} == {"Int", "Flt"} else "Str"
    return types
