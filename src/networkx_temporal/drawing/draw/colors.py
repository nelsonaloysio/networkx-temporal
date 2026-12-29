from collections.abc import Mapping
from numbers import Integral, Real
from typing import List, Optional

import matplotlib as mpl
from matplotlib.colors import is_color_like, to_hex


class _Color:
    """ Wraps a single color passed as option, so it is not confused with an attribute value.
    """
    __slots__ = ("color",)

    def __init__(self, color):
        self.color = color

    def __eq__(self, other):
        return isinstance(other, _Color) and self.color == other.color

    def __hash__(self):
        return hash(("_Color", self.color))


def _map_colors(TG: list, opts: list, kind: str = "nodes") -> None:
    """ Helper function to replace attribute names and dictionaries passed as colors with one
    color per node or edge, consistently across snapshots. Modifies ``opts`` in place.

    Other values, including names not found as attributes, are left for NetworkX to handle.

    :param TG: List of static NetworkX graphs.
    :param opts: List of dictionaries with drawing options, one per snapshot.
    :param kind: Either ``'nodes'`` or ``'edges'``.
    """
    key, cmap_key, list_key = ("node_color", "cmap", "nodelist") if kind == "nodes" else (
        "edge_color", "edge_cmap", "edgelist")

    def _has_attr(name):
        return any(
            name in x[-1]
            for G in TG for x in (G.nodes(data=True) if kind == "nodes" else G.edges(data=True))
        )

    values, every = {}, []
    for t, o in enumerate(opts):
        color = o.get(key)
        if isinstance(color, Mapping) or (isinstance(color, str) and _has_attr(color)):
            elements = o.get(list_key)
            every.append(_get_color_values(TG[t], color, kind))
            values[t] = every[-1] if elements is None else _get_color_values(
                TG[t], color, kind, list(elements))

    if not values:
        return

    cmap = next(opts[t].get(cmap_key) for t in values)
    # Include all elements, so that drawing a subset does not change their colors.
    colors = _get_color_map(every + list(values.values()), cmap=cmap)

    for t, vs in values.items():
        opts[t][key] = [colors[v] for v in vs]
        opts[t].pop(cmap_key, None)


def _get_color_map(values: List[list], cmap=None) -> dict:
    """ Helper function to map values to hexadecimal colors, consistently across snapshots.

    :param values: List of lists with values per snapshot.
    :param cmap: Matplotlib colormap name or object for non-color values. Optional.
    """
    unique = []
    seen = set()
    for vs in values:
        for v in vs:
            if v not in seen:
                seen.add(v)
                unique.append(v)

    mapping = {}
    others = []
    for v in unique:
        if isinstance(v, _Color) or (isinstance(v, (str, tuple)) and is_color_like(v)):
            mapping[v] = to_hex(v.color if isinstance(v, _Color) else v, keep_alpha=False)
        elif v is None:
            mapping[v] = "#d3d3d3"
        else:
            others.append(v)

    if not others:
        return mapping

    # Continuous values (any float) are mapped to a sequential colormap.
    if all(isinstance(v, Real) for v in others)\
    and any(not isinstance(v, Integral) for v in others):
        cmap = mpl.colormaps[cmap or "viridis"] if not callable(cmap) else cmap
        vmin, vmax = min(others), max(others)
        for v in others:
            x = (v - vmin) / (vmax - vmin) if vmax > vmin else 0.5
            mapping[v] = to_hex(cmap(round(x * 63) / 63), keep_alpha=False)
        return mapping

    # Categorical values are mapped to a qualitative colormap.
    try:
        others = sorted(others)
    except TypeError:
        pass

    if cmap is None:
        cmap = "tab10" if len(others) <= 10 else "tab20"
    cmap = mpl.colormaps[cmap] if not callable(cmap) else cmap

    N = getattr(cmap, "N", 256)
    for i, v in enumerate(others):
        mapping[v] = to_hex(
            cmap(i % N if N <= 20 else i / max(1, len(others) - 1)), keep_alpha=False)

    return mapping


def _get_color_values(G, color, kind: str = "nodes", elements: Optional[list] = None) -> list:
    """ Helper function to get one color value per node or edge.

    :param object G: Static NetworkX graph object.
    :param color: A color, list, dictionary, or attribute name.
    :param kind: Either ``'nodes'`` or ``'edges'``.
    :param elements: Nodes or edges to get values for. Defaults to all in the graph.
    """
    if elements is None:
        elements = list(G.nodes()) if kind == "nodes" else (
            list(G.edges(keys=True)) if G.is_multigraph() else list(G.edges()))
    n = len(elements)

    if color is None:
        color = _NODE_OPTS["node_color"] if kind == "nodes" else _EDGE_OPTS["edge_color"]

    # Attribute name (preferred over color names, e.g., 'w' or 'k', if found in the graph).
    if isinstance(color, str):
        data = G.nodes(data=True) if kind == "nodes" else G.edges(data=True)
        if not is_color_like(color) or any(color in x[-1] for x in data):
            if kind == "nodes":
                return [G.nodes[e].get(color) for e in elements]
            data = {}
            for u, v, x in G.edges(data=color):
                data[(u, v)] = x
            if G.is_multigraph():
                data.update({(u, v, k): x for u, v, k, x in G.edges(data=color, keys=True)})
            color = data

    # Single color.
    if isinstance(color, (str, tuple)) and is_color_like(color):
        return [_Color(color)] * n

    # Dictionary keyed by node or edge.
    if isinstance(color, Mapping):
        if kind == "nodes":
            return [color.get(e) for e in elements]
        values = []
        for e in elements:
            v = color.get(e, color.get(e[:2]))
            if v is None and not G.is_directed():
                v = color.get((e[1], e[0]))
            values.append(v)
        return values

    # List with one value per element.
    values = list(color)
    if len(values) != n:
        raise ValueError(
            f"Argument `{'node' if kind == 'nodes' else 'edge'}_color` has {len(values)} "
            f"values, but graph has {n} {kind}."
        )
    return values
