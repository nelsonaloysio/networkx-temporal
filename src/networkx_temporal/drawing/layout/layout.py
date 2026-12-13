from typing import Callable, Union

import networkx as nx

from .datashader import _datashader_layout, _datashader_layouts
from .unrolled import unrolled_layout
from ...typing import StaticGraph, TemporalGraph
from ...utils import is_static_graph

_LAYOUTS = {
    "unrolled_layout": unrolled_layout,
}
_NX_LAYOUTS = [f for f in dir(nx) if f.endswith("_layout")]


def layout(
    TG: Union[TemporalGraph, StaticGraph],
    layout: Union[str, Callable] = "random",
    *args,
    **kwargs
) -> dict:
    """ Compute temporal node positions with algorithm.

    Layout algorithms from `Datashader <https://datashader.org>`__
    are available if installed with the ``datashader_`` prefix, e.g., ``'datashader_forceatlas2'``.
    Layouts with the same name return NetworkX's (e.g., ``forcetlas2``).

    :param object TG: A :class:`~networkx_temporal.classes.TemporalGraph` or static NetworkX graph
        object.
    :param layout: A callable or string to compute node positions with. Accepts
        `NetworkX <https://networkx.org/documentation/stable/reference/drawing.html#module-networkx.drawing.layout>`__
        and `Datashader <https://datashader.org/api.html#layout>`__ layouts.
        Default is ``'random'``.
    :param args: Positional arguments to pass to the layout function.
    :param kwargs: Keyword arguments to pass to the layout function.
    """
    layout_func = _layout_func(layout)

    if is_static_graph(TG):
        return layout_func(TG, **kwargs)

    return [layout_func(G, *args, **kwargs) for G in TG]


def _layout_func(layout):
    """ Returns a layout function from a string or callable.
    """
    if callable(layout):
        return layout

    if isinstance(layout, str):
        layout = f"{(layout or 'random').replace('_layout', '')}_layout"

        if layout in _LAYOUTS:
            return _LAYOUTS[layout]
        if layout in _NX_LAYOUTS:
            return getattr(nx, layout)
        if layout.startswith("datashader_"):
            return _datashader_layout(layout[len("datashader_"):])

    raise ValueError(
        f"Argument `layout` must be a callable or one of: "
        f"{sorted(_LAYOUTS + _NX_LAYOUTS + _datashader_layouts())}."
    )
