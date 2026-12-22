from typing import Callable, Optional, Union

import networkx as nx

from .cugraph import _cugraph_layout, _cugraph_layouts
from .datashader import _datashader_layout, _datashader_layouts
from .unrolled import unrolled_layout
from ...typing import Literal, StaticGraph, TemporalGraph
from ...utils import is_static_graph

_BACKEND = Literal["networkx", "datashader", "cugraph"]
_BACKENDS = list(_BACKEND.__args__)

_LAYOUTS = {
    "unrolled_layout": unrolled_layout,
}
_NX_LAYOUTS = [f for f in dir(nx) if f.endswith("_layout")]


def layout(
    TG: Union[TemporalGraph, StaticGraph],
    layout: Union[str, Callable] = "random",
    *args,
    backend: Optional[_BACKEND] = "networkx",
    **kwargs
) -> dict:
    """ Compute temporal node positions with algorithm.

    Layouts with the same name are available from different backends (e.g., ``'forceatlas2'``),
    with NetworkX's returned by default. A ``'cugraph_'`` or ``'datashader_'`` prefix selects
    the backend from the layout name, e.g., ``'datashader_forceatlas2'``.

    :param object TG: A :class:`~networkx_temporal.classes.TemporalGraph` or static NetworkX graph
        object.
    :param layout: A callable or string to compute node positions with. Accepts
        `NetworkX <https://networkx.org/documentation/stable/reference/drawing.html#module-networkx.drawing.layout>`__
        layouts, or those available from the selected ``backend``. Default is ``'random'``.
    :param str backend: Implementation of the layout algorithm. Available options:

        - ``'networkx'``: uses `NetworkX <https://networkx.org/>`__ layout functions (default).
        - ``'cugraph'``: uses `cuGraph <https://docs.rapids.ai/api/cugraph/stable/>`__ on GPU
          (NVIDIA only), with function names from ``cugraph.layout`` as is, e.g.,
          ``'force_atlas2'``.
        - ``'datashader'``: uses `Datashader <https://datashader.org/api.html#layout>`__
          layouts, e.g., ``'forceatlas2'``, ``'circular'``, and ``'random'``.

        Ignored if ``layout`` is a callable or has a backend prefix.

    :param args: Positional arguments to pass to the layout function.
    :param kwargs: Keyword arguments to pass to the layout function.
    """
    layout_func = _layout_func(layout, backend)

    if is_static_graph(TG):
        return layout_func(TG, **kwargs)

    return [layout_func(G, *args, **kwargs) for G in TG]


def _layout_func(layout, backend: Optional[_BACKEND] = None):
    """ Returns a layout function from a string or callable.
    """
    if callable(layout):
        return layout

    backend = "networkx" if backend is None else backend

    if backend not in _BACKENDS:
        raise ValueError(f"Unknown backend, must be one of: {_BACKENDS}.")

    if isinstance(layout, str):
        for prefix in ("cugraph", "datashader"):
            if layout.startswith(f"{prefix}_"):
                backend, layout = prefix, layout[len(prefix) + 1:]

        if backend == "cugraph":
            if layout not in _cugraph_layouts():
                raise ValueError(
                    f"Layout '{layout}' is not available with `backend='cugraph'`, "
                    f"must be one of: {sorted(_cugraph_layouts())}."
                )
            return _cugraph_layout(layout)

        layout = f"{(layout or 'random').replace('_layout', '')}_layout"

        if backend == "datashader":
            if layout not in _datashader_layouts():
                raise ValueError(
                    f"Layout '{layout}' is not available with `backend='datashader'`, "
                    f"must be one of: {sorted(_datashader_layouts())}."
                )
            return _datashader_layout(layout)

        if layout in _LAYOUTS:
            return _LAYOUTS[layout]

        if layout in _NX_LAYOUTS:
            return getattr(nx, layout)

    raise ValueError(
        f"Argument `layout` must be a callable or one of: {sorted({*_NX_LAYOUTS, *_LAYOUTS})}."
    )
