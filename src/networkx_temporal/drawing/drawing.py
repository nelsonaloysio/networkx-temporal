from typing import Optional, Union

from .draw.datashader import draw_datashader
from .draw.networkx import draw_networkx

from ..typing import Figure, Literal, StaticGraph, TemporalGraph

_BACKEND = Literal["networkx", "datashader"]
_BACKENDS = list(_BACKEND.__args__)


def draw(
    graph: Union[TemporalGraph, StaticGraph],
    backend: Optional[_BACKEND] = "networkx",
    *args,
    **kwargs
) -> Figure:
    """ Plot temporal graph using the specified renderer. By default,
    :func:`~networkx_temporal.drawing.draw_networkx` is used.

    :param object graph: A :class:`~networkx_temporal.classes.TemporalGraph`
        or static NetworkX graph object.
    :param str backend: Renderer to use. Available options:

        - ``'networkx'``: uses
          `NetworkX <https://networkx.org/documentation/stable/reference/generated/networkx.drawing.nx_pylab.draw_networkx.html>`_
          internal functions with `Matplotlib <https://matplotlib.org/>`__.
        - ``'datashader'``: uses `Datashader <https://datashader.org/>`__,
          plus `dask <https://dask.org/>`_ and `scikit-image <https://scikit-image.org/>`_.

    :param kwargs: Keyword arguments to pass to the renderer function.
    """
    backend = "networkx" if backend is None else backend

    if backend == "networkx":
        return draw_networkx(graph, *args, **kwargs)
    if backend == "datashader":
        return draw_datashader(graph, *args, **kwargs)

    raise ValueError(f"Unknown backend, must be one of: {_BACKENDS}.")
