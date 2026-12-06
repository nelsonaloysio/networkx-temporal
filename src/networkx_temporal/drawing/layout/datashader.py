from inspect import Parameter, Signature
from functools import lru_cache
from typing import Callable, Optional

import numpy as np
import pandas as pd

from ...typing import StaticGraph


def _datashader_layouts() -> list:
    """ Returns names of available Datashader layout algorithms, prefixed with ``datashader_``.
    """
    try:
        from datashader import layout as ds_layouts
    except ImportError:
        return []

    return [f"datashader_{name}" for name in dir(ds_layouts) if name.endswith("_layout")]


@lru_cache(maxsize=None)
def _datashader_layout(name: str) -> Callable:
    """ Returns a function computing node positions with a Datashader layout algorithm.

    The returned function takes a static graph and the algorithm's parameters as keyword
    arguments, and returns a dictionary of node positions, as NetworkX layout functions do.
    Its signature lists the parameters, so options can be checked and filtered by name.

    Algorithms with an ``iterations`` parameter (e.g., ForceAtlas2) refine positions from a
    starting point, so they also accept ``pos`` with initial positions, and use the edges of
    the graph. Other algorithms (e.g., random, circular) ignore both.

    :param name: Name of a layout algorithm in ``datashader.layout``, e.g.,
        ``'forceatlas2_layout'``.
    """
    try:
        from datashader import layout as ds_layout
    except ImportError as e:
        raise ImportError(
            "The `datashader` package is required for `draw_datashader`."
            "Optionally install the package with the 'draw' extra to use the drawing module: "
            "`pip install 'networkx-temporal[draw]'`."
        ) from e

    algorithm = getattr(ds_layout, name)

    # Column names are set internally, and only 2-dimensional positions are returned.
    params = [
        p for p in algorithm.param if p not in ("name", "x", "y", "source", "target", "id", "dim")
    ]
    iterative = "iterations" in params

    def layout_func(G: StaticGraph, pos: Optional[dict] = None, **kwargs) -> dict:
        unknown = set(kwargs) - set(params)
        if unknown:
            raise TypeError(
                f"{layout_func.__name__}() got unexpected keyword arguments: {sorted(unknown)}."
            )

        nodes = list(G.nodes())

        if not nodes:
            return {}

        weight = kwargs.pop("weight", None)
        nodes_df = pd.DataFrame(index=range(len(nodes)))
        edges_df = None

        if iterative:
            # Initial positions, from `pos` if available, or random otherwise.
            xy = np.random.default_rng(kwargs.get("seed")).random((len(nodes), 2))
            for i, node in enumerate(nodes):
                if pos and node in pos:
                    xy[i] = tuple(pos[node])[:2]

            # Datashader fails without edges, as there is no attraction to compute.
            if G.size() == 0:
                return dict(zip(nodes, xy))

            index = {node: i for i, node in enumerate(nodes)}
            nodes_df = pd.DataFrame(xy, columns=["x", "y"])
            edges_df = pd.DataFrame(
                [(index[u], index[v], w) for u,v,w in G.edges(data=weight or "weight", default=1)],
                columns=["source", "target", "weight"],
            )

        positions = algorithm(
            nodes_df,
            edges_df,
            weight="weight" if weight else None,
            **kwargs
        )[["x", "y"]].to_numpy()

        return dict(zip(nodes, positions))

    # Expose the algorithm's parameters in the signature, as with NetworkX layout functions.
    P = Parameter
    layout_func.__signature__ = Signature(
        [P("G", P.POSITIONAL_OR_KEYWORD)]
        + ([P("pos", P.POSITIONAL_OR_KEYWORD, default=None)] if iterative else [])
        + [P(p, P.KEYWORD_ONLY, default=getattr(algorithm, p)) for p in params]
    )
    layout_func.__name__ = layout_func.__qualname__ = f"datashader_{name}"
    layout_func.__doc__ = algorithm.__doc__

    if not iterative:
        # Initial positions are not used, so they are not accepted.
        _func = layout_func

        def layout_func(G: StaticGraph, **kwargs) -> dict:
            return _func(G, **kwargs)

        layout_func.__signature__ = _func.__signature__
        layout_func.__name__ = layout_func.__qualname__ = _func.__name__
        layout_func.__doc__ = _func.__doc__

    return layout_func
