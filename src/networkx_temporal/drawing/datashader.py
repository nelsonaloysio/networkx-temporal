from collections.abc import Mapping
from inspect import signature
from numbers import Integral, Real
from typing import Callable, List, Optional, Union

import networkx as nx
import numpy as np
import pandas as pd

from .layout import _layout_func
from .networkx import (
    _check_opts, _get_axes, _get_edge_labels, _get_node_labels, _get_opts, _get_title
)
from ..typing import Figure, StaticGraph, TemporalGraph
from ..utils import is_static_graph, is_temporal_graph, _is_int, _is_sequence

NODE_OPTS = {
    "node_color": "tab:red",
    "node_size": 16,
    "node_shape": "circle",
    "alpha": 1.0,
    "min_alpha": 1.0,
    "how": "eq_hist",
    "cmap": None,
}

EDGE_OPTS = {
    "edge_color": "black",
    "width": 0.5,
    "weight": None,
    "alpha": 1.0,
    "min_alpha": 0.15,
    "how": "eq_hist",
    "cmap": None,
}

BUNDLE_OPTS = {
    "initial_bandwidth": 0.05,
    "decay": 0.7,
    "iterations": 4,
    "batch_size": 20000,
    "tension": 0.3,
    "accuracy": 500,
    "advect_iterations": 50,
    "min_segment_length": 0.008,
    "max_segment_length": 0.016,
    "use_dask": False,
}

NODE_LABEL_OPTS = {
    "font_color": "black",
}

EDGE_LABEL_OPTS = {
    "font_color": "black",
}

CANVAS_OPTS = ("plot_width", "plot_height", "x_range", "y_range", "padding", "dpi", "interpolation")


def draw_datashader(
    TG: Union[TemporalGraph, StaticGraph, List[StaticGraph]],
    pos: Optional[Union[list, dict]] = None,
    layout: Optional[Union[str, Callable]] = None,
    method: str = 'connect',
    nrows: Optional[int] = None,
    ncols: Optional[int] = None,
    fig: Optional[Figure] = None,
    ax: Optional[Union[int, object]] = None,
    figsize: tuple = (3, 3),
    constrained_layout: bool = True,
    border: bool = False,
    title: Optional[Union[str, list, bool]] = None,
    suptitle: Optional[Union[str, bool]] = None,
    nodes: Optional[bool] = True,
    edges: Optional[bool] = True,
    labels: Optional[Union[str, dict, bool]] = False,
    edge_labels: Optional[Union[str, dict, bool]] = False,
    node_opts: Optional[dict] = None,
    edge_opts: Optional[dict] = None,
    node_label_opts: Optional[dict] = None,
    edge_label_opts: Optional[dict] = None,
    layout_opts: Optional[dict] = None,
    bundle_opts: Optional[dict] = None,
    **opts
) -> Figure:
    """ Plot temporal graph snapshots with Datashader.
    Returns a `Matplotlib Figure <https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html>`__
    with subplots.

    Nodes and edges are rasterized with `Datashader <https://datashader.org>`__.
    Edge bundling (``method='bundle'``) additionally requires
    `dask <https://dask.org/>`__ and `scikit-image <https://scikit-image.org/>`__.
    Arguments and behavior match those of :func:`~networkx_temporal.drawing.draw_networkx`.

    Because rendering cost depends on the number of pixels rather than the number of elements, this
    function is suited to plotting large graphs with many thousands or millions of nodes and edges.
    Overlapping edges accumulate, so dense regions are drawn darker than sparse ones.

    This function accepts global or specific options for nodes, edges, labels, and layout
    algorithms. Arguments prefixed with ``temporal_`` expect a dictionary of dictionaries (indexed
    by snapshot index) to be applied per snapshot, overriding static options. Element-specific
    options (e.g., ``node_opts``) override global ``opts`` and allow greater control over the
    drawing process.

    Requires additional libraries to be installed, available from the ``draw`` extra:

    .. code-block:: bash

        pip install 'networkx-temporal[draw]'

    .. rubric:: Example

    Load an :func:`~networkx_temporal.generators.example_sbm_graph`
    and plot its snapshots using NetworkX's
    `ForceAtlas2
    <https://networkx.org/documentation/stable/reference/generated/networkx.drawing.layout.forceatlas2_layout.html>`__
    algorithm to compute node positions, with nodes colored by their ``community`` attribute
    included in the graph:

    .. code-block:: python

        >>> import networkx_temporal as tx
        >>>
        >>> TG = tx.example_sbm_graph()
        >>>
        >>> fig = tx.draw_datashader(TG,
        ...                          layout="forceatlas2",
        ...                          node_color="community",
        ...                          figsize=(9, 3),
        ...                          border=True,
        ...                          suptitle=True)
        >>>
        >>> # Save figure to file.
        >>> # fig.savefig("figure.png")

    .. image:: ../../assets/figure/drawing/draw_datashader.png
       :align: center

    |

    .. important::

        Datashader aggregates elements into pixels: arrows of directed graphs are not drawn and
        color values are blended where elements overlap. Node and edge colors are rendered as
        categories, and more distinct colors require more memory to plot each graph snapshot.

    .. seealso::

        - The `Datashader networks guide <https://datashader.org/user_guide/Networks.html>`__
          for more details on edge rendering and bundling.
        - The `graph-tool drawing <https://graph-tool.skewed.de/static/docs/stable/demos/drawing/drawing.html>`__
          page for a (nice and fast) alternative using `cairo <https://www.cairographics.org/>`__
          as backend.
        - The :func:`~networkx_temporal.drawing.draw_networkx` function for plotting small
          graphs with full control over elements.

    :param object TG: A :class:`~networkx_temporal.classes.TemporalGraph` or static NetworkX graph
        object.
    :param pos: Dictionary or list of dictionaries with nodes as keys and positions as values,
        e.g., ``{'node': (0.19813, 0.74631), ...}``.
    :param layout: A callable or string to be passed to :func:`~networkx_temporal.drawing.layout`
        to compute node positions. Accepts
        `NetworkX <https://networkx.org/documentation/stable/reference/drawing.html#module-networkx.drawing.layout>`__
        and `Datashader <https://datashader.org/user_guide/Networks.html#graph-node-layout>`__
        layouts. Mutually exclusive with ``pos``. Defaults to ``'random'`` if ``pos`` is unset.
    :param method: Edge rendering method. Default is ``'connect'``.

        - If ``'connect'``, draw edges as straight lines.

        - If ``'bundle'``, draw edges with `hammer edge bundling
          <https://datashader.org/user_guide/Networks.html#edge-bundling>`__.

    :param nrows: Number of rows in the figure. Optional.
    :param ncols: Number of columns in the figure. Optional.
    :param fig: Matplotlib figure object. Optional.
    :param ax: Matplotlib axes object, list of axes objects, or index of the first axes in ``fig``
        to draw on. Optional.
    :param figsize: Tuple with the dimensions of the figure. Default is ``(3, 3)``.
    :param constrained_layout: Use a `constrained layout
        <https://matplotlib.org/stable/users/explain/axes/constrainedlayout_guide.html>`__.
        Default is ``True``.
    :param border: Draw border around subplots. Default is ``False``.
    :param title: Subplot titles. Default is ``None``.

        - If ``None``, show the snapshot index as title.

        - If ``True``, show the snapshot index label (if any) or graph ``name`` as title.

        - If ``False``, does not show titles.

        - If a ``list``, passed values are used as titles.

        - If a ``str``, passed value is used as title.

    :param suptitle: Centered figure's `super title
        <https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.suptitle.html>`__.
        Default is ``None``.

        - If ``True``, use the graph's :attr:`~networkx_temporal.classes.TemporalGraph.name`
          property or its string representation.

        - If ``False`` or ``None``, does not show a super title.

        - If a ``str``, use it as the super title.

    :param nodes: Whether to draw nodes. Default is ``True``.
    :param edges: Whether to draw edges. Default is ``True``.
    :param labels: A string, dictionary, or boolean to control node labels, drawn with
        `NetworkX <https://networkx.org/documentation/stable/reference/generated/networkx.drawing.nx_pylab.draw_networkx_labels.html>`__.
        Default is ``False``.

        - If a ``str``, use it as the attribute name to show as labels.

        - If a ``dict``, keys are node indices and values are labels.

        - If a ``bool``, whether to show labels or not.
    :param edge_labels: A string, dictionary, or boolean to control edge labels, drawn with
        `NetworkX <https://networkx.org/documentation/stable/reference/generated/networkx.drawing.nx_pylab.draw_networkx_edge_labels.html>`__.
        Default is ``False``.

        - If a ``str``, use it as the attribute name to show as labels.

        - If a ``dict``, keys are edge indices and values are labels.

        - If a ``bool``, whether to show labels or not.

    :param node_opts: Dictionary with node options. Accepted keys:

        - ``node_color``: a color, a list or dictionary of values per node, or a node attribute
          name. Values that are not colors are mapped to ``cmap``, consistently across
          snapshots, and missing values are drawn in light gray. A string is read as an
          attribute name if any node has it, and as a color otherwise. Default is ``'tab:red'``.

        - ``node_size``: marker area in points², as in NetworkX. Default is ``16``.

        - ``node_shape``: ``'circle'`` (or ``'o'``) or ``'square'`` (or ``'s'``).

        - ``alpha``, ``min_alpha``: opacity range in ``[0, 1]`` for the least and most dense
          pixels. Default is ``1.0`` for both.

        - ``how``: Datashader `shading
          <https://datashader.org/api.html#datashader.transfer_functions.shade>`__ method.
          Default is ``'eq_hist'``.

        - ``cmap``: Matplotlib `colormap <https://matplotlib.org/stable/gallery/color/colormap_reference.html>`__
          name or object for non-color values. Default is ``'tab10'`` or ``'tab20'`` (categorical)
          or ``'viridis'`` (floats).

    :param edge_opts: Dictionary with edge options. Accepts ``edge_color``, ``alpha``,
        ``min_alpha``, ``how``, and ``cmap`` as above, and:

        - ``width``: line width in points. Default is ``0.5``.

        - ``weight``: edge attribute to sum per pixel instead of counting edges.

    :param node_label_opts: Dictionary with options to set NetworkX's ``draw_networkx_labels``.
    :param edge_label_opts: Dictionary with options to set NetworkX's ``draw_networkx_edge_labels``.
    :param layout_opts: Dictionary with additional options for the ``layout`` algorithm.
        Optional.
    :param bundle_opts: Dictionary with additional options for Datashader's
        `hammer_bundle <https://datashader.org/api.html#datashader.bundling.hammer_bundle>`__.
        Optional.
    :param opts: Additional drawing options passed to each of the above. Overriden by
        ``node_opts``, ``edge_opts``, ``node_label_opts``, ``edge_label_opts``,
        ``layout_opts``, and ``bundle_opts`` if provided. Also accepts canvas options:

        - ``plot_width``, ``plot_height``: canvas size in pixels. Defaults to the size of each
          subplot at the figure's resolution (``dpi``).

        - ``x_range``, ``y_range``: tuples with canvas limits in layout coordinates. Defaults
          to the range of node positions (``pos``) in each snapshot.

        - ``dpi``: canvas resolution. Default is the figure's ``dpi``. Set it to the value
          later passed to ``savefig`` for a sharp output at higher resolutions.

        - ``padding``: canvas margin in pixels. Default: node radius plus two pixels.

        - ``interpolation``: Matplotlib `interpolation
          <https://matplotlib.org/stable/gallery/images_contours_and_fields/interpolation_methods.html>`__
          method for showing images.

        Raises ``TypeError`` for options not accepted by any of the above, e.g., misspelled
        argument names.
    """
    try:
        import datashader as ds
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError(
            "The `datashader` package is required for `draw_datashader`. "
            "Optionally install the package with the 'draw' extra to use the drawing module: "
            "`pip install 'networkx-temporal[draw]'`."
        ) from e

    if method not in ("connect", "bundle"):
        raise ValueError("Argument `method` must be either 'connect' or 'bundle'.")
    if nodes is not None and not isinstance(nodes, bool):
        raise TypeError("Argument `nodes` must be a boolean.")
    if edges is not None and not isinstance(edges, bool):
        raise TypeError("Argument `edges` must be a boolean.")
    if labels is not None and not isinstance(labels, (str, Mapping, bool)):
        raise TypeError("Argument `labels` must be a string, dictionary, or boolean.")
    if edge_labels is not None and not isinstance(edge_labels, (str, Mapping, bool)):
        raise TypeError("Argument `edge_labels` must be a string, dictionary, or boolean.")
    for name, value in (("nrows", nrows), ("ncols", ncols)):
        if value is not None and not _is_int(value):
            raise TypeError(f"Argument `{name}` must be a positive integer.")
        if value is not None and value < 1:
            raise ValueError(f"Argument `{name}` must be a positive integer.")
    if suptitle is not None and not isinstance(suptitle, (str, bool)):
        raise TypeError("Argument `suptitle` must be a string or a boolean.")

    if pos is None:
        layout = _layout_func(layout or "random")
    else:
        if layout is not None:
            raise ValueError("Arguments `pos` and `layout` are mutually exclusive.")
        if not (_is_sequence(pos) or isinstance(pos, Mapping)):
            raise TypeError("Argument `pos` must be a dictionary or a list of dictionaries.")

    # Reject options not accepted by any downstream function, e.g., misspelled arguments.
    _check_opts(
        opts, layout, nx.draw_networkx_labels, nx.draw_networkx_edge_labels,
        extra=(*NODE_OPTS, *EDGE_OPTS, *BUNDLE_OPTS, *CANVAS_OPTS, "with_labels"),
        candidates=signature(draw_datashader).parameters,
    )
    _check_opts(node_opts, extra=tuple(NODE_OPTS), name="node_opts")
    _check_opts(edge_opts, extra=tuple(EDGE_OPTS), name="edge_opts")
    _check_opts(bundle_opts, extra=tuple(BUNDLE_OPTS), name="bundle_opts")
    _check_opts(node_label_opts, nx.draw_networkx_labels, name="node_label_opts")
    _check_opts(edge_label_opts, nx.draw_networkx_edge_labels, name="edge_label_opts")
    if pos is not None and layout_opts:
        raise ValueError("Argument `layout_opts` has no effect when `pos` is given.")
    _check_opts(layout_opts, layout, name="layout_opts", exclude=("G",))

    # Keep the graph name and snapshot labels before wrapping static graphs in a list.
    graph = TG if is_static_graph(TG) or is_temporal_graph(TG) else None
    index = TG.index if is_temporal_graph(TG) else None

    # Allow a single graph to be passed as input.
    if is_static_graph(TG):
        TG = [TG]

    T = len(TG)

    # Create figure and axes if not provided, as a flat list of axes.
    fig, axes, created = _get_axes(T, fig, ax, nrows, ncols, figsize, constrained_layout)

    # Compute positions and per-element values for all snapshots first,
    # so that non-color values map to the same colors in every snapshot.
    snapshots = []
    for t in range(T):
        G, ax_ = TG[t], axes[t]

        # Get node positions, from dictionary or list, or compute them.
        if pos is not None:
            pos_ = pos if isinstance(pos, Mapping) else pos[t]
        else:
            opts_ = _get_opts(opts, layout_opts, t=t, sig=layout)
            pos_ = layout(G, **opts_)

        # Element-specific drawing: nodes, edges.
        nopts = _get_opts(NODE_OPTS, opts, node_opts, t=t)
        eopts = _get_opts(EDGE_OPTS, opts, edge_opts, t=t)

        ncolor = _get_values(G, nopts.get("node_color"), "nodes") if nodes is not False else None
        ecolor = _get_values(G, eopts.get("edge_color"), "edges") if edges is not False else None

        snapshots.append({
            "pos": pos_,
            "nopts": nopts,
            "eopts": eopts,
            "ncolor": ncolor,
            "ecolor": ecolor,
        })

        # Set graph borders and titles before rendering, as they affect subplot sizes.
        ax_.set_xticks([])
        ax_.set_yticks([])
        if border is True:
            ax_.set_axis_on()
        else:
            ax_.set_axis_off()
        ax_.set_title(_get_title(TG, title, t, index))

    if suptitle:
        if suptitle is True:
            suptitle = (
                graph.name or str(graph).replace("t=", "$t$=")
            ) if graph is not None else TG[0].name
        if suptitle:
            fig.suptitle(suptitle)

    # Settle subplot sizes, so that each canvas matches its subplot in pixels.
    engine = fig.get_layout_engine()
    if engine is not None:
        engine.execute(fig)

    node_colors = _get_color_map(
        [s["ncolor"] for s in snapshots if s["ncolor"] is not None],
        cmap=next((s["nopts"].get("cmap") for s in snapshots), None))

    edge_colors = _get_color_map(
        [s["ecolor"] for s in snapshots if s["ecolor"] is not None],
        cmap=next((s["eopts"].get("cmap") for s in snapshots), None))

    for t, s in enumerate(snapshots):
        G, ax_, pos_ = TG[t], axes[t], s["pos"]
        copts = _get_opts(opts, t=t)

        # Canvas size in pixels, matching the subplot size at `dpi` by default.
        dpi = copts.get("dpi") or fig.dpi
        bbox = ax_.get_position()
        w_in, h_in = fig.get_size_inches()
        width = int(copts.get("plot_width") or max(1, round(bbox.width * w_in * dpi)))
        height = int(copts.get("plot_height") or max(1, round(bbox.height * h_in * dpi)))
        px_per_pt = dpi / 72

        # Node marker area (points²) to spread radius (pixels).
        node_d = np.sqrt(max(0, s["nopts"].get("node_size") or 0)) * px_per_pt
        node_px = max(0, int(round((node_d - 1) / 2)))
        padding = copts.get("padding", node_px + 2)

        x_range, y_range = _get_ranges(
            pos_, width, height, padding, copts.get("x_range"), copts.get("y_range"))

        images = []
        if x_range is not None and G.order() > 0:
            canvas = ds.Canvas(
                plot_width=width, plot_height=height, x_range=x_range, y_range=y_range
            )
            node_list = list(G.nodes())
            node_index = {n: i for i, n in enumerate(node_list)}
            xy = np.array([tuple(pos_[n])[:2] for n in node_list], dtype=float).reshape(-1, 2)
            ndf = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1]})

            if edges is not False and G.size() > 0:
                bopts_ = {k: v for k, v in _get_opts(BUNDLE_OPTS, opts, bundle_opts, t=t).items()
                         if k in BUNDLE_OPTS}
                images.append(
                    _shade_edges(
                        ds, G, canvas, ndf, node_index, method,
                        colors=[edge_colors[v] for v in s["ecolor"]],
                        opts=s["eopts"],
                        bundle_opts=bopts_,
                        px_per_pt=px_per_pt,
                    )
                )

            if nodes is not False:
                images.append(
                    _shade_nodes(
                        ds, G, canvas, ndf,
                        colors=[node_colors[v] for v in s["ncolor"]],
                        opts=s["nopts"],
                        px=node_px,
                    )
                )

        if images:
            import datashader.transfer_functions as tf
            img = tf.stack(*images, how="over") if len(images) > 1 else images[0]
            ax_.imshow(
                img.to_pil(),
                extent=(*x_range, *y_range),
                aspect="auto",
                interpolation=copts.get("interpolation"),
            )

        # Draw labels with NetworkX on top of the image.
        if labels is not False and opts.get("with_labels", True) and G.order() > 0:
            nlabels_ = _get_node_labels(G, labels)
            nlopts_ = _get_opts(
                NODE_LABEL_OPTS, opts, node_label_opts, t=t, sig=nx.draw_networkx_labels)
            nx.draw_networkx_labels(G, pos=pos_, ax=ax_, **nlopts_, **nlabels_)

        if edge_labels is not False and G.size() > 0:
            elabels_ = _get_edge_labels(G, edge_labels)
            elopts_ = _get_opts(
                EDGE_LABEL_OPTS, opts, edge_label_opts, t=t, sig=nx.draw_networkx_edge_labels)
            nx.draw_networkx_edge_labels(G, pos=pos_, ax=ax_, **elopts_, **elabels_)

        # Restore limits and ticks, which NetworkX may change when drawing labels.
        if x_range is not None:
            ax_.set_xlim(*x_range)
            ax_.set_ylim(*y_range)
        ax_.set_xticks([])
        ax_.set_yticks([])

    if created:
        plt.close(fig)

    return fig


def _get_alpha(opts: dict) -> dict:
    """ Helper function to convert opacity in ``[0, 1]`` to Datashader's ``[0, 255]``.
    """
    def _convert(a, default):
        if a is None:
            return default
        return int(round(a * 255)) if a <= 1 else int(a)

    alpha = _convert(opts.get("alpha"), 255)
    min_alpha = min(alpha, _convert(opts.get("min_alpha"), 40))
    return {"alpha": alpha, "min_alpha": min_alpha}


def _get_color_map(values: List[list], cmap=None) -> dict:
    """ Helper function to map values to hexadecimal colors, consistently across snapshots.

    :param values: List of lists with values per snapshot.
    :param cmap: Matplotlib colormap name or object for non-color values. Optional.
    """
    import matplotlib as mpl
    from matplotlib.colors import is_color_like, to_hex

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


def _get_ranges(pos: dict, width: int, height: int, padding: float,
                x_range: Optional[tuple] = None, y_range: Optional[tuple] = None):
    """ Helper function to compute canvas limits with a margin in pixels.

    Considers all positions in ``pos``, so that a fixed layout yields the
    same limits for every snapshot.
    """
    if x_range is not None and y_range is not None:
        return tuple(x_range), tuple(y_range)
    if not pos:
        return None, None

    xy = np.array([tuple(p)[:2] for p in pos.values()], dtype=float)

    def _range(lo, hi, size):
        if hi <= lo:
            lo, hi = lo - 0.5, hi + 0.5
        pad = (hi - lo) * padding / max(1, size - 2 * padding)
        return (lo - pad, hi + pad)

    x_range = tuple(x_range) if x_range is not None else _range(
        xy[:, 0].min(), xy[:, 0].max(), width)
    y_range = tuple(y_range) if y_range is not None else _range(
        xy[:, 1].min(), xy[:, 1].max(), height)

    return x_range, y_range


def _get_values(G, color, kind: str = "nodes") -> list:
    """ Helper function to get one color value per node or edge.

    :param object G: Static NetworkX graph object.
    :param color: A color, list, dictionary, or attribute name.
    :param kind: Either ``'nodes'`` or ``'edges'``.
    """
    from matplotlib.colors import is_color_like

    elements = list(G.nodes()) if kind == "nodes" else (
        list(G.edges(keys=True)) if G.is_multigraph() else list(G.edges()))
    n = len(elements)

    if color is None:
        color = NODE_OPTS["node_color"] if kind == "nodes" else EDGE_OPTS["edge_color"]

    # Attribute name (preferred over color names, e.g., 'w' or 'k', if found in the graph).
    if isinstance(color, str):
        data = G.nodes(data=True) if kind == "nodes" else G.edges(data=True)
        if not is_color_like(color) or any(color in x[-1] for x in data):
            data = G.nodes(data=color) if kind == "nodes" else G.edges(data=color)
            return [x[-1] for x in data]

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


def _shade_nodes(ds, G, canvas, ndf, colors: list, opts: dict, px: int):
    """ Helper function to rasterize nodes. Returns a Datashader image.
    """
    import datashader.transfer_functions as tf

    ndf = ndf.assign(c=pd.Categorical(colors, categories=sorted(set(colors))))
    agg = canvas.points(ndf, "x", "y", agg=ds.count_cat("c"))

    img = tf.shade(
        agg,
        color_key={c: c for c in ndf.c.cat.categories},
        how=opts.get("how", "eq_hist"),
        **_get_alpha(opts),
    )
    shape = {"o": "circle", "s": "square"}.get(opts.get("node_shape"), opts.get("node_shape"))
    return tf.spread(img, px=px, shape=shape or "circle") if px > 0 else img


def _shade_edges(ds, G, canvas, ndf, node_index: dict, method: str,
                 colors: list, opts: dict, bundle_opts: dict, px_per_pt: float):
    """ Helper function to rasterize edges. Returns a Datashader image.
    """
    import datashader.transfer_functions as tf
    from datashader.bundling import connect_edges

    weight = opts.get("weight")
    edge_list = list(G.edges(data=weight, default=1)) if weight else list(G.edges())

    edf = pd.DataFrame({
        "source": [node_index[e[0]] for e in edge_list],
        "target": [node_index[e[1]] for e in edge_list],
        "weight": np.array([e[2] for e in edge_list] if weight else np.ones(len(edge_list)),
                           dtype=float),
        "edge_id": np.arange(len(edge_list)),
    })

    if method == "bundle":
        try:
            from datashader.bundling import hammer_bundle
            segments = hammer_bundle(
                ndf, edf, weight="weight", include_edge_id=True, **bundle_opts)
        except ImportError as e:
            raise ImportError(
                "The `dask` and `scikit-image` packages are required for edge bundling. "
                "Optionally install the package with the 'draw' extra to use the drawing module: "
                "`pip install 'networkx-temporal[draw]'`."
            ) from e
    else:
        segments = connect_edges(ndf, edf, weight="weight", include_edge_id=True)

    # Map edge identifiers to color categories (separator rows remain NaN).
    categories = sorted(set(colors))
    codes = np.array([categories.index(c) for c in colors], dtype=int)
    edge_id = segments["edge_id"].to_numpy()
    valid = ~np.isnan(edge_id)
    seg_codes = np.full(len(segments), -1, dtype=int)
    seg_codes[valid] = codes[edge_id[valid].astype(int)]
    segments = segments.assign(c=pd.Categorical.from_codes(seg_codes, categories=categories))

    reduction = ds.sum("weight") if weight else ds.count()
    width = (opts.get("width") or 0) * px_per_pt
    agg = canvas.line(
        segments, "x", "y",
        agg=ds.by("c", reduction),
        line_width=width if width > 1 else 0,
    )

    return tf.shade(
        agg,
        color_key={c: c for c in categories},
        how=opts.get("how", "eq_hist"),
        **_get_alpha(opts),
    )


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