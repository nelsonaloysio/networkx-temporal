from collections.abc import Mapping
from inspect import signature
from typing import Callable, List, Optional, Union
from warnings import warn

import networkx as nx

from .colors import _map_colors
from .draw import (
    _check_opts,
    _get_axes,
    _get_edge_labels,
    _get_layout_opts,
    _get_node_labels,
    _get_opts,
    _get_title,
)
from ..layout import _layout_func
from ...typing import Figure, StaticGraph, TemporalGraph
from ...utils import is_static_graph, is_temporal_graph, _is_int, _is_sequence

_NODE_OPTS = {
    "edgecolors": "black",
    "node_color": "tab:red",
    "node_size": 250,
}

_EDGE_OPTS = {
    "arrows": True,
    "edge_color": "black",
}

_NODE_LABEL_OPTS = {
    "font_color": "whitesmoke",
}

_EDGE_LABEL_OPTS = {
    "font_color": "black",
}

_DRAW_FUNCS = (
    nx.draw_networkx_nodes,
    nx.draw_networkx_edges,
    nx.draw_networkx_labels,
    nx.draw_networkx_edge_labels,
)


def draw_networkx(
    TG: Union[TemporalGraph, StaticGraph, List[StaticGraph]],
    pos: Optional[Union[list, dict]] = None,
    layout: Optional[Union[str, Callable]] = None,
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
    node_opts: Optional[Union[list, dict]] = None,
    edge_opts: Optional[Union[list, dict]] = None,
    node_label_opts: Optional[Union[list, dict]] = None,
    edge_label_opts: Optional[Union[list, dict]] = None,
    layout_opts: Optional[Union[list, dict]] = None,
    **opts
) -> Figure:
    """ Plot temporal graph snapshots with NetworkX.
    Returns a `Matplotlib Figure <https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html>`__
    with subplots.

    This function accepts global or specific options for nodes, edges, labels, and layout
    algorithms. Arguments prefixed with ``temporal_`` expect a dictionary of dictionaries (indexed
    by snapshot index) to be applied per snapshot, overriding static options. Element-specific
    options (e.g., ``node_opts``) override global ``opts`` and allow greater control over the
    drawing process.

    Requires additional libraries to be installed, available from the ``draw`` extra:

    .. code-block:: bash

        pip install 'networkx-temporal[draw]'

    Note that the
    :func:`~networkx_temporal.drawing.draw_networkx_nodes`,
    :func:`~networkx_temporal.drawing.draw_networkx_edges`,
    :func:`~networkx_temporal.drawing.draw_networkx_labels`, and
    :func:`~networkx_temporal.drawing.draw_networkx_edge_labels`
    functions allow to plot individual temporal graph elements.

    .. rubric:: Example

    Create a temporal directed graph and plot its snapshots using the `Kamada-Kawai
    <https://networkx.org/documentation/stable/reference/generated/networkx.drawing.layout.kamada_kawai_layout.html>`__
    algorithm, coloring nodes by the time (snapshot index) of their first appearance in the graph:

    .. code-block:: python

        >>> import networkx_temporal as tx
        >>> import matplotlib.pyplot as plt
        >>> import matplotlib.patches as mpatches
        >>>
        >>> colors = plt.cm.tab10.colors
        >>>
        >>> TG = tx.TemporalDiGraph()
        >>>
        >>> TG.add_edges_from([
        ...     ("a", "b", {"time": 0}),
        ...     ("c", "b", {"time": 1}),
        ...     ("d", "c", {"time": 2}),
        ...     ("d", "e", {"time": 2}),
        ...     ("a", "c", {"time": 2}),
        ...     ("f", "e", {"time": 3}),
        ...     ("f", "a", {"time": 3}),
        ...     ("f", "b", {"time": 3}),
        ...     ("c", "a", {"time": 4}),
        ...     ("f", "c", {"time": 5}),
        ...     ("a", "f", {"time": 5}),
        ...     ("f", "c", {"time": 5}),
        ... ])
        >>>
        >>> TG = TG.slice(attr="time")
        >>>
        >>> # Plot temporal graph snapshots with node colors by time of first appearance.
        >>> temporal_node_color = {t: [colors[TG.index_node(node)[0]] for node in nodes]
        ...                        for t, nodes in enumerate(TG.nodes())}
        >>>
        >>> fig = tx.draw(TG,
        ...               layout="kamada_kawai",
        ...               temporal_node_color=temporal_node_color,
        ...               figsize=(6, 4),
        ...               nrows=2,
        ...               ncols=3,
        ...               border=True,
        ...               labels=True,
        ...               suptitle=True)
        >>>
        >>> # Add legend to figure.
        >>> handles = [mpatches.Patch(color=colors[i], label=f"$t$ = {i}")
        ...            for i in range(1+max([TG.index_node(n)[0] for n in TG.temporal_nodes()]))]
        >>>
        >>> fig.legend(handles=handles, ncols=4, bbox_to_anchor=(0.5, -0.15),
        ...            loc="lower center", title="Time of first node appearance")
        >>>
        >>> # Save figure to file.
        >>> # fig.savefig("figure.png")

    .. image:: ../../assets/figure/drawing/draw_networkx.png
       :align: center

    |

    .. important::

        This function calls `NetworkX draw
        <https://networkx.org/documentation/stable/reference/generated/networkx.drawing.nx_pylab.draw.html>`__;
        it does not scale well to large graphs, which require more sophisticated approaches or
        specialized tools. See :func:`~networkx_temporal.drawing.draw_datashader` for a faster
        backend.

    .. seealso::

        - The drawing `documentation
          <https://networkx.org/documentation/stable/reference/drawing.html>`__
          and `gallery
          <https://networkx.org/documentation/stable/auto_examples/index.html#drawing>`__
          from NetworkX for more details and examples.
        - The `Examples → Basic operations → Slice temporal graph
          <../examples/basics.html#slice-temporal-graph>`__
          and `Examples → Community detection
          <../examples/community.html>`__
          pages for more examples using this function to plot simple temporal graphs.

    .. versionchanged:: 1.5

        Warns if both ``pos`` and ``layout`` are defined; ``layout`` is ignored.

    :param object TG: A :class:`~networkx_temporal.classes.TemporalGraph` or static NetworkX graph
        object.
    :param pos: Dictionary or list of dictionaries with nodes as keys and positions as values,
        e.g., ``{'node': (0.19813, 0.74631), ...}``.
    :param layout: A callable or string to be passed to :func:`~networkx_temporal.drawing.layout`
        to compute node positions. Accepts
        `NetworkX <https://networkx.org/documentation/stable/reference/drawing.html#module-networkx.drawing.layout>`__
        and `Datashader <https://datashader.org/user_guide/Networks.html>`__
        layouts. Ignored, with a warning, if ``pos`` is set. Defaults to ``'random'`` otherwise.
    :param nrows: Number of rows in the figure. Optional.
    :param ncols: Number of columns in the figure. Optional.
    :param fig: Matplotlib figure object. Optional.
    :param ax: Matplotlib axes object, array of axes objects, or index of the first axes in
        ``fig`` to draw on. Optional.
    :param figsize: Tuple with the dimensions of the figure. Default is ``(3, 3)``.
    :param constrained_layout: Use a `constrained layout
        <https://matplotlib.org/stable/users/explain/axes/constrainedlayout_guide.html>`__.
        Default is ``True``.
    :param border: Draw border around subplots. Default is ``False``.
    :param title: Subplot titles. Default is ``None``.

        * If ``None``, show the snapshot index as title.

        * If ``True``, show the snapshot index label (if any) or graph ``name`` as title.

        * If ``False``, does not show titles.

        * If a ``list``, passed values are used as titles.

        * If a ``str``, passed value is used as title.

    :param suptitle: Centered figure's
        `super title <https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.suptitle.html>`__.
        Default is ``None``.

        * If ``True``, use the graph's :attr:`~networkx_temporal.classes.TemporalGraph.name`
          property or its string representation. For a list of graphs, use the name of the
          first graph.

        * If ``False`` or ``None``, does not show a super title.

        * If a ``str``, use it as the super title.
    :param nodes: Whether to draw nodes. Default is ``True``.
    :param edges: Whether to draw edges. Default is ``True``.
    :param labels: A string, dictionary, or boolean to control node labels.
        Default is ``False``.

        * If a ``str``, use it as the attribute name to show as labels.

        * If a ``dict``, keys are node indices and values are labels.

        * If a ``bool``, whether to show labels or not.

    :param edge_labels: A string, dictionary, or boolean to control edge labels.
        Default is ``False``.

        * If a ``str``, use it as the attribute name to show as labels.

        * If a ``dict``, keys are edge indices and values are labels.

        * If a ``bool``, whether to show labels or not.

    .. note::

        As in :func:`~networkx_temporal.drawing.draw_datashader`, ``node_color`` and
        ``edge_color`` also accept a node or edge attribute name, or a dictionary of values.
        Values that are not colors are mapped to ``cmap`` (nodes) or ``edge_cmap`` (edges),
        consistently across snapshots, and missing values are drawn in light gray.

    :param node_opts: Dictionary or dictionary of dictionaries (one per snapshot) with
        options to set :func:`~networkx_temporal.drawing.draw_networkx_nodes`.
    :param edge_opts: Dictionary or dictionary of dictionaries (one per snapshot) with
        options to set :func:`~networkx_temporal.drawing.draw_networkx_edges`.
    :param node_label_opts: Dictionary or dictionary of dictionaries (one per snapshot) with
        options to set :func:`~networkx_temporal.drawing.draw_networkx_labels`.
    :param edge_label_opts: Dictionary or dictionary of dictionaries (one per snapshot) with
        options to set :func:`~networkx_temporal.drawing.draw_networkx_edge_labels`.
    :param layout_opts: Dictionary or list of dictionaries (one per snapshot) with
        additional options for the ``layout`` algorithm. Optional.
    :param opts: Additional drawing options passed to each drawing or layout algorithm functions.
        Overriden by ``node_opts``, ``edge_opts``, ``node_label_opts``, ``edge_label_opts``,
        and ``layout_opts`` if provided. Raises ``TypeError`` for options not accepted by any of
        these functions.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError(
            "The `matplotlib` package is required for `draw_networkx`. "
            "Optionally install the package with the 'draw' extra to use the drawing module: "
            "`pip install 'networkx-temporal[draw]'`."
        ) from e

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
            warn("Arguments `pos` and `layout` are mutually exclusive: `layout` is ignored.",
                 UserWarning, stacklevel=2)
            layout = None
        if not (_is_sequence(pos) or isinstance(pos, Mapping)):
            raise TypeError("Argument `pos` must be a dictionary or a list of dictionaries.")

    # Reject options not accepted by any downstream function, e.g., misspelled arguments.
    _check_opts(
        opts, layout, *_DRAW_FUNCS, extra=("with_labels",),
        candidates=signature(draw_networkx).parameters,
    )
    _check_opts(node_opts, nx.draw_networkx_nodes, name="node_opts")
    _check_opts(edge_opts, nx.draw_networkx_edges, name="edge_opts")
    _check_opts(node_label_opts, nx.draw_networkx_labels, name="node_label_opts")
    _check_opts(edge_label_opts, nx.draw_networkx_edge_labels, name="edge_label_opts")
    if layout is not None:
        _check_opts(layout_opts, layout, name=layout.__name__, exclude=("G",))

    # Keep the graph name and snapshot labels before wrapping static graphs in a list.
    graph = TG if is_static_graph(TG) or is_temporal_graph(TG) else None
    index = TG.index if is_temporal_graph(TG) else None

    # Allow a single graph to be passed as input.
    if is_static_graph(TG):
        TG = [TG]

    T = len(TG)

    # Create figure and axes if not provided, as a flat list of axes.
    fig, axes, created = _get_axes(T, fig, ax, nrows, ncols, figsize, constrained_layout)

    # Element-specific options per snapshot, with attribute names mapped to colors.
    node_opts_ = [
        _get_opts(_NODE_OPTS, opts, node_opts, t=t, sig=nx.draw_networkx_nodes) for t in range(T)
    ] if nodes is not False else []
    edge_opts_ = [
        _get_opts(_EDGE_OPTS, opts, edge_opts, t=t, sig=nx.draw_networkx_edges) for t in range(T)
    ] if edges is not False else []

    snapshots = [TG[t] for t in range(T)]
    _map_colors(snapshots, node_opts_, "nodes")
    _map_colors(snapshots, edge_opts_, "edges")

    for t in range(T):
        G, ax_ = TG[t], axes[t]

        # Get node positions, from dictionary or list, or compute them.
        if pos is not None:
            pos_ = pos if isinstance(pos, Mapping) else pos[t]
        else:
            opts_ = _get_layout_opts(opts, layout_opts, t=t, layout=layout)
            pos_ = layout(G, **opts_)

        # Element-specific drawing: nodes, edges, labels, edge labels.
        if nodes is not False:
            nx.draw_networkx_nodes(G, pos=pos_, ax=ax_, **node_opts_[t])

        if edges is not False:
            nx.draw_networkx_edges(G, pos=pos_, ax=ax_, **edge_opts_[t])

        if labels is not False and opts.get("with_labels", True):
            nlabels_ = _get_node_labels(G, labels)
            nlopts_ = _get_opts(
                _NODE_LABEL_OPTS, opts, node_label_opts, t=t, sig=nx.draw_networkx_labels)
            nx.draw_networkx_labels(G, pos=pos_, ax=ax_, **nlabels_, **nlopts_)

        if edge_labels is not False:
            elabels_ = _get_edge_labels(G, edge_labels)
            elopts_ = _get_opts(
                _EDGE_LABEL_OPTS, opts, edge_label_opts, t=t, sig=nx.draw_networkx_edge_labels)
            nx.draw_networkx_edge_labels(G, pos=pos_, ax=ax_, **elabels_, **elopts_)

        # Set graph borders.
        if border is True:
            ax_.set_axis_on()
        else:
            ax_.set_axis_off()

        # Set graph title.
        ax_.set_title(_get_title(TG, title, t, index))

    if suptitle:
        if suptitle is True:
            suptitle = (
                graph.name or str(graph).replace("t=", "$t$=")
            ) if graph is not None else TG[0].name
        if suptitle:
            fig.suptitle(suptitle)

    if created:
        plt.close(fig)

    return fig


def draw_networkx_nodes(*args, **kwargs):
    """ Plot temporal nodes from a :class:`~networkx_temporal.classes.TemporalGraph`.

    .. seealso::

        The `draw_networkx_nodes
        <https://networkx.org/documentation/stable/reference/generated/networkx.drawing.nx_pylab.draw_networkx_nodes.html>`__
        function from NetworkX for a list of accepted arguments.

    :param args: Positional arguments.
    :param kwargs: Keyword arguments.

    :note: This function acts as a wrapper to the :func:`~draw_networkx` function.
    """
    kwargs.update(kwargs.pop("node_opts", {}))
    kwargs.update({"edges": False, "edge_labels": False})
    return draw_networkx(*args, **kwargs)


def draw_networkx_edges(*args, **kwargs):
    """ Plot temporal edges from a :class:`~networkx_temporal.classes.TemporalGraph`.

    .. seealso::

        The `draw_networkx_edges
        <https://networkx.org/documentation/stable/reference/generated/networkx.drawing.nx_pylab.draw_networkx_edges.html>`__
        function from NetworkX for a list of accepted arguments.

    :param args: Positional arguments.
    :param kwargs: Keyword arguments.

    :note: This function acts as a wrapper to the :func:`~draw_networkx` function.
    """
    kwargs.update(kwargs.pop("edge_opts", {}))
    kwargs.update({"nodes": False, "labels": False})
    return draw_networkx(*args, **kwargs)


def draw_networkx_labels(*args, **kwargs):
    """ Plot temporal node labels from a :class:`~networkx_temporal.classes.TemporalGraph`.

    .. seealso::

        The `draw_networkx_labels
        <https://networkx.org/documentation/stable/reference/generated/networkx.drawing.nx_pylab.draw_networkx_labels.html>`__
        function from NetworkX for a list of accepted arguments.

    :param args: Positional arguments.
    :param kwargs: Keyword arguments.

    :note: This function acts as a wrapper to the :func:`~draw_networkx` function.
    """
    kwargs.update(kwargs.pop("node_label_opts", {}))
    kwargs.update({"nodes": False, "edges": False, "labels": True, "edge_labels": False})
    return draw_networkx(*args, **kwargs)


def draw_networkx_edge_labels(*args, **kwargs):
    """ Plot temporal edge labels from a :class:`~networkx_temporal.classes.TemporalGraph`.

    .. seealso::

        The `draw_networkx_edge_labels
        <https://networkx.org/documentation/stable/reference/generated/networkx.drawing.nx_pylab.draw_networkx_edge_labels.html>`__
        function from NetworkX for a list of accepted arguments.

    :param args: Positional arguments.
    :param kwargs: Keyword arguments.

    :note: This function acts as a wrapper to the :func:`~draw_networkx` function.
    """
    kwargs.update(kwargs.pop("edge_label_opts", {}))
    kwargs.update({"nodes": False, "edges": False, "labels": False, "edge_labels": True})
    return draw_networkx(*args, **kwargs)
