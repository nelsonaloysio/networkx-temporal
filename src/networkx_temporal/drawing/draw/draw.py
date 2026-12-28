from collections.abc import Mapping
from difflib import get_close_matches
from inspect import signature
from typing import Callable, List, Optional, Union

import matplotlib.pyplot as plt

from ...typing import Figure
from ...utils import _is_int, _is_sequence


def _check_opts(
    opts: Optional[dict],
    *funcs: Optional[Callable],
    name: str = "opts",
    extra: tuple = (),
    candidates: tuple = (),
    exclude: tuple = ("G", "pos", "ax"),
) -> None:
    """ Helper function to raise an error on options not accepted by any function.

    Keys prefixed with ``temporal_`` are checked without the prefix. Parameters passed
    explicitly by the caller (``exclude``) are not accepted as options.

    :param dict opts: Dictionary with keyword arguments.
    :param funcs: Functions whose named parameters are accepted. ``None`` is skipped.
    :param str name: Argument name to show in the error message. Default is ``'opts'``.
    :param extra: Additional accepted keys. Optional.
    :param candidates: Additional names to suggest from, but not accept. Optional.
    :param exclude: Names not accepted, as they are passed explicitly. Default is
        ``('G', 'pos', 'ax')``.
    """
    if not opts:
        return

    valid = set(extra).union(*(_get_params(f) for f in funcs if f is not None))
    valid -= set(exclude)

    for k in opts:
        prefix = "temporal_" if k.startswith("temporal_") else ""
        key = k[len(prefix):]

        if key not in valid:
            where = "keyword argument" if name == "opts" else f"key in `{name}`"
            matches = get_close_matches(key, sorted(valid.union(candidates)), n=1)
            hint = f" Did you mean '{prefix}{matches[0]}'?" if matches else ""
            raise TypeError(f"Unexpected {where}: '{k}'.{hint}")


def _get_axes(
    T: int,
    fig: Optional[Figure] = None,
    ax: Optional[Union[int, object]] = None,
    nrows: Optional[int] = None,
    ncols: Optional[int] = None,
    figsize: tuple = (3, 3),
    constrained_layout: bool = True,
) -> tuple:
    """ Helper function to get a figure and a flat list of axes to draw snapshots on.

    Creates a figure with ``nrows`` by ``ncols`` subplots if neither ``fig`` nor ``ax`` is given,
    hiding subplots left unused. Returns a tuple with the figure, the list of axes, and whether
    the figure was created.

    :param int T: Number of snapshots to draw.
    :param fig: Matplotlib figure object. Optional.
    :param ax: Matplotlib axes object, array of axes objects, or index of the first axes in
        ``fig`` to draw on. Optional.
    :param nrows: Number of rows in the figure. Optional.
    :param ncols: Number of columns in the figure. Optional.
    :param figsize: Tuple with the dimensions of the figure. Default is ``(3, 3)``.
    :param constrained_layout: Use a constrained layout. Default is ``True``.
    """
    # Decide number of columns and rows if not provided.
    if nrows is None:
        nrows = T if ncols == 1 else 1
    if ncols is None:
        ncols = T if nrows == 1 else 1

    created = fig is None and ax is None

    if created:
        fig, ax = plt.subplots(
            nrows=nrows, ncols=ncols, figsize=figsize, constrained_layout=constrained_layout
        )
    if ax is None or _is_int(ax):
        axes = fig.axes[ax or 0:]
    else:
        axes = [ax] if hasattr(ax, "figure") else [a for a in getattr(ax, "flat", ax)]
        fig = axes[0].figure if fig is None else fig

    if len(axes) < T:
        raise ValueError(f"Not enough axes ({len(axes)}) to draw {T} snapshots.")

    # Hide unused subplots.
    if created:
        for ax_ in axes[T:]:
            ax_.set_axis_off()

    return fig, axes, created


def _get_edge_labels(G, attr: Optional[Union[str, dict]] = None, key: str = "edge_labels") -> dict:
    """ Helper function to get edge labels from attributes in a graph.

    :param object G: :class:`~networkx_temporal.classes.TemporalGraph`
        or static NetworkX graph object.
    :param str attr: Dictionary or edge attribute to use as label. Optional.
    :param key: Dictionary key name. Default is ``'edge_labels'``.
    """
    if isinstance(attr, str):
        if G.is_multigraph():
            return {key: {(u, v, k): x for u, v, k, x in G.edges(data=attr, keys=True)}}
        return {key: {(u, v): x for u, v, x in G.edges(data=attr)}}

    if isinstance(attr, Mapping):
        return {key: attr}

    return {}


def _get_node_labels(G, attr: Optional[Union[str, dict]] = None, key: str = "labels") -> dict:
    """ Helper function to get node labels from attributes in a graph.

    :param object G: :class:`~networkx_temporal.classes.TemporalGraph`
        or static NetworkX graph object.
    :param str attr: Dictionary or node attribute to use as label. Optional.
    :param key: Dictionary key name. Default is ``'labels'``.
    """
    if isinstance(attr, str):
        return {key: {n: x for n, x in G.nodes(data=attr)}}

    if isinstance(attr, Mapping):
        return {key: attr}

    return {}


def _get_opts(*opts: List[Union[dict, list]], t: int, sig: Optional[Callable] = None) -> dict:
    """ Helper function to get options per snapshot.

    Arguments prefixed with ``temporal_`` expect a dictionary of dictionaries (indexed by snapshot
    index) to be applied per snapshot, overriding static options (applied to all graph snapshots).

    :param dict opts: Dictionary or list of dictionaries with keyword arguments.
    :param int t: Snapshot index. Optional.
    :param Callable sig: Function whose named parameters are used to filter keyword
        arguments. Optional.
    """
    options = {}

    for opts_ in opts:
        for k, v in (opts_ or {}).items():
            options.update({k[len("temporal_"):]:v[t]}
                           if k.startswith("temporal_")
                           else {k: v})

    if sig is None:
        return options

    params = _get_params(sig)
    return {k: v for k, v in options.items() if k in params}



def _get_layout_opts(opts: dict, layout_opts: Optional[dict], t: int, layout: Callable) -> dict:
    """ Helper function to get layout options per snapshot.

    A ``node_size`` passed for drawing is not forwarded to the layout, unless it is a dictionary,
    as layouts such as ForceAtlas2 use the same name for a dictionary of sizes per node.
    """
    opts_ = _get_opts(opts, t=t)
    if not isinstance(opts_.get("node_size"), Mapping):
        opts_.pop("node_size", None)
    return _get_opts(opts_, layout_opts, t=t, sig=layout)


def _get_params(func: Callable) -> set:
    """ Helper function to get the named parameters of a function.

    :param Callable func: Function or callable object.
    """
    return {
        name for name, p in signature(func).parameters.items()
        if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }


def _get_title(TG, title, t: int, index: Optional[list] = None):
    """ Helper function to get subplot title.
    """
    if title is False:
        return None
    if title is None:
        return f"$t$ = {t}" if len(TG) > 1 else None
    if title is True:
        # Unlabeled snapshots are referred to by position (integer), so graph names are used.
        return index[t] if index is not None and isinstance(index[t], str) else TG[t].name
    if isinstance(title, str):
        return title
    if _is_sequence(title):
        return title[t]
    return title
