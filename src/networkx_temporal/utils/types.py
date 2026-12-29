from collections import Counter
from collections.abc import Iterable, Mapping, Sequence, Set
from warnings import warn
from numbers import Integral, Real
from typing import Any

import networkx as nx


def is_events_graph(obj: Any) -> bool:
    """ Returns ``True`` if object is a sequence of edge-level events.
    An event graph is a sequence of 3-tuples or 4-tuples with the last
    element being an integer ``(-1, 1)`` or a non-negative float.

    .. seealso::

        The :func:`~networkx_temporal.transform.from_events` function for details on
        supported event formats.

    .. versionchanged:: 1.5 Definition moved to the ``utils`` module; the top-level import remains.

    :param obj: Object to check.
    """
    events = obj
    # (u, v, t)
    if len(events[0]) == 3 and all(_is_int(e[2]) for e in events):
        return True
    # (u, v, t, e), where e is an integer in (-1, 1)
    elif len(events[0]) == 4 and all(_is_int(e[-1]) and e[-1] in (-1, 1) for e in events):
        return True
    # (u, v, t, e), where e is a (non-negative) float defining the duration of the interaction
    elif len(events[0]) == 4 and all(_is_float(e[-1]) and e[-1] >= 0 for e in events):
        return True
    return False


def is_events_multigraph(obj: Any) -> bool:
    """ Returns ``True`` if object is a sequence of edge-level events.
    An event graph is a sequence of 3-tuples or 4-tuples with the last
    element being an integer ``(-1, 1)`` or a non-negative float.

    If events are 3-tuples, returns ``True`` if there are multiple events between the same pair of
    nodes. If events are 4-tuples, returns ``True`` if there are multiple events between the same
    pair of nodes or if any event has a duration (i.e., a non-zero float value for the last tuple
    element).

    .. versionchanged:: 1.5 Definition moved to the ``utils`` module; the top-level import remains.

    :param obj: Object to check.
    """
    events = obj
    # (u, v, t)
    if len(events[0]) == 3:
        is_multigraph = 1 != max(Counter((tuple(e[:2]) for e in events)).values())
    # (u, v, t, e), where e is an integer in (-1, 1)
    elif len(events[0]) == 4 and _is_int(events[0][-1]):
        t_max = 1 + max(events, key=lambda x: x[2])[2]
        temporal_edges = {}
        for u, v, t, e in events:
            if e == 1:
                temporal_edges[(u, v)] = temporal_edges.get((u, v), []) + [range(t, t_max)]
            elif e == -1:
                temporal_edges[(u, v)][-1] = range(temporal_edges[(u, v)][-1].start, t)
            else:
                raise ValueError(f"Expected edge events to be either 1 or -1, received: {e}.")
        is_multigraph = any(
            len(ranges) > 1 or len(ranges[0]) > 1 for ranges in temporal_edges.values())
    # (u, v, t, e), where e is a (non-negative) float defining the duration of the interaction
    elif len(events[0]) == 4 and _is_float(events[0][-1]):
        is_multigraph = any(
            e[-1] > 0 for e in events) or 1 != max(Counter((e[:2] for e in events)).values())
    return is_multigraph


def is_frozen_graph(obj: Any) -> bool:
    """ Returns ``True`` if graph is frozen.

    A frozen graph is immutable, meaning that nodes and edges cannot be added or removed.
    Calling ``copy`` on a frozen graph returns a (mutable) deep copy of the graph object.

    .. versionchanged:: 1.5

        Returns ``False`` instead of raising an exception if input object is not a graph.

    :param obj: Object to check.
    """
    if is_static_graph(obj):
        return nx.is_frozen(obj)
    if is_temporal_graph(obj):
        return all([nx.is_frozen(g) for g in obj])
    return False


def is_frozen(obj: Any) -> bool:
    """ Parallelized multislice Leiden algorithm on GPU.\n\n:meta private:
    """
    warn("The `is_frozen` function is deprecated in favor of  `is_frozen_graph`"
         " and will be removed in a future release.",
         DeprecationWarning, stacklevel=2)
    return is_frozen_graph(obj)



def is_static_graph(obj: Any) -> bool:
    """ Returns ``True`` if object is a static graph.

    Matches any of: NetworkX
    `Graph <https://networkx.org/documentation/stable/reference/classes/graph.html>`__,
    `DiGraph <https://networkx.org/documentation/stable/reference/classes/digraph.html>`__,
    `MultiGraph <https://networkx.org/documentation/stable/reference/classes/multigraph.html>`__,
    `MultiDiGraph <https://networkx.org/documentation/stable/reference/classes/multidigraph.html>`__.

    .. versionchanged:: 1.5 Definition moved to the ``utils`` module; the top-level import remains.

    :param obj: Object to check.
    """
    return (
        not is_temporal_graph(obj)
        and isinstance(obj, (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph))
    )


def is_temporal_graph(obj: Any) -> bool:
    """ Returns ``True`` if object is a temporal graph.

    Matches any of:
    :class:`~networkx_temporal.classes.TemporalGraph`,
    :class:`~networkx_temporal.classes.TemporalDiGraph`,
    :class:`~networkx_temporal.classes.TemporalMultiGraph`,
    :class:`~networkx_temporal.classes.TemporalMultiDiGraph`.

    Returns ``False`` for objects inheriting
    :class:`~networkx_temporal.classes.TemporalABC`
    only.

    .. versionchanged:: 1.5 Definition moved to the ``utils`` module; the top-level import remains.

    .. versionchanged:: 1.5 Returns ``False`` for ``TemporalABC`` subclasses not inheriting ``TemporalGraph``.

    :param obj: Object to check.
    """
    from ..classes import TemporalGraph
    return isinstance(obj, TemporalGraph)


def is_unrolled_graph(obj: Any) -> bool:
    """ Returns ``True`` if graph is an unrolled graph.

    Unrolled graphs are a static representation of temporal networks, where each node is suffixed
    with its temporal index (e.g., ``'a_0'``) and inter-slice edges are added to connect copies of
    the same node at different time steps (e.g., ``'a_0'`` and ``'a_1'``).

    .. versionchanged:: 1.5 Definition moved to the ``utils`` module; the top-level import remains.

    :param obj: Object to check.
    """
    if not is_static_graph(obj):
        return False

    UTG = obj
    for node in UTG.nodes():
        if "_" not in str(node):
            return False
        _, t = str(node).rsplit("_", 1)
        if not t.isdigit():
            return False

    return True


def _is_int(obj: Any) -> bool:
    """ Returns ``True`` if object is an integer, including NumPy integers, but not a boolean.
    """
    return isinstance(obj, Integral) and not isinstance(obj, bool)


def _is_float(obj: Any) -> bool:
    """ Returns ``True`` if object is a non-integer real number, including NumPy floats.
    """
    return isinstance(obj, Real) and not isinstance(obj, Integral)


def _is_number(obj: Any) -> bool:
    """ Returns ``True`` if object is an integer or a float, but not a boolean.
    """
    return isinstance(obj, Real) and not isinstance(obj, bool)


def _is_iterable(obj: Any) -> bool:
    """ Returns ``True`` if object is iterable, but not a string or a 0-d array.
    """
    return isinstance(obj, Iterable) and not isinstance(obj, str) and getattr(obj, "ndim", 1) != 0


def _is_ordered_iterable(obj: Any) -> bool:
    """ Returns ``True`` if object is iterable in a given order, i.e., not a mapping or set.
    """
    return _is_iterable(obj) and not isinstance(obj, (Mapping, Set))


def _is_sequence(obj: Any) -> bool:
    """ Returns ``True`` if object is a sequence, but not a string.
    """
    return isinstance(obj, Sequence) and not isinstance(obj, str)
