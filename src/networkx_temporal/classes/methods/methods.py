from typing import Any, List, Optional, Union

from ...typing import TemporalGraph


def number_of_neighbors(
    self: TemporalGraph, node: Any) -> list:
    """ Returns number of neighbors for each snapshot.

    :param node: Node to get number of neighbors for.
    """
    return [len(list(G.neighbors(node))) if G.has_node(node) else 0 for G in self]


def number_of_edges(
    self: TemporalGraph, weight: Optional[bool] = None, copies: Optional[bool] = None) -> int:
    """ Returns number of edges in the temporal graph.

    :param weight: The edge attribute that holds the numerical value used as a weight.
        If ``None`` (default), then each edge has weight 1.
    :param copies: If ``True``, consider multiple instances of the same edge in different
        snapshots. If ``False``, consider unique edges. Optional.

    :note: Alias to :func:`~networkx_temporal.classes.TemporalGraph.size`.
    """
    return self.size(weight=weight, copies=copies)


def number_of_nodes(
    self: TemporalGraph, copies: Optional[bool] = None) -> int:
    """ Returns number of nodes in the temporal graph.

    :param copies: If ``True``, consider multiple instances of the same node in different
        snapshots. If ``False``, consider unique nodes. Optional.

    :note: Alias to :func:`~networkx_temporal.classes.TemporalGraph.order`.
    """
    return self.order(copies=copies)


def number_of_snapshots(self) -> int:
    """ Returns number of elements stored in
    :attr:`~networkx_temporal.classes.TemporalGraph.graphs`.

    :note: Alias to :func:`~networkx_temporal.classes.TemporalGraph.__len__`.
    """
    return len(self)


def order(
    self: TemporalGraph, copies: Optional[bool] = None) -> Union[int, List[int]]:
    """ Returns number of nodes in the temporal graph.

    :param copies: If ``True``, consider multiple instances of the same node in different
        snapshots. If ``False``, consider unique nodes. Optional.
    """
    if len(self) == 0:
        return 0
    if copies is None:
        return [G.order() for G in self]
    if copies is True:
        return sum(G.order() for G in self)
    if copies is False:
        return len(set(self.temporal_nodes()))
    raise TypeError(f"Argument `copies` must be of type bool, received: {type(copies)}.")


def size(
    self: TemporalGraph, weight: Optional[bool] = None, copies: Optional[bool] = None
    ) -> Union[int, List[int]]:
    """ Returns number of edges in the temporal graph.

    :param weight: The edge attribute that holds the numerical value used as a weight.
        If ``None`` (default), then each edge has weight 1.
    :param copies: If ``True``, consider multiple instances of the same edge in different
        snapshots. If ``False``, consider unique edges. Optional.
    """
    if len(self) == 0:
        return 0
    if copies is None:
        return [G.size(weight=weight) for G in self]
    if copies is True:
        return sum(G.size(weight=weight) for G in self)
    if copies is False:
        if weight is not None and weight is not False:
            raise ValueError("Argument `weight` is not compatible with `copies=False`.")
        return len(self.temporal_edges(copies=False))
    raise TypeError(f"Argument `copies` must be of type bool, received: {type(copies)}.")


def temporal_edges(
    self: TemporalGraph, copies: Optional[bool] = None, *args, **kwargs) -> Union[list, dict]:
    """ Returns sequence of edges (interactions) in all snapshots.

    :param copies: If ``True``, consider multiple instances of the same edge in different
        snapshots. Default is ``True``.
    :param args: Additional arguments to pass to the NetworkX graph method.
    :param kwargs: Additional keyword arguments to pass to the NetworkX graph method.
    """
    copies = True if copies is None else copies
    if len(self) == 0:
        return []
    if copies is False:
        # Unique edges, where (u, v) and (v, u) are the same edge if undirected.
        data = bool(kwargs.get("data", None))
        directed = self.is_directed()
        edges, first = {}, {}
        for G in self:
            for e in G.edges(*args, **kwargs):
                edge = e[:-1] if data else e
                key = edge if directed else (frozenset(edge[:2]), *edge[2:])
                edges[first.setdefault(key, edge)] = e[-1] if data else None
        return edges if data else set(edges)
    return list(e for G in self for e in G.edges(*args, **kwargs))


def temporal_nodes(
    self: TemporalGraph, copies: Optional[bool] = None, *args, **kwargs) -> Union[list, dict]:
    """ Returns sequence of nodes in all snapshots.

    :param copies: If ``True``, consider multiple instances of the same node in different
        snapshots. Default is ``False``.
    :param args: Additional arguments to pass to the NetworkX graph method.
    :param kwargs: Additional keyword arguments to pass to the NetworkX graph method.
    """
    copies = False if copies is None else copies
    if len(self) == 0:
        return []
    if copies is False:
        if kwargs.get("data", None):
            return {k: v for G in self for k, v in G.nodes(*args, **kwargs)}
        return {n for G in self for n in G.nodes(*args, **kwargs)}
    return list(n for G in self for n in G.nodes(*args, **kwargs))


def temporal_order(self) -> int:
    """ Return number of unique nodes.
    Equivalent to :func:`~networkx_temporal.classes.TemporalGraph.order` with ``copies=False``.

    .. seealso::

        The :func:`~networkx_temporal.classes.TemporalGraph.total_order` method for the sum of
        of nodes in all snapshots.
    """
    return self.order(copies=False)


def temporal_size(self) -> int:
    """ Return number of unique interactions.
    Equivalent to :func:`~networkx_temporal.classes.TemporalGraph.size` with ``copies=False``.

    In contrast with :func:`~networkx_temporal.classes.TemporalGraph.total_size`,
    this function does not consider edge weights.

    .. seealso::

        The :func:`~networkx_temporal.classes.TemporalGraph.total_size` method for the sum of
        weighted edges in all snapshots.
    """
    return self.size(copies=False)


def total_order(self) -> int:
    """ Return sum of nodes from all snapshots.
    Equivalent to :func:`~networkx_temporal.classes.TemporalGraph.order` with ``copies=True``.

    .. seealso::

        The :func:`~networkx_temporal.classes.TemporalGraph.temporal_order` method for the
        number of unique nodes in the temporal graph.
    """
    return self.order(copies=True)


def total_size(
    self: TemporalGraph, weight: Optional[str] = None) -> Union[int, float]:
    """ Return sum of edges from all snapshots.
    Equivalent to :func:`~networkx_temporal.classes.TemporalGraph.size` with ``copies=True``.

    .. seealso::

        The :func:`~networkx_temporal.classes.TemporalGraph.temporal_size` method for the
        number of unique edges in the temporal graph.

    :param weight: The edge attribute that holds the numerical value used as a weight.
        If ``None`` (default), then each edge has weight 1.
    """
    return self.size(copies=True, weight=weight)
