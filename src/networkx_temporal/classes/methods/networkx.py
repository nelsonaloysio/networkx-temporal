from functools import wraps
from inspect import signature
from typing import Any, Callable, List, Optional, Union

import networkx as nx

from ..functions import _copy, _degree
from ...typing import StaticGraph, TemporalGraph


def _wraps(TG: TemporalGraph, G: StaticGraph, name: str) -> Callable:
    """ Return a wrapper function for methods inherited from a static NetworkX graph.
    """
    @wraps(getattr(G, name))
    def wrapped(*args, **kwargs):
        # NOTE: if all(r for r in returns) == x: returns single None or boolean
        returns = list(G.__getattribute__(name)(*args, **kwargs) for G in TG)
        if all(r is None for r in returns):
            return None
        if all(r is True for r in returns):
            return True
        if all(r is False for r in returns):
            return False
        return returns
    try:
        # NOTE: preserve method's surface signature or fall back to *args, **kwargs.
        wrapped.__signature__ = signature(getattr(G, name), follow_wrapped=False)
    except (TypeError, ValueError):
        pass
    return wrapped


@wraps(nx.all_neighbors)
def all_neighbors(self: TemporalGraph, node: Any) -> iter:
    yield from (
        list(nx.all_neighbors(G, node)) if G.has_node(node) else []
        for G in self
    )
all_neighbors.__doc__ += "\n:meta private:"


@wraps(nx.Graph.neighbors)
def neighbors(self: TemporalGraph, node: Any) -> iter:
    yield from (
        list(nx.neighbors(G, node)) if G.has_node(node) else []
        for G in self
    )
neighbors.__doc__ += "\n:meta private:"


@wraps(nx.Graph.copy)
def copy(self: TemporalGraph, as_view: bool = False) -> TemporalGraph:
    return _copy(self, [G.copy(as_view=as_view) for G in self])
copy.__doc__ += "\n:meta private:"


@wraps(nx.Graph.degree)
def degree(self: TemporalGraph, nbunch: Any = None, weight: str = None) -> Union[dict, int]:
    return _degree(self, "degree", nbunch=nbunch, weight=weight)
degree.__doc__ += "\n:meta private:"


# NOTE: @wraps(nx.DiGraph.in_degree): ERROR: Unexpected indentation (sphinx docstring).
@wraps(nx.Graph.degree)
def in_degree(self: TemporalGraph, nbunch: Any = None, weight: str = None) -> Union[dict, int]:
    return _degree(self, "in_degree", nbunch=nbunch, weight=weight)
in_degree.__doc__ += "\n:meta private:"


# NOTE: @wraps(nx.DiGraph.out_degree): ERROR: Unexpected indentation (sphinx docstring).
@wraps(nx.Graph.degree)
def out_degree(self: TemporalGraph, nbunch: Any = None, weight: str = None) -> Union[dict, int]:
    return _degree(self, "out_degree", nbunch=nbunch, weight=weight)
out_degree.__doc__ += "\n:meta private:"


@wraps(nx.Graph.remove_edges_from)
def remove_edges_from(self: TemporalGraph, edges: List[list]) -> None:
    if len(edges) != len(self):
        raise ValueError(
            "Argument `edges` must be a list of edges or a list of lists of edges "
            "with the same length as the temporal graph."
        )
    for t, G in enumerate(self):
        G.remove_edges_from(edges[t])
remove_edges_from.__doc__ += "\n:meta private:"


@wraps(nx.Graph.remove_nodes_from)
def remove_nodes_from(self: TemporalGraph, nodes: List[list]) -> None:
    if len(nodes) != len(self):
        raise ValueError(
            "Argument `nodes` must be a list of nodes or a list of lists of nodes "
            "with the same length as the temporal graph."
        )
    for t, G in enumerate(self):
        G.remove_nodes_from(nodes[t])
remove_nodes_from.__doc__ += "\n:meta private:"


@wraps(nx.Graph.to_directed)
def to_directed(self: TemporalGraph, as_view: Optional[bool] = True) -> TemporalGraph:
    if as_view is not None and not isinstance(as_view, bool):
        raise TypeError("Argument `as_view` must be either True or False.")
    from .. import TemporalDiGraph, TemporalMultiDiGraph
    return _copy(
        self,
        [G.to_directed(as_view=as_view) for G in self],
        TemporalMultiDiGraph if self.is_multigraph() else TemporalDiGraph,
    )
to_directed.__doc__ += "\n:meta private:"


@wraps(nx.DiGraph.to_undirected)
def to_undirected(self: TemporalGraph, as_view: Optional[bool] = True) -> TemporalGraph:
    if as_view is not None and not isinstance(as_view, bool):
        raise TypeError("Argument `as_view` must be either True or False.")
    from .. import TemporalGraph, TemporalMultiGraph
    return _copy(
        self,
        [G.to_undirected(as_view=as_view) for G in self],
        TemporalMultiGraph if self.is_multigraph() else TemporalGraph,
    )
to_undirected.__doc__ += "\n:meta private:"
