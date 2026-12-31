import builtins
import inspect
from abc import ABCMeta, abstractmethod
from collections.abc import ItemsView, KeysView, Mapping, ValuesView
from functools import wraps
from typing import Any, Iterator, List, Optional, TypeVar, Union, overload
from warnings import warn

import networkx as nx

from .functions import (
    all_neighbors as _all_neighbors,
    neighbors as _neighbors,
    subgraph,
    edge_subgraph,
    isolates,
    from_multigraph,
    to_multigraph,
)
from .methods import (
    _wraps,
    _slice,
    number_of_neighbors,
    number_of_edges,
    number_of_nodes,
    number_of_snapshots,
    order,
    size,
    temporal_edges,
    temporal_nodes,
    temporal_order,
    temporal_size,
    total_order,
    total_size,
    copy,
    all_neighbors,
    neighbors,
    degree,
    in_degree,
    out_degree,
    remove_edges_from,
    remove_nodes_from,
    to_directed,
    to_undirected,
)
from .snapshots import (
    _Snapshots,
    _SnapshotItems,
    _SnapshotValues,
)
from ..algorithms import (
    degree as temporal_degree,
    in_degree as temporal_in_degree,
    out_degree as temporal_out_degree,
)
from ..transform import (
    to_events,
    to_snapshots,
    to_static,
    to_unrolled
)
from ..typing import StaticGraph, TemporalGraph
from ..utils import convert, _is_int, _is_sequence

_TG = TypeVar("_TG", bound="TemporalABC")  # Same class as `self`, e.g., on slicing.

# NetworkX>=2.8.1 uses `cached_property` for Graph functions such as `nodes` and `edges`,
# older versions use read-only `property`, so classes cannot inherit from NetworkX graphs.
_NX_CACHED_PROP = not isinstance(nx.Graph.__dict__.get("nodes"), property)


class TemporalABC(metaclass=ABCMeta):
    """ Abstract base class for temporal graphs.

    This class is not meant to be instantiated directly, but rather inherited by the classes
    :class:`~networkx_temporal.classes.TemporalGraph`,
    :class:`~networkx_temporal.classes.TemporalDiGraph`,
    :class:`~networkx_temporal.classes.TemporalMultiGraph`,
    and :class:`~networkx_temporal.classes.TemporalMultiDiGraph`.

    :param int t: Number of snapshots to initialize. Optional.
    :param object create_using: Static graph to use as constructor.
    """
    # networkx_temporal.classes.methods
    slice = _slice
    number_of_neighbors = number_of_neighbors
    number_of_edges = number_of_edges
    number_of_nodes = number_of_nodes
    number_of_snapshots = number_of_snapshots
    order = order
    size = size
    temporal_edges = temporal_edges
    temporal_nodes = temporal_nodes
    temporal_order = temporal_order
    temporal_size = temporal_size
    total_order = total_order
    total_size = total_size
    # networkx_temporal.classes.methods.networkx
    copy = copy
    all_neighbors = all_neighbors
    neighbors = neighbors
    degree = degree
    in_degree = in_degree
    out_degree = out_degree
    remove_edges_from = remove_edges_from
    remove_nodes_from = remove_nodes_from
    to_directed = to_directed
    to_undirected = to_undirected
    # networkx_temporal.classes.functions
    subgraph = subgraph
    edge_subgraph = edge_subgraph
    isolates = isolates
    from_multigraph = from_multigraph
    to_multigraph = to_multigraph
    # networkx_temporal.algorithms
    temporal_degree = temporal_degree
    temporal_in_degree = temporal_in_degree
    temporal_out_degree = temporal_out_degree
    # networkx_temporal.transform
    to_events = to_events
    to_snapshots = to_snapshots
    to_static = to_static
    to_undirected = to_undirected
    to_unrolled = to_unrolled
    # networkx_temporal.utils
    convert = convert.convert

    @abstractmethod
    def __init__(self, t: Optional[int], create_using: StaticGraph):
        t = 0 if t is None else t  # Default to empty graph.

        if not _is_int(t):
            raise TypeError(f"Argument `t` must be an integer, received: {type(t)}.")
        if t < 0:
            raise ValueError(f"Argument `t` must be a non-negative integer, received: {t}.")
        if isinstance(create_using, type):
            create_using = create_using()

        self._directed = create_using.is_directed()
        self._multigraph = create_using.is_multigraph()

        # Initialize empty snapshots.
        self.graphs = [create_using.__class__() for _ in range(t)]

        # Inherit methods from NetworkX graph.
        for name in _inherit_methods(create_using):
                try:
                    # self.__dict__[name] = wrapper(self, create_using, name)
                    setattr(self, name, _wraps(self, create_using, name))
                except AttributeError:  # networkx<2.8.1
                    warn("NetworkX version <2.8.1: inherited methods will be undocumented.")

    @overload
    def __getitem__(self: _TG, t: builtins.slice) -> _TG: ...  # Method `slice` shadows type.
    @overload
    def __getitem__(self, t: Any) -> StaticGraph: ...
    def __getitem__(self, t):
        """ Returns snapshot from a given interval.

        Raises ``KeyError`` for a missing entry in label index.
        """
        # Positional slice of snapshots, keeping their index labels if set.
        if isinstance(t, slice):
            TG = self.__class__(t=0)
            TG.graphs = self.graphs[t]
            TG._graph = self.graph.copy()
            if self.__dict__.get("_index") is not None:
                TG.index = self._index[t]
            return TG

        if not _is_int(t) and not isinstance(t, str):
            raise TypeError(
                f"Argument `t` must be an integer, string, or slice, received: {type(t)}."
            )
        if len(self.graphs) == 0:
            raise IndexError("Temporal graph is empty (t=0), cannot index snapshots.")
        if _is_int(t) and (t >= len(self) or t < -len(self)):
            raise IndexError(f"Received index {t}, but temporal graph has {len(self)} snapshots.")
        if isinstance(t, str) and self.__dict__.get("_index") is None:
            raise IndexError("Temporal graph `index` property is unset; cannot index by string.")

        if _is_int(t):
            return self.graphs[t]
        if t not in self._index:
            raise KeyError(t)  # As in a dictionary, for labels not in the index.
        return self.graphs[self._index.index(t)]

    def __iter__(self) -> Iterator:
        """ Returns iterator over slices in the temporal graph.
        """
        if len(self.graphs) == 0:
            self.add_snapshot()  # Ensure at least one snapshot for iteration.
            # raise IndexError("Temporal graph is empty (t=0), cannot iterate snapshots.")
        return iter(self.graphs)

    def __len__(self) -> int:
        """ Returns number of slices in the temporal graph.
        """
        return len(self.graphs)

    def __setitem__(self, t: Any, G: StaticGraph) -> None:
        """ Sets snapshot for a given interval.

        .. versionchanged:: 1.5

        Validates ``G`` as a graph; raises ``TypeError`` otherwise.
        """
        if not _is_int(t) and not isinstance(t, str):
            raise TypeError(f"Argument `t` must be an integer or string, received: {type(t)}.")
        if not isinstance(G, (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)):
            raise TypeError(f"Input must be a static NetworkX graph, received: {type(G)}.")
        G = self._check_snapshot(G)  # Raises if directed or multigraph differ.
        self[t]  # Raises as `TG[...]` if out of range or not in the index.
        self.graphs[t if _is_int(t) else self.index.index(t)] = G

    def __str__(self) -> str:
        """ Returns string representation of the class.
        """
        return f"Temporal"\
               f"{'Multi' if self.is_multigraph() else ''}"\
               f"{'Di' if self.is_directed() else ''}"\
               f"Graph "\
               f"""{f"named '{self.name}' " if self.name else ''}"""\
               f"(t={len(self)}) "\
               f"with {self.order(copies=False)} nodes and {self.size(copies=True)} edges"

    # -- Properties --

    @property
    def t(self) -> int:
        """ The ``t`` property of the temporal graph.

        Returns number of snapshots. Implemented for cohesiveness with ``__str__`` representation.

        :getter: Returns number of snapshots.

        :note: Alias to :func:`~networkx_temporal.classes.TemporalGraph.__len__`.
        """
        return len(self)

    @property
    def graph(self) -> dict:
        """ The ``graph`` property of the temporal graph. Preserved on
        :func:`~networkx_temporal.classes.TemporalGraph.to_static` conversion.
        """
        self._graph = self.__dict__.get("_graph") or {}
        return self._graph

    @property
    def graphs(self) -> list:
        """ The ``graphs`` property of the temporal graph.

        :getter: Returns temporal graph data.
        :setter: Sets temporal graph data. Accepts a list, tuple, or dictionary of NetworkX graphs.
            Passing a dictionary will set the ``index`` property to its keys.
        :note: Alias to :func:`~networkx_temporal.classes.TemporalGraph.snapshots`.
        """
        return self.__dict__.get("_graphs", None)

    @graphs.setter
    def graphs(self, graphs: Union[StaticGraph, list, dict, tuple]):
        """ Setter for the ``graphs`` property of the temporal graph.
        """
        if isinstance(graphs, (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)):
            graphs = [graphs]

        index = list(graphs.keys()) if isinstance(graphs, Mapping) else None
        graphs = list(graphs.values() if isinstance(graphs, Mapping) else graphs)

        if not all(
            isinstance(G, (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph))
            for G in graphs
        ):
            raise TypeError(
                f"Argument `graphs` expects static NetworkX graph objects as input."
            )
        for G in graphs:
            self._check_snapshot(G)  # Raises if directed or multigraph differ.

        previous = self.__dict__.get("_graphs"), self.__dict__.get("_index")
        self._graphs = graphs
        self.__dict__.pop("_index", None)
        try:
            self.index = index  # Validates dictionary keys as index labels.
        except (TypeError, ValueError):
            self._graphs, self._index = previous
            raise

    @property
    def index(self) -> list:
        """ The ``index`` property of the temporal graph. Used to store intervals as strings on
        :func:`~networkx_temporal.classes.TemporalGraph.slice`.

        :getter: Returns index of temporal graph snapshots: their labels, or their positions if
            unlabeled.
        :setter: Sets index of temporal graph snapshots. Labels must be unique strings, as
            integers index positions; unlabeled snapshots are ``None`` or their position.

        .. versionchanged:: 1.5

        Labels must be unique strings, optional per snapshot; integers are positions.
        """
        labels = self.__dict__.get("_index")
        if labels is None:
            return range(len(self))
        # Snapshots without a label are referred to by their position.
        return [t if label is None else label for t, label in enumerate(labels)]

    @index.setter
    def index(self, index: List[str]) -> None:
        """ Setter for the ``index`` property of the temporal graph.
        """
        if index is None or (isinstance(index, range) and index == range(len(self))):
            self.__dict__.pop("_index", None)
            return
        if len(index) != len(self):
            raise ValueError(
                f"Length of index ({len(index)}) differs from number of snapshots ({len(self)})."
            )

        # NOTE: Labels are strings, and integers are reserved for positional indexing.
        # Snapshots without a label are `None` or their position, returned by the getter.
        labels = []
        for t, i in enumerate(index):
            if i is None or (_is_int(i) and i == t):
                labels.append(None)
            elif isinstance(i, str):
                labels.append(i)
            else:
                raise TypeError(
                    "Index labels must be strings, or `None` or their position if unlabeled."
                )
        strings = [label for label in labels if label is not None]
        if len(strings) != len(set(strings)):
            raise ValueError("All elements in index must be unique.")

        # NOTE: Does not work if graphs are views, as setting one view will set all objects.
        # list(setattr(self[t], "name", index[t]) for t in range(len(self)))
        if strings:
            self._index = labels
        else:
            self.__dict__.pop("_index", None)

    @property
    def name(self) -> str:
        """ The ``name`` property of the temporal graph.

        :getter: Returns temporal graph name.
        :setter: Sets temporal graph name.
        """
        return self.graph.get("name", None)

    @name.setter
    def name(self, name: Any):
        """ Setter for the ``name`` property of the temporal graph.
        """
        if name is None:
            self.graph.pop("name", None)
            return
        if not isinstance(name, str):
            raise TypeError(f"Argument `name` must be a string, received: {type(name)}.")
        self.graph["name"] = name

    @property
    def names(self) -> list:
        """ The ``names`` property of the temporal graph.\n\n:meta private:
        """
        warn("TemporalGraph `names` property is deprecated in favor of `index` and will be removed"
             " in a future release.", DeprecationWarning, stacklevel=2)
        return self.index

    @names.setter
    def names(self, names: Optional[List[str]]):
        """ Setter for the ``names`` property of the temporal graph.\n\n:meta private:
        """
        warn("TemporalGraph `names` setter is deprecated in favor of `index` and will be removed"
             " in a future release.", DeprecationWarning, stacklevel=2)
        self.index = names

    # -- Methods --

    def is_directed(self) -> bool:
        """ Returns ``True`` if the temporal graph is directed.
        """
        return bool(self.__dict__.get("_directed", None))

    def is_multigraph(self) -> bool:
        """ Returns ``True`` if the temporal graph is a multigraph.
        """
        return bool(self.__dict__.get("_multigraph", None))

    def offsets(self, node: Optional[Any] = None) -> list:
        """ Returns list of node offsets for each snapshot in the temporal graph.

        :param node: Node to get offsets for. Returns ``None`` for snapshots it is not present in.
        """
        if node is not None:
            return [
                list(self[t].nodes).index(node) + sum(self[i].order() for i in range(t))
                if self[t].has_node(node) else None for t in range(len(self))
            ]
        return [sum(self[i].order() for i in range(t)) for t in range(len(self))]

    def timestamps(self, attr: Optional[str] = None, default: Any = None) -> list:
        """ Returns list of snapshot indices for each edge in the temporal graph.

        :param attr: Edge attribute to use as timestamp. By default, consider current slicing
            of the temporal graph as timestamps (i.e., snapshot indices). Optional.
        :param default: Value to use for missing timestamps if ``attr`` is not ``None``.
        """
        if attr:
            return [d for G in self for _, _, d in G.edges(data=attr, default=default)]
        return [t for t, m in enumerate(self.size()) for _ in range(m)]

    # -- Nodes and edges --

    def edge(self, *edge) -> dict:
        """ Returns a dictionary mapping each edge to their temporal attributes,
        with snapshot indices as keys and dictionaries as values.

        :param edge: Edge to get data for.
        """
        return {t: G.edges[edge] for t, G in self.items() if G.has_edge(*edge)}

    def node(self, node) -> dict:
        """ Returns a dictionary mapping each node to their temporal attributes,
        with snapshot indices as keys and dictionaries as values.

        :param node: Node to get data for.
        """
        return {t: G.nodes[node] for t, G in self.items() if G.has_node(node)}

    def edges(self, *args, copies: Optional[bool] = None, **kwargs) -> list:
        """ Returns a mapping of edges and temporal data.

        :param copies: If set, returns a single list of edges across all snapshots,
            with duplicates if ``True``, and without duplicates if ``False``.
        """
        if len(self) == 0:
            return []
        if copies is None:
            return [G.edges(*args, **kwargs) for G in self]
        return self.temporal_edges(copies=copies, *args, **kwargs)

    def nodes(self, *args, copies: Optional[bool] = None, **kwargs) -> list:
        """ Returns a mapping of nodes and temporal data.

        :param copies: If set, returns a single list of nodes across all snapshots,
            with duplicates if ``True``, and without duplicates if ``False``.
        """
        if len(self) == 0:
            return []
        if copies is None:
            return [G.nodes(*args, **kwargs) for G in self]
        return self.temporal_nodes(copies=copies, *args, **kwargs)


    def index_edge(
        self, edge: tuple, interval: Optional[Union[int, str, range, tuple]] = None
    ) -> list:
        """ Returns index of all snapshots in which an edge is present.

        .. versionchanged:: 1.5

        Argument ``interval`` accepts a position or an index label.

        :param edge: Edge to look for.
        :param interval: Snapshots to consider: a position or index label, a ``range``, or a
            tuple of ``range`` arguments, e.g., ``(stop,)`` or ``(start, stop)``, where
            ``(t, t)`` returns snapshot ``t``. Optional. Defaults to all snapshots.
        """
        return [i for i in self._interval(interval) if self[i].has_edge(*edge)]

    def index_node(
        self, node: Any, interval: Optional[Union[int, str, range, tuple]] = None
    ) -> list:
        """ Returns index of all snapshots in which a node is present.

        .. versionchanged:: 1.5

        Argument ``interval`` accepts a position or an index label.

        :param node: Node to look for.
        :param interval: Snapshots to consider: a position or index label, a ``range``, or a
            tuple of ``range`` arguments, e.g., ``(stop,)`` or ``(start, stop)``, where
            ``(t, t)`` returns snapshot ``t``. Optional. Defaults to all snapshots.
        """
        return [i for i in self._interval(interval) if self[i].has_node(node)]

    # -- Snapshots --

    def flatten(self) -> TemporalGraph:
        """ Returns "flattened" version of temporal graph.
        Equivalent to :func:`~networkx_temporal.classes.TemporalGraph.slice` with ``bins=1``.

        This method differs from :func:`~networkx_temporal.classes.TemporalGraph.to_static` only in
        the sense that it returns a :class:`~networkx_temporal.classes.TemporalGraph` object with a
        single snapshot, rather than a static NetworkX graph object (i.e., the snapshot).

        .. attention::

            As each node in a flattened graph is unique, dynamic node attributes are not preserved.
            Parallel edges from different snapshots are also not preserved, except for multigraphs.
        """
        return self.slice(bins=1)

    def get_edge_data(self, *edge) -> Optional[List[str]]:
        """ Returns a dictionary mapping each edge to their temporal attributes,
        with snapshot indices as keys and dictionaries as values.

        :param edge: Edge to get data for.
        """
        return [G.get_edge_data(*edge) for G in self if G.has_edge(*edge)]

    def get_node_data(self, node: Any) -> list:
        """ Returns a list of all attributes for a given node across all snapshots.

        :param node: Node to get data for.
        """
        return [G._node[node] if G.has_node(node) else None for G in self]

    def all_temporal_neighbors(self, node: Any) -> list:
        """ Returns single list of neighbors for a given node across all snapshots.
        Does not consider edge direction, as :func:`~networkx_temporal.classes.all_neighbors`.

        :param node: Node to get neighbors for.
        """
        return list(_all_neighbors(self, node))

    def temporal_neighbors(self, node: Any) -> list:
        """ Returns single list of neighbors for a given node across all snapshots.
        Considers edge direction, as :func:`~networkx_temporal.classes.neighbors`.

        :param node: Node to get neighbors for.
        """
        return list(_neighbors(self, node))

    def index_snapshot(
        self, snapshot: StaticGraph, interval: Optional[Union[int, str, range, tuple]] = None
    ) -> list:
        """ Returns index of all occurrences of a given snapshot.

        .. versionchanged:: 1.5

        Argument ``interval`` accepts a position or an index label.

        :param snapshot: Snapshot (NetworkX graph) to look for.
        :param interval: Snapshots to consider: a position or index label, a ``range``, or a
            tuple of ``range`` arguments, e.g., ``(stop,)`` or ``(start, stop)``, where
            ``(t, t)`` returns snapshot ``t``. Optional. Defaults to all snapshots.
        """
        if not isinstance(snapshot, (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)):
            raise TypeError("Argument `snapshot` must be a valid NetworkX graph object.")
        return [i for i in self._interval(interval) if self[i] == snapshot]

    def add_snapshot(self, G: Optional[StaticGraph] = None, name: Optional[str] = None
                     ) -> StaticGraph:
        """ Adds a snapshot to the temporal graph.

        If ``G`` is ``None``, adds an empty graph with the same properties as the temporal graph.
        Returns the added snapshot (i.e., the parameter ``G`` if not ``None``, or an empty graph).

        :param G: NetworkX graph object to add as snapshot.
        :param name: Label of the snapshot in the temporal graph ``index``. Optional. If unset,
            the graph ``name`` is used if the ``index`` is set, as in
            :func:`~networkx_temporal.classes.TemporalGraph.insert`. Other snapshots without
            a label are referred to by their position.
        """
        G = self.new_snapshot() if G is None else G
        if name is None:
            self.insert(len(self), G)
            return G
        if not isinstance(name, str):
            raise TypeError(f"Argument `name` must be a string, received: {type(name)}.")

        index = list(self.__dict__.get("_index") or [None] * len(self)) + [name]
        self.graphs.append(self._check_snapshot(G))

        try:
            self.index = index
        except (TypeError, ValueError):
            self.graphs.pop()
            raise

        return G

    def add_snapshots_from(self, graphs: List[StaticGraph]) -> None:
        """ Adds multiple snapshots to the temporal graph.

        :param graphs: List of NetworkX graph objects to add as snapshots.
        """
        for G in graphs:
            self.insert(len(self), G)

    def new_snapshot(self) -> StaticGraph:
        """ Returns a new empty snapshot of the same type as the temporal graph.
        """
        fnc = f"{'Multi' if self.is_multigraph() else ''}{'Di' if self.is_directed() else ''}Graph"
        return getattr(nx, fnc)()

    def remove_snapshot(self, G: StaticGraph) -> None:
        """ Removes first occurrence of snapshot ``G`` (a NetworkX graph) from the temporal graph.

        :param G: NetworkX graph object to remove.
        """
        if not isinstance(G, (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)):
            raise TypeError(f"Argument `G` must be a valid NetworkX graph, received: {type(G)}.")
        self.pop(self.graphs.index(G))

    def snapshots(self) -> list:
        """ Returns list of snapshots in the temporal graph.

        :note: Alias to :attr:`~networkx_temporal.classes.TemporalGraph.graphs`.
        """
        return self.graphs

    # -- List- and dict-like methods --

    def append(self, G: Optional[StaticGraph] = None) -> None:
        """ Adds a new snapshot ``G`` to the temporal graph.
        If unset, adds an empty graph.

        :param G: NetworkX graph object to append. Optional.
        """
        self.insert(len(self), G)

    def insert(self, index: int, G: Optional[StaticGraph] = None) -> None:
        """ Inserts a new snapshot to the temporal graph at a given index.

        If the temporal graph ``index`` is set, the snapshot is labeled by its graph ``name``,
        which must be a string not yet in the ``index``, or is unlabeled if its name is empty.

        :param index: Insert graph object before index.
        :param G: NetworkX graph object to insert. Optional.
        """
        if not _is_int(index):
            raise TypeError(f"Index must be an integer, received: {type(index)}.")
        G = self._check_snapshot(G)

        labels = self.__dict__.get("_index")
        if labels is not None:
            if not isinstance(G.name, str):
                raise TypeError("Snapshot `name` must be a string if index is set.")
            if G.name and G.name in labels:
                raise ValueError(f"Snapshot name '{G.name}' is already in the index.")
            labels.insert(index, G.name or None)  # Unlabeled if the name is empty.

        self.graphs.insert(index, G)

    def items(self) -> ItemsView:
        """ Returns a view of snapshot name and graph pairs.

        .. versionchanged:: 1.5

        Returns a dictionary view (was a tuple).

        :note: Returns pairs of :func:`~networkx_temporal.classes.TemporalGraph.index` and
            :attr:`~networkx_temporal.classes.TemporalGraph.graphs`.
        """
        return _SnapshotItems(_Snapshots(self))

    def keys(self) -> KeysView:
        """ Returns a view of snapshot index.

        .. versionchanged:: 1.5

        Returns a dictionary view (was a tuple).

        :note: Alias to :func:`~networkx_temporal.classes.TemporalGraph.index`.
        """
        return KeysView(_Snapshots(self))

    def pop(self, index: Optional[Union[int, str]] = -1) -> StaticGraph:
        """ Removes and returns graph snapshot at ``index`` (default: last snapshot).

        :param index: Position or index label of snapshot. Default: last snapshot.
        """
        self.__getitem__(index)  # Raises as `TG[...]` if out of range or not in the index.
        index = index if _is_int(index) else self.index.index(index)
        if self.__dict__.get("_index") is not None:
            self._index.pop(index)
            if all(label is None for label in self._index):
                self.__dict__.pop("_index")  # Unset if no labels are left.
        return self.graphs.pop(index)

    def values(self) -> ValuesView:
        """ Returns a view of snapshot graphs.

        .. versionchanged:: 1.5

        Returns a dictionary view (was a tuple).

        :note: Alias to :attr:`~networkx_temporal.classes.TemporalGraph.graphs`.
        """
        return _SnapshotValues(_Snapshots(self))

    # -- Hidden methods and helpers --

    @wraps(temporal_degree)
    def total_degree(self, *args, **kwargs) -> list:
        return self.temporal_degree(*args, **kwargs)
    total_degree.__doc__ += "\n:meta private:"

    @wraps(temporal_in_degree)
    def total_in_degree(self, *args, **kwargs) -> list:
        return self.temporal_in_degree(*args, **kwargs)
    total_in_degree.__doc__ += "\n:meta private:"

    @wraps(temporal_out_degree)
    def total_out_degree(self, *args, **kwargs) -> list:
        return self.temporal_out_degree(*args, **kwargs)
    total_out_degree.__doc__ += "\n:meta private:"

    def _check_snapshot(self, G: Optional[StaticGraph] = None) -> StaticGraph:
        """ Returns ``G`` if it is valid as a snapshot, or a new empty snapshot if ``None``.
        """
        directed = self.is_directed()
        multigraph = self.is_multigraph()

        if G is None:
            G = getattr(nx, f"{'Multi' if multigraph else ''}{'Di' if directed else ''}Graph")()

        if not isinstance(G, (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph)):
            raise TypeError((f"Input must be a static NetworkX graph, received: {type(G)}."))

        if G.is_directed() != directed:
            raise ValueError(
                f"Received a{' directed' if G.is_directed() else 'n undirected'} graph, "
                f"but temporal graph is {'' if directed else 'un'}directed."
            )
        if G.is_multigraph() != multigraph:
            raise ValueError(
                f"Received a {'multi' if G.is_multigraph() else ''}graph, "
                f"but temporal graph is {'' if multigraph else 'not '}a multigraph."
            )
        return G

    def _interval(self, interval: Optional[Union[int, str, range, tuple]] = None) -> range:
        """ Returns snapshot positions within ``interval``: a position or index label, a ``range``,
        or a tuple of ``range`` arguments, where ``(t, t)`` returns snapshot ``t``.
        """
        positions = range(len(self))
        if interval is None:
            return positions
        if _is_int(interval) or isinstance(interval, str):
            self[interval]  # Raises as `TG[...]` if out of range or not in the index.
            i = positions[interval] if _is_int(interval) else self.index.index(interval)
            return range(i, i + 1)
        if isinstance(interval, range):
            return positions[interval.start:interval.stop:interval.step]
        if not _is_sequence(interval) or not all(map(_is_int, interval)):
            raise TypeError(
                "Argument `interval` must be a position, label, range, or tuple of positions."
            )
        if not 1 <= len(interval) <= 3:
            raise ValueError("Argument `interval` must have from one to three range arguments.")
        # Pair of equal positions returns the snapshot at that position.
        if len(interval) == 2 and interval[0] == interval[1]:
            return positions[interval[0]:interval[0] + 1 or None]
        return positions[slice(*interval)]


def _inherit_methods(G: StaticGraph) -> list[str]:
    """ Returns names of ``G`` attributes that are bound methods.
    """
    methods = []
    for name in dir(G):
        # if name.startswith("_") or name in dir(TemporalABC) or not callable(getattr(G, name)):
        if name.startswith("_") or not callable(getattr(G, name)) or name in dir(TemporalABC):
            continue
        try:
            attr = inspect.getattr_static(G, name)  # no descriptor/property triggering
        except AttributeError:
            continue
        if inspect.isroutine(attr) and not inspect.isbuiltin(attr):
            methods.append(name)
    return methods
