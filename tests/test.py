#!/usr/bin/env python

import io
import itertools
import json
import logging as log
import pickle
from argparse import ArgumentParser
from collections import Counter
from collections.abc import ItemsView, KeysView, ValuesView
from io import BytesIO
from os import remove
from sys import modules
from types import MappingProxyType, SimpleNamespace
from warnings import catch_warnings, simplefilter
from zipfile import ZipFile

import networkx as nx
import networkx_temporal as tx
import numpy as np
import pandas as pd
from networkx_temporal.typing import Literal, TemporalGraph
from networkx_temporal.readwrite.readwrite import _READERS, _WRITERS
from networkx_temporal.utils.convert import _FORMATS

from test_data import _COLLEGEMSG, _PUBMED, _SCHOOL, _TRAVIAN
_DATASETS = ["collegemsg", "pubmed", "school", "travian"]

# File formats with both a reader and a writer, from NetworkX or this package.
_FILE_FORMATS = sorted(
    {f[6:] for f in dir(nx) if f.startswith("write_") and hasattr(nx, f"read_{f[6:]}")}
    | (_READERS.keys() & _WRITERS.keys())
)

_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
_LOG_LEVELS = Literal


def _raises(func, error) -> bool:
    # Returns True if calling `func` raises `error`.
    try:
        func()
    except error:
        return True
    return False


def _unpack(ETG):
    """ Returns events, node attributes and edge attributes of ``to_events`` results. """
    return list(ETG), getattr(ETG, "node_attrs", None), getattr(ETG, "edge_attrs", None)


def test_networkx_temporal(*args, **kwargs) -> None:
    log.info("test_networkx_temporal")
    test_dataset = kwargs.pop("test_dataset", [])
    test_convert = kwargs.pop("test_convert", [])
    test_format = kwargs.pop("test_format", "graphml")

    if "all" in test_dataset:
        test_dataset = DATASETS
    if "all" in test_convert:
        test_convert = _FORMATS

    TG = test_temporal_graph()
    test_copy_graph(TG)
    test_write_graph(TG, test_format)
    test_transform_graph(TG)
    test_degree()
    test_getitem()
    test_dict_views()
    test_snapshot_index()
    test_index_files()
    test_read_graph_name()
    test_index_interval()
    test_restored_aliases()
    test_modularity_multislice_directed()
    test_unique_edges()
    test_degree_centrality()
    test_centralization()
    test_numeric_types()
    test_iterable_types()
    test_block_matrix()
    test_generator_types()
    test_unrolled_graph()
    test_unrolled_delta()
    test_leiden_backend()
    test_snap_attrs()
    test_draw_grid()
    test_draw_attr_colors()
    test_draw_layout_node_size()
    test_degree_vectors()
    test_dynamic_sbm()
    test_generators()
    test_events_multigraph()
    test_events_attrs()
    test_events_attrs_alignment()
    test_unrolled_edges_default()
    test_events_time()
    test_events_attrs_disk()
    test_slice_views()
    test_supra_adjacency_subgraph()
    test_isolates()

    if test_dataset:
        for dataset in test_dataset:
            assert dataset in _DATASETS, f"Unsupported dataset: '{dataset}' not in {_DATASETS}"
            test_dataset_graph(dataset)

    if test_convert:
        for pkg in test_convert:
            assert pkg in _FORMATS, f"Unsupported package: '{pkg}' not in {_FORMATS}"
            test_convert_graph(TG, pkg)

    print("All tests passed!")


def test_temporal_graph() -> TemporalGraph:
    log.info("test_temporal_graph")
    # temporal_graph
    TG = tx.temporal_graph(directed=True, multigraph=True)
    TG.add_edges_from([
        ("a", "b", {"time": 0}),
        ("a", "b", {"time": 1}),
        ("c", "b", {"time": 1}),
        ("d", "c", {"time": 2}),
        ("d", "e", {"time": 2}),
        ("a", "c", {"time": 2}),
        ("f", "e", {"time": 3}),
        ("f", "a", {"time": 3}),
        ("f", "b", {"time": 3}),
    ])
    assert TG.is_directed()
    assert TG.is_multigraph()
    assert tx.is_temporal_graph(TG)
    assert not tx.from_multigraph(TG).is_multigraph()
    assert tx.to_multigraph(tx.from_multigraph(TG)).is_multigraph()
    assert type(TG) == tx.TemporalMultiDiGraph
    TG = TG.slice(attr="time")
    order = TG.order()
    size = TG.size()
    assert len(TG.flatten()) == 1
    assert len(TG) == 4
    assert len(TG.slice(bins=2)) == 2
    assert TG.order() == [2, 3, 4, 4]
    assert TG.size() == [1, 2, 3, 3]
    assert TG.temporal_order() == TG.order(copies=False) == 6
    assert TG.temporal_size() == TG.size(copies=False) == 8
    assert TG.total_order() == TG.order(copies=True) == 13
    assert TG.total_size() == TG.size(copies=True) == 9
    assert TG.total_degree() == {"a": 4, "b": 4, "c": 3, "d": 2, "e": 2, "f": 3}
    assert TG.total_degree("a") == 4
    assert TG.total_in_degree("a") == 1
    assert TG.total_out_degree("a") == 3
    assert TG.total_degree() == TG.total_degree()
    assert TG.total_in_degree() == TG.total_in_degree()
    assert TG.total_out_degree() == TG.total_out_degree()
    assert tx.degree_centrality(TG, "a") == 0.8
    assert tx.degree_centralization(TG) == [None, 1.0, 0.3333333333333333, 1.0]
    assert list(TG.neighbors("c")) == [[], ['b'], [], []]
    assert list(tx.neighbors(TG, "c")) == ["b"]
    assert TG.to_directed().is_directed()
    assert not TG.to_undirected().is_directed()
    assert order == TG.order()
    assert size == TG.size()
    return TG


def test_copy_graph(TG) -> None:
    log.info("test_copy_graph")
    TG_ = TG.copy()
    TG_[-1].add_edge("g", "h")
    assert TG_.order()[-1] == TG.order()[-1] + 2
    assert TG_.size()[-1] == TG.size()[-1] + 1


def test_write_graph(TG, format: str = "graphml") -> None:
    log.info("test_write_graph (format: %s)", format)
    path = f"temporal-graph.{format}.zip"  # Format inferred from file name.

    # TG -> path -> TG
    log.info("TG -> path -> TG")
    tx.write_graph(TG, path)
    TG_ = tx.read_graph(path)
    assert TG.order() == TG_.order()
    assert TG.size() == TG_.size()

    # TG -> file -> TG
    log.info("TG -> file -> TG")
    with open(path, "wb") as f:
        tx.write_graph(TG, f)
    with open(path, "rb") as f:
        TG_ = tx.read_graph(f)
    assert TG.order() == TG_.order()
    assert TG.size() == TG_.size()
    remove(path)

    # TG -> buffer -> TG
    log.info("TG -> buffer -> TG")
    bio = BytesIO()
    buffer = tx.write_graph(TG, bio, format=format)
    TG_ = tx.read_graph(bio)
    assert TG.order() == TG_.order()
    assert TG.size() == TG_.size()

    # TG -> bytes -> TG
    log.info("TG -> bytes -> TG")
    buffer = tx.write_graph(TG, format=format)
    TG_ = tx.read_graph(buffer)
    assert TG.order() == TG_.order()
    assert TG.size() == TG_.size()


def test_transform_graph(TG) -> None:
    log.info("test_transform_graph")
    # TG -> G -> TG
    log.info("TG -> G -> TG")
    G = TG.to_static()
    TG_ = tx.from_static(G).slice(attr="time")
    assert TG.order() == TG_.order()
    assert TG.size() == TG_.size()

    # TG -> STG -> TG
    log.info("TG -> STG -> TG")
    STG = TG.to_snapshots()
    TG_ = tx.from_snapshots(STG)
    assert TG.order() == TG_.order()
    assert TG.size() == TG_.size()

    # TG -> ETG -> TG
    log.info("TG -> ETG -> TG")
    ETG = TG.copy().to_events()
    TG_ = tx.from_events(ETG)
    assert TG.order() == TG_.order()
    assert TG.size() == TG_.size()
    ETG = TG.copy().to_events(delta=int)
    TG_ = tx.from_events(ETG)
    assert TG.order() == TG_.order()
    assert TG.size() == TG_.size()
    ETG = TG.copy().to_events(delta=float)
    TG_ = tx.from_events(ETG)
    assert TG.order() == TG_.order()
    assert TG.size() == TG_.size()

    # TG -> UTG -> TG
    log.info("TG -> UTG -> TG")
    UTG = TG.to_unrolled()
    TG_ = tx.from_unrolled(UTG)
    assert TG.order() == TG_.order()
    assert TG.size() == TG_.size()


def test_degree() -> None:
    log.info("test_degree")

    def make(edges, nodes=None, directed=False, multigraph=False):
        # One snapshot per list of edges (u, v) or (u, v, weight); extra nodes per snapshot.
        TG = tx.temporal_graph(t=len(edges), directed=directed, multigraph=multigraph)
        for t, snapshot in enumerate(edges):
            for e in snapshot:
                TG[t].add_edge(e[0], e[1], **({"weight": e[2]} if len(e) > 2 else {}))
            TG[t].add_nodes_from((nodes or {}).get(t, []))
        return TG
    def as_dicts(degrees):
        # Degree views as dicts, keeping numbers and None as they are.
        return [d if d is None or np.isscalar(d) else dict(d) for d in degrees]

    # Node 0 in both snapshots; node 2 only at t=1; node 9 isolated at t=1.
    TG = make([[(0, 1, 1.5)], [(0, 1, 2.0), (0, 2, 0.5)]], nodes={1: [9]})
    # Per-snapshot degrees.
    assert as_dicts(TG.degree()) == [{0: 1, 1: 1}, {0: 2, 1: 1, 2: 1, 9: 0}]
    # Degree of a node, missing/isolated/unexisting/weighted nodes, and self-loops.
    assert TG.degree(0) == [1, 2]
    assert TG.degree(2) == [None, 1]
    assert TG.degree(9) == [None, 0]
    assert TG.degree(42) == [None, None]
    assert TG.degree(0, weight="weight") == [1.5, 2.5]
    assert make([[(0, 1, np.float64(1.5))]]).degree(0, weight="weight") == [1.5]
    assert make([[(0, 0)]]).degree(0) == [2]
    # Iterables and generators, skips missing nodes.
    for nbunch in ([0, 2], (0, 2), {0, 2}, range(0, 3, 2)):
        assert as_dicts(TG.degree(nbunch)) == [{0: 1}, {0: 2, 2: 1}]
    assert as_dicts(TG.degree(n for n in (0, 2))) == [{0: 1}, {0: 2, 2: 1}]
    assert as_dicts(TG.degree([0, 42])) == [{0: 1}, {0: 2}]
    # Tuple nodes, digraphs, multigraphs, and empty snapshots.
    T = make([[((0, 0), (0, 1))], [((0, 1), (1, 1))]])
    assert T.degree((0, 0)) == [1, None]
    assert as_dicts(T.degree([(0, 0), (1, 1)])) == [{(0, 0): 1}, {(1, 1): 1}]
    D = make([[(0, 1), (2, 1)], [(1, 0)]], directed=True)
    assert D.in_degree(1) == [2, 0]
    assert D.out_degree(1) == [0, 1]
    assert D.degree(1) == [2, 1]
    M = make([[(0, 1, 2.0), (0, 1, 3.0)], [(0, 1, 4.0)]], multigraph=True)
    assert M.degree(0) == [2, 1]
    assert M.degree(0, weight="weight") == [5.0, 4.0]
    E = make([[]])
    assert as_dicts(E.degree()) == [{}]
    # Degrees summed over snapshots.
    assert TG.temporal_degree() == {0: 3, 1: 2, 2: 1, 9: 0}
    assert TG.temporal_degree(0) == 3
    assert TG.temporal_degree(2) == 1
    assert TG.temporal_degree(42) is None
    assert TG.temporal_degree(0, weight="weight") == 4.0
    assert TG.temporal_degree(weight="weight") == {0: 4.0, 1: 3.5, 2: 0.5, 9: 0}
    for nbunch in ([0, 2], {0, 2}):
        assert TG.temporal_degree(nbunch) == {0: 3, 2: 1}
    assert TG.temporal_degree(n for n in (0, 2)) == {0: 3, 2: 1}
    assert D.temporal_in_degree(1) == 2
    assert D.temporal_out_degree(1) == 1
    assert D.temporal_degree(1) == 3
    assert M.temporal_degree() == {0: 3, 1: 3}
    assert M.temporal_degree(0, weight="weight") == 9.0
    assert E.temporal_degree() == {}
    # Static graphs return NetworkX degrees, raising for nodes not in the graph.
    G = nx.DiGraph([(0, 1)])
    for func, view in ((tx.degree, G.degree), (tx.in_degree, G.in_degree),
                       (tx.out_degree, G.out_degree)):
        assert dict(func(G)) == dict(view()) and func(G, 0) == view(0)
        assert _raises(lambda: func(G, 42), nx.NetworkXError)
    assert TG.total_degree() == TG.temporal_degree()
    assert TG.total_degree(0, weight="weight") == TG.temporal_degree(0, weight="weight")
    for node in (0, 1, 2, 9):
        assert TG.temporal_degree(node) == sum(d for d in TG.degree(node) if d is not None)


def test_getitem() -> None:
    log.info("test_getitem")
    TG = tx.temporal_graph(t=3)
    TG[0].add_edge(0, 1)
    TG[1].add_edge(1, 2)
    TG[2].add_edge(2, 3)

    # Positional slices return temporal graphs, as in pandas.
    assert TG[0:1].graphs == TG.graphs[0:1]
    assert TG[1:].graphs == TG[np.int64(1):].graphs == TG.graphs[1:]
    assert TG[::-1].graphs == TG.graphs[::-1]
    assert len(TG[5:]) == 0
    assert len(tx.temporal_graph(t=0)[0:1]) == 0
    # Index labels are kept, if set.
    TG.index = ["a", "b", "c"]
    assert TG[1:].index == ["b", "c"]
    assert TG[1:]["b"] is TG["b"] is TG[1]
    # Graph-level data is kept as a shallow copy.
    TG.name = "TG"
    assert TG[1:].name == "TG" and TG[1:].graph is not TG.graph
    # Slice bounds must be integers, as in Python lists.
    for t in (slice("a", "b"), slice("a", 2), slice(0, 1.0)):
        assert _raises(lambda: TG[t], TypeError)

    # Only integers, strings, and positional slices are accepted.
    for t in (1.0, True, None, [0]):
        assert _raises(lambda: TG[t], TypeError)
        assert _raises(lambda: TG.__setitem__(t, nx.Graph()), TypeError)


def test_dict_views() -> None:
    log.info("test_dict_views")
    TG = tx.temporal_graph(t=2)

    # Keys, values, and items are dictionary views, as in a dictionary of snapshots.
    keys, values, items = TG.keys(), TG.values(), TG.items()
    assert isinstance(keys, KeysView) and list(keys) == [0, 1] and 1 in keys
    assert isinstance(values, ValuesView) and list(values) == TG.graphs and TG[1] in values
    assert isinstance(items, ItemsView) and list(items) == [(0, TG[0]), (1, TG[1])]
    assert keys == {0, 1} and (1, TG[1]) in items and (1, nx.Graph()) not in items
    # Views reflect later changes to the temporal graph.
    TG.index = ["a", "b"]
    assert list(keys) == ["a", "b"] and "b" in keys and 1 not in keys
    assert dict(items)["b"] is TG["b"] and len(values) == 2

    # Index labels must be unique strings, as integers index snapshot positions.
    assert _raises(lambda: setattr(TG, "index", ["a", "a"]), ValueError)
    for index in ([1, 0], ["a", 0], ["a", 1.0]):
        assert _raises(lambda: setattr(TG, "index", index), TypeError)
    graphs = TG.graphs
    assert _raises(lambda: setattr(TG, "graphs", {1: graphs[0], 0: graphs[1]}), TypeError)
    assert TG.graphs is graphs and TG.index == ["a", "b"]


def test_snapshot_index() -> None:
    log.info("test_snapshot_index")
    TG = tx.temporal_graph(t=2)

    # Unset index labels are snapshot positions.
    assert TG.index == range(2) and _raises(lambda: TG["a"], IndexError)
    TG.index = range(2)
    assert TG.__dict__.get("_index") is None
    TG.add_snapshot()
    TG.insert(0)
    assert len(TG) == 4 and TG.index == TG.copy().index == range(4)

    # Labels are kept in sync with snapshots added or removed.
    TG.index = pd.Index(["a", "b", "c", "d"])
    assert TG.index == ["a", "b", "c", "d"]
    G = TG.add_snapshot(name="e")
    assert TG["e"] is G and TG.index == ["a", "b", "c", "d", "e"]
    assert TG.pop(0) is not G and TG.index == ["b", "c", "d", "e"]
    TG.remove_snapshot(G)
    assert TG.index == ["b", "c", "d"] and len(TG) == 3
    # Snapshots added without a name are labeled by graph name, which must be unique.
    TG.insert(0, nx.MultiGraph(name="a"))
    TG.add_snapshots_from([nx.MultiGraph(name="e"), nx.MultiGraph(name="f")])
    assert TG.index == ["a", "b", "c", "d", "e", "f"] and TG["f"] is TG[5]
    assert list(TG.keys()) == TG.index and TG["e"] is TG.graphs[4]
    assert _raises(lambda: TG.append(nx.MultiGraph(name=1)), TypeError)
    assert _raises(lambda: TG.append(nx.MultiGraph(name="b")), ValueError)
    # Labels given by name must be unique strings.
    assert _raises(lambda: TG.add_snapshot(name="b"), ValueError)
    assert _raises(lambda: TG.add_snapshot(name=1), TypeError)
    assert len(TG) == 6 and len(TG.index) == 6
    # Snapshots are removed by position or label, with their labels.
    G = TG["f"]
    assert TG.pop("f") is G and TG.pop(-2) is not G and TG.index == ["a", "b", "c", "e"]
    TG.remove_snapshot(TG["b"])
    assert TG.index == ["a", "c", "e"]
    assert _raises(lambda: TG.pop("z"), KeyError) and _raises(lambda: TG.pop(9), IndexError)
    # Labels not in the index raise as in a dictionary, and strings if the index is unset.
    assert _raises(lambda: TG["z"], KeyError) and _raises(lambda: TG.__setitem__("z", G), KeyError)
    assert _raises(lambda: tx.temporal_graph(t=1)["a"], IndexError)
    assert _raises(lambda: tx.temporal_graph(t=1).__setitem__("a", G), IndexError)
    # Snapshots set by position or label must be valid, keeping their labels.
    for H, error in ((None, TypeError), (nx.Graph(), ValueError), (nx.MultiDiGraph(), ValueError)):
        assert _raises(lambda: TG.__setitem__(0, H), error)
    H = nx.MultiGraph(name="new")
    TG["c"] = H
    assert TG["c"] is H and TG.index == ["a", "c", "e"]
    assert _raises(lambda: TG.remove_snapshot(nx.MultiGraph()), ValueError)
    assert len(TG) == 3
    # Slices and subgraphs keep labels.
    assert TG[1:].index == ["c", "e"] and TG.subgraph([0]).index == TG.index
    assert TG[3:].__dict__.get("_index") is None
    # Removing the last snapshot left unsets the index.
    [TG.pop() for _ in range(len(TG))]
    assert TG.__dict__.get("_index") is None and TG.index == range(0)

    # Some snapshots may be labeled, with others referred to by their position.
    TG = tx.temporal_graph(t=2)
    TG.add_snapshot(name="a")
    assert TG.index == [0, 1, "a"] and TG["a"] is TG[2] and TG[1] is TG.graphs[1]
    assert list(TG.keys()) == TG.index and all(TG[k] is G for k, G in TG.items())
    TG.append(TG.new_snapshot())  # Unlabeled if unnamed.
    G = TG.new_snapshot()
    G.name = "b"
    TG.insert(0, G)
    assert TG.index == ["b", 1, 2, "a", 4] and TG.copy().index == TG.index
    # Unlabeled snapshots are renumbered when sliced, as positions if no labels were set.
    assert TG[3:].index == ["a", 1] and TG[1:3].__dict__.get("_index") is None
    # Unlabeled snapshots are `None` or their position, as returned by the index.
    TG.index = TG.index
    assert TG.index == ["b", 1, 2, "a", 4]
    TG.index = [None, None, "c", None, None]
    assert TG.index == [0, 1, "c", 3, 4]
    # Removing the last label unsets the index.
    TG.pop("c")
    assert TG.__dict__.get("_index") is None and TG.index == range(4)
    TG = tx.temporal_graph(t=0)
    TG.add_snapshot(name="a")
    assert TG.index == ["a"] and TG["a"] is TG[0]
    # Labels are copied, and must all be strings; integers only as positions.
    TG = tx.temporal_graph(t=3)
    index = ["x", "y", "z"]
    TG.index = index
    index.append("w")
    assert TG.index == ["x", "y", "z"]
    for index in ([1, 2, 3], ["x", "y", 1], ["x", "y", ["z"]], [True, "y", "z"]):
        assert _raises(lambda: setattr(TG, "index", index), TypeError)
    assert TG.index == ["x", "y", "z"]
    assert _raises(lambda: tx.from_snapshots({2020: TG[0]}), TypeError)
    # NumPy strings are strings.
    TG.index = np.array(["a", "b", "c"])
    assert TG.index == ["a", "b", "c"] and TG["b"] is TG[1]

def test_index_files() -> None:
    log.info("test_index_files")
    TG = tx.temporal_graph(t=12)
    TG.name = "run_5"
    TG.index = ["a_1_b", None, None, "2020/01", None, None, None, "50%", None, None, "12 x", None]
    for t in range(12):
        TG[t].add_edge(f"n{t}", f"n{t+1}")

    # Labels are kept in file names, escaped if not allowed in paths.
    file = tx.write_graph(TG, format="graphml")
    names = ZipFile(BytesIO(file)).namelist()
    assert "run_5_0_a_1_b.graphml" in names and "run_5_1.graphml" in names
    assert "run_5_3_2020%2F01.graphml" in names and "run_5_7_50%25.graphml" in names
    # Labels are restored with snapshots in order, also with digits in names and labels.
    TG_ = tx.read_graph(BytesIO(file), format="graphml")
    assert TG_.index == TG.index and sorted(TG_[10]) == ["n10", "n11"]
    # Files without labels are read as unlabeled snapshots.
    TG.index = None
    file = tx.write_graph(TG, format="graphml")
    assert tx.read_graph(BytesIO(file), format="graphml").index == range(12)
    # Unrolled graphs keep labels of some snapshots.
    TG.index = [None, "b"] + [None] * 10
    assert tx.from_unrolled(tx.to_unrolled(TG)).index == TG.index


def test_index_interval() -> None:
    log.info("test_index_interval")
    TG = tx.temporal_graph(t=4)
    TG[1].add_edge(0, 1)
    TG[2].add_edge(0, 1)
    TG[3].add_edge(0, 1)

    # Intervals as positions or labels, ranges, or tuples of range arguments.
    assert TG.index_edge((0, 1)) == TG.index_node(0) == [1, 2, 3]
    assert TG.index_edge((0, 1), range(4)) == TG.index_node(0, range(-3, 10)) == [1, 2, 3]
    assert TG.index_node(0, range(1, 4, 2)) == TG.index_edge((0, 1), (1, 4, 2)) == [1, 3]
    assert TG.index_edge((0, 1), (0, 2)) == TG.index_node(0, [0, 2]) == [1]
    assert TG.index_node(0, (3,)) == TG.index_node(0, [3]) == [1, 2]  # Stop only.
    assert TG.index_node(0, (3, 4)) == TG.index_node(0, 3) == [3]
    assert TG.index_node(0, -1) == TG.index_node(0, (-1, 4)) == [3]
    assert TG.index_snapshot(TG[2], (0, 4)) == [2] and TG.index_snapshot(TG[2], (0, 2)) == []
    # Pairs of equal positions return the snapshot at that position.
    assert TG.index_node(0, (1, 1)) == [1] and TG.index_node(0, (-1, -1)) == [3]
    TG.index = ["a", "b", "c", "d"]
    assert TG.index_node(0, "c") == [2]
    # Empty intervals return no snapshots.
    assert TG.index_edge((0, 1), range(1, 1)) == TG.index_node(0, (2, 1)) == []
    assert TG.index_node(0, 0) == TG.index_node(0, [0]) == TG.index_node(0, (5, 9)) == []
    # Single positions and labels must exist, as in `TG[...]`.
    assert _raises(lambda: TG.index_node(0, 4), IndexError)
    assert _raises(lambda: TG.index_node(0, "z"), KeyError)
    for interval in ({0, 1}, (0, 1.0), ("a", "c"), ["c"], True):
        assert _raises(lambda: TG.index_node(0, interval), TypeError)
    for interval in ((), (0, 1, 2, 3), (0, 2, 0)):
        assert _raises(lambda: TG.index_node(0, interval), ValueError)


def test_restored_aliases() -> None:
    log.info("test_restored_aliases")
    TG = tx.example_sbm_graph()

    def deprecated(func, *args, **kwargs):
        """ Returns the output of a call, checking that it warns once with `DeprecationWarning`. """
        with catch_warnings(record=True) as warnings:
            simplefilter("always")
            result = func(*args, **kwargs)
        assert [w.category for w in warnings] == [DeprecationWarning], func
        return result

    # Names removed in 1.4 return the same values as their replacements.
    for method in ("jaccard", "intersect", "overlap", "dice", "geometric", "union"):
        assert deprecated(tx.temporal_node_matrix, TG, method=method) == \
            tx.temporal_node_similarity(TG, method=method)
        assert deprecated(tx.temporal_edge_matrix, TG, method=method) == \
            tx.temporal_edge_similarity(TG, method=method)
    union = tx.temporal_node_similarity(TG, method="union")
    assert all(v >= 1 for row in union for v in row)  # |A ∪ B| / |A|

    labels = [[i % 2 for i in range(G.order())] for G in TG]
    assert deprecated(tx.multislice_modularity, TG, labels, interslice_weight=0.5) == \
        tx.modularity_multislice(TG, labels, interslice_weight=0.5)

    adj = tx.to_scipy(TG.to_static())
    z = [i % 2 for i in range(adj.shape[0])]
    assert deprecated(tx.spectral_modularity, adj, z) == \
        tx.modularity_spectral(adj, z, directed=True)
    assert deprecated(tx.spectral_modularity, A=adj, communities=z, resolution=2.0) == \
        tx.modularity_spectral(adj, z, resolution=2.0, directed=True)

    # Neighbors across snapshots, in a single list: `temporal_` follows edge direction as in
    # version 1.4.5, and `all_temporal_` does not.
    TG_ = tx.from_events([("a", "b", 0), ("c", "a", 1), ("a", "b", 2)], directed=True)
    assert TG_.temporal_neighbors("a") == ["b"]
    assert sorted(TG_.all_temporal_neighbors("a")) == ["b", "c"]
    assert TG_.temporal_neighbors("z") == TG_.all_temporal_neighbors("z") == []
    TG_ = TG_.to_undirected()
    assert sorted(TG_.temporal_neighbors("a")) == sorted(TG_.all_temporal_neighbors("a")) == ["b", "c"]


def test_modularity_multislice_directed() -> None:
    log.info("test_modularity_multislice_directed")
    labels = {"a": 0, "b": 0, "c": 1, "d": 1}
    for directed in (True, False):
        TG = tx.temporal_graph(t=2, directed=directed, multigraph=False)
        for G in TG:
            G.add_edges_from([("a", "b"), ("c", "d")])
        # Couplings are counted once if directed, as edges, and twice otherwise.
        assert tx.modularity_multislice(TG, [labels, labels]) == 0.75


def test_unique_edges() -> None:
    log.info("test_unique_edges")
    for multigraph in (True, False):
        for directed in (True, False):
            TG = tx.temporal_graph(t=2, directed=directed, multigraph=multigraph)
            TG[0].add_edge("a", "b", w=1)
            TG[1].add_edge("b", "a", w=2)
            TG[1].add_edge("b", "c", w=3)
            # Unique edges are those of the flattened simple graph: (a, b) and (b, a) are
            # different if directed, or the same if undirected, keeping the first orientation.
            S = (nx.DiGraph if directed else nx.Graph)(TG.to_static())
            assert TG.temporal_size() == TG.size(copies=False) == S.size() == 3 - (not directed)
            edges = {("a", "b"), ("b", "c")} | ({("b", "a")} if directed else set())
            assert TG.temporal_edges(copies=False) == TG.edges(copies=False) == edges
            # Edge data of the last snapshot with each edge.
            data = {("a", "b"): 1 if directed else 2, ("b", "c"): 3}
            data.update({("b", "a"): 2} if directed else {})
            assert TG.temporal_edges(copies=False, data="w") == data
            if multigraph:
                assert TG.temporal_edges(copies=False, keys=True) == {(*e, 0) for e in edges}
            # Snapshots share the edge (a, b) only if undirected.
            assert tx.temporal_edge_similarity(TG)[0][1] == (0.0 if directed else 0.5)
    # Total degree sums interactions, including repeated ones.
    assert tx.degree(TG) == {"a": 2, "b": 3, "c": 1}


def test_degree_centrality() -> None:
    log.info("test_degree_centrality")
    TG = tx.temporal_graph(t=2)
    TG[0].add_edge(0, 1)
    TG[1].add_edge(1, 2)

    assert tx.degree_centrality(TG) == {0: 0.5, 1: 1.0, 2: 0.5}
    assert tx.degree_centrality(TG, 0) == 0.5
    assert tx.degree_centrality(TG, [0, 2]) == {0: 0.5, 2: 0.5}
    assert tx.degree_centrality(TG, (n for n in (0, 2))) == {0: 0.5, 2: 0.5}  # Generator.
    # Missing nodes are ignored, or None if a single node.
    assert tx.degree_centrality(TG, 42) is None
    assert tx.degree_centrality(TG, [0, 42]) == {0: 0.5}
    # Static graphs.
    G = nx.path_graph(3)
    assert tx.degree_centrality(G) == {0: 0.5, 1: 1.0, 2: 0.5}
    assert tx.degree_centrality(G, 0) == 0.5
    assert tx.degree_centrality(G, [0, 2]) == {0: 0.5, 2: 0.5}
    # Missing nodes raise for static graphs, as in NetworkX, unless in a list.
    assert _raises(lambda: tx.degree_centrality(G, 42), nx.NetworkXError)
    assert tx.degree_centrality(G, [0, 42]) == {0: 0.5}
    # Graphs with at most one node have centrality 1, as in NetworkX.
    for G in (nx.Graph(), nx.empty_graph(1), nx.empty_graph(1, create_using=nx.DiGraph)):
        assert tx.degree_centrality(G) == nx.degree_centrality(G)
        if G.is_directed():
            assert tx.in_degree_centrality(G) == nx.in_degree_centrality(G)
            assert tx.out_degree_centrality(G) == nx.out_degree_centrality(G)
    assert tx.degree_centrality(nx.empty_graph(1), 0) == 1
    TG = tx.temporal_graph(t=2)
    list(G.add_node("a") for G in TG)
    assert tx.degree_centrality(TG) == {"a": 1} and tx.degree_centrality(TG, "a") == 1
    assert tx.degree_centrality(tx.temporal_graph(t=2)) == {}


def test_centralization() -> None:
    log.info("test_centralization")
    c = [1, 2, 4]  # Sum of differences to maximum: 5.
    assert tx.centralization(c) == 5.0
    assert tx.centralization({"a": 1, "b": 2, "c": 4}) == 5.0
    assert tx.centralization(np.array(c)) == 5.0
    # Scalar as a number or values to reduce, i.e., sum of differences to maximum.
    assert tx.centralization(c, scalar=2) == tx.centralization(c, scalar=np.float64(2)) == 2.5
    for scalar in ([1, 3], (1, 3), {"a": 1, "b": 3}, np.array([1, 3])):
        assert tx.centralization(c, scalar=scalar) == 2.5
    # Maximum theoretical sum of differences is non-negative, and zero is undefined.
    for scalar in (0, 0.0, [], {}, [1, 1]):
        assert _raises(lambda: tx.centralization(c, scalar=scalar), ZeroDivisionError)
    assert _raises(lambda: tx.centralization(c, scalar=-1), ValueError)
    # Other centralities, e.g., betweenness with a star graph as the theoretical maximum.
    G, star = nx.path_graph(5), nx.star_graph(4)
    bc = nx.betweenness_centrality(G)
    expected = sum(max(bc.values()) - b for b in bc.values()) / (G.order() - 1)
    assert tx.centralization(bc, scalar=nx.betweenness_centrality(star)) == expected
    assert tx.centralization(bc, scalar=G.order() - 1) == expected
    assert tx.centralization(nx.betweenness_centrality(star), scalar=G.order() - 1) == 1.0
    assert tx.centralization([-1, 0, 2], scalar=10) == 0.5  # Negative centralities.
    # Trivial graphs have no degree centralization.
    assert tx.degree_centralization(nx.path_graph(2)) is None
    assert _raises(lambda: tx.centralization("abc"), TypeError)
    assert _raises(lambda: tx.centralization(c, scalar="ab"), TypeError)
    assert _raises(lambda: tx.centralization(c, scalar=True), TypeError)
    assert _raises(lambda: tx.centralization(np.array(5)), TypeError)  # A 0-d array.
    assert _raises(lambda: tx.centralization(c, scalar=np.array(2)), TypeError)
    assert _raises(lambda: tx.centralization({1, 1, 4}), TypeError)  # Unordered.


def test_numeric_types() -> None:
    log.info("test_numeric_types")
    i, f = np.int64, np.float32

    # NumPy integers and floats are accepted as Python integers and floats.
    TG = tx.temporal_graph(t=i(2), multigraph=False)
    assert len(TG) == 2
    assert TG[i(1)] is TG.graphs[1]
    TG.insert(i(0), nx.Graph())
    assert len(TG) == 3
    TS = tx.temporal_graph()
    TS.add_edges_from([(0, 1, {"t": 0}), (1, 2, {"t": 1}), (2, 3, {"t": 2})])
    assert len(TS.slice(bins=i(2))) == 2
    assert tx.is_events_graph([("a", "b", i(0))])
    assert tx.is_events_graph([("a", "b", 0, f(1.0))])
    assert tx.from_events([("a", "b", i(0)), ("b", "c", i(1))]).order() == [2, 2]
    assert tx.from_events([("a", "b", 0, f(1.0))]).size() == [1, 1]
    G = nx.path_graph(4)
    z = {0: 0, 1: 0, 2: 1, 3: 1}
    assert tx.modularity(G, z, resolution=np.float64(1.0)) == tx.modularity(G, z)
    assert tx.generators.generate_community_vector(i(2), k=i(2)).tolist() == [0, 0, 1, 1]
    assert len(tx.generators.generate_degree_vector(i(3), seed=i(0))) == 3

    # Booleans are not accepted as integers or floats.
    assert _raises(lambda: tx.temporal_graph(t=True), TypeError)
    assert _raises(lambda: TG.insert(True, nx.Graph()), TypeError)
    assert not tx.is_events_graph([("a", "b", True)])
    assert not tx.is_events_graph([("a", "b", 0, True), ("a", "b", 1, -1)])
    assert _raises(lambda: tx.from_events([("a", "b", 0, True)]), TypeError)
    assert _raises(lambda: tx.modularity(G, z, resolution=True), TypeError)
    assert _raises(lambda: tx.generators.generate_community_vector(True, k=2), TypeError)
    assert _raises(lambda: tx.generators.generate_degree_vector(True), TypeError)
    assert _raises(lambda: tx.generators.generate_degree_vector(3, seed=True), TypeError)


def test_iterable_types() -> None:
    log.info("test_iterable_types")
    TG = tx.temporal_graph(t=2)
    TG[0].add_edge("a", "b", w=1)
    TG[1].add_edge("b", "c", w=2)

    # Iterables other than lists are accepted.
    assert len(tx.compose_all((TG, TG))) == 4
    assert len(tx.compose_all(G for G in (TG, TG))) == 4
    assert TG.index_node("c", interval=(0, 2)) == [1]
    assert len(tx.generators.generate_degree_vector((3, 2), seed=0)) == 5
    assert len(tx.generators.generate_degree_vector(np.array([3, 2]), seed=0)) == 5
    events, node_attrs, _ = _unpack(tx.to_events(TG, node_attrs=(k for k in ["x"])))
    assert len(node_attrs) == 3 and len(events) == 2  # Two snapshots, and `_name`.
    # Clustering coefficients as any mapping, either shared or one per snapshot.
    coef = MappingProxyType({n: 1.0 for n in "abc"})
    assert tx.brokering_centrality(TG, coef) == tx.brokering_centrality(TG, (coef, coef))
    # Clustering coefficients per node as a Series or array, not per snapshot.
    G = nx.path_graph(3)
    coef = tx.brokering_centrality(G, {0: 1.0, 1: 0.5, 2: 1.0})
    assert tx.brokering_centrality(G, pd.Series([1.0, 0.5, 1.0])) == coef
    assert tx.brokering_centrality(G, np.array([1.0, 0.5, 1.0])) == coef

    # Strings are not accepted as iterables, and dictionaries not as attribute keys.
    assert _raises(lambda: tx.compose_all("ab"), TypeError)
    assert _raises(lambda: tx.compose_all(TG), TypeError)  # A single graph.
    assert _raises(lambda: TG.index_node("c", interval="01"), IndexError)  # Label, as in TG[...].
    assert _raises(lambda: tx.generators.generate_degree_vector("ab"), TypeError)
    assert _raises(lambda: tx.to_events(TG, node_attrs={"w": 1}), TypeError)
    assert _raises(lambda: tx.to_events(TG, edge_attrs={"w": 1}), TypeError)
    for attrs in (0, 5, np.False_):
        assert _raises(lambda: tx.to_events(TG, node_attrs=attrs), TypeError)

    # Mappings and sets are not accepted where order matters.
    assert _raises(lambda: tx.compose_all({"a": TG, "b": TG}), TypeError)
    assert _raises(lambda: tx.generators.generate_degree_vector({10: 3}), TypeError)
    assert _raises(lambda: tx.generators.generate_block_matrix(2, p={0: .9, 1: .8}), TypeError)
    assert _raises(lambda: tx.generators.generate_block_matrix(2, q={.1, .2}), TypeError)

    # False returns no attributes, and an empty list keeps the returned shape.
    assert list(tx.to_events(TG, node_attrs=False, edge_attrs=False)) == list(tx.to_events(TG))
    assert tx.to_events(TG, node_attrs=False, edge_attrs="w").edge_attrs == {"w": [1, 2]}
    events, node_attrs, edge_attrs = _unpack(tx.to_events(TG, node_attrs=[], edge_attrs="w"))
    assert node_attrs == {0: {"_index": [0, 1]}, 1: {"_index": [1, 2]}, "_name": ["a", "b", "c"]}
    assert edge_attrs == {"w": [1, 2]}
    # A static graph is accepted as a single snapshot.
    for G in (TG[1], nx.MultiGraph(TG[1])):
        assert _unpack(tx.to_events(G, edge_attrs="w")) == ([("b", "c", 0)], None, {"w": [2]})


def test_block_matrix() -> None:
    log.info("test_block_matrix")
    B = tx.generators.generate_block_matrix

    assert B(np.int64(2), p=np.float32(0.5)).shape == (2, 2)
    for p in ([0.9, 0.8], (0.9, 0.8), np.array([0.9, 0.8]), np.array(0.9)):
        assert B(2, p=p).shape == (2, 2)
    # Lengths of lists, tuples, and arrays must match the number of communities.
    for p in ([0.9], (0.9,), np.array([0.9])):
        assert _raises(lambda: B(2, p=p), ValueError)
        assert _raises(lambda: B(2, q=p), ValueError)
    assert _raises(lambda: B(2, p=np.float32(1.5)), ValueError)
    assert _raises(lambda: B(True), TypeError)


def test_generator_types() -> None:
    log.info("test_generator_types")
    g, i, f = tx.generators, np.int64, np.float64

    # Python and NumPy integers and floats are accepted where expected.
    assert g.generate_community_vector(i(2), k=i(2), seed=i(0)).tolist() == [0, 0, 1, 1]
    assert g.generate_community_vector((i(1), 2)).tolist() == [0, 1, 1]
    assert g.generate_community_matrix(i(1), k=2).shape == (2, 2)
    assert len(g.generate_degree_vector(5, min_degree=i(1), max_degree=i(3), phi=f(2), seed=0)) == 5
    assert g.generate_transition_matrix(i(2), eta=1, uniform_all=True).shape == (2, 2)
    assert g.community_matrix_from_vector(np.array([0, 1])).shape == (2, 2)
    rng = np.random.SeedSequence(0)
    assert len(g.transition_node_memberships((0, 1), np.eye(2), seed=rng)) == 2

    # Other types are not, including booleans as integers.
    for kwargs in ({"nodes": 2.0, "k": 2}, {"nodes": [2.0]}, {"nodes": "2"},
                   {"nodes": 2, "k": True}, {"nodes": 2, "k": 2, "seed": 1.5}):
        assert _raises(lambda: g.generate_community_vector(**kwargs), TypeError)
    for kwargs in ({"min_degree": 1.5}, {"max_degree": "3"}, {"alpha": True},
                   {"phi": "2"}, {"phi": 2, "mu": "3"}):
        assert _raises(lambda: g.generate_degree_vector(5, **kwargs), TypeError)
    for kwargs in ({"k": 2.0}, {"k": 2, "eta": "0.9"}, {"k": 2, "uniform_all": 1}):
        assert _raises(lambda: g.generate_transition_matrix(**kwargs), TypeError)
    assert _raises(lambda: g.generate_block_matrix(2, p="0.5"), TypeError)
    assert _raises(lambda: g.community_matrix_from_vector([0.0, 1.0]), TypeError)

    # Community vectors, non-empty and with non-negative labels; multiple vectors are stacked.
    assert g.community_matrix_from_vector((0, 2)).tolist() == [[1, 0, 0], [0, 0, 1]]
    assert g.community_matrix_from_vector([0, 1], [1, 1]).tolist() == [
        [1, 0], [0, 1], [0, 1], [0, 1]]
    assert _raises(lambda: g.community_matrix_from_vector(), TypeError)
    assert _raises(lambda: g.community_matrix_from_vector(np.eye(2, dtype=int)), TypeError)
    assert _raises(lambda: g.community_matrix_from_vector([0, 1], [0.0]), TypeError)
    for vector in ([], [0, -1]):
        assert _raises(lambda: g.community_matrix_from_vector(vector), ValueError)
        assert _raises(lambda: g.community_matrix_from_vector([0, 1], vector), ValueError)
    assert _raises(lambda: g.transition_node_memberships(0, np.eye(2)), TypeError)

    # Community sizes may be zero (empty communities), but not negative.
    assert g.generate_community_vector([0, 2]).tolist() == [1, 1]
    assert g.generate_community_matrix([2, 0]).tolist() == [[1, 0], [1, 0]]
    assert len(g.generate_degree_vector([0, 2], seed=0)) == 2
    assert len(g.generate_degree_vector(0)) == len(g.generate_degree_vector([0, 0])) == 0
    assert _raises(lambda: g.generate_community_vector([0, 0]), ValueError)
    for nodes in ([3, -2, 2], -3):
        assert _raises(lambda: g.generate_community_vector(nodes), ValueError)
        assert _raises(lambda: g.generate_degree_vector(nodes), ValueError)
    assert _raises(lambda: g.generate_community_vector(0, k=2), ValueError)


def test_unrolled_graph():
    log.info("testing_unrolled_graph...")

    def canon(TG, strip):
        """ Snapshots as comparable structures (multigraph keys, undirected pairs unordered). """
        out = []
        for G in TG:
            nodes = {str(n): ({} if strip else dict(d)) for n, d in G.nodes(data=True)}
            edges = Counter()
            it = G.edges(keys=True, data=True) if G.is_multigraph() else \
                ((u, v, 0, d) for u, v, d in G.edges(data=True))
            for u, v, k, d in it:
                pair = (str(u), str(v)) if G.is_directed() else tuple(sorted((str(u), str(v))))
                edges[(pair, k, () if strip else tuple(sorted(d.items())))] += 1
            out.append((nodes, edges))
        return out

    def times(UTG):
        """ Time steps of each node in the unrolled graph. """
        out = {}
        for node in UTG:
            n, t = node.rsplit("_", 1)
            out.setdefault(n, set()).add(int(t))
        return out

    for attrs in (None, False, True):
        for directed, multigraph, delta, copies, couplings, method in itertools.product(
            (True, False), (True, False), (0, 1, 2, "dur"), (None, "fill", "persist", "all"),
            (True, False), ("time_ordered", "edges"),
        ):
            config = (f"attrs={attrs}, directed={directed}, multigraph={multigraph}, delta={delta},"
                      f" copies={copies}, couplings={couplings}, method={method}")
            TG = tx.temporal_graph(t=5, directed=directed, multigraph=multigraph)
            # t=0: plain edge, isolated node, node with "_" in its label.
            TG[0].add_edge("a", "b", w=1, dur=1)
            TG[0].add_node("iso", color="red")
            TG[0].add_edge("x_y", "a", w=2, dur=2)
            # t=1: self-loop, reverse pair, node attribute.
            TG[1].add_edge("a", "a", w=3, dur=1)
            TG[1].add_edge("b", "c", w=4, dur=0)
            TG[1].add_edge("c", "b", w=5, dur=1)
            TG.nodes  # noqa
            TG[1].nodes["c"]["color"] = "blue"
            # t=2: empty snapshot (middle).
            # t=3: parallel edges if multigraph; edge reaching beyond the last snapshot with delta.
            TG[3].add_edge("a", "b", w=6, dur=1)
            TG[3].add_edge("a", "b", w=7, dur=2)
            TG[3].add_edge("d", "e", w=8, dur=3)
            # t=4: trailing empty snapshot.
            TG.index = ["s0", "s1", "s2", "s3", "s4"]
            UTG = TG.to_unrolled(delta=delta, node_copies=copies, edge_couplings=couplings,
                                 node_attrs=attrs, edge_attrs=attrs, method=method)

            # Node copies added, compared to the unrolled graph without any.
            expected = times(TG.to_unrolled(delta=delta, method=method))
            horizon = len(TG) + (3 if delta == "dur" else delta)
            if copies == "all":
                expected = {n: set(range(horizon)) for n in TG.temporal_nodes()}
            elif copies is not None:
                expected = {
                    n: set(range(min(ts), max(ts) + 1 if copies == "fill" else horizon))
                    for n, ts in expected.items()}
            assert times(UTG) == expected, f"node copies differ: {config}"
            # Couplings link consecutive copies; self-loops with `delta` are kept if not multigraph.
            n_couplings = sum(1 for *_, c in UTG.edges(data="utg_coupling") if c)
            pairs = [(n, *p) for n, ts in expected.items()
                     for p in zip(sorted(ts), sorted(ts)[1:])]
            loop = ("a", 1, 1 + (1 if delta == "dur" else delta))
            n_expected = len(pairs) - (loop in pairs and not multigraph) if couplings else 0
            assert n_couplings == n_expected, f"couplings differ: {config}"

            buf = io.BytesIO()
            nx.write_graphml(UTG, buf)
            buf.seek(0)
            UTG_file = nx.read_graphml(buf, force_multigraph=UTG.is_multigraph())

            strip = attrs is not True
            for via, UTG_ in (("memory", UTG), ("graphml", UTG_file)):
                RTG = tx.from_unrolled(UTG_)
                assert len(RTG) == len(TG), f"snapshot length differs: {config}, via={via}"
                assert list(RTG.index) == list(TG.index), f"index differs: {config}, via={via}"
                assert RTG.is_directed() == TG.is_directed(), f"directedness: {config}, via={via}"
                # NOTE: Returned graphs are multigraphs if the unrolled graph is.
                assert RTG.is_multigraph() == UTG_.is_multigraph()

                for t, (a, b) in enumerate(zip(canon(TG, strip), canon(RTG, strip))):
                    nodes, edges = a
                    if method == "edges":
                        # Nodes without copies at their time step are only restored from edges,
                        # with the attributes of their next copy, or of its snapshot if in one.
                        linked = {n for pair, *_ in edges for n in pair}
                        kept = {}
                        for n, d in nodes.items():
                            if f"{n}_{t}" in UTG:
                                kept[n] = d
                            elif n in linked:
                                r = next((r for r in range(t+1, horizon) if f"{n}_{r}" in UTG), None)
                                if r is None:
                                    kept[n] = {}
                                elif r < len(TG) and n in TG[r]:
                                    kept[n] = canon(TG, strip)[r][0][n]
                                else:
                                    kept[n] = d
                        nodes = kept
                    assert nodes == b[0], f"t={t} nodes: {nodes} != {b[0]} ({config}, via={via})"
                    assert edges == b[1], f"t={t} edges: {edges} != {b[1]} ({config}, via={via})"

    # Node copies are added in between snapshots only, or to all future ones.
    TG = tx.temporal_graph(t=5)
    TG[0].add_edge("a", "b")
    TG[2].add_edge("a", "c")
    assert times(TG.to_unrolled(node_copies="fill")) == {"a": {0, 1, 2}, "b": {0}, "c": {2}}
    assert times(TG.to_unrolled(node_copies="persist")) == {
        "a": {0, 1, 2, 3, 4}, "b": {0, 1, 2, 3, 4}, "c": {2, 3, 4}}

    # Node indices as any iterable, with unique labels for all nodes.
    for node_index in (["a", "b", "c"], ("a", "b", "c"), np.array(["a", "b", "c"])):
        UTG = TG.to_unrolled(node_index=node_index)
        assert dict(UTG.nodes(data="utg_node_index")) == {"a_0": 0, "b_0": 1, "a_2": 0, "c_2": 2}
    for node_index in (["a", "b"], ["a", "a", "b", "c"], [1, "1", "a", "b", "c"]):
        assert _raises(lambda: TG.to_unrolled(node_index=node_index), ValueError)


def test_leiden_backend() -> None:
    log.info("test_leiden_backend")
    # Temporal graphs are rejected before importing cuGraph, which supports only static graphs.
    TG = tx.example_sbm_graph()
    assert _raises(lambda: tx.leiden_communities(TG, backend="cugraph"), ValueError)
    # Edge weights are considered by `leidenalg`: strong edges pair nodes in the cycle differently.
    G = nx.cycle_graph(4)
    nx.set_edge_attributes(G, {(0, 1): 10, (1, 2): 1, (2, 3): 10, (0, 3): 1}, "weight")
    nx.set_edge_attributes(G, {(0, 1): 1, (1, 2): 10, (2, 3): 1, (0, 3): 10}, "w")
    for graph in (G, tx.from_snapshots([G, G])):
        for kwargs, pairs in (({}, [0, 0, 1, 1]), ({"weight": "w"}, [0, 1, 1, 0])):
            y = tx.leiden_communities(graph, backend="leidenalg", seed=0, **kwargs)
            for y in (y if graph is not G else [y]):
                assert [c == y[0] for c in y] == [c == 0 for c in pairs]
    # Missing weights are equal to 1, and `None` ignores them.
    del G[0][1]["weight"], G[2][3]["weight"]
    G[1][2]["weight"] = G[0][3]["weight"] = 10
    y = tx.leiden_communities(G, backend="leidenalg", seed=0)
    assert y[0] == y[3] != y[1] == y[2]
    H = G.copy()
    for *_, data in H.edges(data=True):
        data.clear()
    for seed in range(5):
        assert (tx.leiden_communities(G, backend="leidenalg", seed=seed, weight=None)
                == tx.leiden_communities(H, backend="leidenalg", seed=seed))


def test_unrolled_delta() -> None:
    log.info("test_unrolled_delta")
    TG = tx.temporal_graph(t=3, directed=True)
    TG[0].add_edge("a", "b", d=1)
    TG[1].add_edge("b", "c", d=np.int64(0))
    TG[2].add_edge("c", "a", d=2)

    def edges(UTG, coupling=False):
        return sorted((u, v) for u, v, c in UTG.edges(data="utg_coupling") if bool(c) == coupling)

    # Integer `delta`, including NumPy integers; `None` is the same as zero.
    assert edges(tx.to_unrolled(TG, delta=np.int64(1), method="time_ordered")) == \
        edges(tx.to_unrolled(TG, delta=1, method="time_ordered"))
    assert sorted(tx.to_unrolled(TG, delta=None, method="time_ordered").edges()) == \
        sorted(tx.to_unrolled(TG, method="time_ordered").edges())
    # Edge attribute as `delta`, with nodes in all snapshots coupled up to the largest value.
    UTG = tx.to_unrolled(TG, delta="d", method="time_ordered")
    assert edges(UTG) == [("a_0", "b_1"), ("b_1", "c_1"), ("c_2", "a_4")]
    assert edges(UTG, coupling=True) == [
        ("a_0", "a_2"), ("a_2", "a_4"), ("b_0", "b_1"), ("c_1", "c_2")]
    for node_copies in ("all", "fill", "persist"):
        UTG_ = tx.to_unrolled(TG, delta="d", node_copies=node_copies, method="time_ordered")
        assert UTG_.order() > UTG.order()
    # Undirected edges link both nodes to the later time step.
    UTG = tx.to_unrolled(TG.to_undirected(), delta=1, method="time_ordered")
    assert UTG.has_edge("a_0", "b_1") and UTG.has_edge("b_0", "a_1")
    # Time-ordered graph as in Kim & Anderson (2012), from the example in their Table I.
    TG_ = tx.temporal_graph(t=3, directed=True, multigraph=False)
    for t, edges_ in enumerate(([("A", "C")], [("A", "D"), ("B", "D")], [("B", "D"), ("C", "D")])):
        TG_[t].add_edges_from(edges_ + [(v, u) for u, v in edges_])
    UTG = tx.to_unrolled(TG_, delta=1, node_copies="all", method="time_ordered")
    assert UTG.order() == 4 * (3 + 1) and UTG.size() == 4 * 3 + 2 * 5
    assert nx.shortest_path(UTG, "A_0", "B_3") == ["A_0", "A_1", "D_2", "B_3"]
    # Only nodes linked by edges are added with `method='edges'`, and undirected edges once.
    UTG = tx.to_unrolled(TG, delta=1, method="edges", node_attrs=True)
    assert sorted(UTG) == ["a_0", "a_3", "b_1", "c_2"]
    assert sorted(n for n, c in UTG.nodes(data="utg_copy") if c) == ["a_3"]
    assert edges(UTG) == [("a_0", "b_1"), ("b_1", "c_2"), ("c_2", "a_3")]
    assert edges(UTG, coupling=True) == [("a_0", "a_3")]
    UTG = tx.to_unrolled(TG.to_undirected(), delta=1, method="edges")
    assert sorted(UTG) == ["a_0", "a_3", "b_1", "c_2"] and len(edges(UTG)) == 3
    TG_ = tx.temporal_graph(t=1)
    TG_[0].add_edge("a", "b")
    TG_[0].add_nodes_from([("a", {"x": 1}), "i"])  # Isolated node not added, attributes kept.
    UTG = tx.to_unrolled(TG_, method="edges", node_attrs=True)
    assert dict(UTG.nodes(data=True)) == {"a_0": {"x": 1}, "b_0": {}}
    assert _raises(lambda: tx.to_unrolled(TG, method="other"), ValueError)
    # Unrolled graphs map edges back to their original snapshots, for any `delta`.
    for directed, method in itertools.product((True, False), ("time_ordered", "edges")):
        TG_ = TG.to_directed() if directed else TG.to_undirected()
        edge = tuple if directed else frozenset  # Undirected edges in either order.
        for delta in (0, 1, 2, "d"):
            UTG = tx.to_unrolled(TG_, delta=delta, method=method)
            assert [{edge(e) for e in G.edges()} for G in tx.from_unrolled(UTG)] == [
                {edge(e) for e in G.edges()} for G in TG_]
    # Graphs unrolled up to v1.4.5 are restored from edges, without couplings or node copies.
    for delta in (0, 1):
        UTG = nx.MultiDiGraph(name="UnrolledTemporalGraph")
        UTG.add_edges_from([("a_0", f"b_{delta}"), ("b_1", f"c_{1 + delta}")])
        UTG.add_edges_from([("a_0", "a_1"), ("b_0", "b_1"), ("c_0", "c_1")], coupling=True)
        file = BytesIO(tx.write_graph(UTG, format="graphml"))
        for UTG_ in (UTG, tx.read_graph(file, format="graphml", force_multigraph=True)[0]):
            assert [(sorted(G), list(G.edges())) for G in tx.from_unrolled(UTG_)] == [
                (["a", "b"], [("a", "b")]), (["b", "c"], [("b", "c")])]
    # Files without graph attributes (GEXF) are not taken as such, keeping isolated nodes.
    TG_ = tx.temporal_graph(t=2, directed=True)
    TG_[0].add_edge("a", "b", coupling=True)
    TG_[1].add_edge("b", "c")
    TG_[1].add_node("i")
    for couplings in (True, False):
        UTG = tx.to_unrolled(
            TG_, edge_couplings=couplings, edge_attrs=True, method="time_ordered")
        UTG = tx.read_graph(BytesIO(tx.write_graph(UTG, format="gexf")), format="gexf")[0]
        assert "utg_snapshots" not in UTG.graph
        assert [(sorted(G), list(G.edges())) for G in tx.from_unrolled(UTG)] == [
            (["a", "b"], [("a", "b")]), (["b", "c", "i"], [("b", "c")])]
    # Edges are mapped from their earlier node, as undirected edges come in either order.
    UTG = nx.MultiGraph([("a_0", "b_1"), ("c_0", "b_1"), ("b_1", "d_2")])
    assert list(UTG.edges())[1] == ("b_1", "c_0")
    assert [set(map(frozenset, G.edges())) for G in tx.from_unrolled(UTG)] == [
        {frozenset("ab"), frozenset("bc")}, {frozenset("bd")}, set()]  # Node `d_2` not a copy.
    # Argument `delta` is deprecated and has no effect, with a warning.
    TG_ = tx.temporal_graph(t=3, directed=True)
    TG_[0].add_edge("a", "b", lag=1)
    TG_[1].add_edge("b", "c", lag=0)
    TG_[2].add_edge("c", "a", lag=2)
    UTG = tx.to_unrolled(TG_, delta="lag")
    for delta in (True, False, 1, "lag"):
        with catch_warnings(record=True) as warnings:
            simplefilter("always")
            R = tx.from_unrolled(UTG, delta=delta)
        assert [list(G.edges()) for G in R] == [list(G.edges()) for G in TG_]
        assert [w.category for w in warnings] == [DeprecationWarning]
    # Snapshots without nodes are kept, also in copies and files.
    TG_ = tx.temporal_graph(t=4, directed=True)
    TG_[1].add_edge("a", "b")
    TG_[2].add_edge("b", "c")
    for delta in (0, 2):
        UTG = tx.to_unrolled(TG_, delta=delta)
        file = BytesIO(tx.write_graph(UTG, format="graphml"))
        for UTG_ in (UTG, UTG.copy(), tx.read_graph(file, format="graphml")[0]):
            assert [list(G.edges()) for G in tx.from_unrolled(UTG_)] == [
                [], [("a", "b")], [("b", "c")], []]
    # Temporal graphs are restored, with isolated nodes, attributes, and index.
    TG_ = tx.temporal_graph(t=3, multigraph=True)
    TG_.index = ["x", "y", "z"]
    TG_[0].add_edge("a", "b", key="k", w=1)
    TG_[0].add_node("i", color="red")  # Isolated.
    TG_[1].add_edge("d", "d", w=2)
    for delta in (0, 1):
        UTG = tx.to_unrolled(
            TG_, delta=delta, node_copies="all", node_attrs=True, edge_attrs=True)
        assert UTG.graph["utg_index"] == '["x", "y", "z"]' and UTG.graph["utg_snapshots"] == 3
        # Also from files, if read as multigraphs (without parallel edges, read as graphs).
        file = BytesIO(tx.write_graph(UTG, format="graphml"))
        for UTG_ in (UTG, tx.read_graph(file, format="graphml", force_multigraph=True)[0]):
            R = tx.from_unrolled(UTG_)
            assert R.index == ["x", "y", "z"] and len(R) == 3
            assert [dict(G.nodes(data=True)) for G in R] == [
                dict(G.nodes(data=True)) for G in TG_]
            assert [list(G.edges(keys=True, data=True)) for G in R] == [
                list(G.edges(keys=True, data=True)) for G in TG_]
    # Nodes not in snapshots are marked as copies, such as edge targets in later time steps.
    UTG = tx.to_unrolled(TG_, delta=1, method="time_ordered")
    assert UTG.nodes["b_1"]["utg_copy"] and "utg_copy" not in UTG.nodes["a_0"]
    # Attributes are not kept by default.
    UTG = tx.to_unrolled(TG_, method="time_ordered")
    assert dict(UTG.nodes(data=True)) == {"a_0": {}, "b_0": {}, "i_0": {}, "d_1": {}}
    assert all(data == {} for *_, data in UTG.edges(data=True))
    # Attributes are kept if selected, as a string or list of strings.
    UTG = tx.to_unrolled(TG_, node_attrs="color", edge_attrs=["w"], method="time_ordered")
    assert UTG.nodes["i_0"]["color"] == "red" and UTG.edges["a_0", "b_0", "k"] == {"w": 1}
    for attrs in (1, {"w": 1}):
        assert _raises(lambda: tx.to_unrolled(TG_, node_attrs=attrs), TypeError)
        assert _raises(lambda: tx.to_unrolled(TG_, edge_attrs=attrs), TypeError)
    # Node labels are returned as strings, with a warning if not strings.
    with catch_warnings(record=True) as warnings:
        simplefilter("always")
        UTG = tx.to_unrolled(tx.from_events([(1, 2, 0)]))
    assert [w.category for w in warnings] == [UserWarning]
    assert list(tx.from_unrolled(UTG)[0]) == ["1", "2"]
    # Temporal graphs are returned as multigraphs only if the unrolled graph is, unless set.
    UTG = tx.to_unrolled(tx.temporal_graph(t=1, multigraph=False))
    assert not tx.from_unrolled(UTG).is_multigraph()
    assert tx.from_unrolled(UTG, multigraph=True).is_multigraph()
    assert tx.from_unrolled(tx.to_unrolled(tx.temporal_graph(t=1))).is_multigraph()
    TG_ = tx.temporal_graph(t=1)
    TG_[0].add_edges_from([("a", "b"), ("a", "b")])
    assert tx.from_unrolled(tx.to_unrolled(TG_))[0].size() == 2
    assert _raises(lambda: tx.from_unrolled(tx.to_unrolled(TG_), multigraph=False), ValueError)
    assert _raises(lambda: tx.from_unrolled(UTG, multigraph="yes"), TypeError)
    # Edge attributes without prefix are not taken as couplings.
    TG_ = tx.temporal_graph(t=1)
    TG_[0].add_edge("a", "b", coupling=True)
    R = tx.from_unrolled(tx.to_unrolled(TG_, edge_attrs=True))
    assert list(R[0].edges(data=True)) == [("a", "b", {"coupling": True})]

    # Only non-negative integers are accepted, as argument or attribute values.
    assert _raises(lambda: tx.to_unrolled(TG, delta=-1), ValueError)
    for delta in (True, False, 1.0):
        assert _raises(lambda: tx.to_unrolled(TG, delta=delta), TypeError)
    for value in (1.0, -1, None):
        TG[2].edges["c", "a", 0]["d"] = value
        assert _raises(lambda: tx.to_unrolled(TG, delta="d"), ValueError)
    # Edges without the attribute are not accepted either.
    del TG[2].edges["c", "a", 0]["d"]
    assert _raises(lambda: tx.to_unrolled(TG, delta="d"), ValueError)


def test_snap_attrs() -> None:
    log.info("test_snap_attrs")

    class Graph:
        # Records method calls in place of SNAP graph objects.
        def __init__(self):
            self.calls = []

        def __getattr__(self, name):
            return lambda *args: self.calls.append((name, *args))

    snap = SimpleNamespace(
        **{cls: SimpleNamespace(New=Graph) for cls in ("TNEANet", "TNGraph", "TUNGraph")}
    )
    G = nx.Graph()
    G.add_node(1, w=1, id=0)
    G.add_node(2, w=2.5, z=None)
    G.add_edge(1, 2, x=np.int64(1), y=[1])

    module, modules["snap"] = modules.get("snap"), snap
    try:
        calls = tx.utils.to_snap(G).calls
        calls_list = tx.utils.to_snap(G, node_attrs=["z"], edge_attrs=["x"]).calls
    finally:
        if module is None:
            modules.pop("snap")
        else:
            modules["snap"] = module

    # Node identifiers are strings, and attribute types are set from all values.
    assert ("AddStrAttrDatN", 0, "1", "id") in calls and ("AddFltAttrN", "w") in calls
    assert ("AddFltAttrDatN", 0, 1.0, "w") in calls and ("AddStrAttrDatN", 1, "None", "z") in calls
    # Node attribute named as the identifier is skipped, and edge attributes set on both directions.
    assert ("AddIntAttrN", "id") not in calls and ("AddIntAttrDatN", 0, 0, "id") not in calls
    assert ("AddIntAttrDatE", 0, 1, "x") in calls and ("AddIntAttrDatE", 1, 1, "x") in calls
    assert ("AddStrAttrDatE", 1, "[1]", "y") in calls
    # Only listed attributes are converted.
    assert not any(c[-1] in ("w", "y") for c in calls_list if len(c) > 1)
    assert ("AddStrAttrN", "z") in calls_list and ("AddIntAttrE", "x") in calls_list


def test_read_graph_name() -> None:
    log.info("test_read_graph_name")
    TG = tx.from_events([("a", "b", 0), ("b", "c", 1)])
    # Files are named after their path, but not byte data or buffers.
    tx.write_graph(TG, "named-graph.graphml.zip")
    try:
        assert tx.read_graph("named-graph.graphml.zip").name == "named-graph"
    finally:
        remove("named-graph.graphml.zip")
    assert tx.read_graph(tx.write_graph(TG, format="graphml")).name is None
    assert tx.read_graph(io.BytesIO(tx.write_graph(TG, format="graphml"))).name is None
    # Names may be set, or disabled with `False`.
    data = tx.write_graph(TG, format="graphml")
    assert tx.read_graph(data, name="custom").name == "custom"
    tx.write_graph(TG, "named-graph.graphml.zip")
    try:
        assert tx.read_graph("named-graph.graphml.zip", name="custom").name == "custom"
        assert tx.read_graph("named-graph.graphml.zip", name=False).name is None
    finally:
        remove("named-graph.graphml.zip")
    for name in (True, 1, ["a"]):
        assert _raises(lambda: tx.read_graph(data, name=name), TypeError)


def test_draw_grid() -> None:
    log.info("test_draw_grid")
    TG = tx.temporal_graph(t=2)

    # Rows and columns must be positive integers, checked before drawing.
    for kwargs in ({"nrows": 0}, {"ncols": -1}):
        assert _raises(lambda: tx.draw(TG, **kwargs), ValueError)
    for kwargs in ({"nrows": 2.0}, {"ncols": True}):
        assert _raises(lambda: tx.draw(TG, **kwargs), TypeError)
    # Layout is ignored with a warning if positions are set.
    pos = {n: (0, 0) for n in TG.nodes(copies=False)}
    with catch_warnings(record=True) as warnings:
        simplefilter("always")
        tx.draw(TG, pos=pos, layout="circular")
    assert [w.category for w in warnings] == [UserWarning]
    # Titles show index labels, or graph names of unlabeled snapshots.
    TG.index = [None, "b"]
    TG[0].graph["name"] = "a"
    assert [ax.get_title() for ax in tx.draw(TG, title=True).axes] == ["a", "b"]


def test_draw_attr_colors() -> None:
    log.info("test_draw_attr_colors")
    from matplotlib.colors import to_hex

    TG = tx.TemporalGraph(t=2)
    TG[0].add_edge("a", "b", kind="u")
    TG[1].add_edge("c", "b", kind="v")
    for t, groups in enumerate([{"a": 0, "b": 1}, {"c": 2, "b": 1}]):
        nx.set_node_attributes(TG[t], groups, "group")

    def colors(ax, i=0):
        return [to_hex(c) for c in ax.collections[i].get_facecolor()]

    def tab10(*values):
        import matplotlib as mpl
        return [to_hex(mpl.colormaps["tab10"](v)) for v in values]

    # Attribute values map to the same colors in every snapshot.
    a0, a1 = tx.draw(TG, node_color="group", edges=False).axes
    assert colors(a0) == tab10(0, 1)
    assert colors(a1) == tab10(2, 1)

    # Dictionaries of values, per-snapshot options, `cmap`, and `nodelist`.
    ax = tx.draw(TG[0], node_color={"a": "u", "b": "v"}, edges=False).axes[0]
    assert colors(ax) == tab10(0, 1)
    a0, a1 = tx.draw(TG, temporal_node_color=["group", "red"], edges=False).axes
    assert colors(a0) == tab10(0, 1)
    assert set(colors(a1)) == {to_hex("red")}
    ax = tx.draw(TG[0], node_color="group", cmap="Set1", edges=False).axes[0]
    assert colors(ax)[0] != tab10(0)[0]
    ax = tx.draw(TG[0], node_color="group", nodelist=["b"], edges=False).axes[0]
    assert colors(ax) == tab10(1)

    # Edge attributes, on undirected and multigraphs.
    for G in (TG, [nx.MultiDiGraph(TG[0]), nx.MultiDiGraph(TG[1])]):
        axes = tx.draw(G, edge_color="kind", nodes=False, arrows=False).axes
        assert [to_hex(ax.collections[0].get_color()[0]) for ax in axes] == tab10(0, 1)

    # Unknown names are still rejected by NetworkX.
    assert _raises(lambda: tx.draw(TG, node_color="missing"), ValueError)


def test_draw_layout_node_size() -> None:
    log.info("test_draw_layout_node_size")
    TG = tx.TemporalGraph(t=2)
    TG[0].add_edge("a", "b")
    TG[1].add_edge("c", "b")

    # Drawing sizes are not passed to layouts with a `node_size` argument of their own.
    for kwargs in ({"node_size": 10}, {"temporal_node_size": [10, 20]}):
        axes = tx.draw(TG, layout="forceatlas2", seed=0, **kwargs).axes
        assert [ax.collections[0].get_sizes()[0] for ax in axes] == (
            kwargs.get("temporal_node_size") or [10, 10])
    tx.draw(TG, "datashader", layout="forceatlas2", node_size=10, seed=0)

    # It may still be set for the layout.
    sizes = {n: 0.1 for n in "abc"}
    tx.draw(TG, layout="forceatlas2", node_size=10, layout_opts={"node_size": sizes}, seed=0)


def test_degree_vectors() -> None:
    d1 = tx.generators.generate_degree_vector(100, max_degree=20, seed=0)
    d2 = tx.generators.generate_degree_vector(100, max_degree=20, phi=6, seed=0)
    d3 = tx.generators.generate_degree_vector(100, max_degree=20, alpha=2, seed=0)
    assert sum(d1)/len(d1) == 10.7
    assert sum(d2)/len(d2) == 10.26
    assert sum(d3)/len(d3) == 3.2


def test_dynamic_sbm() -> None:
    log.info("test_dynamic_sbm")
    n, k = 5, 2
    TG = tx.generators.dynamic_stochastic_block_model(
        B=tx.generators.generate_block_matrix(k),
        z=tx.generators.generate_community_vector(n, k),
        d=tx.generators.generate_degree_vector(n*k, seed=0),
        transition_matrix=tx.generators.generate_transition_matrix(k, eta=0.9),
        t=2,
        seed=0,
    )
    clusters = [
        [len([i for i in community_t if i == c]) for c in set(community_t)]
        for community_t in [[c for n, c in G.nodes(data="community")] for G in TG]
    ]
    assert TG.order() == [10, 10]
    assert TG.order(copies=True) == 20
    assert TG.order(copies=False) == 10
    assert TG.size() == [17, 24]
    assert TG.size(copies=True) == 41
    assert TG.size(copies=False) == 20
    assert clusters == [[5, 5], [5, 5]]


def test_generators() -> None:
    log.info("test_generators")
    d = tx.generators.generate_degree_vector(10, max_degree=10, seed=0)
    assert d.tolist() == [9, 7, 6, 3, 4, 1, 1, 1, 2, 9]
    z = tx.generators.generate_community_vector(5, 2, shuffle=True, seed=0)
    assert z.tolist() == [0, 1, 0, 1, 0, 1, 1, 0, 1, 0]
    Z = tx.generators.generate_community_matrix(3, 2, shuffle=True, seed=0)
    assert Z.tolist() == [[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]
    B = tx.generators.generate_block_matrix(2, p=0.8, q=0.2)
    assert B.tolist() == [[0.8, 0.2], [0.2, 0.8]]
    tau = tx.generators.generate_transition_matrix(2, eta=[.6, .3], uniform_all=False)
    assert tau.tolist() == [[0.6, 0.4], [0.7, 0.3]]
    z_ = tx.generators.transition_node_memberships(z, tau, seed=0)
    assert z_.tolist() == [1, 0, 0, 0, 1, 1, 0, 1, 0, 1]
    Z_ = tx.generators.transition_node_memberships(Z, tau, seed=0)
    assert Z_.tolist() == [0, 0, 0, 0, 1, 1]


def test_events_multigraph() -> None:
    log.info("test_events_multigraph")
    ETG = [(1,2,0,1), (2,3,1,1), (1,2,2,-1)]
    TG = tx.from_events(ETG, multigraph=False)
    TG_multi = tx.from_events(ETG, multigraph=True)
    assert TG.order() == TG_multi.order() == [2, 3, 2]
    assert TG.size() == TG_multi.size() == [1, 2, 1]


def test_events_attrs() -> None:
    log.info("test_events_attrs")

    ETG = [("a", "b", 0), ("b", "a", 1), ("a", "c", 1)]
    # Node attributes are set per snapshot.
    TG = tx.from_events(ETG, node_attrs={0: {"a": {"x": 0}}, 1: {"a": {"x": 1}}})
    assert [G.nodes["a"]["x"] for G in TG] == [0, 1]
    # Node attributes are shared across views.
    node_attrs = {0: {"a": {"x": 0}}, 1: {"a": {"x": 1}}}
    assert _raises(lambda: tx.from_events(ETG, as_view=True, node_attrs=node_attrs), ValueError)
    # Edge attributes are kept for reversed node pairs.
    for directed in (False, True):
        TG = tx.from_events(ETG, directed=directed, edge_attrs=[{"w": w} for w in (0, 1, 2)])
        assert [sorted(w for _, _, w in G.edges(data="w")) for G in TG] == [[0], [1, 2]]
    # Edge attributes are set on every snapshot an event spans.
    ETG = [("a", "b", 0, 1.0), ("b", "a", 1, 0.0)]
    TG = tx.from_events(ETG, edge_attrs=[{"w": w} for w in (0, 1)])
    assert [sorted(w for _, _, w in G.edges(data="w")) for G in TG] == [[0], [0, 1]]


def test_events_attrs_alignment() -> None:
    log.info("test_events_attrs_alignment")
    # Edge attributes stay aligned with events when multigraph keys are not contiguous.
    G = nx.MultiGraph()
    for w in "abc":
        G.add_edge(0, 1, w=w)
    G.add_edge(1, 2, w="d")
    G.remove_edge(0, 1, key=1)
    assert _unpack(tx.to_events(G, edge_attrs="w")) == (
        [(0, 1, 0), (0, 1, 0), (1, 2, 0)], None, {"w": ["a", "c", "d"]})

    # Deletion events have no edge attributes, nor those of nodes removed along with the edge.
    TG = tx.temporal_graph(t=2)
    TG[0].add_edge("a", "b", w=1)
    TG[0].add_edge("b", "c", w=2)
    TG[1].add_edge("a", "b", w=3)
    for t, G in enumerate(TG):
        for n in G:
            G.nodes[n]["x"] = f"{n}{t}"
    events, node_attrs, edge_attrs = _unpack(tx.to_events(TG, delta=int, node_attrs="x", edge_attrs="w"))
    assert events[-1] == ("b", "c", 1, -1) and edge_attrs["w"][-1] is None
    assert node_attrs == {0: {"x": ["a0", "b0", "c0"], "_index": [0, 1, 2]},
                          1: {"x": ["a1", "b1"], "_index": [0, 1]}, "_name": list("abc")}
    # The same graph is reconstructed, also from a dictionary.
    for attrs in ("x", ["x"], True):
        events, node_attrs, _ = _unpack(tx.to_events(TG, delta=int, node_attrs=attrs))
        for node_attrs_ in (node_attrs, dict(node_attrs)):
            TG_ = tx.from_events(events, node_attrs=node_attrs_)
            assert [dict(G.nodes(data="x")) for G in TG_] == [dict(G.nodes(data="x")) for G in TG]

    # All attributes are returned as copies.
    _, node_attrs, edge_attrs = _unpack(tx.to_events(TG, node_attrs=True, edge_attrs=True))
    node_attrs[0]["x"][0], edge_attrs["w"][0] = None, None
    assert TG[0].nodes["a"]["x"] == "a0" and TG[0].edges["a", "b", 0]["w"] == 1

    # Node attributes per snapshot: isolates kept, times without edges skipped without a warning.
    TG = tx.temporal_graph(t=3, multigraph=False)
    TG[0].add_edge("a", "b")
    TG[0].add_node("i")
    TG[2].add_edge("b", "c")
    for t, G in enumerate(TG):
        for n in G:
            G.nodes[n]["x"] = t
    events, node_attrs, _ = _unpack(tx.to_events(TG, node_attrs="x"))
    assert node_attrs == {0: {"x": [0, 0, 0], "_index": [0, 1, 2]}, 1: {"x": [], "_index": []},
                          2: {"x": [2, 2], "_index": [1, 3]}, "_name": ["a", "b", "i", "c"]}
    events, node_attrs, _ = _unpack(tx.to_events(TG, node_attrs=["x"]))
    TG_ = tx.from_events(events, multigraph=False, node_attrs=node_attrs)
    assert [dict(G.nodes(data="x")) for G in TG_] == [{"a": 0, "b": 0, "i": 0}, {"b": 2, "c": 2}]
    TG[1].add_node("j", x=1)
    events, node_attrs, _ = _unpack(tx.to_events(TG, node_attrs=["x"]))
    with catch_warnings(record=True) as warnings:
        simplefilter("always")
        tx.from_events(events, multigraph=False, node_attrs=node_attrs)
    assert len(warnings) == 0


def test_unrolled_edges_default() -> None:
    log.info("test_unrolled_edges_default")
    # Only nodes linked by edges are added by default.
    TG = tx.temporal_graph(t=2, directed=True)
    TG[0].add_edge("a", "b")
    TG[0].add_nodes_from([("b", {"x": 1}), "i"])
    UTG = tx.to_unrolled(TG, delta=1, node_attrs=True)
    assert sorted(UTG) == ["a_0", "b_1"]
    # Attributes of nodes without a copy at their time step are kept on the next one.
    assert UTG.nodes["b_1"] == {"x": 1, "utg_copy": True}
    assert dict(tx.from_unrolled(UTG)[0].nodes(data=True)) == {"a": {}, "b": {"x": 1}}
    # A later node keeps its own attributes, which are also used for the previous step.
    TG[1].add_edge("b", "c")
    TG[1].add_node("b", x=2)
    TG_ = tx.from_unrolled(tx.to_unrolled(TG, delta=1, node_attrs=True))
    assert [G.nodes["b"] for G in TG_] == [{"x": 2}, {"x": 2}]


def test_events_time() -> None:
    log.info("test_events_time")
    for delta, last in ((None, ()), (int, (1,)), (float, (0.0,))):
        events = [("a", "b", t, *last) for t in (10, 20)]
        for as_view in (False, True):
            # Times are kept as index labels, not as an edge attribute.
            TG = tx.from_events(events, as_view=as_view)
            assert all(d == {} for G in TG for *_, d in G.edges(data=True))
            assert TG.index[0] == "10" and "20" in TG.index
    # Edge attributes named `time` are those of the graph.
    TG = tx.temporal_graph(t=2, directed=True)
    TG[0].add_edge("a", "b", time=10)
    TG[1].add_edge("a", "b", time=30)
    TG_ = tx.from_events(TG.to_events(edge_attrs=True))
    assert [list(G.edges(data="time")) for G in TG_] == [[("a", "b", 10)], [("a", "b", 30)]]


def test_events_attrs_disk() -> None:
    log.info("test_events_attrs_disk")

    def snapshots(TG):
        return [(dict(G.nodes(data=True)), sorted(G.edges())) for G in TG]

    for nodes in (("a", "b", "c", "i"), (1, 2, 3, 4)):
        a, b, c, i = nodes
        TG = tx.temporal_graph(t=4)
        for t, G in enumerate(TG):
            G.add_edge(a, b)
            G.add_nodes_from([(a, {"x": t}), (b, {"y": [t]})])
        TG[0].add_edge(b, c)
        TG[1].add_node(i, x="isolate")

        for delta in (None, int, float):
            events, node_attrs, _ = _unpack(tx.to_events(TG, delta=delta, node_attrs=True))
            # JSON, with one row per snapshot and node.
            events_, rows = json.loads(json.dumps([events, list(node_attrs.items())]))
            from_json = dict(rows)
            # Restored exactly, with isolates and trailing snapshots without edge changes.
            for attrs in (node_attrs, dict(node_attrs), from_json,
                          pickle.loads(pickle.dumps(node_attrs))):
                assert snapshots(tx.from_events(events_, node_attrs=attrs)) == snapshots(TG)
            # Formats that would change the graph are not accepted.
            values = list(node_attrs.values())
            for attrs in (
                list(node_attrs), values, list(node_attrs.items()),
                [dict(node_attrs[t]) for t in range(4)], (ns for ns in node_attrs.values()), dict(enumerate("abcd")), str(node_attrs), True, [],
                json.loads(json.dumps(dict(node_attrs))),  # Times as strings.
            ):
                assert _raises(lambda: tx.from_events(events, node_attrs=attrs), TypeError)
            if a == 1:  # Nodes as strings.
                attrs = {**node_attrs, "_name": [str(n) for n in node_attrs["_name"]]}
                assert _raises(lambda: tx.from_events(events, node_attrs=attrs), TypeError)

    # A single event, whose edge lasts up to the last snapshot with node attributes.
    assert len(tx.from_events([("a", "b", 0, 1)])) == 1
    assert len(tx.from_events([("a", "b", 0, 1)], node_attrs={2: {"a": {"x": 1}}})) == 1

    # Events and node attributes from generators.
    ETG = tx.generators.dynamic_sbm(
        tx.generate_block_matrix(2, .5, .1), [0] * 5 + [1] * 5, t=3, as_events=True, seed=0)
    E, X = list(ETG), ETG.node_attrs
    assert repr(ETG) == "EventList(%d events, node_attrs=True, edge_attrs=False)" % len(E)
    assert snapshots(tx.from_events(ETG)) == snapshots(tx.from_events(E, node_attrs=X))
    assert _raises(lambda: tx.from_events(E, node_attrs=E), TypeError)

    # Events with optional attributes; edge attributes need one element per event.
    ETG = tx.classes.EventList([("a", "b", 0)], {0: {"a": {"x": 1}}}, {"w": [5]})
    assert _unpack(ETG) == ([("a", "b", 0)], {0: {"a": {"x": 1}}}, {"w": [5]})
    assert _unpack(tx.classes.EventList([("a", "b", 0)]))[1:] == (None, None)
    G = tx.from_events(ETG)[0]
    assert G.nodes["a"] == {"x": 1} and list(G.edges(data="w")) == [("a", "b", 5)]
    # Explicit arguments take precedence over those of the object.
    assert tx.from_events(ETG, edge_attrs=[{"w": 1}])[0].edges["a", "b", 0]["w"] == 1
    # Behaves as a list of events.
    ev = [("a", "b", 0), ("b", "c", 1)]
    ETG = tx.classes.EventList(ev)
    assert list(ETG) == ETG == ev and len(ETG) == 2 and ETG[1] == ("b", "c", 1)
    assert type(ETG[:1]) is list
    assert pickle.loads(pickle.dumps(ETG)).node_attrs is None
    # Requested attributes are kept, even if empty.
    empty = tx.to_events(tx.temporal_graph(t=2), node_attrs=True, edge_attrs=True)
    assert repr(empty) == "EventList(0 events, node_attrs=True, edge_attrs=True)"
    assert _raises(lambda: tx.classes.EventList([("a", "b", 0)], edge_attrs=[]), ValueError)
    assert _raises(lambda: tx.classes.EventList([("a", "b", 0)], edge_attrs={"w": []}), ValueError)
    # Edge attributes need one value per event, as a list or in columns, instead of dropping events.
    ev = [("a", "b", 0), ("b", "c", 1)]
    for edge_attrs in ([{"w": 1}], [{"w": 1}] * 3, {"w": [1]}, {"w": [1, 2, 3]}):
        assert _raises(lambda: tx.from_events(ev, edge_attrs=edge_attrs), ValueError)
    assert tx.from_events(ev, edge_attrs=({"w": 1}, {"w": 2}))[1].size() == 1
    # Positions in `_index` need the nodes in `_name`.
    assert _raises(lambda: tx.from_events([("a", "b", 0)], node_attrs={0: {"_index": [0]}}), TypeError)
    assert tx.from_events([("a", "b", 0)], node_attrs={0: {"x": [1], "_index": [1]}, "_name": ["a", "b"]}
                          )[0].nodes["b"] == {"x": 1}
    # Edge attributes in columns are restored, without those an event lacks.
    TG = tx.temporal_graph(t=2)
    TG[0].add_edge("a", "b", w=1)
    TG[1].add_edge("a", "b", w=2, z="x")
    ETG = tx.to_events(TG, edge_attrs=True)
    assert ETG.edge_attrs == {"w": [1, 2], "z": [None, "x"]}
    TG_ = tx.from_events(ETG)
    assert [[(d.get("w"), d.get("z")) for *_, d in G.edges(data=True)] for G in TG_] == [
        [(1, None)], [(2, "x")]]
    # Events only are returned as a list, unless attributes are requested.
    TG = tx.temporal_graph(t=2)
    TG[0].add_edge("a", "b", w=1)
    assert type(tx.to_events(TG)) is list
    assert tx.to_events(TG, node_attrs=True).node_attrs == {
        0: {"_index": [0, 1]}, 1: {"_index": []}, "_name": ["a", "b"]}
    assert tx.to_events(TG, edge_attrs="w").node_attrs is None
    # Isolates are kept with `isolates=True`, also without node attributes.
    TG = TG.copy()
    TG[0].add_node("i")
    ETG = tx.to_events(TG, isolates=True)
    assert list(ETG) == [("a", "b", 0)] and ETG.node_attrs == {
        0: {"_index": [0, 1, 2]}, 1: {"_index": []}, "_name": ["a", "b", "i"]}
    assert [sorted(G) for G in tx.from_events(ETG)] == [["a", "b", "i"]]
    assert [sorted(G) for G in tx.from_events(tx.to_events(TG))] == [["a", "b"]]
    assert tx.to_events(TG, isolates=True, edge_attrs="w").edge_attrs == {"w": [1]}
    # Generated events without isolates match the generated graph.
    B, z = tx.generate_block_matrix(2, .15, .02), [0] * 15 + [1] * 15
    for kw in ({}, {"isolates": False}):
        TG = tx.generators.dynamic_sbm(B, z, t=3, seed=0, **kw)
        ETG = tx.generators.dynamic_sbm(B, z, t=3, seed=0, as_events=True, **kw)
        assert [dict(G.nodes(data="community")) for G in tx.from_events(ETG)
                ] == [dict(G.nodes(data="community")) for G in TG]


def test_slice_views() -> None:
    log.info("test_slice_views")
    edges = [("a", "b", 0), ("b", "a", 0), ("a", "b", 1), ("c", "b", 1),
             ("c", "c", 2), ("d", "a", 2), ("a", "d", 3), ("b", "e", 3)]

    for directed in (False, True):
        for multigraph in (False, True):
            TG = tx.temporal_graph(directed=directed, multigraph=multigraph)
            TG.add_nodes_from((n, {"label": n.upper()}) for n in "abcde")
            TG.add_edges_from((u, v, {"time": t}) for u, v, t in edges)
            # Copies (default) are equal to views.
            for bins in (None, 2):
                views = TG.slice(attr="time", bins=bins, as_view=True)
                copies = TG.slice(attr="time", bins=bins)
                assert views.index == copies.index
                assert views.order() == copies.order()
                assert views.size() == copies.size()
                assert all(G.adj == H.adj and G.nodes == H.nodes and G.graph == H.graph
                           for G, H in zip(views, copies))
                assert all(nx.is_frozen(G) for G in views)
                assert not any(nx.is_frozen(H) for H in copies)
            # Copies have independent node attributes.
            copies[0].nodes["a"]["label"] = "Z"
            assert copies[1].nodes["a"]["label"] == "A"


def test_supra_adjacency_subgraph() -> None:
    log.info("test_supra_adjacency_subgraph")
    TG = tx.generators.example_sbm_graph()
    TG = TG.subgraph([0, 1, 2, 12]).copy()
    TG.remove_nodes_from(list(tx.isolates(TG)))
    assert TG.order(copies=False) == 4
    assert TG.size(copies=True) == 4
    assert tx.to_supra_adjacency_matrix(TG).sum() == 14
    assert tx.to_supra_adjacency_matrix(TG, interslice_couple="first").sum() == 16
    assert tx.to_supra_adjacency_matrix(TG, interslice_couple="all").sum() == 18


def test_isolates() -> None:
    log.info("test_isolates")
    TG = tx.temporal_graph(3, multigraph=False)
    TG[0].add_edge(1, 2)
    TG[1].add_nodes_from([5, 9])
    TG[2].add_edge(5, 6)
    TG[2].add_node(9)
    assert [sorted(n) for n in tx.isolates(TG)] == [[], [5, 9], [9]]
    assert [sorted(n) for n in TG.isolates()] == [[], [5, 9], [9]]
    assert sorted(tx.isolates(TG, "any")) == [5, 9]
    assert sorted(tx.isolates(TG, any)) == [5, 9]
    assert list(tx.isolates(TG, "all")) == [9]
    assert list(tx.isolates(TG[1])) == [5, 9]
    assert list(tx.isolates(tx.temporal_graph(0), "all")) == []
    assert _raises(lambda: list(tx.isolates(TG, "some")), ValueError)


def test_dataset_graph(dataset) -> None:
    if dataset == "collegemsg":
        log.info("test_datasets: collegemsg_graph")
        TG = tx.generators.collegemsg_graph()
        assert TG.order() == _COLLEGEMSG["order"]
        assert TG.size() == _COLLEGEMSG["size"]
    if dataset == "pubmed":
        log.info("test_datasets: pubmed_graph")
        TG = tx.generators.pubmed_graph()
        # TG = tx.generators.pubmed_graph(features=True).flatten()
        assert TG.order() == _PUBMED["order"]
        assert TG.size() == _PUBMED["size"]
    if dataset == "school":
        log.info("test_datasets: school")
        TG = tx.generators.school_graph()
        assert TG.order() == _SCHOOL["order"]
        assert TG.size() == _SCHOOL["size"]
    if dataset == "travian":
        log.info("test_datasets: travian_graph")
        TG = tx.generators.travian_graph()
        assert TG.order() == _TRAVIAN["order"]
        assert TG.size() == _TRAVIAN["size"]


def test_convert_graph(TG, pkg) -> None:
    log.info("test_convert_graph")
    # TG -> graph
    log.info("TG -> %s", pkg)
    tx.convert(TG, to=pkg)
    G = tx.to_static(TG)
    log.info("G -> %s", pkg)
    tx.convert(G, to=pkg)


if __name__ == "__main__":
    parser = ArgumentParser()

    parser.add_argument("--log-level",
                        choices=["debug", "info", "warning", "error", "critical"],
                        default="info",
                        help="Set the logging level.")

    parser.add_argument("--convert",
                        choices=["all"] + _FORMATS,
                        default=["igraph"],
                        dest="test_convert",
                        help="Perform tests for the specified packages.",
                        nargs="+")

    parser.add_argument("--format",
                        choices=_FILE_FORMATS,
                        default="graphml",
                        dest="test_format",
                        help="File format to write and read graphs with.")

    parser.add_argument("--dataset",
                        choices=["all"] + _DATASETS,
                        default=["collegemsg"],
                        dest="test_dataset",
                        help="Perform tests for the specified datasets.",
                        nargs="+")

    args = parser.parse_args()
    log_level = args.__dict__.pop("log_level")

    if log_level is not None:
        log.basicConfig(format=_LOG_FORMAT, level=getattr(log, log_level.upper()))

    test_networkx_temporal(**vars(args))
