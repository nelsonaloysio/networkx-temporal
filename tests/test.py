#!/usr/bin/env python

import logging as log
from argparse import ArgumentParser
from io import BytesIO
from os import remove

import networkx as nx
import networkx_temporal as tx
import numpy as np
from networkx_temporal.generators.datasets import DATASETS
from networkx_temporal.typing import Literal, TemporalGraph
from networkx_temporal.utils.convert import FORMATS

from test_data import _COLLEGEMSG, _PUBMED, _SCHOOL, _TRAVIAN

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_LEVELS = Literal



def test_networkx_temporal(*args, **kwargs) -> None:
    log.info("test_networkx_temporal")
    test_dataset = kwargs.pop("test_dataset", [])
    test_convert = kwargs.pop("test_convert", [])

    if "all" in test_dataset:
        test_dataset = DATASETS
    if "all" in test_convert:
        test_convert = FORMATS

    TG = test_temporal_graph()
    test_copy_graph(TG)
    test_write_graph(TG)
    test_transform_graph(TG)
    test_degree()
    test_degree_vectors()
    test_dynamic_sbm()
    test_generators()
    test_events_multigraph()
    test_events_attrs()
    test_slice_views()
    test_supra_adjacency_subgraph()

    if test_dataset:
        for dataset in test_dataset:
            assert dataset in DATASETS, f"Unsupported dataset: '{dataset}' not in {DATASETS}"
            test_dataset_graph(dataset)

    if test_convert:
        for pkg in test_convert:
            assert pkg in FORMATS, f"Unsupported package: '{pkg}' not in {FORMATS}"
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
    assert tx.degree_centralization(TG) == [0, 1.0, 0.3333333333333333, 1.0]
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


def test_write_graph(TG) -> None:
    log.info("test_write_graph")
    # TG -> path -> TG
    log.info("TG -> path -> TG")
    tx.write_graph(TG, "temporal-graph.graphml.zip")
    TG_ = tx.read_graph("temporal-graph.graphml.zip")
    assert TG.order() == TG_.order()
    assert TG.size() == TG_.size()

    # TG -> file -> TG
    log.info("TG -> file -> TG")
    with open("temporal-graph.graphml.zip", "wb") as f:
        tx.write_graph(TG, f)
    with open("temporal-graph.graphml.zip", "rb") as f:
        TG_ = tx.read_graph(f)
    assert TG.order() == TG_.order()
    assert TG.size() == TG_.size()
    remove("temporal-graph.graphml.zip")

    # TG -> buffer -> TG
    log.info("TG -> buffer -> TG")
    bio = BytesIO()
    buffer = tx.write_graph(TG, bio)
    TG_ = tx.read_graph(bio)
    assert TG.order() == TG_.order()
    assert TG.size() == TG_.size()

    # TG -> bytes -> TG
    log.info("TG -> bytes -> TG")
    buffer = tx.write_graph(TG)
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
    assert TG.total_degree() == TG.temporal_degree()
    assert TG.total_degree(0, weight="weight") == TG.temporal_degree(0, weight="weight")
    for node in (0, 1, 2, 9):
        assert TG.temporal_degree(node) == sum(d for d in TG.degree(node) if d is not None)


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
    TG = tx.from_events(ETG, node_attrs=[{"a": {"x": x}} for x in (0, 1, 1)])
    assert [G.nodes["a"]["x"] for G in TG] == [0, 1]
    # Node attributes are shared across views.
    try:
        tx.from_events(ETG, as_view=True, node_attrs=[{"a": {"x": x}} for x in (0, 1, 1)])
        raise AssertionError("Expected ValueError for `as_view=True` with `node_attrs`.")
    except ValueError:
        pass
    # Edge attributes are kept for reversed node pairs.
    for directed in (False, True):
        TG = tx.from_events(ETG, directed=directed, edge_attrs=[{"w": w} for w in (0, 1, 2)])
        assert [sorted(w for _, _, w in G.edges(data="w")) for G in TG] == [[0], [1, 2]]
    ETG = [("a", "b", 0, 1.0), ("b", "a", 1, 0.0)]
    TG = tx.from_events(ETG, edge_attrs=[{"w": w} for w in (0, 1)])
    assert [sorted(w for _, _, w in G.edges(data="w", default=-1)) for G in TG] == [[0], [-1, 1]]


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
    TG.remove_nodes_from(tx.isolates(TG))
    assert TG.order(copies=False) == 4
    assert TG.size(copies=True) == 4
    assert tx.to_supra_adjacency_matrix(TG).sum() == 14
    assert tx.to_supra_adjacency_matrix(TG, interslice_couple="first").sum() == 16
    assert tx.to_supra_adjacency_matrix(TG, interslice_couple="all").sum() == 18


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
                        choices=["all"] + FORMATS,
                        default=[],
                        dest="test_convert",
                        help="Perform tests for the specified packages.",
                        nargs="+")

    parser.add_argument("--dataset",
                        choices=["all"] + DATASETS,
                        default=["collegemsg"],
                        dest="test_dataset",
                        help="Perform tests for the specified datasets.",
                        nargs="+")

    args = parser.parse_args()
    log_level = args.__dict__.pop("log_level")

    if log_level is not None:
        log.basicConfig(format=LOG_FORMAT, level=getattr(log, log_level.upper()))

    test_networkx_temporal(**vars(args))
