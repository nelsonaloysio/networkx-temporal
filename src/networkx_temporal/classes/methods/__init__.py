from .methods import (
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
)
from .networkx import (
    _wraps,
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
from .slice import _slice
