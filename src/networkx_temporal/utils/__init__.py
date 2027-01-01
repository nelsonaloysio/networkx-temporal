"""
Utility functions and helpers for static and temporal graphs.

.. rubric:: Summary -- Graph operations

.. autosummary::

    combine_snapshots
    from_adjacency_matrix
    from_edgelist
    map_to_offsets
    propagate_snapshots
    temporal_edge_similarity
    temporal_node_similarity
    to_adjacency_matrix
    to_supra_adjacency_matrix

.. rubric:: Graph type checks

.. autosummary::

    is_events_graph
    is_events_multigraph
    is_frozen_graph
    is_static_graph
    is_temporal_graph
    is_unrolled_graph

.. rubric:: Node and edge attributes

.. autosummary::

    get_edge_attributes
    get_node_attributes
    get_unique_edge_attributes
    get_unique_node_attributes
    map_attr_to_edges
    map_attr_to_nodes
    map_edge_attr_to_nodes
    map_node_attr_to_edges
    map_partitions_to_edges
    map_partitions_to_nodes
    partition_edges
    partition_nodes

.. rubric:: Conversion functions

.. autosummary::

    convert.convert
    from_numpy
    from_pandas
    from_scipy
    to_cugraph
    to_cupy
    to_dgl
    to_dynetx
    to_graph_tool
    to_igraph
    to_networkit
    to_numpy
    to_pandas
    to_scipy
    to_snap
    to_stellargraph
    to_teneto
    to_torch_geometric

.. note::

    The :func:`convert.convert` function is available through the
    :class:`~networkx_temporal.classes.TemporalGraph` method
    :meth:`~networkx_temporal.classes.TemporalGraph.convert`, and supports converting static and
    temporal graphs to and from the supported libraries above.

    For example, passing ``'igraph'`` calls :func:`~networkx_temporal.utils.to_igraph`
    on the :func:`~networkx_temporal.generators.example_sbm_graph` loaded below:

    .. code-block:: python

        >>> import networkx_temporal as tx
        >>>
        >>> TG = tx.example_sbm_graph()
        >>> print(TG)

        TemporalMultiGraph (t=3) with 75 nodes and 620 edges

    .. code-block:: python

        >>> TG_igraph = TG.convert("igraph")
        >>> TG_igraph

        [<igraph.Graph at 0x132ea8050>,
         <igraph.Graph at 0x132ea8170>,
         <igraph.Graph at 0x132ea8290>]

    Or converting the static graph obtained aggregating all snapshots after calling
    :func:`~networkx_temporal.transform.to_static`:

    .. code-block:: python

        >>> G = TG.to_static()
        >>> G_igraph = tx.convert(G, "igraph")
        >>> G_igraph

        <igraph.Graph at 0x132dbcb90>

-----

.. rubric:: Functions
"""

from .adjacency import from_adjacency_matrix
from .convert.cugraph import to_cugraph  # to_pylibcugraph
from .convert.cupy import to_cupy
from .convert.dgl import to_dgl
from .convert.dynetx import to_dynetx
from .convert.graph_tool import to_graph_tool
from .convert.igraph import to_igraph
from .convert.networkit import to_networkit
from .convert.numpy import from_numpy, to_numpy
from .convert.pandas import from_pandas, to_pandas
from .convert.scipy import from_scipy, to_scipy
from .convert.snap import to_snap
from .convert.stellargraph import to_stellargraph
from .convert.teneto import to_teneto
from .convert.torch_geometric import to_torch_geometric
from .edges import (
    from_edgelist,
    get_edge_attributes,
    get_unique_edge_attributes,
    map_attr_to_edges,
    map_edge_attr_to_nodes,
    map_partitions_to_edges,
    partition_edges,
)
from .graph import (
    combine_snapshots,
    map_to_offsets,
    propagate_snapshots,
    to_adjacency_matrix,
    to_supra_adjacency_matrix,
    temporal_edge_matrix,
    temporal_edge_similarity,
    temporal_node_matrix,
    temporal_node_similarity,
    temporal_split,
)
from .nodes import (
    get_node_attributes,
    get_unique_node_attributes,
    map_attr_to_nodes,
    map_node_attr_to_edges,
    map_partitions_to_nodes,
    partition_nodes,
)
from .types import (
    is_events_graph,
    is_events_multigraph,
    is_frozen,
    is_frozen_graph,
    is_static_graph,
    is_temporal_graph,
    is_unrolled_graph,
    _is_int,
    _is_float,
    _is_number,
    _is_iterable,
    _is_ordered_iterable,
    _is_sequence,
)

__all__ = (
    "combine_snapshots",
    "is_events_graph",
    "is_events_multigraph",
    "is_frozen",
    "is_frozen_graph",
    "is_static_graph",
    "is_temporal_graph",
    "is_unrolled_graph",
    "map_to_offsets",
    "propagate_snapshots",
    "temporal_edge_matrix",
    "temporal_edge_similarity",
    "temporal_node_matrix",
    "temporal_node_similarity",
    "temporal_split",
    "from_adjacency_matrix",
    "from_edgelist",
    "to_adjacency_matrix",
    "to_supra_adjacency_matrix",
    "is_events_graph",
    "is_events_multigraph",
    "get_node_attributes",
    "get_unique_node_attributes",
    "map_attr_to_nodes",
    "map_edge_attr_to_nodes",
    "map_partitions_to_nodes",
    "partition_nodes",
    "get_edge_attributes",
    "get_unique_edge_attributes",
    "map_attr_to_edges",
    "map_node_attr_to_edges",
    "map_partitions_to_edges",
    "partition_edges",
    "from_numpy",
    "from_pandas",
    "from_scipy",
    "to_cugraph",
    "to_cupy",
    "to_dgl",
    "to_dynetx",
    "to_graph_tool",
    "to_igraph",
    "to_networkit",
    "to_numpy",
    "to_pandas",
    "to_scipy",
    "to_snap",
    "to_stellargraph",
    "to_teneto",
    "to_torch_geometric",
)