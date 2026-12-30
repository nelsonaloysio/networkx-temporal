from typing import List, Optional, Union

import networkx as nx
import scipy.sparse as sp

from ..types import is_static_graph
from ...typing import Literal, StaticGraph, TemporalGraph

try:
    from networkx import from_scipy_sparse_array, to_scipy_sparse_array
except ImportError:  # networkx <= 2.7 (#5262)
    from networkx import (from_scipy_sparse_matrix as from_scipy_sparse_array,
                          to_scipy_sparse_matrix as to_scipy_sparse_array)

_FORMAT = Literal["csr", "csc", "dok", "lil"]
_FORMATS = list(_FORMAT.__args__)


def to_scipy(
    graph: Union[TemporalGraph, StaticGraph],
    supra: Optional[bool] = False,
    weight: Optional[str] = "weight",
    interslice_weight: Optional[float] = 1.0,
    nodelist: Optional[list] = None,
    dtype: Optional[object] = None,
    format: _FORMAT = "csr",
) -> Union[sp.spmatrix, List[sp.spmatrix]]:
    """ Convert from NetworkX to sparse `SciPy <https://scipy.org>`__ matrix.

    :param object graph: A :class:`~networkx_temporal.classes.TemporalGraph` or static NetworkX
        graph object.
    :param supra: If ``True`` and a temporal graph is provided, returns the supra-adjacency
        matrix of the temporal graph instead of a list of adjacency matrices, one per snapshot.
        Default: ``False``.
    :param weight: Edge attribute key used to compute edge weights (default: ``'weight'``). If
        ``None``, all edge weights are considered as ``1``.
    :param interslice_weight: Inter-slice coupling strength for temporal graphs. Default: ``1.0``.
    :param nodelist: List of nodes to consider for conversion. If unset, all nodes are considered.
    :param dtype: Data type of the resulting adjacency matrix. If ``None``, the type is inferred.
    :param str format: Sparse matrix format. Available choices:

        - ``'csr'``: Compressed Sparse Row (default).

        - ``'csc'``: Compressed Sparse Column.

        - ``'dok'``: Dictionary of Keys (CPU only).

        - ``'lil'``: List of Lists (CPU only).
    """
    kwargs = {"weight": weight, "dtype": dtype, "format": format}

    if nodelist:
        graph = graph.subgraph(nodelist)

    if is_static_graph(graph):
        return to_scipy_sparse_array(graph, **kwargs)

    if supra:
        from ..graph import to_supra_adjacency_matrix
        return to_supra_adjacency_matrix(
            graph, interslice_weight=interslice_weight, device="cpu", **kwargs
        )

    return [to_scipy_sparse_array(g, **kwargs) for g in graph]


def from_scipy(
    adj: Union[sp.spmatrix, List[sp.spmatrix]],
    directed: Optional[bool] = False,
    multigraph: Optional[bool] = True,
    edge_attr: Optional[str] = "weight",
) -> Union[TemporalGraph, StaticGraph]:
    """ Convert from sparse `SciPy <https://scipy.org>`__ matrix to NetworkX.

    :param adj: A SciPy sparse array/matrix, or a list of them, representing graph adjacencies.
    :param directed: If ``True``, returns a directed graph. Default is ``False``.
    :param multigraph: If ``True``, returns a multigraph. Default is ``True``.
    :param edge_attr: Edge attribute key used to store edge weights. Default is ``'weight'``.

    :note: If ``directed=False``, adjacencies are expected to be symmetric. Entries below the
        diagonal are ignored if ``multigraph=True`` (default); set ``multigraph=False``
        to override corresponding entries above the diagonal when both are non-zero.
    """
    multigraph = True if multigraph is None else multigraph
    create_using = getattr(nx, f"{'Multi' if multigraph else ''}{'Di' if directed else ''}Graph")

    if sp.issparse(adj):
        return from_scipy_sparse_array(
            adj,
            parallel_edges=multigraph,
            create_using=create_using,
            edge_attribute=edge_attr,
        )

    from ...transform import from_snapshots
    return from_snapshots([
        from_scipy_sparse_array(
            array,
            parallel_edges=multigraph,
            create_using=create_using,
            edge_attribute=edge_attr,
        )
        for array in adj
    ])
