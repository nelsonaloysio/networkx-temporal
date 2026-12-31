from typing import List, Optional, Union

from ..types import is_static_graph
from ...typing import Literal, StaticGraph, TemporalGraph

_FORMAT = Literal["csr", "csc"]  # "dok", "lil": NotImplementedError (cupy <= 8.6.0)
_FORMATS = list(_FORMAT.__args__)


def to_cupy(
    graph: Union[TemporalGraph, StaticGraph],
    supra: Optional[bool] = False,
    weight: Optional[str] = "weight",
    interslice_weight: Optional[float] = 1.0,
    nodelist: Optional[list] = None,
    dtype: Optional[object] = None,
    format: _FORMAT = "csr",
) -> Union[object, List[object]]:
    """ Convert from NetworkX to sparse `CuPy <https://cupy.dev>`__ matrix.

    .. versionchanged:: 1.5

        Accepts a static or temporal graph object as input, not a list of graphs.

    :param object graph: A :class:`~networkx_temporal.classes.TemporalGraph` or static NetworkX
        graph object.
    :param supra: If ``True`` and a temporal graph is provided, returns the supra-adjacency
        matrix of the temporal graph instead of a list of adjacency matrices, one per snapshot.
        Default: ``False``.
    :param weight: Edge attribute key used to compute edge weights (default: ``'weight'``). If
        ``None``, all edge weights are considered as ``1``.
    :param interslice_weight: Inter-slice coupling strength for temporal graphs. Default: ``1.0``.
    :param nodelist: List of nodes to consider for conversion. If unset, all nodes are considered.
    :param dtype: Data type of the intermediate adjacency matrix. Defaults to ``float32``.
    :param str format: Sparse matrix format. Available choices:

        - ``'csr'``: Compressed Sparse Row (default).

        - ``'csc'``: Compressed Sparse Column.
    """
    from ..graph import to_adjacency_matrix, to_supra_adjacency_matrix

    kwargs = {"weight": weight, "dtype": dtype, "format": format, "device": "gpu"}

    if nodelist:
        graph = graph.subgraph(nodelist)

    if is_static_graph(graph):
        return to_adjacency_matrix(graph, **kwargs)

    if supra:
        return to_supra_adjacency_matrix(graph, interslice_weight=interslice_weight, **kwargs)

    return [to_supra_adjacency_matrix(g, **kwargs) for g in graph]
