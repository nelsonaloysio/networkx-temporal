from typing import List, Optional, Union

import numpy as np

from ..types import is_static_graph, is_temporal_graph
from ...typing import StaticGraph, TemporalGraph


def to_cugraph(
    graph: Union[TemporalGraph, StaticGraph],
    weight: Optional[str] = "weight",
    nodelist: Optional[list] = None,
    use_compat_graph: bool = True,
) -> Union[object, List[object]]:
    """ Convert from NetworkX to `cuGraph <https://docs.rapids.ai/api/cugraph/stable/>`__.

    .. versionchanged:: 1.5

        Accepts a static or temporal graph object as input, not a list of graphs.

    :param object graph: A :class:`~networkx_temporal.classes.TemporalGraph` or static NetworkX
        graph object.
    :param weight: Edge attribute key used to compute edge weights (default: ``'weight'``). If
        ``None``, all edge weights are considered as ``1``. Ignored if ``use_compat_graph=False``.
    :param nodelist: List of nodes to consider for conversion. If unset, all nodes are considered.
    :param use_compat_graph: If ``True`` (default), returns a NetworkX-compatible graph wrapper.
        If ``False``, returns a native CudaGraph object.

    :note: For versioned documentation, see: `NVIDIA Documentation Hub <https://docs.nvidia.com/>`__.
    """
    try:
        import nx_cugraph as nxcg
    except ImportError as e:
        raise ImportError(
            "The `nx-cugraph` package is required for `to_cugraph`. Available from conda: "
            "`conda install -c rapidsai -c nvidia -c conda-forge nx-cugraph`."
        ) from e

    if is_temporal_graph(graph):
        return [to_cugraph(g) for g in graph]

    if nodelist:
        graph = graph.subgraph(nodelist)

    return nxcg.from_networkx(
        graph,
        edge_attrs=weight,
        use_compat_graph=use_compat_graph,
    )


def to_pylibcugraph(
    graph: Union[TemporalGraph, StaticGraph],
    weight: Optional[str] = "weight",
    nodelist: Optional[list] = None,
) -> Union[object, List[object]]:
    """ Convert from NetworkX to `pylibcugraph <https://docs.nvidia.com/cugraph/latest/api_docs/plc/pylibcugraph/>`__.

    :param object graph: A :class:`~networkx_temporal.classes.TemporalGraph` or static NetworkX
        graph object.
    :param weight: Edge attribute key used to compute edge weights (default: ``'weight'``). If
        ``None``, all edge weights are considered as ``1``. Ignored if ``use_compat_graph=False``.
    :param nodelist: List of nodes to consider for conversion. If unset, all nodes are considered.

    :note: For versioned documentation, see: `NVIDIA Documentation Hub <https://docs.nvidia.com/>`__.
    """
    try:
        import cupy as cp
        import pylibcugraph as plc
    except ImportError as e:
        raise ImportError(
            "The `pylibcugraph` package is required for `to_pylibcugraph`. Available from conda: "
            "`conda install -c rapidsai -c nvidia -c conda-forge pylibcugraph`."
        ) from e

    edgelist = graph.edges(nodelist, data=weight)

    if is_static_graph(graph):
        edgelist = [edgelist]

    srcs = cp.array([e[0] for e in edgelist for e in e], dtype=np.int32)
    dsts = cp.array([e[1] for e in edgelist for e in e], dtype=np.int32)
    weights = cp.array([e[-1] for e in edgelist for e in e], dtype=np.float32)

    graph_props = plc.GraphProperties(
        is_symmetric=not graph.is_directed(),
        is_multigraph=graph.is_multigraph(),
    )

    return plc.SGGraph(
        plc.ResourceHandle(),
        graph_props,
        srcs,
        dsts,
        weight_array=weights,
        store_transposed=True,
        renumber=False,
        do_expensive_check=False,
    )
