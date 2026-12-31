import logging as log
from inspect import signature
from typing import List, Optional, Union
from warnings import warn

import numpy as np

from ....typing import TemporalGraph, StaticGraph

from .temporal import leiden_communities_temporal
from ...gpu import _NX_GPU_AUTOCONFIG, _NX_CUGRAPH_AUTOCONFIG
from ....typing import TemporalGraph, StaticGraph, Literal
from ....utils import is_static_graph, is_temporal_graph, _is_ordered_iterable

_BACKEND = Literal["networkx_temporal", "leidenalg", "cugraph"]
_BACKENDS = list(_BACKEND.__args__)


def leiden_communities(
    graph: Union[TemporalGraph, StaticGraph],
    device: Optional[Literal["cpu", "gpu"]] = None,
    backend: Optional[_BACKEND] = "networkx_temporal",
    **kwargs,
) -> Union[List[int], List[List[int]]]:
    """ Leiden algorithm for community detection.
    By default, optimizes
    :func:`~networkx_temporal.algorithms.modularity_multislice` if ``graph`` is a
    :class:`~networkx_temporal.classes.TemporalGraph` object, or
    :func:`~networkx_temporal.algorithms.modularity` if ``graph`` is a static NetworkX graph
    object.

    High-level function that dispatches to CPU or GPU
    devices based on ``backend`` and ``device``.
    The ``backend`` parameter controls which algorithm implementation is used.
    Available choices are:

    - ``'networkx_temporal'``: Default backend (CPU/GPU). Calls
      :func:`~networkx_temporal.algorithms.leiden_communities_temporal`.

    - ``'leidenalg'``: Sequential `leidenalg <https://leidenalg.readthedocs.io>`__ algorithm
      [1]_ for static/temporal graphs (CPU only).

    - ``'cugraph'``: Parallelized optimization with
      `cuGraph <https://docs.rapids.ai/api/cugraph/stable/>`__
      for static graphs (NVIDIA GPUs only).

    Results may differ between backends and runs due to parallelism and floating point precision.
    Note that backends accept different keyword arguments; see their documentation for details.

    .. seealso::

        The `Examples → Community detection → Leiden communities
        <../examples/community.html#leiden-communities>`__ page for examples.

    .. [1] V. A. Traag, L. Waltman, N. J. van Eck (2019).
       From Louvain to Leiden: guaranteeing well-connected communities.
       Scientific Reports, 9(1), 5233.

    :param object graph: A :class:`~networkx_temporal.classes.TemporalGraph` or static NetworkX
        graph object.
    :param str device: Device to use for computation. Optional. Available choices:

        - ``'cpu'``: Available for the default backend or ``'leidenalg'``.

        - ``'gpu'``: Available for the default backend or ``'cugraph'``.
          Used by default if ``NX_GPU_AUTOCONFIG=1`` is set on the environment on import.

    :param str backend: Backend to use for computation. Optional.

        - ``'networkx_temporal'`` (default): Calls
          :func:`~networkx_temporal.algorithms.leiden_communities_temporal`.

        - ``'leidenalg'``: Calls
          `leidenalg find_partition <https://leidenalg.readthedocs.io/en/stable/reference.html#leidenalg.find_partition>`__
          or `find_partition_temporal <https://leidenalg.readthedocs.io/en/stable/reference.html#leidenalg.find_partition_temporal>`__.

        - ``'cugraph'``: Calls
          `cuGraph Leiden <https://docs.nvidia.com/cugraph/latest/api_docs/api/cugraph/cugraph.leiden/>`__.
          Not available for temporal graphs.
    :param kwargs: Keyword arguments to pass to the backend caller.
    """
    if device is None:
        device = "cpu"
        if _NX_GPU_AUTOCONFIG and backend not in ("leidenalg",):
            device = "gpu"
        elif _NX_CUGRAPH_AUTOCONFIG and backend == "cugraph":
            device = "gpu"
    if device not in ("cpu", "gpu"):
        raise ValueError(f"Unsupported device: '{device}', expects 'cpu' or 'gpu'.")

    if backend == "networkx_temporal":
        fnc = leiden_communities_temporal
        kwargs["device"] = device
    elif backend == "leidenalg":
        fnc = _leiden_communities_leidenalg
    elif backend == "cugraph":
        if is_temporal_graph(graph):
            raise ValueError(f"Unsupported backend for temporal graphs: '{backend}'.")
        fnc = _leiden_communities_cugraph
    else:
        raise ValueError(f"Invalid backend: '{backend}' not in {_BACKENDS}.")

    # Compute the spectral partition using the specified device and backend.
    assignments = fnc(graph, **kwargs)
    return assignments


def _leiden_communities_leidenalg(graph: Union[TemporalGraph, StaticGraph], **kwargs):
    """ CPU-based Leiden optimization via leidenalg/igraph.
    """
    from ....utils.convert.igraph import to_igraph

    try:
        import leidenalg as la
    except ImportError as e:
        raise ImportError(
            "The `leidenalg` package is required for Leiden with leidenalg. "
            "Available from PyPI: `pip install leidenalg`."
        ) from e

    vertex_id_attr = kwargs.pop("vertex_id_attr", None)
    weight = kwargs.pop("weight", "weight")  # Edge attribute to read; None = unweighted.

    def to_igraph_weighted(G):
        iG = to_igraph(G)
        iG.es["weight"] = ([1 if w is None else w for w in iG.es[weight]]
                           if weight in iG.es.attributes() else 1)
        return iG

    if is_static_graph(graph):
        iG = to_igraph_weighted(graph)
        vertex_id_attr = "_nx_name" if vertex_id_attr is None else vertex_id_attr
    elif is_temporal_graph(graph):
        iG = [to_igraph_weighted(G) for G in graph]
        vertex_id_attr = "_nx_name" if vertex_id_attr is None else vertex_id_attr
    else:
        # Assume the input graph is already an igraph object.
        iG = graph

    if vertex_id_attr is None:
        raise ValueError("leidenalg: requires setting `vertex_id_attr` for temporal graphs.")

    # Select function based on whether input is a single graph or a sequence of graphs.
    fnc = la.find_partition_temporal if _is_ordered_iterable(iG) else la.find_partition
    # Optimizer function; defaults to ModularityVertexPartition if unset.
    opt = kwargs.pop("partition_type", la.ModularityVertexPartition)

    # NOTE: leidenalg reads edge weights from `weights`, and couplings from `weight_attr`.
    weights = None
    if is_static_graph(graph) or is_temporal_graph(graph):
        weights = "weight" if "weights" in signature(opt).parameters else None

    defaults = {
        "vertex_id_attr": vertex_id_attr,  #   str
        "n_iterations": 2,                 #   int
        "max_comm_size": 0,                #   int
        "interslice_weight": 1.0,          #   float
        "slice_attr": "slice",             #   str
        "edge_type_attr": "type",          #   str
        "weight_attr": "weight",           #   str
        "initial_membership": None,        #   Optional[List[int]]
        "weights": weights,                #   Optional[str]
        "seed": None,                      #   Optional[int]
    }
    # Inspect the function signature to filter out unsupported keyword arguments.
    fnc_sig = signature(fnc)
    fnc_kwargs = {k: v for k, v in {**defaults, **kwargs}.items() if k in fnc_sig.parameters
                  and v is not None}

    # Inspect the optimizer signature to filter out unsupported keyword arguments.
    # NOTE: Some optimizer functions take the same argument names as the main function.
    opt_sig = signature(opt)
    opt_kwargs = {k: v for k, v in {**defaults, **kwargs}.items() if k in opt_sig.parameters
                  and v is not None}

    # Validate that all arguments are valid for the selected algorithm and optimizer.
    valid_kwargs = set(fnc_sig.parameters) | set(opt_sig.parameters)
    if any(k not in valid_kwargs and v is not None for k, v in kwargs.items()):
        invalid_kwargs = set(kwargs) - set(fnc_sig.parameters) - set(opt_sig.parameters)
        raise ValueError(
            f"Invalid arguments {invalid_kwargs} for {fnc.__name__} with {opt.__name__}. "
            f"\nSupported {fnc.__name__} arguments: {set(fnc_sig.parameters)}. "
            f"\nSupported {opt.__name__} arguments: {set(opt_sig.parameters)}."
        )

    # Run the Leiden algorithm with the selected optimizer and filtered kwargs.
    partition = fnc(iG, opt, **{**fnc_kwargs, **opt_kwargs})

    if fnc == la.find_partition:
        membership = partition.membership
        log.debug("leidenalg modularity: %s", partition.quality)
    else:
        membership, modularity = partition
        log.debug("leidenalg modularity: %s", modularity)

    return membership


def _leiden_communities_cugraph(graph: StaticGraph, **kwargs):
    """ GPU-based Leiden optimization of static modularity via nx-cugraph/pylibcugraph.
    """
    from ....utils.convert.cugraph import to_cugraph

    try:
        import cupy as cp
        import pylibcugraph as plc
    except ImportError as e:
        raise ImportError(
            "The `cugraph` and `nx-cugraph` packages are required for cuGraph Leiden. Available "
            "from: `conda install -c rapidsai -c nvidia -c conda-forge cugraph nx-cugraph`."
        ) from e

    weight = kwargs.get("weight", "weight")

    cuG = graph  # Assume the input graph is already a cuGraph object.
    if is_static_graph(graph):  # Or convert if static NetworkX graph.
        cuG = to_cugraph(graph, weight=weight, use_compat_graph=False)

    n_nodes = cuG.number_of_nodes()
    cuG = cuG._get_plc_graph(weight, 1, np.float32)

    # Inspect algorithm signature, filter kwargs and raise an error for unsupported arguments.
    # NOTE: cuGraph Leiden requires all six arguments below to be passed on function call.
    defaults = {
        "weight": weight,             # str
        "resolution": 1.0,            # float
        "theta": 1.0,                 # float
        "max_level": 500,             # float
        "random_state": None,         # Optional[float]
        "do_expensive_check": False,  # bool
    }
    fnc_sig = signature(plc.leiden)
    fnc_kwargs = {k: v for k, v in {**defaults, **kwargs}.items() if k in fnc_sig.parameters}

    if any(k not in fnc_sig.parameters for k in kwargs):
        invalid_kwargs = set(kwargs) - set(fnc_sig.parameters)
        raise ValueError(
            f"Invalid arguments {invalid_kwargs} for {plc.leiden.__name__}. "
            f"Supported keywords are: {set(fnc_sig.parameters)}."
        )

    node_ids, clusters, _modularity = plc.leiden(
        graph=cuG,
        resource_handle=plc.ResourceHandle(),
        **fnc_kwargs,
    )
    log.debug("CuGraph Leiden modularity: %s", _modularity)

    # Vertices missing from the result (isolates) become their own singletons.
    membership = np.full(n_nodes, -1, dtype=np.int64)
    membership[cp.asnumpy(node_ids)] = cp.asnumpy(clusters)
    isolated = membership < 0
    if isolated.any():
        membership[isolated] = membership.max() + 1 + np.arange(int(isolated.sum()))
    return np.unique(membership, return_inverse=True)[1].astype(int).tolist()


def _leiden_multislice_gpu(graph: Union[TemporalGraph, StaticGraph], **kwargs):
    """ Parallelized multislice Leiden algorithm on GPU.\n\n:meta private:
    """
    warn("The `leiden_multislice_gpu` function is deprecated in favor of  `leiden_communities"
         "(..., device='gpu')` and will be removed in a future release.",
         DeprecationWarning, stacklevel=2)
    return leiden_communities_temporal(graph, **{**kwargs, "device": "gpu"})
