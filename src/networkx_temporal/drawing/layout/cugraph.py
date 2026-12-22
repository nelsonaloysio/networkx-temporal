from typing import Callable, Optional

import numpy as np

from ...typing import StaticGraph


def _cugraph_layouts() -> list:
    """ Returns names of implemented cuGraph layout algorithms.
    """
    # return ["force_atlas2"]
    try:
        from cugraph import layout as cg_layout
    except ImportError:
        return []
    return [
        name for name in dir(cg_layout)
        if not name.startswith("_") and callable(getattr(cg_layout, name))
    ]


def _cugraph_layout(name: str) -> Callable:
    """ Returns a function computing node positions with a cuGraph layout algorithm.

    Only ``'force_atlas2'`` is implemented, as it is the only algorithm in ``cugraph.layout``.

    :param name: Name of an algorithm in ``cugraph.layout``, e.g., ``'force_atlas2'``.
    """
    if name == "force_atlas2":
        return _cugraph_force_atlas2
    raise NotImplementedError(
        f"Layout '{name}' support is not implemented for `backend='cugraph'`."
    )


def _cugraph_force_atlas2(
    G: StaticGraph,
    pos: Optional[dict] = None,
    max_iter: int = 500,
    seed: Optional[int] = None,
) -> dict:
    """ Compute node positions with cuGraph. Tested with
    `force_atlas2 <https://docs.nvidia.com/cugraph/latest/api_docs/api/cugraph/cugraph.force_atlas2/>`__.

    Returns a dictionary of node positions, as NetworkX layout functions do.

    :param object G: A static NetworkX graph object.
    :param pos: Initial node positions, as ``{node: (x, y)}``. Optional.
    :param max_iter: Maximum number of iterations. Default is ``500``.
    :param seed: Random seed (``random_state`` in cuGraph). Optional.
    """
    try:
        import cudf
        import cugraph
    except ImportError as e:
        raise ImportError(
            "The `cugraph` and `cudf` packages are required for `backend='cugraph'`. Available "
            "from conda: `conda install -c rapidsai -c nvidia -c conda-forge cugraph cudf`."
        ) from e

    nodes = list(G.nodes())

    if not nodes:
        return {}

    # Initial positions: from `pos` if available, or random otherwise.
    xy = np.random.default_rng(seed).random((len(nodes), 2))
    for i, node in enumerate(nodes):
        if pos and node in pos:
            xy[i] = tuple(pos[node])[:2]

    # Undirected edges without self-loops or duplicates; as in NetworkX, direction is ignored.
    index = {node: i for i, node in enumerate(nodes)}
    edges = np.array([(index[u], index[v]) for u, v in G.edges() if u != v], dtype=int)
    edges = np.unique(np.sort(edges.reshape(-1, 2), axis=1), axis=0)

    # Without edges there is nothing to compute, and isolates are not part of a cuGraph graph.
    if len(edges) == 0:
        return {node: (float(xy[i, 0]), float(xy[i, 1])) for i, node in enumerate(nodes)}

    # Vertices are renumbered to a contiguous range excluding isolates, so cuGraph does not
    # renumber them again (and `pos_list` refers to the same identifiers).
    linked = np.unique(edges)
    edges = np.searchsorted(linked, edges).astype("int32")
    cuG = cugraph.from_edgelist(
        cudf.DataFrame({"source": edges[:, 0], "target": edges[:, 1]}),
        source="source",
        destination="target",
        create_using=cugraph.Graph,
        renumber=False,
    )

    pos_list = cudf.DataFrame({
        "vertex": np.arange(len(linked), dtype="int32"),
        "x": xy[linked, 0].astype("float32"),
        "y": xy[linked, 1].astype("float32"),
    })

    result = cugraph.force_atlas2(
        cuG, max_iter=max_iter, pos_list=pos_list, random_state=seed,
    ).to_pandas()

    # Isolates keep their initial positions; the rest get the computed ones.
    positions = {node: (float(xy[i, 0]), float(xy[i, 1])) for i, node in enumerate(nodes)}
    for v, x, y in zip(result["vertex"], result["x"], result["y"]):
        positions[nodes[linked[int(v)]]] = (float(x), float(y))

    return positions
