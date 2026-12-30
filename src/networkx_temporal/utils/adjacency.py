from typing import List, Optional, Union

import numpy as np
import scipy.sparse as sp

from .convert.numpy import from_numpy
from .convert.scipy import from_scipy


def from_adjacency_matrix(
    adj: Union[np.ndarray, sp.spmatrix],
    directed: Optional[bool] = False,
) -> Union[object, List[object]]:
    """ Returns temporal graph from adjacency matrix.
    Calls :func:`~networkx_temporal.utils.from_numpy`
    or :func:`~networkx_temporal.utils.from_scipy`.

    :param adj: A dense or sparse `NumPy <https://numpy.org>`__ or  `SciPy <https://scipy.org>`__
        array/matrix.
    :param directed: If ``True``, creates a directed graph. Default: ``False``.

    :note: If ``directed=False``, adjacencies are expected to be symmetric and entries below the
        diagonal are ignored. Set ``directed=True`` for asymmetric matrices.
    """
    if isinstance(adj, np.ndarray):
        return from_numpy(adj, directed=directed)

    if sp.issparse(adj):
        return from_scipy(adj, directed=directed)

    raise TypeError(f"Expected a NumPy or SciPy array/matrix, received: {type(adj).__name__}.")
