from typing import List, Optional, Union

import scipy.sparse as sp

from ...gpu import _NX_GPU_AUTOCONFIG
from ....typing import Literal

_DEVICE = "gpu" if _NX_GPU_AUTOCONFIG else "cpu"


def spectral_clustering_laplacian(
    adj: sp.spmatrix,
    k: int,
    normalized: bool = True,
    n_init: int = 10,
    max_iter: int = 300,
    seed: Optional[int] = None,
    device: Literal["cpu", "gpu"] = _DEVICE,
) -> List[int]:
    """ Spectral clustering via the Laplacian operator.
    Only implemented for undirected graphs.

    Given a (supra-)adjacency matrix, computes the eigenvectors associated with the :math:`k`
    smallest eigenvalues of the graph Laplacian and clusters the resulting embedding with
    :math:`k`-means. If ``normalized=True`` (default), the symmetric normalized Laplacian matrix
    is used, that is,

    .. math::

        \\hat{\\mathbf{L}} =
        \\mathbf{D}^{-1/2} \\mathbf{L} \\mathbf{D}^{-1/2} \\; = \\;
        \\mathbf{I} - \\mathbf{D}^{-1/2} \\mathbf{A} \\mathbf{D}^{-1/2},

    where :math:`\\mathbf{A}` is the adjacency matrix,
    :math:`\\mathbf{D}` is the diagonal degree matrix,
    :math:`\\mathbf{I}` is the identity matrix,
    and :math:`\\mathbf{L} = \\mathbf{D} - \\mathbf{A}` is the unnormalized Laplacian.
    In this case, rows of the embeddings are also rescaled to unit :math:`\\ell_2`-norm before
    clustering to correct for the degree-dependent factor :math:`\\sqrt{d_i}` carried by the
    eigenvectors of :math:`\\hat{\\mathbf{L}}` [3]_. The number of communities/clusters :math:`k`
    must be provided in advance.

    Unlike the Bethe-Hessian, spectral clustering of the Laplacian yields decreasing performance
    in sparse graphs. Note that the construction is equivalent to the Bethe-Hessian with
    :math:`r = 1`.

    .. [3] A. Ng, M. Jordan, and Y. Weiss (2001). On spectral clustering: Analysis and an
       algorithm. In: Dietterich, T., Becker, S., Ghahramani, Z. (eds.) Advances in Neural
       Information Processing Systems, 14. MIT Press.

    :param adj: Adjacency or supra-adjacency matrix in CSR format.
        Accepts NumPy/SciPy (CPU) or CuPy (GPU) matrices.
    :param k: Number of communities. If unset, estimate from the number of negative eigenvalues.
    :param normalized: Whether to use the normalized Laplacian construction.
    :param n_init: Number of random initializations for :math:`k`-means.
    :param max_iter: Maximum number of iterations for :math:`k`-means.
    :param seed: Random seed for :math:`k`-means.
    :param str device: Device to use for computation. Available choices:

        - ``'cpu'``: Uses NumPy, SciPy, and scikit-learn.

        - ``'gpu'``: Uses CuPy and cuML (NVIDIA RAPIDS).
          If cuML is not installed, uses CuPy and scikit-learn's :math:`k`-means as fallback.
          Used by default if ``NX_GPU_AUTOCONFIG=1`` is set on the environment on import.

    :note: Full GPU aceleration requires cuML on NVIDIA CUDA-enabled hardware.
    :note: Also available via :func:`~networkx_temporal.algorithms.spectral_clustering`
        for static/temporal graphs as input.
    """
    from .spectral import _resolve_pathway
    xp, xsp, KMeans, eigsh, _ = _resolve_pathway(device)

    n_nodes = adj.shape[0]
    if n_nodes == 0:
        return []
    if k is None or k < 1:
        raise ValueError("Number of clusters `k` must be a positive integer when provided.")
    if k > n_nodes:
        raise ValueError(f"Number of clusters `k` exceeds number of nodes ({n_nodes}).")

    # Degree vector and diagonal degree matrix.
    degrees = xp.asarray(adj.sum(axis=1)).ravel().astype(xp.float32)
    D = xsp.diags(degrees, offsets=0, format="csr", dtype=xp.float32)

    # Laplacian L = D - A; normalized variant L_sym = I - D^{-1/2} A D^{-1/2}.
    L = D - adj
    if normalized:
        mask = degrees > 0
        d_inv_sqrt = xp.zeros_like(degrees)
        d_inv_sqrt[mask] = 1.0 / xp.sqrt(degrees[mask])
        d_inv_sqrt = d_inv_sqrt.astype(xp.float32)
        D_inv_sqrt = xsp.diags(
            d_inv_sqrt, offsets=0, format="csr", dtype=xp.float32)
        L = D_inv_sqrt @ L @ D_inv_sqrt

    # The k smallest-algebraic eigenpairs give the low-dimensional embedding.
    _eigenvalues, U = eigsh(L.astype(xp.float32), k=k, which="SA")

    # For the symmetric normalized Laplacian, row-normalize the embedding
    # (Ng et al., 2002) to correct for the D^{1/2} scaling before k-means.
    if normalized:
        norms = xp.linalg.norm(U, axis=1, keepdims=True)
        norms = xp.where(norms < xp.float32(1e-10), xp.float32(1.0), norms)
        U = U / norms

    km = KMeans(n_clusters=k, random_state=seed, n_init=n_init, max_iter=max_iter)
    labels = km.fit_predict(U.astype(xp.float32, copy=False))
    labels = xp.asarray(labels).astype(int, copy=False)
    return labels.tolist()
