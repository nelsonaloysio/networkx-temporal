from typing import List, Optional, Tuple

import numpy as np


def sample_poisson_edges(
    W: np.ndarray,
    comm: np.ndarray,
    a: Optional[np.ndarray],
    b: Optional[np.ndarray],
    directed: bool,
    selfloops: bool,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """ Samples edge lists with independent Poisson counts of rate
    ``Lambda[i, j] = W[z_i, z_j] * a_i * b_j`` per node pair: ordered pairs ``i != j`` if
    directed, unordered pairs ``i < j`` otherwise; self-loops, if allowed, with rate
    ``Lambda[i, i]`` if directed and ``Lambda[i, i] / 2`` otherwise.

    By Poisson splitting, drawing one count per block pair ``(r, s)`` with rate
    ``W[r, s] * sum(a[r]) * sum(b[s])`` and assigning each edge endpoints in proportion to
    ``a`` and ``b`` is equivalent to drawing every node pair independently, in
    :math:`O(n + m + k^2)` time and memory instead of :math:`O(n^2)`.
    """
    n, k = comm.size, W.shape[0]
    a = np.ones(n) if a is None else a
    b = np.ones(n) if b is None else b
    members = _block_members(comm, k)

    # Expected counts per block pair. Undirected: one draw per unordered block pair, and half
    # the rate within blocks, as ordered draws visit each unordered node pair twice.
    rate = W * np.outer(np.bincount(comm, weights=a, minlength=k),
                        np.bincount(comm, weights=b, minlength=k))
    if not directed:
        rate = np.triu(rate)
        rate[np.diag_indices(k)] /= 2.0

    # Number of edges per block pair, then endpoints for every edge.
    M = rng.poisson(rate)
    r, s = np.nonzero(M)
    counts = M[r, s]
    src = _sample_nodes(np.repeat(r, counts), members, a, rng)
    dst = _sample_nodes(np.repeat(s, counts), members, b, rng)

    # Self-pairs drawn within blocks have rate Lambda[i, i] if directed (kept if allowed),
    # and Lambda[i, i] / 2 if undirected (always discarded, then sampled with their own rate).
    if not directed or not selfloops:
        keep = src != dst
        src, dst = src[keep], dst[keep]
    if not directed and selfloops:
        loops = np.repeat(np.arange(n), rng.poisson(_self_loop_rate(W, comm, a, b, directed)))
        src, dst = np.concatenate([src, loops]), np.concatenate([dst, loops])

    return src, dst


def _sample_nodes(
    blocks: np.ndarray,
    members: List[np.ndarray],
    w: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """ Draws one node per entry of ``blocks``, among that block's ``members``, in
    proportion to their weights ``w`` (inverse-CDF sampling).
    """
    out = np.empty(blocks.size, dtype=np.int64)
    order = np.argsort(blocks, kind="stable")
    bounds = np.searchsorted(blocks[order], np.arange(len(members) + 1))

    for r, nodes in enumerate(members):
        lo, hi = bounds[r], bounds[r + 1]
        if hi == lo:
            continue
        # Nodes with zero weight never receive edges.
        nodes = nodes[w[nodes] > 0]
        cdf = np.cumsum(w[nodes])
        x = rng.random(hi - lo) * cdf[-1]
        j = np.minimum(np.searchsorted(cdf, x, side="right"), nodes.size - 1)
        out[order[lo:hi]] = nodes[j]

    return out


def _self_loop_rate(
    W: np.ndarray,
    comm: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    directed: bool,
) -> np.ndarray:
    """ Expected self-loops per node: ``Lambda[i, i]`` if directed, ``Lambda[i, i] / 2``
    otherwise, as an undirected self-loop adds two to the degree.
    """
    return W[comm, comm] * a * b * (1.0 if directed else 0.5)


def _block_members(comm: np.ndarray, k: int) -> List[np.ndarray]:
    """ Returns node indices grouped by community in increasing order.
    """
    order = np.argsort(comm, kind="stable")
    bounds = np.searchsorted(comm[order], np.arange(k + 1))
    return [order[bounds[r]:bounds[r + 1]] for r in range(k)]
