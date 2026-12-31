from typing import List, Optional

from .dynamic_sbm import dynamic_stochastic_block_model, _DISTRIBUTION
from ...typing import StaticGraph


def stochastic_block_model(
    B: List[List[float]],
    z: List[int],
    d: Optional[List[int]] = None,
    d_out: Optional[List[int]] = None,
    directed: Optional[bool] = None,
    multigraph: Optional[bool] = None,
    isolates: Optional[bool] = True,
    selfloops: Optional[bool] = False,
    create_using: Optional[StaticGraph] = None,
    distribution: _DISTRIBUTION = "poisson",
    as_events: bool = False,
    sparse: Optional[bool] = None,
    seed: Optional[int] = None,
) -> StaticGraph:
    """ Generates a stochastic block model graph.
    Returns a :class:`~networkx_temporal.typing.StaticGraph` object, or edge events and
    their node attributes if ``as_edgelist=True``.

    Adjacencies :math:`\\mathbf{A}` are sampled from a Poisson (default) or Bernoulli (if
    ``distribution='bernoulli'``) distribution based on community memberships and degree-correction
    factors, with probabilities

    .. math::

        \\mathbb{E}[\\mathbf{A}] = \\boldsymbol{\\Lambda} =
        \\mathbf{\\Theta}_{out} \\; \\mathbf{C} \\; \\mathbf{\\Omega} \\;
        \\mathbf{C}^\\text{T} \\; \\mathbf{\\Theta}_{in},

    where :math:`\\mathbf{C}` is the :math:`n \\times k` community assignment matrix and
    :math:`\\mathbf{\\Theta}` are degree-correction factors.

    Without expected degrees ``d``, :math:`\\mathbf{\\Theta}` are identity matrices and
    :math:`\\mathbf{\\Omega} = \\mathbf{B}`, i.e., entries of :math:`\\mathbf{B}` are edge
    probabilities (Bernoulli) or rates (Poisson) between node pairs.
    With expected degrees ``d``, the model is degree-corrected [2]_: the diagonal matrices
    :math:`\\mathbf{\\Theta}` hold :math:`\\theta_i = d_i / D_{z_i}`, where :math:`D_r` is the
    sum of expected degrees in community :math:`r` (in- or out-degrees, if directed), and
    :math:`\\Omega_{rs} = x_r B_{rs} y_s` rescales :math:`\\mathbf{B}` so that each community's
    expected degree sum equals :math:`D_r`. As this rescaling absorbs any per-community factors,
    only relative affinities in :math:`\\mathbf{B}` matter, not its scale: the normalized
    affinities :math:`B_{rs} / \\sqrt{B_{rr} B_{ss}}` for undirected graphs, and ratios such as
    :math:`B_{rs} B_{sr} / (B_{rr} B_{ss})` for directed graphs. The expected number of edges
    matches the degree sum. With self-loops, expected node degrees equal ``d`` exactly; without,
    they deviate slightly, by at most the largest share :math:`d_i / D_r` of a community's
    degree held by a single node. In undirected graphs, self-loops are sampled with expected
    value :math:`\\Lambda_{ii} / 2`, as each added self-loop increases a node's degree by two.

    Under the Poisson model, edge multiplicities are drawn as counts, yielding a multigraph;
    with ``multigraph=False``, counts are collapsed, so edges follow
    :math:`\\text{Bernoulli}(1 - e^{-\\Lambda_{ij}})` rather than
    :math:`\\text{Bernoulli}(\\Lambda_{ij})`. Under the Bernoulli model, edge probabilities are
    :math:`\\min(1, \\Lambda_{ij})`; if expected degrees require probabilities above one for some
    node pairs (e.g., between hubs), those degrees cannot be matched, in which case a warning
    displays the fraction of (expected) edges lost.
    Both distributions are sampled as edge lists in approximately :math:`O(n + m)` for :math:`n`
    nodes and :math:`m` edges.

    Note that if degrees ``d`` are set, they determine the expected node degrees, so only the ratios between
    entries of ``B`` matter: multiplying ``B`` by a constant yields the same graphs for a ``seed``.

    .. rubric:: Example

    To generate an SBM with :math:`k=3` communities of :math:`n=15` nodes each, :math:`p=0.25`
    within-community edge probabilities and :math:`q=0.01` between-community edge probabilities:

    .. code-block:: python

        >>> import networkx_temporal as tx
        >>>
        >>> n = 15     # Nodes per community.
        >>> k = 3      # Number of communities.
        >>> p = 0.25   # Within-community edge probability.
        >>> q = 0.01   # Inter-community edge probability.
        >>>
        >>> B = tx.generate_block_matrix(k=k, p=p, q=q)
        >>> z = tx.generate_community_vector(nodes=n, k=k)
        >>> G = tx.generators.stochastic_block_model(B, z, isolates=False, seed=42)
        >>>
        >>> print(G)

        MultiGraph with 44 nodes and 74 edges

    .. code-block:: python

        >>> tx.draw(G,
        ...         figsize=(3, 3),
        ...         layout="kamada_kawai",
        ...         node_size=75,
        ...         node_color=tx.get_node_attributes(G, "community", index=False),
        ...         title=str(G))


    For large graphs, passing ``as_events=True`` returns an edge list of temporal interactions:

    .. code-block:: python

        >>> ETG = tx.generators.stochastic_block_model(
        ...     B=B, z=z,
        ...     node_attrs=True,
        ...     as_events=True,
        ...     seed=42
        ... )
        >>> # TG == tx.from_events(ETG)
        >>> print(ETG)

        EventList(117 events, node_attrs=True, edge_attrs=False)

    .. image:: ../../assets/figure/generators/stochastic_block_model.png
       :align: center

    .. seealso::

        The `graph-tool <https://graph-tool.skewed.de>`__ library, which provides efficient
        implementations of stochastic block models for graph generation and inference, with
        features such as hierarchical community structures.

    .. [2] Brian Karrer and Mark E. J. Newman (2011).
       Stochastic Blockmodels and Community Structure in Networks.
       doi: `10.1103/PhysRevE.83.016107 <https://doi.org/10.1103/PhysRevE.83.016107>`__

    .. versionchanged:: 1.5

        Uses ``numpy.random.default_rng``; outputs differ for a same ``seed``.

    .. versionchanged:: 1.5

        Returns an ``EventList`` if ``as_events=True``.

    :param B: Block matrix with edge probabilities (Bernoulli) or rates (Poisson) between
        communities. Must be symmetric for undirected graphs. If ``d`` is set, only relative
        affinities matter, not its scale.
    :param z: Community vector assigning nodes to communities, with indices in
        ``[0, k)`` for a :math:`k \\times k` block matrix.
    :param d: Vector of expected node degrees.
        For directed graphs, this sets the in-degree vector.
    :param d_out: Expected node out-degrees vector (for asymmetric directed graphs).
        If only one of ``d`` or ``d_out`` is set, the other defaults to it. If their sums
        differ, in-degrees are rescaled to the out-degree sum with a warning.
        Requires a directed graph; if set, ``directed`` defaults to ``True``.
    :param directed: Whether edges are directed. Defaults to ``False``, or to ``True`` if
        ``d_out`` is set.
    :param multigraph: Allows parallel edges. Defaults to ``True``.
    :param isolates: Allows isolated nodes (without any connections). Default is ``True``.
        If ``False``, isolates are removed from the graph; remaining nodes keep their
        indices, matching positions in ``z`` and ``d``.
    :param selfloops: Allows self-loops. Default is ``False``.
    :param object create_using: Static or :class:`~networkx_temporal.classes.TemporalGraph` to use
        as constructor. Optional. Does not allow setting ``directed`` and ``multigraph`` if passed.
    :param str distribution: Edge sampling distribution, either ``'poisson'`` (default) or
        ``'bernoulli'``. Poisson yields edge counts (a multigraph); Bernoulli yields a
        simple graph, and requires ``B`` entries in ``[0, 1]`` if no degrees are set.
    :param as_events: If ``True``, returns a
        :class:`~networkx_temporal.classes.EventList` instead of a temporal graph,
        Edges match the graph returned, including parallel edges merged if ``multigraph=False``.
        If ``True``, ``isolates`` has no effect. Default is ``False``.
    :param seed: Integer seed for reproducibility. Optional.

    :note: Wrapper for :func:`~networkx_temporal.generators.dynamic_stochastic_block_model`
        with ``t=1``.
    """
    result = dynamic_stochastic_block_model(
        B, z, d, d_out,
        directed=directed,
        multigraph=multigraph,
        isolates=isolates,
        selfloops=selfloops,
        create_using=create_using,
        distribution=distribution,
        as_events=as_events,
        sparse=sparse,
        seed=seed,
    )
    return result if as_events else result[0]
