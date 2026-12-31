from typing import Optional

import networkx as nx

from .abc import TemporalABC, _NX_CACHED_PROP
from .graph import TemporalGraph


class TemporalMultiDiGraph(TemporalGraph, nx.MultiDiGraph if _NX_CACHED_PROP else object):
    """ Creates a temporal directed multigraph. Allows parallel edges among the same pair of nodes.

    It inherits a static NetworkX `MultiDiGraph
    <https://networkx.org/documentation/stable/reference/classes/multidigraph.html>`__
    and includes all methods available from it, such as :func:`add_node`, :func:`add_edge`,
    :func:`neighbors`, :func:`subgraph`, :func:`to_directed`, and :func:`to_undirected`,
    as well as additional methods implemented for handling temporal graphs and snapshots.

    This is equivalent to calling :func:`~networkx_temporal.classes.temporal_graph` with ``directed=True``
    and ``multigraph=True``.

    .. seealso::

        The :class:`~networkx_temporal.classes.TemporalGraph` class documentation
        for details on its implemented methods.

    .. versionchanged:: 1.5

        Inherits ``TemporalGraph``, matching NetworkX class logic.

    :param int t: Number of snapshots to initialize. Optional.

    :note: Documentation on inherited methods is available only if ``networkx>=2.8.1``.
    """
    def __init__(self, t: Optional[int] = None):
        TemporalABC.__init__(self, t=t, create_using=nx.MultiDiGraph)
