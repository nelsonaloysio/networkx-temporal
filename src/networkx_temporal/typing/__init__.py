"""
Type hints exclusively used in function definitions.

.. rubric:: Summary

.. autosummary::

    Literal
    Figure
    StaticGraph
    TemporalGraph
    TemporalDiGraph
    TemporalMultiGraph
    TemporalMultiDiGraph

.. rubric:: Note

Type hints are used to specify the type of arguments and return values in function definitions
only, raising a ``TypeError`` if used to check if an object is an instance of the class as in
the example below.

    >>> from networkx_temporal import TemporalGraph
    >>> from networkx_temporal.typing import TemporalGraph as TemporalGraphType
    >>>
    >>> TG = TemporalGraph()
    >>> isinstance(TG, TemporalGraph)      # return True
    >>> isinstance(TG, TemporalGraphType)  # raises TypeError exception

.. note::

    The convenience functions :func:`~networkx_temporal.classes.is_temporal_graph`
    and :func:`~networkx_temporal.classes.is_static_graph`
    may be used instead to check if an object is an instance of a temporal or
    static NetworkX graph/digraph/multigraph.
"""

from .typing import (
    Literal,
    Figure,
    StaticGraph,
    TemporalGraph,
    TemporalDiGraph,
    TemporalMultiGraph,
    TemporalMultiDiGraph,
)
