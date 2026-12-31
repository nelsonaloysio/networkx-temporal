"""
Type hints used exclusively in function definitions for annotation.

.. rubric:: Summary

.. autosummary::

    Figure
    Literal
    StaticGraph
    TemporalGraph
    TemporalDiGraph
    TemporalMultiGraph
    TemporalMultiDiGraph

.. note::

    Type hints are used to specify the type of arguments and return values in function definitions
    only, and raise a ``TypeError`` in recent Python versions if used to check an object type.
    Example:

        >>> from networkx_temporal import TemporalGraph
        >>> from networkx_temporal.typing import TemporalGraph as TemporalGraphType
        >>>
        >>> TG = TemporalGraph()
        >>> isinstance(TG, TemporalGraph)      # return True
        >>> isinstance(TG, TemporalGraphType)  # raises TypeError

    The convenience functions
    :func:`~networkx_temporal.utils.is_static_graph`
    and
    :func:`~networkx_temporal.utils.is_temporal_graph`
    may be used to check if an object is a NetworkX or NetworkX-Temporal
    ``StaticGraph`` or
    :class:`~networkx_temporal.classes.TemporalGraph`, respectively.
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
