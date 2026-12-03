import sys
from typing import Union, TYPE_CHECKING

if sys.version_info >= (3, 8):
    from typing import Literal
else:  # Python 3.7
    from typing import _GenericAlias, _SpecialForm
    class _LiteralForm(_SpecialForm, _root=True):
        def __repr__(self):
            return "typing_extensions." + self._name
        def __getitem__(self, parameters):
            return _GenericAlias(self, parameters)
    Literal = _LiteralForm("Literal", doc="Type for ``typing.Literal`` with Python 3.7 support.")

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from networkx import Graph as StaticGraph
    from ..classes import (
        TemporalGraph,
        TemporalDiGraph,
        TemporalMultiGraph,
        TemporalMultiDiGraph,
    )

else:
    class _Placeholder:
        """Runtime stand-in for a type, used only in annotations."""
        def __init__(self, name, doc):
            self._name = name
            self.__doc__ = doc
        def __call__(self, *args, **kwargs):
            raise TypeError(f"{self._name!r} is a type placeholder and cannot be instantiated.")
        def __repr__(self):
            return self._name
        def __or__(self, other):
            return Union[self, other]
        def __ror__(self, other):
            return Union[other, self]

    Figure = _Placeholder("Figure",
        "Type for ``matplotlib.figure.Figure`` objects.")
    StaticGraph = _Placeholder("StaticGraph",
        "Type for ``networkx`` static graph objects.")
    TemporalGraph = _Placeholder("TemporalGraph",
        "Type for :class:`~networkx_temporal.classes.TemporalGraph` objects.")
    TemporalDiGraph = _Placeholder("TemporalDiGraph",
        "Type for :class:`~networkx_temporal.classes.TemporalDiGraph` objects.")
    TemporalMultiGraph = _Placeholder("TemporalMultiGraph",
        "Type for :class:`~networkx_temporal.classes.TemporalMultiGraph` objects.")
    TemporalMultiDiGraph = _Placeholder("TemporalMultiDiGraph",
        "Type for :class:`~networkx_temporal.classes.TemporalMultiDiGraph` objects.")