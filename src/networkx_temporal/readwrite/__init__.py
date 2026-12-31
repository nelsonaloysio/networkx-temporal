"""
Input/Output functions to read and write graphs to files and file-like objects.

.. rubric:: Summary

.. autosummary::

    read_graph
    write_graph

-----

.. rubric:: Functions
"""

from .reader import read_graph
from .writer import write_graph

__all__ = (
    "read_graph",
    "write_graph",
)