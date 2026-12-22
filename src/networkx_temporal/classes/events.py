from collections.abc import Iterable, Mapping, Sequence
from typing import Optional


class TemporalEvents(list):
    """ List of edge-level events, with optional node and edge attributes.

    Behaves as a list of events: iterating, ``len()``, indexing and comparing refer to the events
    only. Slicing or concatenating returns a plain list, without attributes.

    :param events: List of 3-tuple or 4-tuple events.
    :param node_attrs: Node attributes per snapshot, as returned by
        :func:`~networkx_temporal.transform.to_events`. Optional.
    :param edge_attrs: Edge attributes in columns ``{name: [values]}``, with one value per event,
        or a list with one element per event. Optional.
    """
    def __init__(
        self,
        events: Iterable = (),
        node_attrs: Optional[Mapping] = None,
        edge_attrs: Optional[Sequence] = None,
    ) -> None:
        super().__init__(events)
        if edge_attrs is not None:
            if not isinstance(edge_attrs, Mapping):
                edge_attrs = list(edge_attrs)
            if any(len(v) != len(self) for v in (
                    edge_attrs.values() if isinstance(edge_attrs, Mapping) else [edge_attrs])):
                raise ValueError("Argument `edge_attrs` must have one value per event.")
        self.node_attrs = node_attrs
        self.edge_attrs = edge_attrs

    def __repr__(self) -> str:
        return (f"TemporalEvents({len(self)} events, "
                f"node_attrs={self.node_attrs is not None}, "
                f"edge_attrs={self.edge_attrs is not None})")
