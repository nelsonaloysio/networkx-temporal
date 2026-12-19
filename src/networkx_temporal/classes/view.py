from typing import Sequence

# Events converted to Python objects at a time when iterating over node attributes.
_NODE_ATTRS_CHUNK = 2 ** 16


class NodeAttrsView(Sequence):
    """ Read-only sequence of node attributes per edge event, one
    ``{u: {name: values[t, u]}, v: {name: values[t, v]}}`` for each row ``(u, v, t)`` of
    ``events``: the format returned by :func:`~networkx_temporal.transform.to_events` and
    accepted by :func:`~networkx_temporal.transform.from_events`.

    Entries are built on access from the :math:`t \\times n` array ``values``, instead of
    stored per event, which would take hundreds of bytes per edge; ``list(view)`` returns the
    equivalent list.

    :param events: Integer array of shape :math:`m \\times 3`, with rows :math:`(u, v, t)`.
    :param values: Array of shape :math:`t \\times n`, with one value per snapshot and node.
    :param name: Node attribute name.
    """
    def __init__(self, events: np.ndarray, values: np.ndarray, name: str) -> None:
        self.events, self.values, self.name = events, values, name

    def __len__(self) -> int:
        return len(self.events)

    def __getitem__(self, i: Union[int, slice]) -> Union[dict, list]:
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        u, v, t = self.events[i].tolist()
        return {u: {self.name: self.values[t, u].item()}, v: {self.name: self.values[t, v].item()}}

    def __iter__(self) -> Iterator[dict]:
        # Converts events and their values to Python objects in chunks, not one at a time.
        for lo in range(0, len(self.events), _NODE_ATTRS_CHUNK):
            u, v, t = self.events[lo:lo + _NODE_ATTRS_CHUNK].T
            for ui, vi, cu, cv in zip(u.tolist(), v.tolist(),
                                      self.values[t, u].tolist(), self.values[t, v].tolist()):
                yield {ui: {self.name: cu}, vi: {self.name: cv}}

    def __repr__(self) -> str:
        return f"NodeAttrsView({len(self)} events, name={self.name!r})"
