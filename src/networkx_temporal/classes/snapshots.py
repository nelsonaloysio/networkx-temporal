from collections.abc import ItemsView, Mapping, ValuesView


class _Snapshots(Mapping):
    """ Read-only mapping of index labels to snapshots.
    """
    def __init__(self, TG):
        self._TG = TG

    def __getitem__(self, label):
        try:
            return self._TG.graphs[self._TG.index.index(label)]
        except ValueError:
            raise KeyError(label) from None

    def __iter__(self):
        return iter(self._TG.index)

    def __len__(self):
        return len(self._TG)


class _SnapshotItems(ItemsView):
    """ View of (label, snapshot) pairs, iterated in order instead of looked up by label.
    """
    def __iter__(self):
        return zip(self._mapping, self._mapping._TG.graphs)


class _SnapshotValues(ValuesView):
    """ View of snapshots, iterated in order instead of looked up by label.
    """
    def __iter__(self):
        return iter(self._mapping._TG.graphs)

    def __contains__(self, value):
        return any(G is value or G == value for G in self)
