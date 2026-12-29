import os.path as osp
import re
import zipfile
from io import BufferedReader, BufferedWriter, BytesIO, StringIO, TextIOWrapper
from typing import Callable, Optional, Union
from urllib.parse import unquote

import networkx as nx

from .readwrite import _get_filename, _get_filepath, _get_format, _get_function
from ..transform import from_snapshots, from_static
from ..typing import TemporalGraph


def read_graph(
    file: Union[str, BufferedReader, BytesIO],
    format: Optional[Union[str, Callable]] = None,
    name: Optional[Union[str, bool]] = None,
    **kwargs,
) -> TemporalGraph:
    """ Returns a :class:`~networkx_temporal.classes.TemporalGraph` from file or binary object.

    If ``file`` is a compressed
    `ZipFile <https://docs.python.org/3/library/zipfile.html#zipfile.ZipFile>`__,
    it must contain one or more graphs named ``{name}_{t}.{ext}``,
    where ``t`` is their snapshot index and ``ext`` is the extension format,
    or ``{name}_{t}_{label}.{ext}`` for snapshots with an index label.
    See: :func:`~networkx_temporal.readwrite.write_graph`.

    .. rubric:: Example

    Reading a temporal graph from a compressed file:

    .. code-block:: python

        >>> import networkx_temporal as tx
        >>>
        >>> TG = tx.read_graph("snapshots.graphml.zip")

    .. seealso::

        The latest `read and write documentation
        <https://networkx.org/documentation/stable/reference/readwrite/index.html>`__
        from NetworkX for a list of supported formats.

    :param object file: Binary file-like object or string containing path to ZIP file.
    :param format: Extension format or callable function to read compressed graphs with. If unset,
        it is inferred from their file extension.
    :param name: Name of the returned graph. If unset, the file name is used if ``file`` is a path
        (and none for binary objects). Set to ``False`` to leave the graph unnamed.
    :param kwargs: Additional arguments to pass to NetworkX reader function.
    """
    if not (name is None or name is False or isinstance(name, str)):
        raise TypeError("Argument `name` must be a string, `False`, or `None`.")

    name = _get_filename(file) if name is None else (name or None)

    def read(file, frmt, **kwargs):
        path = _get_filepath(file)
        frmt = _get_format(path, format)
        func = _get_function(frmt, "read")

        if frmt is None:
            raise ValueError("Missing extension format to read graph in file name or `format`.")
        if not isinstance(frmt, str) and not callable(frmt):
            raise TypeError(f"Argument `frmt` expects a string or callable, not {type(frmt)}.")
        if func is None:
            raise ValueError(f"Extension '{frmt}' is not among supported NetworkX formats: "
                             f"{[f[5:] for f in dir(nx) if f.startswith('read_')]}")

        return func(file, **kwargs)

    if isinstance(file, str) and osp.isdir(file):
        raise FileNotFoundError("Argument `file` must be a file path or object, not a directory.")
    if isinstance(file, TextIOWrapper):
        raise TypeError(
            f"File must be opened in binary mode, "
            f"received {type(file)} but expected {BufferedWriter}."
        )
    if isinstance(file, StringIO):
        raise TypeError(
            f"Buffer must be binary, "
            f"received {type(file)} but expected {BytesIO}."
        )
    if isinstance(file, bytes):
        file = BytesIO(file)

    if zipfile.is_zipfile(f"{file}.zip") and not zipfile.is_zipfile(file):
        file += ".zip"

    if zipfile.is_zipfile(file):
        with zipfile.ZipFile(file, "r") as zf:
            if len(zf.namelist()) == 0:
                raise ValueError("ZIP file is empty.")
            if len(zf.namelist()) == 1:
                with zf.open(zf.namelist()[0]) as f:
                    TG = from_static(read(f, format, **kwargs))
            else:
                # Files share their name up to the snapshot index, followed by its label, if any.
                stems = [osp.splitext(z)[0] for z in zf.namelist()]
                prefix = osp.commonprefix(stems)
                prefix = prefix[:prefix.rfind("_") + 1]
                parts = [re.fullmatch(r"(\d+)(?:_(.*))?", s[len(prefix):], re.S) for s in stems]

                if not prefix or not all(parts):
                    raise ValueError(
                        "Snapshots in ZIP file must contain an index 't' in their filename, "
                        "such as '{name}_{t}.{ext}' or '{name}_{t}_{label}.{ext}'."
                    )

                order = sorted(range(len(stems)), key=lambda i: int(parts[i].group(1)))
                TG = from_snapshots([
                    read(zf.open(zf.namelist()[i]), format, **kwargs) for i in order
                ])
                labels = [parts[i].group(2) for i in order]
                if any(label is not None for label in labels):
                    TG.index = [None if label is None else unquote(label) for label in labels]
    else:
        TG = from_static(read(file, format, **kwargs))

    TG.name = name
    return TG
