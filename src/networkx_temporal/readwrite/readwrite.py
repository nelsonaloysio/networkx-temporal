import os.path as osp
from io import BufferedReader, BufferedWriter, BytesIO
from typing import Callable, Optional, Union

import networkx as nx

from .gdf import read_gdf, write_gdf
from ..typing import Literal

_READERS = {
    "gdf": read_gdf,
}
_WRITERS = {
    "gdf": write_gdf,
}


def _get_filepath(
    file: Optional[Union[str, BufferedReader, BufferedWriter, BytesIO]]
) -> Union[str, None]:
    """ Returns file path from file object or string, if available.
    """
    return file if isinstance(file, str) else file.name if hasattr(file, "name") else None


def _get_filename(path: Optional[str]) -> Union[str, None]:
    """ Returns file name from path, if it is a string.
    """
    name = None
    if isinstance(path, str):
        name = osp.splitext(osp.basename(path[:-4] if path.endswith(".zip") else path))[0]
    return name


def _get_format(
    path: Optional[str],
    frmt: Optional[Union[str, Callable]] = None,
) -> Union[str, None]:
    """ Returns file format from path, if it is a string.
    """
    if callable(frmt):
        return frmt
    elif isinstance(frmt, str):
        return frmt.lower().lstrip(".")
    elif isinstance(path, str):
        frmt = osp.splitext(path[:-4] if path.endswith(".zip") else path)[-1]
        frmt = frmt.lower().lstrip(".")
        return frmt
    return None


def _get_format_ext(frmt: Optional[str]) -> str:
    """ Returns file format extension, if available.
    """
    ext = ""
    if isinstance(frmt, str):
        ext = f".{frmt}"
    elif callable(frmt) and any(frmt.__name__.startswith(_) for _ in ("generate_", "write_")):
        ext = f".{frmt.__name__.split('_', 1)[-1]}"
    return ext


def _get_function(
    frmt: Union[str, Callable],
    prefix: Literal["generate", "read", "write"]
) -> Union[Callable, None]:
    """ Returns generator, reader, or writer function, if format is a string.
    """
    if callable(frmt):
        return frmt
    if isinstance(frmt, str):
        if prefix == "read" and frmt in _READERS:
            return _READERS[frmt]
        if prefix == "write" and frmt in _WRITERS:
            return _WRITERS[frmt]
        return getattr(nx, f"{prefix}_{frmt}", None)
    return None
