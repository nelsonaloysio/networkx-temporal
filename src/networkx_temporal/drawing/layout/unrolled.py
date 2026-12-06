from typing import Optional

from ...classes import is_unrolled_graph
from ...typing import StaticGraph


def unrolled_layout(
    UTG: StaticGraph,
    nodes: Optional[list] = None,
) -> dict:
    """ Compute unrolled temporal graph node positions.

    .. seealso::

       The `Examples → Convert and transform → Unrolled temporal graphs <../examples/convert.html#unrolled-temporal-graph>`__
       page.

    :param object UTG: A :class:`~networkx_temporal.classes.TemporalGraph` or unrolled static
        graph from :func:`~networkx_temporal.transform.to_unrolled` function.
    :param nodes: A list of node identifiers to sort the layout by.
    """
    if not is_unrolled_graph(UTG):
        raise TypeError("Argument `UTG` must be a static unrolled temporal graph.")

    if not nodes:
        nodes = sorted(
            set([n.rsplit("_")[0] for n in UTG.nodes()])
        )
    pos = {node: (int(node.rsplit("_")[1]), -nodes.index(node.rsplit("_")[0]))
           for node in UTG.nodes()}

    return pos
