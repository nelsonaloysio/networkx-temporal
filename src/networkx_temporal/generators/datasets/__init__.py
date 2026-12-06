from .collegemsg import collegemsg_graph
from .fediverse import fediverse_graph
from .pubmed import pubmed_graph
from .school import school_graph
from .travian import travian_graph

DATASETS = [
    "collegemsg",
    # "fediverse",
    "pubmed",
    "school",
    "travian"
]

__all__ = (
    "collegemsg_graph",
    "fediverse_graph",
    "pubmed_graph",
    "school_graph",
    "travian_graph",
)