import gzip
from datetime import datetime
from pathlib import Path

import networkx as nx

from ....transform import from_static
from ....typing import TemporalMultiDiGraph

_DATA_PATH = Path(__file__).parent.resolve()

_DATA_URL = "https://zenodo.org/records/17860933/files/pubmed-features.csv.zip"


def school_graph() -> TemporalMultiDiGraph:
    """ Returns the School temporal graph.

    The School dataset [16]_ is a contact network among high school students in Marseilles, France,
    constructed in December 2013. Students wore sensors and each contact was recorded in 20-second
    intervals. Edges have a ``'time'`` attribute indicating the original unix timestamp of the
    interaction, and a ``'simplex'`` attribute with the clique information in the original dataset.

    By default, the returned graph is sliced into daily periods, for a total of 5 snapshots.

    .. rubric:: Example

    To load the dataset already sliced into daily snapshots:

    .. code-block:: python

        >>> import networkx_temporal as tx
        >>>
        >>> TG = tx.generators.school_graph()
        >>> print(TG)

        TemporalMultiDiGraph named 'School' (t=5) with 327 nodes and 189928 edges

    .. [16] R. Mastrandrea, J. Fournet, A. Barrat (2015).
       Contact Patterns in a High School: A Comparison between Data Collected Using Wearable
       Sensors, Contact Diaries and Friendship Surveys.
       PloS one 10(9).

    :note: Dataset and files available from `Cornell <https://www.cs.cornell.edu/~arb/data/contact-high-school/>`__.
    """
    def to_date(x):
        # Convert unix timestamp to "2002-04-05" for slicing.
        return datetime.strftime(datetime.fromtimestamp(x), "%Y-%m-%d")

    with gzip.open(_DATA_PATH / "school.csv.gz", "r") as f:
        G = nx.read_edgelist(f.readlines()[1:],
                             create_using=nx.MultiDiGraph,
                             data=[("time", int), ("clique", int)],
                             delimiter=",",
                             nodetype=str)

    TG = from_static(G)
    TG = TG.slice(attr="time", applymap=to_date)
    TG.name = "School"
    return TG
