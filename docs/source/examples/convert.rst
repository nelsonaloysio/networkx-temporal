.. include:: ../include-template.rst

#####################
Convert and transform
#####################

   .. image:: https://colab.research.google.com/assets/colab-badge.svg
      :target: https://colab.research.google.com/github/nelsonaloysio/networkx-temporal/blob/main/notebook/networkx-temporal-02-convert.ipynb
      :alt: Open on Colab
      :align: right

   Examples in this guide are also available as an interactive
   `Jupyter notebook
   <https://github.com/nelsonaloysio/networkx-temporal/blob/main/notebook/networkx-temporal-02-convert.ipynb>`__.

This package provides a set of functions to manipulate graph classes, formats, and representations.
In this context, :func:`~networkx_temporal.classes.TemporalGraph.convert` refers to third-party
libraries, e.g., `igraph <https://igraph.org/python>`__, and
:mod:`~networkx_temporal.transform` refers to native underlying data structures used to store
network data, e.g., `event-based temporal graphs <#event-based-temporal-graph>`__.


Graph types and classes
=======================

The :mod:`~networkx_temporal.transform` module provides functions to convert among different
:class:`~networkx_temporal.classes.TemporalGraph` types, depending on whether the underlying data
structure allows parallel edges (multigraphs) or not.
Static or temporal multigraphs may be converted to graphs without parallel edges and vice-versa.

.. code-block:: python

   >>> import networkx_temporal as tx
   >>>
   >>> TG = tx.temporal_graph(directed=True)  # tx.TemporalMultiDiGraph()
   >>>
   >>> TG.add_edge("a", "b", time=0)
   >>> TG.add_edge("c", "b", time=1)
   >>> TG.add_edge("d", "c", time=2)
   >>> TG.add_edge("d", "e", time=2)
   >>> TG.add_edge("a", "c", time=2)
   >>> TG.add_edge("f", "e", time=3)
   >>> TG.add_edge("f", "a", time=3)
   >>> TG.add_edge("f", "b", time=3)
   >>>
   >>> print(TG)

   TemporalMultiDiGraph (t=1) with 6 nodes and 8 edges

.. code-block:: python

   >>> TG.add_edge("c", "b", time=0)   # <-- parallel edge
   >>> print(TG)

   TemporalMultiDiGraph (t=1) with 6 nodes and 9 edges

The :func:`~networkx_temporal.classes.from_multigraph` function combines parallel edges
and sums their ``weight`` (default: :math:`1`) values. Notice that :math:`(c, b)` ``time``
is now set to :math:`0`, as later attribute values take precedence over earlier ones:

.. code-block:: python

   >>> TG = tx.from_multigraph(TG)
   >>> TG.edge("c", "b")

   {0: {'time': 0, 'weight': 2}}

Converting the resulting
:class:`~networkx_temporal.classes.TemporalDiGraph`
back to a
:class:`~networkx_temporal.classes.TemporalMultiDiGraph`
does not restore data:

.. code-block:: python

   >>> TG = tx.to_multigraph(TG)
   >>> print(TG)

   TemporalMultiDiGraph (t=1) with 6 nodes and 8 edges

.. code-block:: python

   >>> TG.add_edge("c", "b", time=1)   # <-- parallel edge
   >>> print(TG)

   TemporalMultiDiGraph (t=1) with 6 nodes and 9 edges


Graph representations
=====================

Once instantiated, :class:`~networkx_temporal.classes.TemporalGraph` objects may be transformed into
different representations, depending on the analysis or visualization requirements. Due to the
nature of temporal graphs, some representations may not preserve all the data, such as dynamic node
attributes.

Observe that the total number of returned nodes :math:`V` and edges :math:`E`
after transformation might differ from the number of temporal nodes :math:`V_T` and
edges :math:`E_T`, depending on the data and method used:

+------------------+----------------------+---------------------+-------------------------------------+-------------------------------------+
| Representation   | .. centered:: Order  | .. centered:: Size  | Dynamic node attributes             | Dynamic edge attributes             |
+==================+======================+=====================+=====================================+=====================================+
| |to_static|_     | :math:`V = V_T`      | :math:`E = E_T`     | .. centered:: |:x:|                 | .. centered:: |:heavy_check_mark:|  |
+------------------+----------------------+---------------------+-------------------------------------+-------------------------------------+
| |to_snapshots|_  | :math:`V \ge V_T`    | :math:`E = E_T`     | .. centered:: |:heavy_check_mark:|  | .. centered:: |:heavy_check_mark:|  |
+------------------+----------------------+---------------------+-------------------------------------+-------------------------------------+
| |to_events|_     | :math:`V = V_T`      | :math:`E = E_T`     | .. centered:: |:heavy_check_mark:|  | .. centered:: |:heavy_check_mark:|  |
+------------------+----------------------+---------------------+-------------------------------------+-------------------------------------+
| |to_unrolled|_   | :math:`V \ge V_T`    | :math:`E \ge E_T`   | .. centered:: |:heavy_check_mark:|  | .. centered:: |:heavy_check_mark:|  |
+------------------+----------------------+---------------------+-------------------------------------+-------------------------------------+

.. .. |to_static| replace:: :func:`~networkx_temporal.classes.TemporalGraph.to_static`
.. .. |to_snapshots| replace:: :func:`~networkx_temporal.classes.TemporalGraph.to_snapshots`
.. .. |to_events| replace:: :func:`~networkx_temporal.classes.TemporalGraph.to_events`
.. .. |to_unrolled| replace:: :func:`~networkx_temporal.classes.TemporalGraph.to_unrolled`

.. |to_static| replace:: Static
.. _to_static: #static-graph

.. |to_snapshots| replace:: Snapshots\*
.. _to_snapshots: #snapshot-based-temporal-graph

.. |to_events| replace:: Events
.. _to_events: #event-based-temporal-graph

.. |to_unrolled| replace:: Unrolled
.. _to_unrolled: #unrolled-temporal-graph

(\*) Default underlying data structure for temporal graphs with multiple snapshots on
:func:`~networkx_temporal.classes.TemporalGraph.slice`.


Static graph
------------

A static graph :const:`G` is a single graph object containing all the nodes and edges found in the
temporal graph. It is the simplest representation of a network and is the most common type of graph.

.. attention::

   Dynamic node attributes are not preserved when transforming a temporal to a static graph.

.. seealso::

   The `Basic operations → Import static graphs <basics.html#import-static-graphs>`__ page for
   more static graph conversion examples.


:const:`TG` → :const:`G`
^^^^^^^^^^^^^^^^^^^^^^^^

Transforming a :class:`~networkx_temporal.classes.TemporalGraph` into a static graph
with the :func:`~networkx_temporal.classes.TemporalGraph.to_static` method:

.. code-block:: python

   >>> G = TG.to_static()
   >>> print(G)

   MultiDiGraph with 6 nodes and 9 edges

.. code-block:: python

   >>> tx.draw(G, layout="kamada_kawai", labels=True, suptitle="Static Graph")

.. image:: ../../assets/figure/notebook/networkx-temporal-02-convert_0.png
   :align: center

|


:const:`G` → :const:`TG`
^^^^^^^^^^^^^^^^^^^^^^^^

Transforming a static graph into a :class:`~networkx_temporal.classes.TemporalGraph`
with the :func:`~networkx_temporal.transform.from_static` function:

.. code-block:: python

   >>> TG = tx.from_static(G)
   >>> TG = TG.slice(attr="time")
   >>> print(TG)

   TemporalMultiDiGraph (t=4) with 6 nodes and 9 edges


Snapshot-based temporal graph
-----------------------------

A snapshot-based temporal graph :const:`STG` is a sequence of graphs where each element represents
a snapshot of the original temporal graph. It is the most common representation of temporal graphs.

.. note::

   Like the :func:`~networkx_temporal.classes.TemporalGraph.slice` method,
   :func:`~networkx_temporal.classes.TemporalGraph.to_snapshots` internally returns
   views of the original graph data, so no data is copied unless specified otherwise, i.e., by
   passing ``as_view=False`` to the function.


:const:`TG` → :const:`STG`
^^^^^^^^^^^^^^^^^^^^^^^^^^

Transforming a :class:`~networkx_temporal.classes.TemporalGraph` into a snapshot-based
temporal graph with :func:`~networkx_temporal.classes.TemporalGraph.to_snapshots`:

.. code-block:: python

   >>> STG = TG.to_snapshots()
   >>> STG

   [<networkx.classes.multidigraph.MultiDiGraph at 0x7fd9132420d0>,
    <networkx.classes.multidigraph.MultiDiGraph at 0x7fd913193710>,
    <networkx.classes.multidigraph.MultiDiGraph at 0x7fd912906d50>,
    <networkx.classes.multidigraph.MultiDiGraph at 0x7fd91290d350>]


:const:`STG` → :const:`TG`
^^^^^^^^^^^^^^^^^^^^^^^^^^

Transforming a snapshot-based temporal graph into a :class:`~networkx_temporal.classes.TemporalGraph`
with :func:`~networkx_temporal.transform.from_snapshots`:

.. code-block:: python

   >>> TG = tx.from_snapshots(STG).copy()
   >>> print(TG)

   TemporalMultiDiGraph (t=4) with 6 nodes and 9 edges


Event-based temporal graph
--------------------------

An event-based temporal graph :const:`ETG` is a sequence of 3- or 4-tuple edge-based events.

* **3-tuples** (:math:`u, v, t`), where elements are the source node, target node, and time attribute;

* **4-tuples** (:math:`u, v, t, \delta`), where an additional element :math:`\delta` is either an
  ``int`` for edge addition (``1``) or deletion (``-1``) events, or a ``float`` for the duration
  of the interaction (zero for a single snapshot).

Depending on the temporal graph data, one of these may allow a more compact representation than the
others. The default is to return a 3-tuple sequence, also known as a *stream graph*.

.. note::

   As events are edge-based, node isolates without self-loops are not preserved.


:const:`TG` → :const:`ETG`
^^^^^^^^^^^^^^^^^^^^^^^^^^

Transforming a :class:`~networkx_temporal.classes.TemporalGraph` into an event-based temporal
graph with :func:`~networkx_temporal.classes.TemporalGraph.to_events`:

.. code-block:: python

   >>> ETG = TG.to_events()  # delta=None
   >>> len(ETG)

   9

.. code-block:: python

   >>> ETG = TG.to_events(delta=int)
   >>> list(ETG)

   [('a', 'b', 0, 1),
    ('c', 'b', 0, 1),
    ('a', 'b', 1, -1),
    ('a', 'c', 2, 1),
    ('d', 'c', 2, 1),
    ('d', 'e', 2, 1),
    ('c', 'b', 2, -1),
    ('f', 'e', 3, 1),
    ('f', 'a', 3, 1),
    ('f', 'b', 3, 1),
    ('a', 'c', 3, -1),
    ('d', 'c', 3, -1),
    ('d', 'e', 3, -1)]

.. code-block:: python

   >>> ETG = TG.to_events(delta=float)
   >>> list(ETG)

   [('a', 'b', 0, 0.0),
    ('c', 'b', 0, 1.0),
    ('a', 'c', 2, 0.0),
    ('d', 'c', 2, 0.0),
    ('d', 'e', 2, 0.0),
    ('f', 'e', 3, 0.0),
    ('f', 'a', 3, 0.0),
    ('f', 'b', 3, 0.0)]

The events are returned as a list. To preserve node and edge attributes from the temporal graph
as well, use ``node_attrs`` and ``edge_attrs``, which return a
:class:`~networkx_temporal.classes.EventList` instead: a list of events, with ``node_attrs``
as columns per snapshot, ``{t: {name: [values], '_index': [ids]}, '_name': [nodes]}``, and
``edge_attrs`` as columns, ``{name: [values]}``, with one value per event:

.. code-block:: python

   >>> ETG = TG.to_events(node_attrs=True, edge_attrs=True)
   >>> ETG

   EventList(9 events, node_attrs=True, edge_attrs=True)

:const:`ETG` → :const:`TG`
^^^^^^^^^^^^^^^^^^^^^^^^^^

The returned object is a multigraph by default, with node and edge attributes preserved:

.. code-block:: python

   >>> TG = tx.from_events(ETG, directed=True)  # multigraph=True
   >>> print(TG)

   TemporalMultiDiGraph (t=4) with 6 nodes and 9 edges


Unrolled temporal graph
-----------------------

An unrolled temporal graph :const:`UTG` is a single graph object that contains the original temporal
data, plus additional time-adjacent node copies (from each snapshot) and edge couplings connecting
them. It is mainly useful for certain analysis and visualization tasks, e.g., based on temporal flows.

.. seealso::

   For an example with temporal node centrality metrics, see
   `Kim & Anderson, 2012 <https://doi.org/10.1103/PhysRevE.85.026107>`_ [1]_.


:const:`TG` → :const:`UTG`
^^^^^^^^^^^^^^^^^^^^^^^^^^

Transforming a :class:`~networkx_temporal.classes.TemporalGraph` into an unrolled temporal
graph with :func:`~networkx_temporal.classes.TemporalGraph.to_unrolled`:

.. code-block:: python

   >>> UTG = TG.to_unrolled()  # edge_couplings=True (default)
   >>> print(UTG)

   MultiDiGraph named 'UnrolledMultiDiGraph' with 13 nodes and 16 edges

Let's draw the resulting graph with original nodes in red, copies in black, and dotted edge couplings:

.. code-block:: python

   >>> def draw_unrolled(UTG, **kwargs):
   ...     return tx.draw(
   ...         UTG,
   ...         layout=tx.unrolled_layout,
   ...         labels={n: f"{n.split('_')[0]}$_{n.split('_')[1]}$" for n in UTG.nodes()},
   ...         style=[':' if u.split("_", 1)[0] == v.split("_", 1)[0] else '-' for u, v in UTG.edges()],
   ...         font_size=10,
   ...         arrowsize=15,
   ...         **kwargs,
   ...     )
   >>>
   >>> node_color = [
   ...     "tab:red" if int(n.split("_")[1]) == TG.index_node(n.split("_")[0])[0] else "#333"
   ...     for n in UTG.nodes()]
   >>>
   >>> draw_unrolled(UTG,
   ...               node_color=node_color,
   ...               connectionstyle="arc3,rad=0.25",
   ...               title="Unrolled Temporal Graph")

.. image:: ../../assets/figure/notebook/networkx-temporal-02-convert_1.png
   :align: center

|

Nodes in an edge are by default represented in the same snapshot, e.g., from :math:`u_t`
to :math:`v_t`. The ``delta`` parameter allows to create edges connecting nodes across time, e.g.,
from :math:`u_t` to :math:`v_{t+\delta}`, considering a graph- or edge-level attribute, ``delta='duration'``,
or time difference, e.g., ``delta=1``.

In the following plot with ``delta=1``, nodes that were not present in ``UTG`` graph are
colored in green:

.. code-block:: python

   >>> UTG_delta = TG.to_unrolled(delta=1)
   >>>
   >>> node_color = [
   ...     "#333" if UTG.has_node(n) else "tab:green" for n in UTG_delta.nodes()]
   >>>
   >>> draw_unrolled(UTG_delta,
   ...               node_color=node_color,
   ...               connectionstyle="arc3,rad=0.1",
   ...               title="Unrolled Temporal Graph ($\\delta=1$)")

.. image:: ../../assets/figure/notebook/networkx-temporal-02-convert_2.png
   :align: center

|

By default, only the nodes linked by edges are added, :math:`u_t` and :math:`v_{t+\delta}`.
To add nodes at origin event times as in [1]_, pass ``method='time_ordered'``.
Note that the resulting graph is the same unles :math:`\delta > 0`.

.. code-block:: python

   >>> UTG_delta_ = TG.to_unrolled(method="time_ordered", delta=1)
   >>>
   >>> node_color = [
   ...     "#333" if UTG.has_node(n) else "tab:blue" for n in UTG_delta_.nodes()]
   >>>
   >>> draw_unrolled(UTG_delta_,
   ...               node_color=node_color,
   ...               connectionstyle="arc3,rad=0.1",
   ...               title="Unrolled Temporal Graph (method='time_ordered', $\\delta=1$)")

.. image:: ../../assets/figure/notebook/networkx-temporal-02-convert_3.png
   :align: center

|

Lastly, the additional parameters ``edge_couplings`` and ``node_copies`` allow further control over
the creation of temporal node copies and edge couplings. A comparison of the newly added nodes:

.. code-block:: python

   >>> import matplotlib.pyplot as plt
   >>>
   >>> fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(8, 2))
   >>>
   >>> UTG_fill = TG.to_unrolled(delta=1, node_copies="fill")
   >>> UTG_persist = TG.to_unrolled(delta=1, node_copies="persist")
   >>> UTG_all = TG.to_unrolled(delta=1, node_copies="all")
   >>>
   >>> draw_unrolled(
   ...     UTG_fill,
   ...     node_color=["#333" if UTG.has_node(n) else "tab:green" for n in UTG_fill.nodes()],
   ...     node_size=200, fig=fig, ax=0, title="node_copies='fill'")
   >>>
   >>> draw_unrolled(
   ...     UTG_persist,
   ...     node_color=["#333" if UTG_fill.has_node(n) else "tab:green" for n in UTG_persist.nodes()],
   ...     node_size=200, fig=fig, ax=1, title="node_copies='persist'")
   >>>
   >>> draw_unrolled(
   ...     UTG_all,
   ...     node_color=["#333" if UTG_persist.has_node(n) else "tab:green" for n in UTG_all.nodes()],
   ...     node_size=200, fig=fig, ax=2, title="node_copies='all'")

.. image:: ../../assets/figure/notebook/networkx-temporal-02-convert_4.png
   :align: center

|


:const:`UTG` → :const:`TG`
^^^^^^^^^^^^^^^^^^^^^^^^^^

As with events, node and edge attributes are not preserved when unrolling and rerolling graphs,
but their structural information is retained.
Obtaining a :class:`~networkx_temporal.classes.TemporalGraph`
with :func:`~networkx_temporal.transform.from_unrolled`:

.. code-block:: python

   >>> TG = tx.from_unrolled(UTG)
   >>> print(TG)

   TemporalMultiDiGraph (t=4) with 6 nodes and 9 edges


External library formats
========================

Support for the following external libraries is currently implemented:

+-------------------------------------------------------------------+--------------------------------------+-------------------------------------------------------------------+
| Format                                                            | Parameter (Package)                  | .. centered:: Calls (Function)                                    |
+===================================================================+======================================+===================================================================+
| `cuGraph <https://docs.rapids.ai/api/cugraph/stable/>`__          | .. centered:: ``'cugraph'``          | .. centered:: :func:`~networkx_temporal.utils.to_cugraph`         |
+-------------------------------------------------------------------+--------------------------------------+-------------------------------------------------------------------+
| `CuPy <https://cupy.dev>`__                                       | .. centered:: ``'cupy'``             | .. centered:: :func:`~networkx_temporal.utils.to_cupy`            |
+-------------------------------------------------------------------+--------------------------------------+-------------------------------------------------------------------+
| `Deep Graph Library <https://www.dgl.ai>`__                       | .. centered:: ``'dgl'``              | .. centered:: :func:`~networkx_temporal.utils.to_dgl`             |
+-------------------------------------------------------------------+--------------------------------------+-------------------------------------------------------------------+
| `DyNetX <https://dynetx.readthedocs.io>`__                        | .. centered:: ``'dynetx'``           | .. centered:: :func:`~networkx_temporal.utils.to_dynetx`          |
+-------------------------------------------------------------------+--------------------------------------+-------------------------------------------------------------------+
| `graph-tool <https://graph-tool.skewed.de>`__                     | .. centered:: ``'graph_tool'``       | .. centered:: :func:`~networkx_temporal.utils.to_graph_tool`      |
+-------------------------------------------------------------------+--------------------------------------+-------------------------------------------------------------------+
| `igraph <https://igraph.org/python>`__                            | .. centered:: ``'igraph'``           | .. centered:: :func:`~networkx_temporal.utils.to_igraph`          |
+-------------------------------------------------------------------+--------------------------------------+-------------------------------------------------------------------+
| `NetworKit <https://networkit.github.io>`__                       | .. centered:: ``'networkit'``        | .. centered:: :func:`~networkx_temporal.utils.to_networkit`       |
+-------------------------------------------------------------------+--------------------------------------+-------------------------------------------------------------------+
| `NumPy <https://numpy.org>`__                                     | .. centered:: ``'numpy'``            | .. centered:: :func:`~networkx_temporal.utils.to_numpy`           |
+-------------------------------------------------------------------+--------------------------------------+-------------------------------------------------------------------+
| `Pandas <https://pandas.pydata.org>`__                            | .. centered:: ``'pandas'``           | .. centered:: :func:`~networkx_temporal.utils.to_pandas`          |
+-------------------------------------------------------------------+--------------------------------------+-------------------------------------------------------------------+
| `PyTorch Geometric <https://pytorch-geometric.readthedocs.io>`__  | .. centered:: ``'torch_geometric'``  | .. centered:: :func:`~networkx_temporal.utils.to_torch_geometric` |
+-------------------------------------------------------------------+--------------------------------------+-------------------------------------------------------------------+
| `SciPy <https://scipy.org>`__                                     | .. centered:: ``'scipy'``            | .. centered:: :func:`~networkx_temporal.utils.to_scipy`           |
+-------------------------------------------------------------------+--------------------------------------+-------------------------------------------------------------------+
| `SNAP <https://snap.stanford.edu>`__                              | .. centered:: ``'snap'``             | .. centered:: :func:`~networkx_temporal.utils.to_snap`            |
+-------------------------------------------------------------------+--------------------------------------+-------------------------------------------------------------------+
| `StellarGraph <https://stellargraph.readthedocs.io>`__            | .. centered:: ``'stellargraph'``     | .. centered:: :func:`~networkx_temporal.utils.to_stellargraph`    |
+-------------------------------------------------------------------+--------------------------------------+-------------------------------------------------------------------+
| `Teneto <https://teneto.readthedocs.io>`__                        | .. centered:: ``'teneto'``           | .. centered:: :func:`~networkx_temporal.utils.to_teneto`          |
+-------------------------------------------------------------------+--------------------------------------+-------------------------------------------------------------------+

Graphs may be converted to a different library format with the high-level
:func:`~networkx_temporal.classes.TemporalGraph.convert` function:

.. code-block:: python

   >>> tx.convert(TG, "igraph")

   [<igraph.Graph at 0x7ff6f1803e40>,
    <igraph.Graph at 0x7ff6f181c040>,
    <igraph.Graph at 0x7ff6f181c140>,
    <igraph.Graph at 0x7ff6f181c240>]

By default, the number of objects returned matches the number of slices (snapshots). To return a
single object containing all the nodes and edges found in the temporal graph:

.. code-block:: python

   >>> tx.convert(TG.to_static(), "igraph")

   <igraph.Graph at 0x7ff6f1803d40>


File readers and writers
========================

Reading and writing temporal graph data to and from external file formats is supported
through the :mod:`~networkx_temporal.readwrite` module,
for which :func:`~networkx_temporal.readwrite.read_graph`
and :func:`~networkx_temporal.readwrite.write_graph`
offer a high-level interface:

.. code-block:: python

   >>> tx.write_graph(TG, "temporal-graph.graphml.zip")
   >>> TG = tx.read_graph("temporal-graph.graphml.zip")
   >>> print(TG)

   TemporalDiGraph named 'temporal-graph' (t=4) with 6 nodes and 9 edges

File formats supported by the installed version of NetworkX may be used to read and write temporal
graph data, including GML, GEXF, GraphML, Pajek, LEDA, and adjacency list formats.
Input and output may be omitted or fed directly to the functions as well:

.. code-block:: python

   >>> byte_data = tx.write_graph(TG, format="graphml")
   >>> TG = tx.read_graph(byte_data)
   >>> print(TG)

   TemporalDiGraph (t=4) with 6 nodes and 9 edges

Additional support for the GDF format is provided and requires the
`networkx-gdf <https://pypi.org/project/networkx-gdf/>`__ package to be installed. The GDF format
is a legacy tabular format for graphs, where nodes and edges are defined in separate sections,
still supported by `Gephi <https://gephi.org>`__ and other external tools.

.. seealso::

   The `read and write documentation <https://networkx.org/documentation/stable/reference/readwrite/index.html>`__
   from NetworkX for a list of supported formats and details.

-----

.. rubric:: References

.. [1] Kim, H. & Anderson, R. (2012). Temporal node centrality in complex networks.
   Physical Review E, 85(2).