   .. include:: ../include-template.rst

##############
Drawing graphs
##############

   .. image:: https://colab.research.google.com/assets/colab-badge.svg
      :target: https://colab.research.google.com/github/nelsonaloysio/networkx-temporal/blob/main/notebook/networkx-temporal-06-draw.ipynb
      :alt: Open on Colab
      :align: right

   Examples in this guide are also available as an interactive
   `Jupyter notebook
   <https://github.com/nelsonaloysio/networkx-temporal/blob/main/notebook/networkx-temporal-06-draw.ipynb>`__.


This section showcases how to render small and large-scale graphs with NetworkX and Datashader.
It shows how to select a renderer, style nodes, edges, and labels across snapshots consistently.


Graph renderers
===============

The :func:`~networkx_temporal.drawing.draw` function plots a temporal or static graph and selects a
renderer according to the ``backend`` argument: the default ``'networkx'`` backend calls
:func:`~networkx_temporal.drawing.draw_networkx`, suiting smaller graphs and Markov chains with
per-element styling. However, it does not scale well to large graphs.

Alternatively, the ``'datashader'`` backend calls :func:`~networkx_temporal.drawing.draw_datashader`,
suitable for denser graphs but with less control over individual elements, e.g., no arrows on
directed edges. Both renderers share most arguments, such as ``pos``, ``layout``, ``figsize``,
and ``node_opts``; see the `drawing API <../api/drawing.html>`__ for details.

Optional dependencies for both renderers can be installed from the ``draw`` extra:

.. code-block:: bash

   pip install 'networkx-temporal[draw]'

Let's first load an :func:`~networkx_temporal.generators.example_sbm_graph` and get its node-level
``community`` attribute values:

.. code-block:: python

   >>> import networkx_temporal as tx
   >>>
   >>> TG = tx.example_sbm_graph()
   >>> print(TG)
   >>>
   >>> community = tx.get_node_attributes(TG, "community", index=False)

   TemporalMultiGraph (t=3) with 75 nodes and 620 edges


Drawing with NetworkX
=====================

The NetworkX renderer draws each snapshot on a Matplotlib subplot using NetworkX's drawing
functions. Passing ``temporal_node_color`` colors nodes per snapshot, here by
their community:

.. code-block:: python

   >>> tx.draw(TG,
   ...         layout="kamada_kawai",
   ...         figsize=(6, 2),
   ...         node_size=50,
   ...         temporal_node_color=community,
   ...         suptitle="Example SBM graph")

.. image:: ../../assets/figure/notebook/networkx-temporal-06-draw_0.png
   :align: center

|

In this example, ``layout='kamada_kawai'`` was passed to compute node positions per snapshot.
The same may be achieved by calling the :func:`~networkx_temporal.drawing.layout` function,
passing the output as the ``pos`` parameter.

.. hint::

   Node positions can be computed with GPU-accelerated backends, such as
   `cuGraph ForceAtlas2 <https://docs.nvidia.com/cugraph/latest/api_docs/api/cugraph/cugraph.force_atlas2/>`__.
   See `GPU acceleration → Drawing graphs <gpu.html#for-drawing-graphs>`__ for requirements and
   examples.


Let's build a different graph with four snapshots for the next example, highlighting node additions.

.. code-block:: python

   >>> TGs = tx.temporal_graph(directed=True)
   >>>
   >>> TGs.add_edges_from([
   ...     ("a", "b", {"time": 0}),
   ...     ("c", "b", {"time": 1}),
   ...     ("d", "c", {"time": 2}),
   ...     ("d", "e", {"time": 2}),
   ...     ("a", "c", {"time": 2}),
   ...     ("f", "e", {"time": 3}),
   ...     ("f", "a", {"time": 3}),
   ...     ("f", "b", {"time": 3}),
   ... ])
   >>>
   >>> TGs = TGs.slice(attr="time")
   >>> print(TGs)

   TemporalMultiDiGraph (t=4) with 6 nodes and 8 edges

We'll use the :func:`~networkx_temporal.utils.propagate_snapshots` function to preserve previous
nodes and edges, and compute node positions with the Kamada-Kawai algorithm [1]_ on the aggregated
(static) graph with all nodes:

.. code-block:: python

   >>> G = tx.to_static(TGs)
   >>> pos = tx.layout(G, layout="kamada_kawai")
   >>>
   >>> tx.draw(G, pos=pos, labels=True, edge_labels="time")

.. image:: ../../assets/figure/notebook/networkx-temporal-06-draw_1.png
   :align: center

|

.. code-block:: python

   >>> PGs = tx.propagate_snapshots(TGs)
   >>>
   >>> node_color = [
   ...     ["tab:red" if G.has_node(n) else "gray" for n in PG.nodes()]
   ...     for G, PG in zip(TGs, PGs)]
   >>>
   >>> edge_color = [
   ...     ["black" if G.has_edge(*e) else "gray" for e in PG.edges()]
   ...     for G, PG in zip(TGs, PGs)]
   >>>
   >>> tx.draw(PGs,
   ...         pos=pos,
   ...         figsize=(8, 2),
   ...         labels=True,
   ...         node_size=250,
   ...         temporal_node_color=node_color,
   ...         temporal_edge_color=edge_color,
   ...         border=True)

.. image:: ../../assets/figure/notebook/networkx-temporal-06-draw_2.png
   :align: center

|

Individual elements can be drawn by calling :func:`~networkx_temporal.drawing.draw_networkx_nodes`,
:func:`~networkx_temporal.drawing.draw_networkx_edges`,
:func:`~networkx_temporal.drawing.draw_networkx_labels`, and
:func:`~networkx_temporal.drawing.draw_networkx_edge_labels`,
using the same ``fig`` or ``ax`` objects:

.. code-block:: python

   >>> fig = tx.draw_networkx_edges(TGs,
   ...                              pos=pos,
   ...                              figsize=(8, 2),
   ...                              border=True,
   ...                              edge_opts={"edge_color": "tab:gray",
   ...                                         "connectionstyle": "arc3,rad=0.1"})
   >>>
   >>> tx.draw_networkx_nodes(TGs,
   ...                        pos=pos,
   ...                        ax=fig.axes,
   ...                        border=True,
   ...                        node_opts={"node_color": "tab:blue", "node_size": 250})
   >>>
   >>> tx.draw_networkx_labels(TGs,
   ...                         pos=pos,
   ...                         ax=fig.axes,
   ...                         border=True,
   ...                         labels=True)

.. image:: ../../assets/figure/notebook/networkx-temporal-06-draw_3.png
   :align: center

|

Unrolled temporal graphs can be drawn with the
:func:`~networkx_temporal.drawing.unrolled_layout` layout for index positioning:


.. code-block:: python

   >>> UTG = TGs.to_unrolled()
   >>>
   >>> tx.draw_networkx(UTG,
   ...                  layout="unrolled_layout",
   ...                  figsize=(3, 3),
   ...                  node_size=400,
   ...                  border=True,
   ...                  labels={n: f"${n.split('_')[0]}_{n.split('_')[1]}$" for n in UTG.nodes()},
   ...                  node_opts={"node_color": "tab:blue"})

.. image:: ../../assets/figure/notebook/networkx-temporal-06-draw_4.png
   :align: center

|


Drawing with Datashader
=======================

The Datashader renderer is selected with ``backend="datashader"``. Using the same arguments as in
the NetworkX example renders a rasterized version of the three snapshots from the SBM graph.

A string passed as color is read as an attribute name if any element has it. Edge opacity may be
set with ``alpha`` and ``min_alpha``, passed inside ``edge_opts``, to highlight overlapping edges
in the plot:

.. code-block:: python

   >>> tx.draw(TG,
   ...         backend="datashader",
   ...         layout="kamada_kawai",
   ...         figsize=(8, 3),
   ...         node_size=50,
   ...         node_color="community",
   ...         edge_opts={"edge_color": "black",
   ...                    "alpha": 0.8,
   ...                    "min_alpha": 0.3},
   ...         suptitle="Example SBM graph",
   ...         border=True)

.. image:: ../../assets/figure/notebook/networkx-temporal-06-draw_5.png
   :align: center

|

Dense graphs may be decluttered with Datashader's
`hammer_bundle <https://datashader.org/api.html#datashader.bundling.hammer_bundle>`__ [2]_
by setting ``method="bundle"``:

.. code-block:: python

   >>> tx.draw(TG,
   ...         backend="datashader",
   ...         method="bundle",
   ...         layout="circular",
   ...         figsize=(8, 3),
   ...         node_size=30,
   ...         node_color="community")

.. image:: ../../assets/figure/notebook/networkx-temporal-06-draw_6.png
   :align: center

|

Datashader scales well to larger graphs, as elements are not rendered individually on the image.
Let's generate another :func:`~networkx_temporal.generators.dynamic_stochastic_block_model`
and keep all node positions fixed.
We see that nodes change community over time, but connections among communities
show little variation:

.. code-block:: python

   >>> block_matrix = tx.generate_block_matrix(3, 0.2, 0.01)
   >>> community_vector = tx.generate_community_vector(250, 3)
   >>> transition_matrix = tx.generate_transition_matrix(3, 0.9)
   >>>
   >>> LTG = tx.dynamic_stochastic_block_model(
   ...     block_matrix, community_vector, transition_matrix=transition_matrix, t=3, seed=0)
   >>>
   >>> print(LTG)

   TemporalMultiGraph (t=3) with 750 nodes and 61828 edges

.. code-block:: python

   >>> large_pos = tx.layout(LTG[0], layout="spring", seed=0)
   >>>
   >>> tx.draw(LTG,
   ...         backend="datashader",
   ...         pos=large_pos,
   ...         figsize=(8, 3),
   ...         node_size=12,
   ...         node_color="community",
   ...         edge_opts={"edge_color": "tab:gray",
   ...                    "alpha": 0.6,
   ...                    "min_alpha": 0.05})

.. image:: ../../assets/figure/notebook/networkx-temporal-06-draw_7.png
   :align: center

|

Combining renderers
===================

Both renderers may be combined on the same image, allowing to tweak individual elements:

.. code-block:: python

   >>> TG = tx.temporal_graph()
   >>>
   >>> core_edges = [
   ...     ("a","b"), ("a","c"), ("b","c"), ("e","f"), ("e","g"), ("f","g")]
   >>>
   >>> time_edges = {
   ...     0: [("d","a"), ("d","c"), ("c","e")],
   ...     1: [("d","a"), ("d","c"), ("d","e"), ("c","e")],
   ...     2: [("d","c"), ("d","e"), ("d","f")],
   ...     3: [("d","e"), ("d","f"), ("c","e")]}
   >>>
   >>> for t, edges in time_edges.items():
   ...     TG.add_edges_from(edges + core_edges, time=t)
   >>>
   >>> TG = TG.slice(attr="time")
   >>> G = TG.to_static()
   >>>
   >>> pos = tx.layout(G, "spring", seed=0)
   >>> communities = tx.leiden_communities(TG, seed=0)
   >>>
   >>> fig = tx.draw_datashader(
   ...     TG,
   ...     pos=pos,
   ...     figsize=(12, 2.5),
   ...     labels=True,
   ...     node_size=350,
   ...     width=1,
   ...     temporal_node_color=communities,
   ...     edge_color="gray",
   ...     font_color="white",
   ... )
   >>> fig

.. image:: ../../assets/figure/notebook/networkx-temporal-06-draw_8.png
   :align: center

|

In the following example, we change some aspects of node :math:`d`, which changes communities from
:math:`t=1` to :math:`t=2`. Note that we may pass either the figure ``fig`` or axis ``ax`` object
to the function; let's keep the same ``'tab:blue'`` and ``'tab:orange'`` node colors,
but a ``'bold'`` font and a ``'red'`` border:


.. code-block:: python

   >>> d_colors = ["tab:blue", "tab:blue", "tab:orange", "tab:orange"]
   >>>
   >>> fig = tx.draw_networkx_nodes(
   ...     TG.subgraph("d"),
   ...     fig=fig,
   ...     pos=pos,
   ...     labels=True,
   ...     edgecolors="red",
   ...     font_color="white",
   ...     font_weight="bold",
   ...     temporal_node_color=d_colors,
   ... )
   >>> fig

.. image:: ../../assets/figure/notebook/networkx-temporal-06-draw_9.png
   :align: center

|

Saving figures
==============

The ``savefig`` method allows to save any of the resulting figures in diverse formats:

.. code-block:: python

   >>> fig.savefig("output.png", dpi=300)  # "pdf", "eps", "svg" ...

Figure background can be made transparent allowing better presentation, along with other options.
By default, each canvas matches its subplot size in pixels at the figure's resolution. For
instance, passing ``dpi`` matching the value later passed to ``fig.savefig`` allows for sharper
figures, and canvas options such as ``plot_width``, ``plot_height``, ``x_range``, ``y_range``,
``padding``, and ``interpolation``.


.. seealso::

   - The `Algorithms and metrics → Temporal dynamics <../examples/metrics.html#temporal-evolution>`__
     page for other visualization examples.
   - The `graph-tool <https://graph-tool.skewed.de>`__
     library for a fast alternative with Python bindings using
     `cairo <https://www.cairographics.org/>`__ as backend.
   - The `Gephi <https://gephi.org>`__  software for a GUI-based software for static graph
     analysis and visualization.


-----

.. rubric:: References

.. [1] Kamada, T. & Kawai, S.
   An Algorithm for Drawing General Undirected Graphs.
   Information Processing Letters, 31/1, 7--15, 1989.

.. [2] C. Hurter, O. Ersoy, A. Telea.
   Graph Bundling by Kernel Density Estimation.
   2012, Eurographics Conference on Visualization (EuroVis), 31(3).