   .. include:: ../include-template.rst

##############
Drawing graphs
##############

   .. image:: https://colab.research.google.com/assets/colab-badge.svg
      :target: https://colab.research.google.com/github/nelsonaloysio/networkx-temporal/blob/main/notebook/networkx-temporal-06-drawing.ipynb
      :alt: Open on Colab
      :align: right

   Examples in this guide are also available as an interactive
   `Jupyter notebook
   <https://github.com/nelsonaloysio/networkx-temporal/blob/main/notebook/networkx-temporal-06-drawing.ipynb>`__.


This section showcases how to render small and large-scale graphs with NetworkX and Datashader.
It shows how to select a renderer, style nodes, edges, and labels across snapshots consistently.


Choosing a renderer
===================

The :func:`~networkx_temporal.drawing.draw` function plots a temporal or static graph and selects a renderer according to the
``backend`` argument:
The ``'networkx'`` backend (default) calls :func:`~networkx_temporal.drawing.draw_networkx`, suiting smaller
graphs and Markov chains with per-element styling, but it is slow on large graphs.

The ``'datashader'`` backend calls :func:`~networkx_temporal.drawing.draw_datashader`, suiting large or dense
graphs, with less control over individual elements and no arrows on directed graphs.
Both renderers share most arguments, such as ``pos``, ``layout``, ``figsize``, ``node_opts``, and
``edge_opts``; see the `drawing API <../api/drawing.html>`__ for details.

Optional dependencies for both renderers can be installed from the ``draw`` extra:

.. code-block:: bash

   pip install 'networkx-temporal[draw]'

Let's load the example stochastic block model graph and obtain its community
assignments:

.. code-block:: python

   >>> import networkx_temporal as tx
   >>>
   >>> TG = tx.example_sbm_graph()
   >>> node_color = tx.get_node_attributes(TG, "community", index=False)
   >>> print(TG)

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
   ...         temporal_node_color=node_color,
   ...         suptitle="Example SBM graph")

.. image:: ../../assets/figure/notebook/networkx-temporal-06-drawing_0.png
   :align: center

|

When ``layout`` is passed, node positions are computed independently for each snapshot.
Computing positions once on the static graph returns a fixed ``pos``. Labels are displayed with ``labels`` and
``edge_labels``, while ``node_opts`` and ``edge_opts`` style elements individually:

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

.. code-block:: python

   >>> pos = tx.layout(TGs.to_static(), layout="kamada_kawai")
   >>>
   >>> tx.draw(TGs,
   ...         pos=pos,
   ...         figsize=(8, 2),
   ...         labels=True,
   ...         edge_labels="time",
   ...         node_size=250,
   ...         node_opts={"node_color": "tab:blue"},
   ...         edge_opts={"edge_color": "tab:gray"},
   ...         border=True)

.. image:: ../../assets/figure/notebook/networkx-temporal-06-drawing_1.png
   :align: center

|

Individual functions such as :func:`~networkx_temporal.drawing.draw_networkx_edges`,
:func:`~networkx_temporal.drawing.draw_networkx_nodes`, and
:func:`~networkx_temporal.drawing.draw_networkx_labels` may also be combined to draw layers on
the same axes:

.. code-block:: python

   >>> fig = tx.draw_networkx_edges(TGs,
   ...                              pos=pos,
   ...                              figsize=(8, 2),
   ...                              border=True,
   ...                              edge_opts={"edge_color": "tab:gray",
   ...                                         "connectionstyle": "arc3,rad=0.1"})
   >>> tx.draw_networkx_nodes(TGs,
   ...                        pos=pos,
   ...                        ax=fig.axes,
   ...                        border=True,
   ...                        node_opts={"node_color": "tab:blue", "node_size": 250})
   >>> tx.draw_networkx_labels(TGs,
   ...                         pos=pos,
   ...                         ax=fig.axes,
   ...                         border=True,
   ...                         labels=True)

.. image:: ../../assets/figure/notebook/networkx-temporal-06-drawing_2.png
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

.. image:: ../../assets/figure/notebook/networkx-temporal-06-drawing_3.png
   :align: center

|


Drawing with Datashader
=======================

The Datashader renderer is selected with ``backend="datashader"``. Using the same arguments as in
the NetworkX example renders a rasterized version of the three snapshots from the SBM graph:

.. code-block:: python

   >>> tx.draw(TG,
   ...         backend="datashader",
   ...         layout="kamada_kawai",
   ...         figsize=(8, 3),
   ...         node_size=50,
   ...         temporal_node_color=node_color,
   ...         suptitle="Example SBM graph",
   ...         border=True)

.. image:: ../../assets/figure/notebook/networkx-temporal-06-drawing_4.png
   :align: center

|

A string passed as color is read as an attribute name if any element has it. Edge opacity may be
set with ``alpha`` and ``min_alpha`` to highlight overlapping edges:

.. code-block:: python

   >>> tx.draw(TG,
   ...         backend="datashader",
   ...         layout="kamada_kawai",
   ...         figsize=(8, 3),
   ...         node_size=50,
   ...         node_color="community",
   ...         edge_opts={"edge_color": "tab:gray",
   ...                    "alpha": 0.8,
   ...                    "min_alpha": 0.3},
   ...         border=True)

.. image:: ../../assets/figure/notebook/networkx-temporal-06-drawing_5.png
   :align: center

|

Dense graphs may be decluttered with Datashader's
`hammer_bundle <https://datashader.org/api.html#datashader.bundling.hammer_bundle>`__
by setting ``method="bundle"``:

.. code-block:: python

   >>> tx.draw(TG,
   ...         backend="datashader",
   ...         method="bundle",
   ...         layout="circular",
   ...         figsize=(8, 3),
   ...         node_size=30,
   ...         node_color="community")

.. image:: ../../assets/figure/notebook/networkx-temporal-06-drawing_6.png
   :align: center

|

Datashader pays off on larger graphs, as rendering cost does not grow with each element drawn.
Let's generate one with :func:`~networkx_temporal.generators.dynamic_stochastic_block_model`,
keeping the node positions of the first snapshot to follow nodes as they change community:

.. code-block:: python

   >>> block_matrix = tx.generate_block_matrix(3, 0.2, 0.01)
   >>> community_vector = tx.generate_community_vector(250, 3)
   >>> transition_matrix = tx.generate_transition_matrix(3, 0.9)
   >>>
   >>> LTG = tx.dynamic_stochastic_block_model(
   ...     block_matrix, community_vector, transition_matrix=transition_matrix, t=3, seed=0)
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

.. image:: ../../assets/figure/notebook/networkx-temporal-06-drawing_7.png
   :align: center

|

Labels are drawn with NetworkX on top of the rasterized image, so ``labels``, ``edge_labels``, and
their option dictionaries also work with the Datashader renderer:

.. code-block:: python

   >>> tx.draw(TGs,
   ...         backend="datashader",
   ...         pos=pos,
   ...         figsize=(8, 2),
   ...         node_size=250,
   ...         node_color="tab:blue",
   ...         padding=20,
   ...         labels=True,
   ...         edge_labels="time",
   ...         border=True)

.. image:: ../../assets/figure/notebook/networkx-temporal-06-drawing_8.png
   :align: center

|

To save any of the resulting figures, simply call the ``savefig`` method:

.. code-block:: python

   >>> fig.savefig("output.png")

By default, each canvas matches its subplot size in pixels at the figure's resolution. For
sharper saved figures, pass ``dpi`` matching the value later passed to ``fig.savefig``, or set
canvas options such as ``plot_width``, ``plot_height``, ``x_range``, ``y_range``, ``padding``,
and ``interpolation``.


GPU-accelerated drawing
=======================

Node positions can be computed on NVIDIA GPUs with the `nx-cugraph
<https://rapids.ai/nx-cugraph>`__ backend, by passing ``layout="forceatlas2"`` and
``layout_opts={"backend": "cugraph"}`` to :func:`~networkx_temporal.drawing.draw` with either renderer. See
`GPU acceleration → Drawing graphs <gpu.html#drawing-graphs>`__ for installation requirements and
examples.

.. seealso::

   The `Algorithms and metrics → Temporal dynamics <../examples/metrics.html#temporal-evolution>`__
   page for other visualization examples and the `graph-tool <https://graph-tool.skewed.de>`__
   library for a fast alternative using `cairo <https://www.cairographics.org/>`__ as backend.
