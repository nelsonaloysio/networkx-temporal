NetworkX-Temporal
---

- Links:
[Documentation](https://networkx-temporal.readthedocs.io/en/stable/examples/basics.html) |
[PyPI project](https://pypi.org/p/networkx-temporal/) |
[GitHub repository](https://github.com/nelsonaloysio/networkx-temporal)

- Examples:
[Basic operations](networkx-temporal-01-basics.ipynb) |
[Convert and transform](networkx-temporal-02-convert.ipynb) |
[Algorithms and metrics](networkx-temporal-03-metrics.ipynb) |
[Community detection](networkx-temporal-04-community.ipynb) |
[GPU acceleration](networkx-temporal-05-gpu.ipynb)


```python
!pip install -q 'networkx-temporal[ipynb]' 'networkx-temporal[draw]'   # Installs additional libraries used in this notebook.
```

___

# Drawing graphs

This section showcases how to render small and large-scale graphs with NetworkX and Datashader,
respectively. It shows how to select a renderer, style nodes, edges, and labels across snapshots,
and lay out snapshots consistently.

## Temporal networks

The `draw` function plots a temporal or static graph and selects
a renderer according to the ``backend`` argument:

- ``'networkx'`` (default): calls `draw_networkx`, which employs
NetworkX and Matplotlib. All node and edge elements are rendered individually and may be styled
separately, including directed edges drawn with different properties. Suited to smaller graphs
and markov chains.

- ``'datashader'``: calls `draw_datashader` rasterizes nodes and
edges into pixels with Datashader. Rendering cost depends on the number of pixels, so it
scales well to larger graphs. Less flexibility over individual elements: arrows are not drawn for
directed graphs.

Both renderers accept the same main arguments, including ``pos``, ``layout``, ``layout_opts``,
``figsize``, ``nrows``, ``ncols``, ``border``, ``title``, ``suptitle``, ``nodes``, ``edges``,
``labels``, ``edge_labels``, ``node_opts``, ``edge_opts``, ``node_label_opts``,
``edge_label_opts``, and arguments prefixed with ``temporal_``.

Let's load the example stochastic block model graph and obtaining its community
assignments:



```python
%load_ext autoreload
%autoreload 2
import networkx_temporal as tx

TG = tx.example_sbm_graph()
node_color = tx.get_node_attributes(TG, "community", index=False)
print(TG)
```

    TemporalMultiGraph (t=3) with 75 nodes and 620 edges


### Drawing with NetworkX

The NetworkX renderer draws each snapshot on a Matplotlib subplot using NetworkX's drawing
functions. Passing ``temporal_node_color`` colors nodes per snapshot, here by
their community:


```python
tx.draw(TG,
        layout="kamada_kawai",
        figsize=(6, 2),
        node_size=50,
        temporal_node_color=node_color,
        suptitle="Example SBM graph")
```




    
![png](networkx-temporal-06-drawing_files/networkx-temporal-06-drawing_8_0.png)
    



When ``layout`` is passed, node positions are computed independently for each snapshot, which may
cause nodes to move between subplots. To keep positions fixed, compute a layout once on the static
graph and pass it through ``pos``. Labels and edge labels are displayed with ``labels`` and
``edge_labels``, while ``node_opts`` and ``edge_opts`` style elements individually:



```python
TGs = tx.temporal_graph(directed=True)

TGs.add_edges_from([
    ("a", "b", {"time": 0}),
    ("c", "b", {"time": 1}),
    ("d", "c", {"time": 2}),
    ("d", "e", {"time": 2}),
    ("a", "c", {"time": 2}),
    ("f", "e", {"time": 3}),
    ("f", "a", {"time": 3}),
    ("f", "b", {"time": 3}),
])

TGs = TGs.slice(attr="time")
print(TGs)
```

    TemporalMultiDiGraph (t=4) with 6 nodes and 8 edges



```python
pos = tx.layout(TGs.to_static(), layout="kamada_kawai")

tx.draw(TGs,
        pos=pos,
        figsize=(8, 2),
        labels=True,
        edge_labels="time",
        node_size=250,
        node_opts={"node_color": "tab:blue"},
        edge_opts={"edge_color": "tab:gray"},
        border=True)
```




    
![png](networkx-temporal-06-drawing_files/networkx-temporal-06-drawing_11_0.png)
    



Individual functions such as `draw_networkx_edges`,
`draw_networkx_nodes`, and
`draw_networkx_labels` may also be combined to draw layers on
the same axes:


```python
fig = tx.draw_networkx_edges(TGs,
                            pos=pos,
                            figsize=(8, 2),
                            border=True,
                            edge_opts={"edge_color": "tab:gray",
                                       "connectionstyle": "arc3,rad=0.1"})
tx.draw_networkx_nodes(TGs,
                       pos=pos,
                       ax=fig.axes,
                       border=True,
                       node_opts={"node_color": "tab:blue", "node_size": 250})
tx.draw_networkx_labels(TGs,
                        pos=pos,
                        ax=fig.axes,
                        border=True,
                        labels=True)
```




    
![png](networkx-temporal-06-drawing_files/networkx-temporal-06-drawing_13_0.png)
    



Unrolled temporal graphs can be drawn with the
`unrolled_layout` layout, which arranges node copies by
snapshot time.


```python
UTG = TGs.to_unrolled()

tx.draw_networkx(UTG,
        layout="unrolled_layout",
        figsize=(3, 3),
        node_size=400,
        border=True,
        labels={n: f"${n.split('_')[0]}_{n.split('_')[1]}$" for n in UTG.nodes()},
        node_opts={"node_color": "tab:blue"})
```




    
![png](networkx-temporal-06-drawing_files/networkx-temporal-06-drawing_15_0.png)
    



### Drawing with Datashader

The Datashader renderer is selected with ``backend="datashader"``. Using the same arguments as in
the NetworkX example renders a rasterized version of the three snapshots from the SBM graph:


```python
tx.draw(TG,
        backend="datashader",
        layout="kamada_kawai",
        figsize=(8, 3),
        node_size=50,
        temporal_node_color=node_color,
        suptitle="Example SBM graph",
        border=True)
```

    <function kamada_kawai_layout at 0x7f9c73398c10>





    
![png](networkx-temporal-06-drawing_files/networkx-temporal-06-drawing_17_1.png)
    



The renderer reads node and edge colors from attribute names: a string is interpreted as an
attribute if any element has it, and its values are mapped to a consistent colormap across
snapshots (``tab10`` or ``tab20`` by default), while floating-point values use ``viridis``,
with missing values in gray.

Edge opacity may be set with ``alpha`` and ``min_alpha`` to highlight overlapping edges,
and
dense graphs may be decluttered with Datashader's
[hammer_bundle](https://datashader.org/api.html#datashader.bundling.hammer_bundle)
by setting ``method="bundle"``:


```python
tx.draw(TG,
        backend="datashader",
        method="bundle",
        layout="circular",
        figsize=(8, 3),
        node_size=30,
        node_color="community")
```

    <function circular_layout at 0x7f9c73398700>





    
![png](networkx-temporal-06-drawing_files/networkx-temporal-06-drawing_19_1.png)
    



Labels are drawn with NetworkX on top of the rasterized image, so ``labels``, ``edge_labels``, and
their option dictionaries also work with the Datashader renderer:


```python
tx.draw(TGs,
        backend="datashader",
        pos=pos,
        figsize=(8, 2),
        labels=True,
        edge_labels="time",
        border=True)
```




    
![png](networkx-temporal-06-drawing_files/networkx-temporal-06-drawing_21_0.png)
    



To save any of the resulting figures, simply call the `savefig` method:


```python
# fig = tx.draw(...)
# fig.savefig("output.png")
```

By default, each canvas matches its subplot size in pixels at the figure's resolution. For
sharper saved figures, pass ``dpi`` matching the value later passed to ``fig.savefig``, or set
canvas options such as ``plot_width``, ``plot_height``, ``x_range``, ``y_range``, ``padding``,
and ``interpolation``.

## GPU-accelerated drawing

Computation of node positions can be accelerated on NVIDIA GPUs with the 
[nx-cugraph](https://rapids.ai/nx-cugraph) backend, which dispatches supported NetworkX layout functions,
such as 
[ForceAtlas2](https://networkx.org/documentation/stable/reference/generated/networkx.drawing.layout.forceatlas2_layout.html)
to [cuGraph](https://docs.nvidia.com/cugraph/latest/installation/getting_cugraph/). With
``nx-cugraph`` installed, pass ``layout="forceatlas2"`` and
``layout_opts={"backend": "cugraph"}`` to `draw`, or set
``NX_CUGRAPH_AUTOCONFIG=True`` to dispatch supported layouts automatically.


```python
# node_color = tx.get_node_attributes(TG, "community", index=False)

# fig = tx.draw(TG,
#               layout="forceatlas2",
#               layout_opts={"seed": 0},
#               figsize=(6, 2),
#               node_opts={"node_size": 50},
#               temporal_node_color=node_color)
```

The ``layout`` and ``layout_opts`` arguments are shared by both renderers, so GPU-accelerated
layouts can be combined with either the NetworkX or Datashader backend. See the
[GPU acceleration](networkx-temporal-05-gpu.ipynb) guide for installation requirements and further examples of GPU acceleration in
NetworkX-Temporal.

> See also: the [Algorithms and metrics → Temporal dynamics](networkx-temporal-03-metrics.ipynb#temporal-evolution)
> page for other visualization examples
> and the [graph-tool](https://graph-tool.skewed.de) library for a fast alternative using
> [cairo](https://www.cairographics.org/) as backend.
