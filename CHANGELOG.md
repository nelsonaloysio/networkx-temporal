# Changelog

<!--
## \[Version\] - YYYY-MM-DD
### Breaking
### Added
### Changed
### Deprecated
### Fixed
### Removed
-->

## \[1.5\] - 29-12-2026

### Major changes
- Argument `as_view` of `slice` defaults to `False` to iterate snapshot edges in O(E_t),
  before O(E); pass `as_view=True` for the previous read-only views sharing node attributes
  with the original graph.
- Function `from_events` accepts `node_attrs` only as `{t: {node: attrs}}` (was a list with one
  element per event); other formats raise `TypeError`, as they may change the graph.
- Function `modularity_spectral`: `weight` accepts only booleans; `weight=False` binarizes edges.
- Function `temporal_degree` returns `None` for nodes not in any snapshot (instead of `{}`).
- Function `to_events` returns a list of events, or a `EventList` (a `list` subclass) with
  attributes `node_attrs` and `edge_attrs` if either is set (was a 1- or 2-tuple before).
- Generator `dynamic_stochastic_block_model`: expected degrees `d` hold per community and snapshot;
  sampling reworked sl Bernoulli yields simple graphs with expected self-loops `lambda_ii/2` if the
  graph is undirected and `selfloops=True`; integer-based node IDs are kept if `isolates=False`;
  snapshot `t` generated with `seed=n` no longer matches sequence-generated graph `seed=n+t`; if
  degrees `d` are set, scale is ignored and only relative affinities in block matrix `B` matter.
- Generators employ `numpy.random.default_rng` instead of a global seed; generated outputs differ.
- High-level `convert` function loads sequences of static graphs into a temporal graph by default.
- Label-based index must be unique strings if set, made optional per snapshot; integer-based index
  refer to positional index; `write_graph` saves slices as `{name}_{t}_{label}.{ext}` if labeled.
- Trying to get from a missing label/index raises `KeyError`; `TG[t] = G` validates `G` as a graph.
- Methods `keys`, `values`, and `items` return dictionary views (were tuples).
- Module `convert` functions accept either a static or temporal graph object as input (not lists).
- Unrolled graph follows paper definition from Kim & Anderson (2012); unrolled graph attributes
  use `utg_` (e.g., `utg_coupling, utg_delta`) to avoid overwriting existing metadata.

### Added
- Argument `method` in `to_unrolled`; defaults to `'time_ordered'` (Kim & Anderson, 2012).
- Argument `multigraph` in `from_unrolled`; defaults to the type of the unrolled graph.
- Argument `name` to `add_snapshot`; label-based index support to `pop`.
- Argument `name` to `read_graph` to set the graph name; `False` disables the file name.
- Arguments `node_attrs` and `edge_attrs` in `to_unrolled` to select attributes to keep.
- Backend `cugraph` to `drawing.layout` submodule; supported/tested only with `force_atlas2`.
- Backend `datashader` to `drawing` module; recommended for larger networks.
- Functions `from_edgelist` and `from_adjacency_matrix` supporting dense/sparse NumPy/SciPy arrays.
- Method `all_temporal_neighbors`: single list of neighbors across snapshots, ignoring direction.
- New `school_graph` temporal dataset from Mastrandrea et al. (2011) to `generators` module.
- Parallelized Leiden on CPU and GPU with `leiden_communities_temporal` (NumPy/SciPy and CuPy).
- Utility function `map_to_offsets` to return a list of values re-indexed by temporal node offsets.

### Changed
- Function `from_events` keeps times as index labels only, without a `time` edge attribute.
- Argument `delta` from `to_unrolled` accepts edge-level attribute keys.
- Argument `isolates` of `to_events` returns the nodes of each snapshot without node attributes.
- Automatic device selection based on `NX_GPU_AUTOCONFIG` for adjacency matrix transformations.
- Classes inheriting `TemporalABC` without `TemporalGraph`: `is_temporal_graph` returns `False`.
- Classes `Temporal{Di,Multi,MultiDi}Graph` now inherit `TemporalGraph` (matches NetworkX logic).
- Function `draw.draw` within `drawing` module moved to `drawing.draw`; top-level import remains.
- Function `draw_networkx` warns when both `pos` and `layout` are defined; `layout` is ignored.
- Function `generate_degree_vector` accepts a size of zero (returns `[]`), checks `alpha > 1`.
- Function `is_frozen{_graph}` no longer raises exception if input is not a static/temporal graph.
- Function `temporal_split`: stricter split limits; raises on invalid input or missing `attr`.
- Functions `{dynamic_,}stochastic_block_model` with `as_events=True` return `EventList`.
- Functions `is_{events,frozen,static,temporal,unrolled}...`: definitions moved to `utils` module.
- Methods `index_{node,edge,snapshot}` accept a position or index label as `interval`.
- Refactored `dynamic_stochastic_block_model` Poisson and Bernoulli sampling, linear time O(n+m).
- Speed up slicing with `as_view=False`: snapshots are now built directly from their edge lists.

### Deprecated
- Function `leiden_multislice_gpu` deprecated for `leiden_communities_temporal(..., device='gpu')`.
- Functions `multislice_modularity` and `spectral_modularity`: added DeprecationWarning and
  restored as aliases for `modularity_multislice` and `modularity_spectral`, respectively.
- Parameter `delta` in `from_unrolled` deprecated and without effect; not needed to restore data.
- Parameter `gamma` from `modularity_spectral` deprecated for `resolution` (submodule convention).
- Parameter `sparse` from `modularity` deprecated, always builds SciPy matrix if `spectral=True`.

### Fixed
- Calling `__dict__` on a temporal graph instance: fixed signatures of inherited graph methods.
- Copying a graph (e.g., with `copy` or `subgraph`) preserves graph-level attributes of the parent.
- Function `centralization` silently returning the unnormalized sum if `scalar` is zero; now raises
  `ZeroDivisionError` (and `ValueError` if negative).
- Function `community_matrix_from_vector` overwriting rows given multiple vectors, now stacked.
- Function `degree_centrality` failing for static and single-node graphs.
- Function `draw_networkx`: fixes `title` and `suptitle` logic for static/unindexed graphs.
- Function `dynamic_stochastic_block_model`: degree correction for communities differing in size,
  directed graphs if `d_out` is set, and `directed` and `multigraph` defaults set to `None`.
- Function `from_events` dropping edge attrs in undirected multigraphs for reversed node pairs.
- Function `from_events` node attributes leaking across snapshots with views (previous default).
- Function `from_unrolled` returning wrong time steps and dropping empty snapshots; also restores
  graphs unrolled by previous versions, with couplings marked as `coupling`.
- Function `generate_community_matrix` dropping columns of trailing empty communities.
- Function `generate_degree_vector`: fixed setting `mu=0` or defaulting to `(max-min)/2`.
- Function `leiden_communities`: raise `ValueError` for temporal graphs if `backend='cugraph'`;
  consider edge weights in static graphs if `backend='leidenalg'`; accepts `weight` parameter.
- Function `modularity`: `spectral=True` failing for temporal graphs.
- Function `modularity_multislice`: couplings and normalization matching Mucha et al. definition.
- Function `modularity_multislice`: couplings counted once in directed graphs, as their edges.
- Function `modularity_spectral`: self-loops, soft-assignment normalization, and trace computation.
- Function `temporal_split`: Training cutoff for static graphs, list and non-integer timestamps.
- Function `to_snap` failing for non-string nodes and node attributes.
- Function `to_supra_adjacency_matrix`: storing explicit zeros for directed inter-slice couplings.
- Function `to_unrolled` losing self-loops in simple graphs.
- Function `to_unrolled`: `node_copies='fill'` adds copies only up to the last time step of each
  node (was the same as `'persist'` for nodes with more than one).
- Functions `degree`, `in_degree`, and `out_degree` failing for static graphs; now NetworkX degrees.
- Functions `degree` and `temporal_degree` for single/tuple/weighted nodes, and `bunch` generators.
- Functions `{map_attr_to_nodes,edges}`: input handling, validation and multigraph keys support.
- Index out of sync after `insert`, `pop`, or `remove_snapshot`.
- Methods `index_edge` and `index_snapshot` mishandling `range` and tuple intervals.
- Reversed undirected edges counted twice by `temporal_size` and `temporal_edge_similarity`.
- Slicing `TG[start:stop]` returning all snapshots, and type hinted as a static graph.
- Solved conflicting default `directed`, `multigraph` if `create_using` is passed to `from_pandas`
  and factory functions `empty_graph` and `temporal_graph`; returns multigraphs by default.
- Type checks rejecting `int` subclasses and NumPy numbers in generators and other functions.


## \[1.4.6\] - 29-12-2026

### Deprecated/Fixed
- Functions `temporal_{node,edge}_matrix` restored as aliases of `temporal_{node,edge}_similarity`,
  removed in 1.4 without deprecation period; method `'union'` restored (from 1.3, dropped on 1.4).


## \[1.4.5\] - 09-11-2026

### Added
- Missing `scikit-learn` dependency for `leiden_multislice_gpu` and `spectral_clustering`.

### Fixed
- Keyword argument selection and typo in `modularity_spectral`.
- Mixing pandas with turtles in `from_pandas` and `to_pandas`.


## \[1.4.4\] - 09-08-2026

### Added
- Argument `offsets` to `leiden_multislice_gpu` to support passing supra-adjacency matrices.
- Environment variable `NX_GPU_AUTOCONFIG` to enable GPU acceleration on supported algorithms.

### Changed
- Environment variable `NX_CUGRAPH_AUTOCONFIG` now only enables GPU Leiden for static graphs.


## \[1.4.3\] - 08-08-2026

### Added
- Alias `dynamic_sbm` to `dynamic_stochastic_block_model`.
- Argument `values` to `get_{edge,node}_attributes` returns a list or set of values per node/edge.

### Changed
- Argument `random_state` renamed to `seed` for `leiden_multislice_gpu` to match other functions.

### Deprecated
- Argument `sparse` from `{stochastic,dynamic_stochastic}_block_mdoel`.

### Fixed
- Argument `gamma` (modularity resolution parameter) not passed to CPU-based Leiden algorithm.


## \[1.4.2\] - 07-08-2026

### Fixed
- For temporal multigraphs, `to_{,supra_}adjacency_matrix` matches (weighted) `to_{numpy,scipy}`.


## \[1.4.1\] - 07-08-2026

### Fixed
- Keyword argument filtering for CPU/GPU and static/temporal Leiden backends.


## \[1.4\] - 07-08-2026

### Added
- Arguments `node_attrs` and `edge_attrs` to `to_events` function to return node/edge attributes.
- Class method `get_edge_data` to iterate over temporal graph snapshots.
- Class methods `nodes` and `edges` with `copies` support, previously `temporal_{nodes,edges}`.
- Class property `timestamps` to get a list of edge timestamps based on current slicing.
- Community detection algorithms (Leiden and spectral clustering) for static and temporal graphs.
- Conversion functions `from_{cupy,numpy,pandas,spacy}` for static and temporal graphs.
- Conversion functions `to_{cugraph,cupy,pandas}` for static and temporal graphs.
- Function `isolates` to return a list of node isolates in each snapshot.
- Function `temporal_split` to split a temporal graph into train/val/test sets.
- Sparse temporal `to_supra_adjacency_matrix` function with CPU (SciPy) and GPU (CuPy) support.
- Loader `fediverse_graph` for temporal graph datasets from Fediverse. [networkx_temporal#4]
- Loader `travian_graph` for temporal graphs from the Travian dataset (attacks, messages, trades).
- Missing `supra` graph implementation for `to_numpy` conversion function.
- Support for GDF extension format from `networkx-gdf`.
- Support for node and edge attributes in `{from_to}_events` functions.
- Support for supra-adjacency matrix conversion in `to_{cupy,numpy,scipy}` functions.

### Changed
- All temporal graphs now start empty (`t=0`), with the first snapshot created on demand.
- Any new nodes and edges added to a temporal graph with zero snapshots create a new snapshot.
- Calling `pop` from a temporal graph with `index=None` raises `TypeError`.
- Functions `remove_{edges,nodes}_from` now support a list or list of lists of nodes/edges.
- Functions `subgraph` and `edge_subgraph` now return a TemporalGraph instead of a list of graphs.
- Functions `temporal_{node,edge}_matrix` renamed to `temporal_{node,edge}_similarity` for clarity.
- Item assignment is now permitted from object, not `graphs` attribute (e.g., `TG[0] = G`).
- Loader `from_snapshots` accepts snapshots from temporal graph objecs.
- Loader `read_graph` looks for compressed `.zip` extension if the provided file is not found.
- Passing `weight` to `temporal_size` or `edges` with `copies=False` raises `ValueError`.
- Review `slice` implementation. [networkx-temporal#3]
- SBM edge sampling from a Poisson distribution for multi/graphs, with Bernoulli as an option.
- Styling: variable `graph` used for time-agnostic implementations, `G` or `TG` otherwise.
- Utility functions `get_{edge,node}_attributes` skips nodes/edges without attributes by default.
- Utility functions refactored to `edges`, `nodes`, `time` submodules, now always require a graph.

### Deprecated
- Argument `apply_func` of `slice` deprecated in favor of `applymap`.
- Property `names` of `TemporalGraph` deprecated in favor of `index`.

### Fixed
- SBM edge sampling output matches sparse and dense matrix methods.

### Removed
- Argument `attr` from `to_events` function.


## \[1.3.3\] - 2027-07-01

### Added
- Added optional `mu` (mean) parameter for Gaussian degree vectors.

### Fixed
- Added missing `weight` argument to `size` and  `number_of_edges`.


## \[1.3.2\] - 2026-05-11

### Fixed
- Data loss calling `from_events` on event list with parallel edges if `multigraph=False`. [#5]


## \[1.3.1\] - 2026-04-14

### Changed
- Class method `add_snapshot` now returns graph object for variable assignment (empty by default).
- Parameter `delta` now explicitly stored as a graph attribute in `to_unrolled` graphs.
- Refactored `neighbors`, `all_neighbors` generators from functions and methods avoiding `reduce`.
- Refactored node and edge iteration from `temporal_{order,size}` and `degree_centrality`.

### Fixed
- Calling `temporal_{nodes,edges}` with `copies=False` and `data=True` raised `TypeError`.
- CollegeMsg and PubMed dataset files (nodes/edges) now included with PyPI package.
- Graph parameters (e.g., `name`) now preserved when converting from/to multigraphs.
- Import submodule `urllib.request` for external file downloading, not `urllib`.
- Parameter `index=False` for `get_{edge,node}_attributes` now considered for static graphs.


## \[1.3\] - 2025-11-26

### Added
- Drawing function `unrolled_layout`.
- Function `slice` argument `axis` in `[0, 1]` for time and node/edge bins.
- Improved NetworkX graph functions to `classes` module.
- Module `algorithms` with centrality, centralization, and community metrics.
- Module `generators` with example datasets and generative functions.
- Parameter `delta` added to `to_unrolled` (previously `to_unified`).
- Parameter `intervals` added to `slice` method of temporal graphs.
- Quality of life functions to temporal graph objects, for example, `from_multigraph`.
- Type objects `TemporalDiGraph`, `TemporalMultiGraph`, `TemporalMultiDiGraph`.
- Utility functions for static and temporal graphs.

### Changed
- Functions `transform.{from,to}_unrolled` renamed from `transform.{from,to}_unified`.
- Module `classes` renamed from `graph`.
- Module `readwrite` renamed from `io`.
- Parameter `copies` added to `order`, `number_of_nodes`, `size`, `number_of_edges` methods.
- Parameter `delta` renamed from `eps` (`transform.to_events`).
- Type object `TemporalGraph` now refers to undirected, non-multigraph temporal graphs.
- Wrapping methods of inherited NetworkX static graph classes by temporal graph classes.

### Deprecated
- Alias parameters for package conversion, for example, `'nk'` for `'networkit'`.

### Fixed
- Drawing node and edge elements returning empty plots with `labels=False`.
- Node-level slices on empty graphs (without edges) are now supported.
- Slicing a graph with `slice` when specifying `attr` but not `bins` now returns unique points.


## \[1.2.1\] - 2025-03-10

### Fixed
- Single graph drawing passing `fig` to `draw_networkx`.


## \[1.2\] - 2024-12-02

### Added
- Conversion functions from NetworkX to SNAP, StellarGraph.
- Function `is_static_graph` to `utils` module.
- Functions `to_{}` in `utils.convert` submodule.
- Method `convert` to temporal graph objects.
- Tests for order and size of `to_directed`, `to_undirected` output graphs.

### Changed
- Function `convert` moved to `utils.convert` submodule.
- Functions `is_frozen`, `is_temporal_graph` moved from `graph` to `utils` module.
- Package logo image.

### Fixed
- Copy missing `names` property to `{from,to}_multigraph` output graphs.
- Original object changed on `to_directed`, `to_undirected`.

### Removed
- Unused parameters from `temporal_neighbors`: `start` and `end`.


## \[1.1.1\] - 2024-11-22

### Fixed
- `typing` module compatibility with `python<3.11`.


## \[1.1\] - 2024-11-21

### Added
- Element-specific drawing with NetworkX: `draw_networkx_{nodes,edges,labels,edge_labels}`.
- Event-based representation with `to_events` using floats for interaction duration/interval.
- Function `is_frozen` to return single boolean value for temporal graph object.
- High-level `draw` function to support wrapping around possible multiple backends.
- Multigraph transform functions: `{from,to}_multigraph`.
- Override for `is_frozen` to return single boolean value for temporal graph.

### Changed
- Drawing defaults for node and edge colors using Matplotlib's `tab10` palette.
- Drawing parameter `layout` now accepts a callable to calculate node positions.
- Function `draw` refactored and renamed to `draw_networkx`.
- Module `drawing` renamed from `draw`.
- Module `utils` renamed from `convert`.
- Moved `tests` to repository root folder.
- Number of nodes when calling `str` on a temporal graph object do not consider node copies.
- Optimized `from_events` function to use ranges for edge addition/deletion (`1`/`-1`) events.
- Output of `from_events` is a (frozen) subgraph if `as_view=True` for reduced memory footprint.
- Output of `from_events` is a multigraph if parallel edges are not found and `multigraph=None`.
- Restructured package reference in documentation.

### Fixed
- Exception from rounded time values on `slice` resulting in duplicate categories.
- Exception in case a list of static graphs is passed as input to `write_graph`.
- Inconsistent `to_events` output in case of frozen graphs.
- Inconsistent `from_events` output in case of infinitely preserved edges.

### Removed
- Parameter from `to_events`: `stream` (replaced with `eps`).
- Parameters from `draw`: `fig_opts` and `temporal_opts` (replaced with `temporal_...`).


## \[1.0\] - 2024-09-26
- First release.
