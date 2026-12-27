# Topological Accuracy Synthetic Benchmark

Generates synthetic occupancy maps with ground truth for evaluating topological and
topometric maps, and how robust they are to noise. Every map consists of regions of three
types: intersections (green), pathways (white) and dead ends (blue). From each base map,
rotated maps with different levels of noise, and with randomly introduced obstacles, are
generated; the noise preserves the topological structure of the map, so every map has the
same regions as its base map. Every map is validated when it is generated, and maps that
fail are regenerated automatically. `gt_validator.py` scores the output of your own method
on the dataset (see [Validating your method](#validating-your-method)).

## Setup

Requirements: Python 3.10-3.12 with numpy, scipy, Pillow and PyYAML, pinned in
`requirements.txt` to the versions that generated the published dataset. Newer versions
also work and give the same maps and labels (see [Deterministic seed](#deterministic-seed)).

Optional, but recommended: install them in a virtual environment, so that the pinned
versions do not change the packages of your system Python:

```bash
python3 -m venv venv              # create the environment (once), e.g. with python3.12
source venv/bin/activate          # activate it (Windows: venv\Scripts\activate)
```

Install the requirements (in the activated environment, or system-wide without one):

```bash
pip install -r requirements.txt
```

Run `deactivate` to leave the environment; activate it again before the next run.

## Quick start

```bash
python3 generate_dataset.py
```

This reads `config.yaml` and writes the dataset to `dataset/`. With the default config
(50 base maps x 121 maps each = 6050 maps, 6.2 GB) it takes about 1.5 h with 8 worker
processes. At the end it prints a summary and writes it to `dataset/summary.md`.

```bash
python3 generate_dataset.py --jobs 16                 # worker processes (default: half the cores)
python3 generate_dataset.py --maps grid_00,organic_03 --out test_dataset   # a few base maps
python3 generate_dataset.py --config my_config.yaml   # another config
python3 generate_dataset.py --check                   # re-validate a dataset on disk + summary
```

The output folder is cleared at the start of a run. The exit code is 0 only if every map is
valid.

The generator is deterministic: the default `config.yaml` always produces the same dataset
(the published one). **To generate a different dataset, change `seed` in the config** (see
[Deterministic seed](#deterministic-seed)).

## What is generated

All numbers in this section are those of the default configuration (`config.yaml`); map
counts, sizes, noise and obstacles can all be changed in the config.

**Base maps.** 50 random maps with a cell size of 0.1 m, generated with two approaches:
* **grid** (25 maps): all corridors are axis-aligned rectangles of varying width, with
  squared dead ends.
* **organic** (25 maps): corridors with random orientations and random widths, with rounded
  dead ends.

Both approaches also add straight corridors with side branches (like a hallway with doors),
whose ends are connected back to the map (closing loops), continued by further pathways, or
left as dead ends. Corridors are 1.1-3.1 m wide, walls between corridors that do not meet are
at least 1.6 m thick, every dead end reaches at least three corridor widths beyond its
intersection, and no base map is longer than 100 m.

**Rotated and noisy maps.** Each base map is rotated in increments of 15 deg (`rotations:
24`, evenly spaced over 360 deg), giving 24 new maps per base map for every map type below
(1200 maps of each type with 50 base maps):

| folder | maps per base map | content |
|---|---:|---|
| `no_noise/` | 1 | the base map |
| `rotation/` | 24 | rotated, no noise |
| `noise_rotation_low/` | 24 | rotated, low noise |
| `noise_rotation_medium/` | 24 | rotated, medium noise |
| `noise_rotation_high/` | 24 | rotated, high noise |
| `rotation_noise_obstacles/` | 24 | the high-noise maps with randomly introduced obstacles |

### Regions

The ground truth is the corridor graph reduced to its branch points and end points:
* **intersection** (three or more connections): the region where the corridors meet,
  bounded by the wall corners, with one opening per connection;
* **dead end** (one connection): the whole pathway leading to the end; its end point is the
  centre of the closed end;
* **pathway**: every other free cell, one region per connection between two intersections
  or between an intersection and a dead end. Bends and corners are part of a pathway.

`loops` = pathways - (intersections + dead ends) + 1, the number of holes in the free space.
Every intersection region extends `gt.intersection_cut_margin` (2 cells) into its pathways,
as a tolerance. In the noisy maps the intersection regions are derived again from the
deformed map, so that they follow the noisy walls; all other regions are transformed with
the map.

### Noise

The noise consists of **skewing**, which deforms the map, and **random perturbations of the
walls**. The noise levels, their parameters and the resulting noise sigmas below are those of
the **default configuration** (`config.yaml` as provided); they are set in `noise_levels` of
the config and change with it. All noise of a level is applied together, after the rotation:
1. skewing: column strips are shifted up/down and row strips left/right (a bounded random
   walk), followed by a smooth elastic warp that cannot fold the map;
2. wall perturbations: round bumps added to or cut out of the walls, and ragged single-cell
   changes of the wall edge; a change is kept only if it preserves the topological structure;
3. every pathway is then widened where needed, so that a disc of
   `validation.min_corridor_width` (0.6 m) still passes everywhere.

Noise parameters of the default configuration:

| parameter (cells) | low | medium | high |
|---|---|---|---|
| skew strip width | 10-40 | 8-35 | 6-30 |
| skew offset: max step / max total | 3 / 10 | 5 / 20 | 8 / 30 |
| warp amplitude / smoothness | 3-8 / 35-60 | 6-14 / 32-55 | 10-20 / 30-50 |
| wall bumps per 100 wall cells / radius | 3-6 / 1.5-2.5 | 6-12 / 1.75-3 | 10-18 / 2-3.5 |
| ragged edge changes per 100 wall cells | 15-30 | 30-55 | 50-85 |

**Noise sigmas.** For every noisy map, the error of its walls is measured against the
noise-free map at the same rotation, separately for the two kinds of noise:
* sigma_def (deformation by the skewing): points on the walls are moved with the skewing;
  after removing the best rigid fit (a global offset or rotation is not a map error),
  sigma_def is the RMS remaining displacement per axis;
* sigma_wall (wall perturbations): the RMS distance between the walls of the skewed map and of
  the final map;
* the total sigma = sqrt(sigma_def^2 + sigma_wall^2).

The summary of every generated dataset reports them per noise level. For the dataset
generated with the default configuration, the medians are:

| level | sigma_def | sigma_wall |
|---|---:|---:|
| low | 0.34 m | 0.07 m |
| medium | 0.58 m | 0.12 m |
| high | 0.94 m | 0.17 m |

### Obstacles

The obstacle maps are the high-noise maps with small free-standing obstacles introduced at
random: deformed discs of 1-4 cells diameter (smaller ones more common), 6-12 per 10 000 free
cells, each at least 5 free cells from every wall and every other obstacle (so it can be
passed on both sides) and 3 cells from every branch point and end point. The regions are
those of the map without obstacles; obstacle cells are occupied and belong to no region, and
`gt_json` lists every obstacle.

## Validation and regeneration

Every map (base map and variant) must pass, in memory and again after it is written:
* one connected free space, whose holes equal `loops`, for 4- and 8-connectivity;
* the same topology after eroding and after dilating the free space by 2 cells (no corridor
  pinched, no wall thinned below ~4 cells);
* every corridor lets a disc of 6 cells (0.6 m) pass (on a 2x supersampled map);
* the same numbers of intersections, dead ends, pathways and loops as the base map (the
  topological structure is preserved);
* every region non-empty and in one piece, every branch point and end point inside its own
  region, no two pathways touching directly;
* maps with obstacles: without the obstacles they equal their source map, every obstacle is
  one solid piece with its free gap, and every obstacle adds exactly one hole;
* the files read back equal the validated map.

A variant that fails is re-sampled with a new seed (`validation.max_retries`, 30). If it
still fails, its base map is regenerated with a new seed (`validation.max_base_retries`,
10) and all its variants are made again. After generation the whole dataset on disk is
validated once more.

## Deterministic seed

The generator is fully deterministic. Every random draw comes from a random generator seeded
only with `seed` from the config and fixed indices (base map, variant, attempt); nothing
depends on the time, the number of worker processes (`--jobs`) or the order in which they
finish. The same `seed` with the same settings therefore always gives exactly the same maps,
noise, obstacles and ground truth, and `--maps` gives the same maps as a full run.

**The default `seed: 2026` reproduces the default dataset. To generate a new, different
dataset, set `seed` to another integer.** Changing other settings also changes the maps (for
example, the number of rotations or of grid maps changes the seeds of later variants), but
a different seed is the intended way to get a new dataset with the same properties.

With the pinned versions (`requirements.txt`) every map, label image and preview is
byte-identical to the published dataset; depending on the BLAS library numpy uses, the last
digit of a stored transformation matrix in `gt_json` may differ (~1e-14). With numpy 2.5 /
scipy 1.18 / Pillow 12 (Python 3.15) the maps and label images were still bit-identical;
only the last digits of some floating-point values in `gt_json` and a few anti-aliased
pixels of the preview text differed. The run times in `manifest.csv` always differ.

## Output

```
dataset/
  summary.md, summary.json     dataset summary (also printed at the end of a run)
  manifest.csv                 one row per map
  config_used.yaml             the config of the run
  overview/base_maps.png       all base maps; overview/<map>.png: all maps of one base map
  <type>/                      no_noise, rotation, noise_rotation_*, rotation_noise_obstacles
    map/      <name>.pgm + .yaml   occupancy map for ROS 2 map_server (free 254, occupied 0)
    gt_json/  <name>.json          GT graph, counts, noise parameters and provenance
    gt_class/ <name>.png           pixel value = class: 0 wall, 1 pathway, 2 intersection, 3 dead end
    gt_nodes/ <name>.png           pixel value = intersection / dead-end id (gt_json nodes[].id), 0 = none
    gt_edges/ <name>.png           pixel value = pathway id (gt_json edges[].id), 0 = none
    gt_color/ <name>.png           colour image (green intersection, white pathway, blue dead end)
    preview/  <name>.png           gt_color with node points, ids and pathway centre lines
```
Names: `<map>`, `<map>_rot<deg>`, `<map>_rot<deg>_noise_<level>` and
`<map>_rot<deg>_noise_high_obstacles`, with `<map>` = `grid_00` ... `organic_24`.

`gt_class`, `gt_nodes` and `gt_edges` are palette PNGs: they display in colour, but
`np.array(Image.open(f))` returns the raw class / id values.

`gt_json` contents: `nodes` (id, type, degree, pixel and world position; dead ends also their
leaf pathway and depth), `edges` (pathways: id, type, end nodes, corridor widths, length,
centre line in pixels), `counts`, `transform.ops` (every rotation / noise step with its
parameters, including the error sigma as op `noise_error`), `seed`, `attempts` and, for
obstacle maps, `obstacles` (id, diameter, cells, centre, GT region) and `source_variant`.

`manifest.csv` columns: map, type, name, rotation_deg, noise_level, error_sigma_m,
error_sigma_def_m, error_sigma_wall_m, width, height (cells), intersections, dead_ends,
pathways, loops, obstacles, valid, attempts, base_attempt, ops (JSON), seconds.

**Coordinates.** Pixel: x = column, y = row (down), cell centres at integers. World (ROS map
frame): `x = origin_x + (px + 0.5) * res`, `y = origin_y + (height - py - 0.5) * res`.

## Configuration

All parameters are in `config.yaml`, with comments: seed and output folder, map resolution
(0.1 m/cell), GT options, validation limits, the base-map generators, number of rotations, noise
levels and obstacles.

## Code

```
generate_dataset.py    the only entry point: generation, validation, regeneration, summary
gt_validator.py        scores your method's output on the dataset (see Validating your method)
config.yaml            the dataset configuration
synthmap/
  graphgen.py          grid and organic corridor graphs
  features.py          added corridors with side branches, loops and extensions
  raster.py            corridor graph -> occupancy map + GT regions
  gtmap.py             GT container (free space, regions, nodes, pathways)
  transforms.py        rotation, strip shift, elastic warp
  boundary_noise.py    wall bumps and edge roughening
  widen.py             widening to the minimum corridor width
  rederive.py          re-deriving the intersections on noisy maps
  noise_error.py       error sigma of a noisy map
  obstacles.py         small obstacles
  topology.py          validation checks
  mapio.py             writing / reading a map and its GT
  visualize.py         previews and overview sheets
  util.py              sampling and geometry helpers
```

## Validating your method

`gt_validator.py` scores the output of a method on the dataset with the metrics of the
benchmark: correct regions, correct maps, violations and connectivity. It lists the maps,
scores every output against the ground truth and summarises the results per map type. You
only write the interface that converts the output of your method (its skeleton or
topometric map) to the standard format below. It needs only the packages in
`requirements.txt`; copy it next to your benchmark code or add this folder to your Python
path.

### Example

```python
from gt_validator import Dataset, Skeleton

ds = Dataset('dataset')                       # the dataset folder
for case in ds.maps():                        # all 6050 maps (or ds.maps(types=[...], maps=[...]))
    # the inputs: case.pgm_path + case.yaml_path (ROS map_server files), or
    # case.occupancy() (uint8 image: 254 free, 0 occupied), case.resolution, case.origin
    output = run_my_method(case.yaml_path)    # your method
    if output is None:                        # it failed on this map
        ds.add(case, None)
        continue

    # your interface: the output in the standard format
    sk = Skeleton(nodes=[{'x': x, 'y': y, 'type': 'branch', 'degree': 3},   # branch point
                         {'x': x2, 'y': y2, 'type': 'end'}],                 # end point
                  paths=[[(x, y), (xa, ya), (x2, y2)]],                      # paths the robot can follow
                  frame='world')                                             # metres, ROS map frame
    ds.add(case, sk, compute_time_s=output.time)    # extra columns are optional

ds.save('my_results')                         # results.csv, summary.md, summary.json
print(ds.summary_markdown())
```

If your method needs a start point (for example the robot position), `case.start_point()`
gives the one used in the benchmark: a point on the centre line of a long, straight part of a
pathway, at least 3 cells from any wall or obstacle, that is the same point of the base map
in every rotated and noisy map (pixels; `case.to_world(px, py)` gives metres).

### Standard format

A `Skeleton` holds the branch points and end points of the method and the paths a robot can
follow:

| field | content |
|---|---|
| `frame` | `'pixel'`: x = column, y = row (down) of the map image, cell centres at integers; `'world'`: metres in the ROS map frame of the map's `.yaml` |
| `nodes` | branch points and end points: dicts `{'x', 'y', 'type': 'branch' or 'end', 'degree'}` or tuples `(x, y, type, degree)`. `degree` is the number of connections of a branch point |
| `paths` | polylines `[[(x, y), ...], ...]`: the skeleton graph, or the paths of the topometric map. Paths whose cells touch (8-connected) are connected; add a two-point polyline to connect two path ends |
| `hubs` | optional, for topometric maps: per intersection of the method, the paths that meet in its centre. They count as connected in the GT intersection even if the centre lies a little outside it |
| `skeleton` | instead of `paths`: a boolean image (H x W, same size as the map) of skeleton cells |

Which points are branch points and end points is up to the interface, as in the benchmark:
for topometric maps the centre of an intersection is a branch point (degree = its
openings) and the end of the path into a dead end is an end point; for a skeleton graph the
vertices with three or more edges are branch points and those with one edge end points.
Helpers:
* `Skeleton.from_graph(vertices, edges, frame)`: vertices `[(x, y)]`, edges `[(i, j)]` or
  `[(i, j, polyline)]`; node types and degrees from the number of edges per vertex.
* `Skeleton.from_raster(image)`: a skeleton image (nonzero = skeleton); end points are cells
  with one neighbouring branch, branch points cells with three or more, and branch cells
  within 2 cells of each other are merged into one branch point.
* `sk.save(path)` / `Skeleton.load(path)`: JSON (`{frame, nodes, paths, hubs}`) or, for a
  raster skeleton, PNG.

### Scoring

Every branch point and end point is assigned to the region it lies in (a node up to 2 cells
off the free space to the nearest region). Per region:
* **intersection**: correct if its branch points can be merged into a single branch point
  with the same number of connections as the intersection has openings
  (`sum(degree - 2) + 2 <= openings`, at least one branch point) and it contains no end point;
* **dead end**: correct if it contains exactly one end point and no branch point;
* **pathway**: correct if it contains no branch points and no end points.

Each extra or misplaced node is a violation (nodes in a pathway, extra end points and branch
points in a dead end, end points and excess connections in an intersection, nodes outside
the free space); a missing node makes the region incorrect but is not a violation. A map is
correct if all of its regions are correct.

**Connectivity** is tested on each pathway and each intersection, on the cells of the paths:
a pathway is connected if the paths can be followed from one end of the pathway to the other,
and an intersection if they lead from every opening to every other opening without leaving
the intersection. Paths may cross the border of a region by 2 cells (ragged borders of noisy
maps). It is given in % of all pathways and intersections (dead ends are not scored). In the
dataset of the default configuration, two intersections whose ground truth is broken are
left out (`EXCLUDED_SEED_2026` in `gt_validator.py`); with another seed none are.

A map without output (`None`) counts as a map with all regions incorrect and not connected.

### Output

`ds.save(folder)` writes:
* `results.csv`: one row per map: map, type, name, status, n_nodes, n_branch, n_end,
  n_correct_regions, n_gt_regions, correct / GT intersections, dead ends and pathways,
  n_violations, n_outside, connected / scored intersections and pathways, the GT ids of the
  regions that are not connected (`I3 P7`), and any extra columns given to `ds.add`;
* `summary.md` / `summary.json`: per map type the correct regions (all and per region type),
  correct maps, violations and connectivity (all, intersections, pathways);
* with `per_map=True`: `eval/<type>/<name>.json`, the result of every region and node.

`ds.evaluate(case, sk)` scores a single map without storing it, and
`gt_validator.draw(case, sk, result, path=...)` draws a skeleton over the ground truth
(paths red, branch points yellow circles, end points blue squares, violations magenta).

### Command line

Skeletons saved as files (`<folder>/<type>/<name>.json` or `.png`, with `sk.save`) can be
scored without writing any Python:

```bash
python3 gt_validator.py --dataset dataset --skeletons my_skeletons --out my_results
python3 gt_validator.py --dataset dataset --skeletons my_skeletons --types no_noise,rotation \
    --maps grid_00,organic_03 --skip-missing --images --per-map
```

A missing file counts as a failed map unless `--skip-missing` is given.

Note: the GT centre lines in `gt_json` (`polyline_pixel`) of the noisy maps are the centre
lines of the base map moved with the deformation. They are close to the centre of the noisy
corridors but can touch a wall cell where the noise narrows a corridor, so they are not a
perfect skeleton of a noisy map.

## Disclaimer

This project was generated with the assistance of AI.
