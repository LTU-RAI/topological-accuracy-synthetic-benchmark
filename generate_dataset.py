#!/usr/bin/env python3
"""Generate and validate the ground-truth map dataset.

    python3 generate_dataset.py                          # config.yaml -> ./dataset
    python3 generate_dataset.py --jobs 8                 # worker processes
    python3 generate_dataset.py --maps grid_00,organic_03 --out test_dataset   # a subset
    python3 generate_dataset.py --check                  # re-validate a dataset on disk

Every base map and every variant is validated as it is made (topology, corridor width,
wall thickness, GT regions, counts equal to the base map) and again after it is written
(the files read back equal the validated map). A variant that fails is re-sampled with a
new seed (validation.max_retries); if it still fails, its base map is regenerated with a
new seed (validation.max_base_retries) and all its variants are made again. At the end
the dataset is summarised (sizes, structure, noise sigmas, obstacles, retries) in
summary.md / summary.json and on the console.

Everything is deterministic: the same config gives the same dataset.
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')      # one thread per worker process (set before numpy loads)

import argparse
import csv
import json
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from synthmap import boundary_noise, noise_error, obstacles, topology, transforms   # noqa: E402
from synthmap.features import add_structures   # noqa: E402
from synthmap.graphgen import generate_grid_graph, generate_organic_graph, match_bend_widths   # noqa: E402
from synthmap.mapio import LAYERS, read_variant, write_variant   # noqa: E402
from synthmap.obstacles import obstacle_mask   # noqa: E402
from synthmap.raster import rasterize   # noqa: E402
from synthmap.rederive import rederive_junctions   # noqa: E402
from synthmap.visualize import contact_sheet   # noqa: E402
from synthmap.widen import widen   # noqa: E402

LEVELS = ('low', 'medium', 'high')
NOISE_TYPES = {lvl: f'noise_rotation_{lvl}' for lvl in LEVELS}
OBST = 'rotation_noise_obstacles'
OBST_LEVEL = 'high'                     # the obstacle maps are the high-noise maps + obstacles
TYPES = ('no_noise', 'rotation', *NOISE_TYPES.values(), OBST)       # folder order
STYLES = {'grid': (1, generate_grid_graph), 'organic': (2, generate_organic_graph)}
OUTPUTS = TYPES + ('overview', 'manifest.csv', 'summary.md', 'summary.json', 'config_used.yaml')


def rotation_angles(cfg):
    """The rotation angles [deg]: `rotations` evenly spaced over 360 deg, starting at 0."""
    n = int(cfg.get('rotations', 0))
    return [k * 360.0 / n for k in range(n)]


def vparams(cfg):
    """(gap_r, wall_r, min_corridor_width, obstacle min_gap) of the validation."""
    v = cfg.get('validation', {})
    return (float(v.get('gap_r', 2)), float(v.get('wall_r', 2)), float(v.get('min_corridor_width', 0)),
            float(cfg.get('obstacles', {}).get('min_gap', 5)))


# ------------------------------------------------------------------------- base maps
def map_jobs(cfg):
    """(name, style, index) of every base map, in seed order."""
    jobs = []
    for style in STYLES:
        for i in range(int((cfg['base_maps'].get(style) or {}).get('count', 0))):
            jobs.append((f'{style}_{i:02d}', style, i))
    return jobs


def make_base(cfg, style, i, base_attempt):
    """A valid base map: graph + structures, rasterised and validated (re-sampled until
    valid). Returns (GTMap, attempts)."""
    gcfg = cfg.get('gt', {})
    margin = gcfg.get('junction_wall_margin', 6)
    gap_r, wall_r, min_w, _ = vparams(cfg)
    bm = cfg['base_maps']
    sid, gen = STYLES[style]
    min_depth = float(bm.get('deadend_min_depth_factor', 0))
    p = dict(bm[style], deadend_factor=min_depth or 2.0)      # the generators aim for this depth
    if p.get('corridors'):
        p['corridors'] = dict(p['corridors'], deadend_factor=min_depth or 2.0)
    max_size = float(bm.get('max_size', np.inf))
    for attempt in range(200):
        rng = np.random.default_rng([cfg['seed'], sid, i, base_attempt, attempt])
        g, _ = add_structures(rng, gen(rng, p), p)
        if style == 'organic':          # same width at both sides of every bend
            g = match_bend_widths(g)
        gt = rasterize(g, gcfg.get('deadend_region', 'branch'), gcfg.get('tip_factor', 1.5), margin,
                       gcfg.get('intersection_cut_margin', 2.0))
        errors, warnings, _ = topology.validate(gt, None, gap_r, wall_r, min_w)
        shallow = [n for n in gt.nodes if n.get('depth_ratio', np.inf) < min_depth]
        if not errors and not warnings and not shallow and max(gt.shape) <= max_size:
            return gt, attempt + 1
    raise RuntimeError(f'could not build a valid {style} map {i}')


# ------------------------------------------------------------------------- variants
def apply_noise(gt, rng, cfg, angle, level):
    """Rotation, then all noise of the level at once: strip shift (local skew) -> elastic
    warp -> wall bumps -> edge roughening; then every GT pathway is widened to the minimum
    corridor width along its Voronoi path, and the intersection regions are re-derived from
    the noisy geometry. The error sigma of the map is recorded as op `noise_error`."""
    noise = cfg['noise_levels'][level]
    gap_r, wall_r, min_w, _ = vparams(cfg)
    gcfg = cfg.get('gt', {})
    if angle is not None:
        gt = transforms.rotate(gt, angle)
    P0 = noise_error.start(gt)
    if 'shift' in noise:
        gt = transforms.strip_shift(gt, rng, noise['shift'])
    if 'warp' in noise:
        gt = transforms.elastic(gt, rng, noise['warp'])
    s_def, max_def = noise_error.deformation(gt, P0)
    free_def = gt.free
    if 'bumps' in noise:
        gt = boundary_noise.wall_bumps(gt, rng, noise['bumps'], gap_r, wall_r)
    if 'rough' in noise:
        gt = boundary_noise.roughen(gt, rng, noise['rough'])
    if min_w > 0:
        gt = widen(gt, min_w)
    s_wall, p95_wall = noise_error.wall(free_def, gt.free)
    s = float(np.hypot(s_def, s_wall))
    res = float(cfg.get('resolution', 0.1))
    gt.meta['ops'].append({'op': 'noise_error', 'level': level, 'sigma_cells': round(s, 3),
                           'sigma_m': round(s * res, 4), 'sigma_deform_cells': round(s_def, 3),
                           'max_deform_cells': round(max_def, 2), 'sigma_wall_cells': round(s_wall, 3),
                           'p95_wall_cells': round(p95_wall, 2), 'n_probes': len(P0)})
    return rederive_junctions(gt, gcfg.get('junction_wall_margin', 6), gcfg.get('intersection_cut_margin', 2.0))


def noise_error_op(gt):
    return next((o for o in gt.meta.get('ops', []) if o.get('op') == 'noise_error'), None)


def variant_specs(cfg):
    """(type, name suffix, angle, noise level or None) of every variant of a base map. The
    variant seeds use the position in this list, so the order is fixed: no noise, rotation,
    high noise, obstacles (high noise + obstacles), low noise, medium noise. The obstacle maps
    are made from the high-noise maps on disk, so those come first."""
    angles = rotation_angles(cfg)
    def noisy(level):
        return [(f'_rot{int(round(a)):03d}_noise_{level}', a) for a in angles]
    specs = [('no_noise', '', None, None)]
    specs += [('rotation', f'_rot{int(round(a)):03d}', a, None) for a in angles]
    specs += [(NOISE_TYPES['high'], suf, a, 'high') for suf, a in noisy('high')]
    specs += [(OBST, suf + '_obstacles', a, OBST_LEVEL) for suf, a in noisy(OBST_LEVEL)]
    for level in ('low', 'medium'):
        specs += [(NOISE_TYPES[level], suf, a, level) for suf, a in noisy(level)]
    return specs


# ------------------------------------------------------------------------- validation
def check_files(out, vtype, name, js):
    """Checks of the written files that the in-memory validation cannot see."""
    errors = []
    d = Path(out) / vtype
    y = yaml.safe_load((d / 'map' / f'{name}.yaml').read_text())
    w, h = Image.open(d / 'map' / y['image']).size
    if (w, h) != (js['width'], js['height']):
        errors.append('image size mismatch with gt_json')
    for layer in ('gt_class', 'gt_nodes', 'gt_edges', 'gt_color'):
        if Image.open(d / layer / f'{name}.png').size != (w, h):
            errors.append(f'{layer} size mismatch')
    return errors


def check_obstacle_source(out, gt, js):
    """A map with obstacles must equal its high-noise source map without the obstacles."""
    svt, sname = js['source_variant'].split('/')
    if not (Path(out) / svt / 'gt_json' / f'{sname}.json').exists():
        return [f"source {js['source_variant']} missing"]
    src, _ = read_variant(out, svt, sname)
    om = obstacle_mask(gt.shape, js['obstacles'])
    if src.shape != gt.shape or ((gt.free | om) != src.free).any():
        return [f'map without obstacles differs from {svt}/{sname}']
    return []


def check_written(out, vtype, name, gt):
    """The files read back equal the validated map."""
    back, js = read_variant(out, vtype, name)
    errors = check_files(out, vtype, name, js)
    if back.shape != gt.shape or (back.free != gt.free).any():
        errors.append('map read back differs')
    elif (back.edge_id != gt.edge_id).any() or (back.node_id != gt.node_id).any():
        errors.append('GT labels read back differ')
    if back.counts() != gt.counts():
        errors.append('counts read back differ')
    if vtype == OBST:
        errors += check_obstacle_source(out, back, js)
    return errors


def remove_map(out, mname, specs):
    for vtype, suffix, _, _ in specs:
        for layer in LAYERS:
            for f in (Path(out) / vtype / layer).glob(f'{mname}{suffix}.*'):
                f.unlink()


# ------------------------------------------------------------------------- generation
def make_variants(map_idx, mname, base, base_attempt, cfg, out, specs):
    """All variants of one base map. Returns (manifest rows, name of a variant that could not
    be made valid or None)."""
    gap_r, wall_r, min_w, o_gap = vparams(cfg)
    max_retries = int(cfg.get('validation', {}).get('max_retries', 30))
    base_counts = base.counts()
    rows = []
    for v_idx, (vtype, suffix, angle, level) in enumerate(specs):
        name = mname + suffix
        t0 = time.time()
        src_extra = {}
        if vtype == OBST:            # source: the high-noise map of the same name, as written
            src_name = name[:-len('_obstacles')]
            src_type = NOISE_TYPES[OBST_LEVEL]
            src, src_js = read_variant(out, src_type, src_name)
            src_extra = {'source_variant': f'{src_type}/{src_name}', 'source_seed': src_js.get('seed')}
        ok = False
        for attempt in range(max_retries):
            seed = [int(cfg['seed']), 1000 + map_idx, v_idx, attempt, base_attempt]
            rng = np.random.default_rng(seed)
            if vtype == OBST:
                gt = obstacles.add_obstacles(src, rng, cfg.get('obstacles', {}))
            else:
                gt = base.copy()
                gt.meta['ops'] = []
                gt.meta['base_to_variant_affine'] = np.eye(3).tolist()
                if level:
                    gt = apply_noise(gt, rng, cfg, angle, level)
                elif angle is not None:
                    gt = transforms.rotate(gt, angle)
            errors, warnings, stats = topology.validate(gt, base_counts, gap_r, wall_r, min_w, o_gap)
            if errors or warnings:
                continue
            extra = {'map_name': mname, 'variant_type': vtype, 'rotation_deg': angle, 'noisy': bool(level),
                     'noise_level': level,
                     'seed': seed, 'attempts': attempt + 1, 'base_attempt': base_attempt,
                     'base_style': base.meta.get('style'), 'structures': base.meta.get('structures', {}),
                     **src_extra,
                     'validation': {'ok': True, 'errors': [], 'warnings': [],
                                    'topology_signature': stats['signature']}}
            write_variant(out, vtype, name, gt, cfg, extra)
            if check_written(out, vtype, name, gt):
                continue
            ok = True
            break
        if not ok:
            return rows, name
        c = gt.counts()
        if vtype == OBST:
            c['obstacles'] = len(gt.meta['obstacles'])
        ne = noise_error_op(gt) or {}
        res = float(cfg.get('resolution', 0.1))
        sig = lambda k: round(ne[k] * res, 4) if k in ne else ''      # noqa: E731
        rows.append({'map': mname, 'type': vtype, 'name': name,
                     'rotation_deg': '' if angle is None else angle,
                     'noise_level': level or '', 'error_sigma_m': ne.get('sigma_m', ''),
                     'error_sigma_def_m': sig('sigma_deform_cells'),
                     'error_sigma_wall_m': sig('sigma_wall_cells'),
                     'width': gt.shape[1], 'height': gt.shape[0], **c,
                     'valid': True, 'attempts': attempt + 1, 'base_attempt': base_attempt,
                     'ops': json.dumps(gt.meta.get('ops', [])), 'seconds': round(time.time() - t0, 2)})
    return rows, None


def process_map(job):
    """One base map and all its variants (one worker). The base map is regenerated with a
    new seed if a variant cannot be made valid."""
    map_idx, mname, style, i, cfg, out = job
    specs = variant_specs(cfg)
    max_base = int(cfg.get('validation', {}).get('max_base_retries', 10))
    log = []
    for base_attempt in range(max_base):
        base, _ = make_base(cfg, style, i, base_attempt)
        rows, failed = make_variants(map_idx, mname, base, base_attempt, cfg, out, specs)
        if failed is None:
            break
        log.append(f'{failed} failed validation {cfg.get("validation", {}).get("max_retries", 30)} times')
        remove_map(out, mname, specs)
    else:
        raise RuntimeError(f'{mname}: no valid dataset after {max_base} base maps ({log})')
    # overview of this map: every variant
    thumbs = [(f'{vtype}: {mname}{suffix}', Image.open(Path(out) / vtype / 'preview' / f'{mname}{suffix}.png'))
              for vtype, suffix, _, _ in specs]
    sheet = contact_sheet(thumbs, cols=12 if len(thumbs) > 40 else 9 if len(thumbs) > 30 else 6,
                          title=f'{mname}  {base.counts()}  structures {base.meta.get("structures", {})}')
    sheet.save(Path(out) / 'overview' / f'{mname}.png')
    return rows, thumbs[0], log


def write_manifest(out, rows):
    order = {t: k for k, t in enumerate(TYPES)}
    rows = sorted(rows, key=lambda r: (r['map'], order.get(r['type'], 99), r['name']))
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / 'manifest.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------------- check
def _check_map(job):
    """Re-validate every map of one base map on disk. Returns (maps checked, messages)."""
    root, cfg, mname = job
    root = Path(root)
    gap_r, wall_r, min_w, o_gap = vparams(cfg)
    base, _ = read_variant(root, 'no_noise', mname)
    base_counts = base.counts()
    n, msgs = 0, []
    for vtype in TYPES:
        d = root / vtype / 'gt_json'
        for f in sorted([d / f'{mname}.json'] + list(d.glob(f'{mname}_*.json'))):
            if not f.exists():
                continue
            n += 1
            gt, js = read_variant(root, vtype, f.stem)
            errors, warnings, _ = topology.validate(gt, base_counts, gap_r, wall_r, min_w, o_gap)
            errors += check_files(root, vtype, f.stem, js)
            if vtype == OBST:
                errors += check_obstacle_source(root, gt, js)
            if errors or warnings:
                msgs.append(f'{vtype}/{f.stem}: errors={errors} warnings={warnings}')
    return n, msgs


def check_dataset(root, cfg, jobs):
    """Re-validate every map on disk, as during generation (one worker per base map).
    Returns (maps checked, maps with errors)."""
    names = sorted(f.stem for f in (root / 'no_noise' / 'gt_json').glob('*.json'))
    n = bad = 0
    with mp.Pool(max(1, min(jobs, len(names)))) as pool:
        for k, msgs in pool.imap_unordered(_check_map, [(str(root), cfg, m) for m in names]):
            n += k
            bad += len(msgs)
            for m in msgs:
                print(m, flush=True)
    print(f'checked {n} maps: {bad} with errors or warnings', flush=True)
    return n, bad


# ------------------------------------------------------------------------- summary
def _stats(v):
    v = np.asarray(v, float)
    if not len(v):
        return {}
    return {'n': int(len(v)), 'min': float(v.min()), 'p5': float(np.percentile(v, 5)),
            'median': float(np.median(v)), 'mean': float(v.mean()),
            'p95': float(np.percentile(v, 95)), 'max': float(v.max()), 'total': float(v.sum())}


def summarize(out, cfg, validation, elapsed=None):
    """Summary of the dataset on disk (manifest + gt_json): written to summary.json and
    summary.md, returns the markdown."""
    res = float(cfg.get('resolution', 0.1))
    with open(out / 'manifest.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    num = lambda r, k: float(r[k]) if r.get(k, '') not in ('', None) else np.nan   # noqa: E731
    by_type = {t: [r for r in rows if r['type'] == t] for t in TYPES}
    base = by_type['no_noise']
    S = {'config': {'seed': cfg['seed'], 'resolution_m': res,
                    'rotations_deg': rotation_angles(cfg)},
         'maps': {'base_maps': len(base),
                  'base_maps_by_style': {s: sum(r['map'].startswith(s + '_') for r in base) for s in STYLES},
                  'by_type': {t: len(v) for t, v in by_type.items()}, 'total': len(rows)},
         'validation': validation}
    if elapsed is not None:
        S['runtime_s'] = round(elapsed, 1)

    # map size and structure (base maps)
    S['base_map_size_m'] = {'width': _stats([num(r, 'width') * res for r in base]),
                            'height': _stats([num(r, 'height') * res for r in base])}
    S['all_map_size_m'] = {'width': _stats([num(r, 'width') * res for r in rows]),
                           'height': _stats([num(r, 'height') * res for r in rows])}
    S['base_map_structure'] = {k: _stats([num(r, k) for r in base])
                               for k in ('intersections', 'dead_ends', 'pathways', 'loops')}
    widths, structures = [], {}
    for r in base:
        js = json.loads((out / 'no_noise' / 'gt_json' / f"{r['name']}.json").read_text())
        widths += [w * res for e in js['edges'] for w in (e.get('width_cells') or [])]
        for k, v in (js.get('structures') or {}).items():
            structures[k] = structures.get(k, 0) + int(v)
    S['corridor_width_m'] = _stats(widths)
    S['added_structures_total'] = structures

    # noise sigmas
    S['noise_sigma_m'] = {}
    for level in LEVELS:
        ops = [next(o for o in json.loads(r['ops']) if o.get('op') == 'noise_error')
               for r in by_type[NOISE_TYPES[level]]]
        S['noise_sigma_m'][level] = {k: _stats([o[c] * res for o in ops])
                                     for k, c in (('total', 'sigma_cells'), ('def', 'sigma_deform_cells'),
                                                  ('wall', 'sigma_wall_cells'))}

    # obstacles
    ob = by_type[OBST]
    diam, region = {}, {}
    for r in ob:
        js = json.loads((out / OBST / 'gt_json' / f"{r['name']}.json").read_text())
        for o in js.get('obstacles', []):
            diam[int(o['diameter_cells'])] = diam.get(int(o['diameter_cells']), 0) + 1
            region[o['region']] = region.get(o['region'], 0) + 1
    S['obstacles'] = {'per_map': _stats([num(r, 'obstacles') for r in ob]),
                      'by_diameter_cells': dict(sorted(diam.items())), 'by_region': region}

    # retries
    S['retries'] = {
        'variants_needing_resample': {t: sum(int(r['attempts']) > 1 for r in v) for t, v in by_type.items()},
        'max_variant_attempts': max((int(r['attempts']) for r in rows), default=0),
        'base_maps_regenerated': sorted({r['map'] for r in rows if int(r['base_attempt']) > 0}),
    }
    (out / 'summary.json').write_text(json.dumps(S, indent=1))

    # markdown
    f2 = lambda x: f'{x:.2f}'      # noqa: E731
    f3 = lambda x: f'{x:.3f}'      # noqa: E731
    L = ['# Dataset summary', '']
    v = S['validation']
    L += [f"Seed {S['config']['seed']}, {res} m/cell. "
          + (f"Generated in {S['runtime_s'] / 60:.1f} min. " if 'runtime_s' in S else '')
          + f"Validation: {v['maps_checked']} maps checked, {v['maps_with_errors']} with errors.", '']
    L += ['## Maps', '', '| type | maps |', '|---|---:|']
    L += [f'| {t} | {n} |' for t, n in S['maps']['by_type'].items()]
    L += [f"| **total** | **{S['maps']['total']}** |", '',
          f"{S['maps']['base_maps']} base maps ("
          + ', '.join(f'{n} {s}' for s, n in S['maps']['base_maps_by_style'].items())
          + f"), {len(S['config']['rotations_deg'])} rotations.", '']
    L += ['## Base maps', '', '| | min | median | max | total |', '|---|---:|---:|---:|---:|']
    for k, s in S['base_map_structure'].items():
        L.append(f"| {k} | {s['min']:.0f} | {s['median']:.0f} | {s['max']:.0f} | {s['total']:.0f} |")
    for k in ('width', 'height'):
        s = S['base_map_size_m'][k]
        L.append(f"| {k} [m] | {f2(s['min'])} | {f2(s['median'])} | {f2(s['max'])} | |")
    s = S['corridor_width_m']
    L.append(f"| corridor width [m] | {f2(s['min'])} | {f2(s['median'])} | {f2(s['max'])} | |")
    L += ['', 'Added structures (all base maps): '
          + ', '.join(f'{k} {n}' for k, n in S['added_structures_total'].items()) + '.', '']
    a = S['all_map_size_m']
    L += [f"All maps: width {f2(a['width']['min'])}-{f2(a['width']['max'])} m, "
          f"height {f2(a['height']['min'])}-{f2(a['height']['max'])} m.", '']
    L += ['## Noise sigmas [m]', '',
          'Error of the walls of each noisy map against the noise-free map at the same rotation: '
          'sigma_def from the skewing (deformation of the map, global offset and rotation removed), '
          'sigma_wall from the random perturbations of the walls, total = sqrt(sigma_def^2 + sigma_wall^2).', '',
          '| level | maps | sigma_def median | sigma_wall median | total median | total mean | total 5-95 % |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for level, d in S['noise_sigma_m'].items():
        t = d['total']
        if not t:
            continue
        L.append(f"| {level} | {t['n']} | {f3(d['def']['median'])} | {f3(d['wall']['median'])} "
                 f"| {f3(t['median'])} | {f3(t['mean'])} | {f3(t['p5'])}-{f3(t['p95'])} |")
    o = S['obstacles']
    if o['per_map']:
        p = o['per_map']
        L += ['', '## Obstacles', '',
              f"{p['total']:.0f} obstacles in {p['n']} maps ({p['min']:.0f}-{p['max']:.0f} per map, "
              f"median {p['median']:.0f}).",
              'By diameter [cells]: ' + ', '.join(f'{d}: {n}' for d, n in o['by_diameter_cells'].items()) + '.',
              'By GT region of the centre: ' + ', '.join(f'{k} {n}' for k, n in o['by_region'].items()) + '.']
    r = S['retries']
    L += ['', '## Retries', '',
          'Variants that needed more than one sample: '
          + ', '.join(f'{t} {n}' for t, n in r['variants_needing_resample'].items())
          + f" (at most {r['max_variant_attempts']} attempts).",
          'Base maps regenerated: ' + (', '.join(r['base_maps_regenerated']) or 'none') + '.', '']
    md = '\n'.join(L)
    (out / 'summary.md').write_text(md)
    return md


# ------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=str(HERE / 'config.yaml'), help='config file (default: config.yaml)')
    ap.add_argument('--out', default=None, help='output folder (default: output_dir of the config, '
                                                'relative to the config file)')
    ap.add_argument('--jobs', type=int, default=max(1, mp.cpu_count() // 2),
                    help='worker processes (default: half the cores)')
    ap.add_argument('--maps', default=None, help='comma separated subset of base maps, e.g. grid_00,organic_03')
    ap.add_argument('--check', action='store_true', help='only re-validate the dataset on disk and summarise it')
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text())
    out = Path(args.out).resolve() if args.out else (cfg_path.parent / cfg.get('output_dir', 'dataset'))

    if args.check:
        n, bad = check_dataset(out, cfg, args.jobs)
        print(summarize(out, cfg, {'maps_checked': n, 'maps_with_errors': bad}))
        sys.exit(1 if bad else 0)

    indexed = list(enumerate(map_jobs(cfg)))         # seed index = position in the full list
    if args.maps:
        keep = set(args.maps.split(','))
        unknown = keep - {j[0] for _, j in indexed}
        if unknown:
            ap.error(f'unknown maps: {", ".join(sorted(unknown))}')
        indexed = [(k, j) for k, j in indexed if j[0] in keep]
    for sub in OUTPUTS:                               # start from an empty dataset
        p = out / sub
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    (out / 'overview').mkdir(parents=True, exist_ok=True)
    (out / 'config_used.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))

    t0 = time.time()
    print(f'{len(indexed)} base maps, {len(variant_specs(cfg))} maps each -> {out}', flush=True)
    jobs = [(k, name, style, i, cfg, str(out)) for k, (name, style, i) in indexed]
    rows, base_thumbs = [], []
    with mp.Pool(min(args.jobs, len(jobs))) as pool:
        for r, th, log in pool.imap_unordered(process_map, jobs):
            rows += r
            base_thumbs.append((r[0]['map'], th[1]))
            ba = r[0]['base_attempt']
            print(f"  {r[0]['map']:<12} {len(r)} maps valid"
                  + (f' (base map regenerated {ba}x: ' + '; '.join(log) + ')' if ba else '')
                  + f'  [{time.time() - t0:.0f} s]', flush=True)
    write_manifest(out, rows)
    base_thumbs.sort()
    contact_sheet(base_thumbs, cols=5, thumb=320, title='base maps').save(out / 'overview' / 'base_maps.png')
    print(f'generated {len(rows)} maps in {time.time() - t0:.0f} s; checking the dataset on disk', flush=True)
    n, bad = check_dataset(out, cfg, args.jobs)
    print(summarize(out, cfg, {'maps_checked': n, 'maps_with_errors': bad}, time.time() - t0))
    print(f'summary: {out / "summary.md"}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
