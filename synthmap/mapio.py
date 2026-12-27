"""Write / read map variants.

Layout:  <root>/<type>/<layer>/<name>.<ext>
  type   no_noise | rotation | noise_rotation_{low,medium,high} | rotation_noise_obstacles
  layer  map/        <name>.pgm + <name>.yaml  ROS 2 map_server map (trinary: free 254, occ 0, unknown 205)
         gt_json/    <name>.json  topological GT (nodes, pathways, counts, provenance)
         gt_class/   <name>.png   palette PNG, pixel value = class: 0 obstacle/unknown,
                                  1 pathway, 2 intersection, 3 dead end (shown in the GT colours)
         gt_nodes/   <name>.png   palette PNG, pixel value = node id (gt_json nodes[].id), 0 = none
         gt_edges/   <name>.png   palette PNG, pixel value = pathway id (gt_json edges[].id), 0 = none
         gt_color/   <name>.png   RGB: black wall, white pathway, green intersection, blue dead end
         preview/    <name>.png   gt_color + node points / ids + pathway polylines
gt_json of maps with obstacles also has `obstacles`: [{id, diameter_cells, n_cells,
center_pixel, cells_pixel [[x, y], ...], in_node, in_pathway, region}] (see obstacles.py).
Palette PNGs display in colour but np.array(Image.open(f)) returns the raw values. If an
id ever exceeds 255 the layer is written as 16-bit greyscale instead.
"""
import colorsys
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .gtmap import COLORS, DEAD_END, GTMap

FREE_V, OCC_V, UNK_V = 254, 0, 205
LAYERS = ('map', 'gt_json', 'gt_class', 'gt_nodes', 'gt_edges', 'gt_color', 'preview')


def occupancy(gt, outside='occupied', wall_thickness=10):
    """Return (uint8 pgm image, unknown mask)."""
    img = np.full(gt.shape, OCC_V, np.uint8)
    img[gt.free] = FREE_V
    unknown = np.zeros(gt.shape, bool)
    if outside == 'unknown':
        d = ndi.distance_transform_edt(~gt.free)
        unknown = ~gt.free & (d > wall_thickness)
        img[unknown] = UNK_V
    return img, unknown


def _id_palette(n):
    pal = [(0, 0, 0)]
    for i in range(1, n):
        h = (i * 0.61803398875) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.95 if i % 2 else 0.75)
        pal.append((int(r * 255), int(g * 255), int(b * 255)))
    return pal


def save_indexed(path, arr, palette):
    arr = np.asarray(arr)
    if arr.max(initial=0) > 255:
        Image.fromarray(arr.astype(np.uint16)).save(path)
        return
    im = Image.fromarray(arr.astype(np.uint8), mode='P')
    flat = [c for rgb in palette for c in rgb]
    im.putpalette(flat + [0] * (768 - len(flat)))
    im.save(path)


def px_to_world(pt, H, res, origin):
    x, y = pt
    return [origin[0] + (x + 0.5) * res, origin[1] + (H - y - 0.5) * res]


def gt_to_json(gt, res, origin, name, extra):
    H, W = gt.shape
    nodes = []
    for n in gt.nodes:
        d = {'id': int(n['id']), 'type': n['type'], 'degree': int(n['degree']),
             'pixel': [round(float(n['pt'][0]), 2), round(float(n['pt'][1]), 2)],
             'world': [round(v, 4) for v in px_to_world(n['pt'], H, res, origin)]}
        if n['type'] == DEAD_END:
            d['leaf_pathway'] = n.get('leaf_edge')
            d['region'] = n.get('region', 'branch')
            if 'depth' in n:
                d['depth_cells'] = round(float(n['depth']), 2)
                d['depth_over_width'] = round(float(n['depth_ratio']), 3)
            if d['region'] == 'tip':
                d['tip_radius_cells'] = round(float(n['tip_radius']), 2)
        nodes.append(d)
    edges = []
    for e in gt.edges:
        d = {'id': int(e['id']), 'type': e['type'], 'nodes': [int(e['u']), int(e['v'])],
             'width_cells': e.get('width')}
        if e.get('polyline') is not None:
            pl = np.asarray(e['polyline'])
            d['length_m'] = round(float(np.linalg.norm(np.diff(pl, axis=0), axis=1).sum() * res), 3)
            d['polyline_pixel'] = np.round(pl, 2).tolist()
        edges.append(d)
    obst = {}
    if gt.meta.get('obstacles') is not None:
        obst = {'obstacles': gt.meta['obstacles']}
    return {
        'format_version': 2,
        'name': name,
        **extra,
        'files': {'map_yaml': f'../map/{name}.yaml', 'map_image': f'../map/{name}.pgm',
                  'gt_class': f'../gt_class/{name}.png', 'gt_nodes': f'../gt_nodes/{name}.png',
                  'gt_edges': f'../gt_edges/{name}.png', 'gt_color': f'../gt_color/{name}.png',
                  'preview': f'../preview/{name}.png'},
        'width': W, 'height': H, 'resolution': res, 'origin': origin,
        'conventions': {
            'pixel': 'x = column, y = row (down), cell centres at integer coords, (0,0) = top-left cell',
            'world': 'ROS map frame: x = origin_x + (px + 0.5) * res, y = origin_y + (height - py - 0.5) * res',
            'gt_class': {'0': 'obstacle/unknown', '1': 'pathway', '2': 'intersection', '3': 'dead_end'},
            'gt_nodes': 'node id (nodes[].id), 0 = none',
            'gt_edges': 'pathway id (edges[].id), 0 = none (inside intersections)',
        },
        'counts': gt.counts(),
        'nodes': nodes,
        'edges': edges,
        'transform': {'ops': gt.meta.get('ops', []),
                      'base_to_variant_affine_px': gt.meta.get('base_to_variant_affine',
                                                               np.eye(3).tolist())},
        **obst,
    }


def write_variant(root, vtype, name, gt, cfg, extra, preview=True):
    d = Path(root) / vtype
    for layer in LAYERS:
        (d / layer).mkdir(parents=True, exist_ok=True)
    res = float(cfg.get('resolution', 0.05))
    origin = [float(v) for v in cfg.get('origin', [0.0, 0.0, 0.0])]
    img, unknown = occupancy(gt, cfg.get('outside', 'occupied'), cfg.get('wall_thickness', 10))
    Image.fromarray(img).save(d / 'map' / f'{name}.pgm')
    (d / 'map' / f'{name}.yaml').write_text(
        f'image: {name}.pgm\nmode: trinary\n'
        f'resolution: {res}\norigin: [{origin[0]}, {origin[1]}, {origin[2]}]\n'
        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    save_indexed(d / 'gt_class' / f'{name}.png', gt.class_map(),
                 [COLORS['obstacle'], COLORS['path'], COLORS['intersection'], COLORS['dead_end']])
    n_ids = max([0] + [n['id'] for n in gt.nodes] + [e['id'] for e in gt.edges]) + 1
    save_indexed(d / 'gt_nodes' / f'{name}.png', gt.node_id, _id_palette(n_ids))
    save_indexed(d / 'gt_edges' / f'{name}.png', gt.edge_id, _id_palette(n_ids))
    color = gt.color_image(unknown)
    Image.fromarray(color).save(d / 'gt_color' / f'{name}.png')
    js = gt_to_json(gt, res, origin, name, extra)
    (d / 'gt_json' / f'{name}.json').write_text(json.dumps(js, indent=1))
    if preview:
        from .visualize import preview_image
        preview_image(gt, color).save(d / 'preview' / f'{name}.png')
    return js


def read_variant(root, vtype, name):
    d = Path(root) / vtype
    js = json.loads((d / 'gt_json' / f'{name}.json').read_text())
    free = np.array(Image.open(d / 'map' / f'{name}.pgm')) == FREE_V
    node_id = np.array(Image.open(d / 'gt_nodes' / f'{name}.png')).astype(np.uint16)
    edge_id = np.array(Image.open(d / 'gt_edges' / f'{name}.png')).astype(np.uint16)
    nodes = []
    for n in js['nodes']:
        nd = {'id': n['id'], 'type': n['type'], 'degree': n['degree'],
              'pt': np.array(n['pixel'], float)}
        if n['type'] == DEAD_END:
            nd.update({'leaf_edge': n.get('leaf_pathway'), 'region': n.get('region', 'branch'),
                       'tip_radius': n.get('tip_radius_cells', 0)})
        nodes.append(nd)
    edges = [{'id': e['id'], 'u': e['nodes'][0], 'v': e['nodes'][1], 'type': e['type'],
              'width': e.get('width_cells'),
              'polyline': np.array(e['polyline_pixel']) if 'polyline_pixel' in e else None}
             for e in js['edges']]
    is_junc = np.isin(node_id, [n['id'] for n in nodes if n['type'] != DEAD_END])
    meta = {'ops': js.get('transform', {}).get('ops', []),
            'base_to_variant_affine': js.get('transform', {}).get('base_to_variant_affine_px',
                                                                  np.eye(3).tolist())}
    if 'obstacles' in js:
        meta['obstacles'] = js['obstacles']
    gt = GTMap(free, np.where(is_junc, node_id, 0).astype(np.uint16), edge_id, nodes, edges,
               js['counts']['loops'], meta=meta, node_id=node_id)
    return gt, js
