import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .gtmap import INTERSECTION

_FONT_CACHE = {}


def _font(size):
    if size not in _FONT_CACHE:
        try:
            _FONT_CACHE[size] = ImageFont.load_default(size=size)
        except TypeError:
            _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


def preview_image(gt, color, target=900):
    H, W = gt.shape
    s = max(1, int(target // max(H, W)))
    im = Image.fromarray(np.kron(color, np.ones((s, s, 1), np.uint8)))
    dr = ImageDraw.Draw(im)
    c = lambda p: ((p[0] + 0.5) * s, (p[1] + 0.5) * s)
    for e in gt.edges:
        if e.get('polyline') is not None and len(e['polyline']) > 1:
            dr.line([c(p) for p in e['polyline']], fill=(255, 140, 0), width=max(1, s))
    f = _font(max(12, 5 * s))
    for n in gt.nodes:
        x, y = c(n['pt'])
        r = 3 * s
        col = (220, 0, 0) if n['type'] == INTERSECTION else (255, 0, 255)
        dr.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=(0, 0, 0))
        dr.text((x + r + 1, y - r - 2), str(n['id']), fill=(200, 0, 0), font=f,
                stroke_width=2, stroke_fill=(255, 255, 255))
    return im


def contact_sheet(items, cols=6, thumb=260, title=None):
    """items: list of (label, PIL.Image)."""
    rows = int(np.ceil(len(items) / cols))
    head = 30 if title else 0
    sheet = Image.new('RGB', (cols * thumb, head + rows * (thumb + 18)), (60, 60, 60))
    dr = ImageDraw.Draw(sheet)
    if title:
        dr.text((8, 6), title, fill=(255, 255, 255), font=_font(18))
    for k, (label, im) in enumerate(items):
        im = im.copy()
        im.thumbnail((thumb - 6, thumb - 6), Image.NEAREST)
        x0 = (k % cols) * thumb
        y0 = head + (k // cols) * (thumb + 18)
        sheet.paste(im, (x0 + (thumb - im.width) // 2, y0 + 18 + (thumb - 6 - im.height) // 2))
        dr.text((x0 + 4, y0 + 2), label, fill=(255, 255, 255), font=_font(12))
    return sheet
