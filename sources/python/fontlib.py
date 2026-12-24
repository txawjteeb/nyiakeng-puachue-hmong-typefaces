"""Outline reader, and the check that no tone mark touches a letter:  python fontlib.py font.ttf ..."""
import os, sys, uharfbuzz as hb
from fontTools.ttLib import TTFont
from fontTools.pens.recordingPen import DecomposingRecordingPen
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely import affinity as A
from strokes import G, M
def poly(gs, n):
    p = DecomposingRecordingPen(gs); gs[n].draw(p); out = []
    for op, a in p.value:
        if op == 'moveTo': q = [a[0]]
        elif op == 'closePath':
            if len(q) > 2: out.append(Polygon(q).buffer(0))
        elif op == 'qCurveTo' and a[-1] is None: q = list(a[:-1])
        else: q += [t for t in a if t]
    return unary_union(out)
def check(path):
    t = TTFont(path); gs = t.getGlyphSet(); cm = t.getBestCmap(); f = hb.Font(hb.Face(hb.Blob.from_file_path(path))); lo = 9e9; hi = 0; C = {}; who = None; touch = 0
    for b in G:
        for pre in ('', chr(b), chr(b)*2, chr(b)*3, chr(b)*4):
            for m in M:
                u = hb.Buffer(); u.add_str(pre+chr(b)+chr(m)); u.guess_segment_properties(); hb.shape(f, u); i, p = u.glyph_infos, u.glyph_positions; ns = [f.glyph_to_string(x.codepoint) for x in i]
                for n in ns[-2:]: C.setdefault(n, poly(gs, n))
                q = A.translate(C[ns[-1]], p[-2].x_advance+p[-1].x_offset, p[-1].y_offset); d = q.distance(C[ns[-2]]); hi = max(hi, q.bounds[3]); touch += d < 1
                if d < lo: lo, who = d, (ns[-2], ns[-1])
            if pre and 'calt' not in [x.FeatureTag for x in (t['GSUB'].table.FeatureList.FeatureRecord if 'GSUB' in t else [])]: break
    e = t['head'].unitsPerEm; print(os.path.basename(path), f"covered {sum(0x1E100 <= c <= 0x1E14F for c in cm)}/71, smallest letter-to-mark gap {lo/e:.3f} em at {who}, touching {touch}, top {hi:.0f} of {t['OS/2'].usWinAscent}")
if __name__ == '__main__':
    for f in sys.argv[1:]: check(f)
