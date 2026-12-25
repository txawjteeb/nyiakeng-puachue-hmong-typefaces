import os, pixel as P, gfkit as K, latin as LT, styles as ST
from shapely.geometry import box, MultiPolygon
from shapely.ops import unary_union
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.ttLib import TTFont, newTable
def outline(cells, px, dx):
    tp = TTGlyphPen(None)
    if not cells: return tp.glyph()
    g = unary_union([box(x*px, y*px, (x+1)*px, (y+1)*px) for x, y in cells])
    for q in (g.geoms if isinstance(g, MultiPolygon) else [g]):
        for r, hole in [(q.exterior, False)]+[(i, True) for i in q.interiors]:
            c = [(int(a), int(b)) for a, b in r.coords][:-1]; c = [p for i, p in enumerate(c) if (c[i-1][0]-p[0])*(c[(i+1) % len(c)][1]-p[1]) != (c[i-1][1]-p[1])*(c[(i+1) % len(c)][0]-p[0])]
            if (not r.is_ccw) == hole: c = c[::-1]
            tp.moveTo((c[0][0]+dx, c[0][1]))
            for p in c[1:]: tp.lineTo((p[0]+dx, p[1]))
            tp.closePath()
    return tp.glyph()
def build(fam, key, upm, px, get, L, MK, PN, top, gap, space, asc, desc):
    order, gl, mt, cm, base, mark = [], {}, {}, {}, {}, {}
    def add(n, cells, adv, cp=None, dx=0):
        order.append(n); gl[n] = outline(cells, px, dx*px); mt[n] = (adv*px, (min(x for x, _ in cells)+dx)*px if cells else 0)
        if cp is not None: cm[cp] = n
    nd = P.cells(f'0 0>*0 {top-1}>*{top-3} {top-1}>*{top-3} 0>0 0', 1, 1); add('.notdef', nd, top)
    for n, cp in (('space', 0x20), ('nbspace', 0xA0), ('uni200B', 0x200B), ('uni200C', 0x200C), ('uni200D', 0x200D)): add(n, set(), space if cp in (0x20, 0xA0) else 0, cp)
    dig = max(max(x for x, _ in get(c))-min(x for x, _ in get(c))+1 for c in range(0x30, 0x3A)); hi = 0; lo = 0
    for cp in sorted(L)+sorted(PN):
        s = get(cp); a, b = min(x for x, _ in s), max(x for x, _ in s); w = b-a+1; n = f'u{cp:05X}' if cp > 0xFFFF else f'uni{cp:04X}'
        if 0x30 <= cp <= 0x39: adv = dig+gap; dx = (dig-w)//2-a
        else: adv = w+gap; dx = -a
        add(n, s, adv, cp, dx); lo = min(lo, min(y for _, y in s))
        if cp > 0xFFFF or cp == 0x25CC: base[n] = (w, max(y for _, y in s)+1)
    for cp in sorted(MK):
        s = get(cp); a, b = min(x for x, _ in s), max(x for x, _ in s); w = b-a+1; n = f'u{cp:05X}'; back = -(7*top//8+gap)//2-w//2          # sits back over a typical letter without mark support
        add(n, s, 0, cp, back-a); mark[n] = (back, w); hi = max(hi, max(y for _, y in s)+1)
    tops, bots, mt_, mb_ = {}, {}, {}, {}
    for ch in K.chars():
        s = ST.cells_of(ch, key == 'px16'); a, b = min(x for x, _ in s), max(x for x, _ in s); n = K.gname(ord(ch)); add(n, s, b-a+1+gap, ord(ch), -a); lo = min(lo, min(y for _, y in s)); hi2 = max(hi, max(y for _, y in s)+1)
        if ch in LT.H and K.isl(ch): t_, b_ = K.pxanch(key, ch); tops[n] = (t_[0]-a*px, t_[1]); bots[n] = (b_[0]-a*px, b_[1])
    for m in K.TOP+K.LOW: k, (ax, ay) = K.pxmark(key, m); n = K.gname(m); d = -(top*3//8+gap)-ax//px; add(n, k, 0, m, d); (mt_ if m in K.TOP else mb_)[n] = (ax+d*px, ay)
    m, hi_, lo_ = K.circle(gl, 'uni25CC', 0, upm); m = m//px*px; tops['uni25CC'] = (m, hi_+px); bots['uni25CC'] = (m, lo_)
    lf, lc, lm = K.latin_fea(tops, bots, mt_, mb_, [('i', 'dotlessi'), ('j', 'uni0237')])
    fea = ["languagesystem DFLT dflt;", "languagesystem hmnp dflt;", "languagesystem latn dflt;"]+lf+lc; lift = max(max(0, t-top) for _, t in base.values())
    by = {}
    for n, (back, w) in mark.items(): by.setdefault(w % 2, []).append((n, back, w))
    for k, v in by.items():
        for n, back, w in v: fea.append(f"markClass {n} <anchor {(back+w//2)*px} {top*px}> @T{k};")
    fea.append("feature mark {")                       # odd and even marks get their own anchor so pixels always line up
    for n, (w, t) in base.items(): fea.append(f"  pos base {n} "+' '.join(f"<anchor {((w-1)//2 if k else w//2)*px} {(top+max(0, t-top))*px}> mark @T{k}" for k in by)+";")
    fea += ["} mark;"]+lm+[f"table GDEF {{ GlyphClassDef [{' '.join(list(base)+list(tops))}], , [{' '.join(list(mark)+list(mt_)+list(mb_))}], ; }} GDEF;"]
    fb = FontBuilder(upm, isTTF=True); fb.setupGlyphOrder(order); fb.setupCharacterMap(cm); fb.setupGlyf(gl); fb.setupHorizontalMetrics(mt); fb.setupHorizontalHeader(ascent=asc*px, descent=-desc*px, lineGap=0)
    ps, nd = K.names(fam, 'Regular', '1.301'); fb.setupNameTable(nd)
    fb.setupOS2(sTypoAscender=asc*px, sTypoDescender=-desc*px, sTypoLineGap=0, usWinAscent=max(asc, hi+lift)*px, usWinDescent=max(desc, -lo)*px, usWeightClass=400, fsType=0, fsSelection=0xC0, version=4, sxHeight=top*px, sCapHeight=top*px, achVendID='NONE'); fb.setupPost(); fb.font['head'].fontRevision = 1.0
    K.add_features(fb.font, ps, "\n".join(fea)); K.finish(fb.font, ps, '1.301')
build('Nyiakeng Puachue Hmong Pixel 8', 'px8', 1200, 100, P.glyph8, P.E, P.EM, P.EP, 8, 1, 4, 14, 3)
build('Nyiakeng Puachue Hmong Pixel 16', 'px16', 1000, 50, P.glyph16, P.X, P.XM, P.XP, 14, 2, 7, 23, 6)
