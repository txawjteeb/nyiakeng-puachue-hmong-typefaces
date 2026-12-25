import os
import numpy as np
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.ttLib import TTFont, newTable
import strokes, hand

import gfkit as K, latin as LT, styles as ST
FAMILY = "Nyiakeng Puachue Hmong Hand"; VERSION = "1.200"
SIGNS = set(range(0x1E137, 0x1E13C)); SIDE = 40

def glyph(conts, dx):
    tp = TTGlyphPen(None)
    for c in conts:
        tp.qCurveTo(*[(int(round(x+dx)), int(round(y))) for x, y in c], None); tp.closePath()
    return tp.glyph()

def bbox(conts, dx=0):
    a = np.vstack(conts); return a[:, 0].min()+dx, a[:, 1].min(), a[:, 0].max()+dx, a[:, 1].max()

def build(style, width, weight):
    order, glyphs, metrics, cmap, bases, marks = [], {}, {}, {}, {}, {}
    ymax = ymin = 0
    def add(name, conts, adv, cp=None, dx=0):
        nonlocal ymax, ymin
        order.append(name); glyphs[name] = glyph(conts, dx)
        if cp is not None: cmap[cp] = name
        if not conts: metrics[name] = (adv, 0); return None
        bb = bbox(conts, dx); metrics[name] = (adv, int(round(bb[0])))
        ymax, ymin = max(ymax, bb[3]), min(ymin, bb[1]); return bb
    add('.notdef', hand.outline(["M 80 0 L 80 660 L 420 660 L 420 0 L 80 0"], width*.7, 1, 0)[0], 500)
    for name, cp in (('space', 0x20), ('nbspace', 0xA0), ('uni200B', 0x200B), ('uni200C', 0x200C), ('uni200D', 0x200D)):
        add(name, [], 270 if cp in (0x20, 0xA0) else 0, cp)
    letters = sorted(strokes.G)
    for v in range(3):
        for cp in letters:
            st = strokes.G[cp][1]
            conts, (a, b) = hand.outline(st, width, cp*7+1+v*1000003, loose=1.0 if v == 0 else 1.25, small=cp in SIGNS)
            name = f'u{cp:05X}' + ('' if v == 0 else f'.alt{v}')
            adv = int(round(b-a+2*SIDE)); dx = SIDE-a
            bb = add(name, conts, adv, cp if v == 0 else None, dx)
            bases[name] = (adv, bb, dx+(a+b)/2)
    for cp, st in sorted(strokes.P.items()):
        small = cp not in range(0x30, 0x3A)
        conts, (a, b) = hand.outline(st, 50 if cp == 0x25CC else width, cp, loose=.35 if cp == 0x25CC else .8, small=small,
                                     slant=.0 if cp == 0x25CC else hand.SLANT)
        if not small: adv = 500+int((width-54)/2); dx = (adv-a-b)/2
        else: dx = 45-a; adv = int(round(b-a+90))
        bb = add(f'uni{cp:04X}', conts, adv, cp, dx)
        if cp == 0x25CC: bases['uni25CC'] = (adv, bb, (bb[0]+bb[2])/2)
    for cp, st in sorted(strokes.M.items()):
        conts, _ = hand.outline(st, min(width*.96, 64), cp, loose=.8, small=True)
        marks[f'u{cp:05X}'] = add(f'u{cp:05X}', conts, 0, cp)

    key = 'handbold' if width > 70 else 'hand'; tops, bots, mt_, mb_ = {}, {}, {}, {}; groups = {}; LN = []
    for ch in K.chars():
        az = ch in K.AZ; g0 = K.gname(ord(ch)); LN += [g0] if az else []; groups.update({g0: [g0, g0+'.alt1', g0+'.alt2']} if az else {})
        for v in range(3 if az else 1):
            o, a, b = ST.glyph(key, ch, v); n = g0+(f'.alt{v}' if v else ''); dx = 35-a; add(n, o, int(round(b-a+70)), ord(ch) if v == 0 else None, dx)
            if ch in LT.H and K.isl(ch): (tx, ty), (bx, by) = K.anchors(key, ch); tops[n] = (int(round(tx+dx+hand.SLANT*K.YT)), int(ty)); bots[n] = (int(round(bx+dx)), int(by))
    for m in K.TOP+K.LOW:
        pth = ["M -14 665 L -108 560", "M 152 667 L 58 560"] if m == 0x30B and width > 70 else LT.HM[m]; o, _ = hand.outline(pth, width, m, loose=.8, small=True); n = K.gname(m); add(n, o, 0, m, -230); y = K.YT if m in K.TOP else K.YB; (mt_ if m in K.TOP else mb_)[n] = (int(round(hand.SLANT*y-230)), int(y))
    for q in (0x2E, 0x2C, 0x2019, 0x201D): groups[f'uni{q:04X}'] = [f'uni{q:04X}']
    m, hi_, lo_ = K.circle(glyphs, 'uni25CC', hand.SLANT, 1000); tops['uni25CC'] = (m, int(hi_+30)); bots['uni25CC'] = (m, int(lo_-10))
    lf, lc, lm = K.latin_fea(tops, bots, mt_, mb_, [('i', 'dotlessi'), ('j', 'uni0237')])
    fea = ["languagesystem DFLT dflt;", "languagesystem hmnp dflt;", "languagesystem latn dflt;"]+lf+lc
    for v in range(3):
        fea.append(f"@V{v} = [{' '.join(f'u{c:05X}'+('' if v==0 else f'.alt{v}') for c in letters)} {' '.join(n+(f'.alt{v}' if v else '') for n in LN)}];")
    fea += ["lookup TO1 { sub @V0 by @V1; } TO1;", "lookup TO2 { sub @V0 by @V2; } TO2;",
            "feature calt {", "  lookupflag IgnoreMarks;",
            "  sub @V1 @V0' lookup TO2;", "  sub @V2 @V0' lookup KEEP;" if False else "  ignore sub @V2 @V0';",
            "  sub @V0 @V0' lookup TO1;",
            "  sub @V1 [space nbspace] @V0' lookup TO2;", "  ignore sub @V2 [space nbspace] @V0';",
            "  sub @V0 [space nbspace] @V0' lookup TO1;", "} calt;"]
    for n, bb in marks.items():
        fea.append(f"markClass {n} <anchor {int(round((bb[0]+bb[2])/2))} 750> @TONE;")
    fea += ["feature mark {", "  lookupflag 0;"]
    for n, (adv, bb, mid) in bases.items():
        lift = max(0, bb[3]-705)
        x = mid if n == 'uni25CC' else mid+hand.SLANT*(500+lift)     # follow the slant upward
        fea.append(f"  pos base {n} <anchor {int(round(x))} {int(round(750+lift+(26 if width > 70 else 8)))}> mark @TONE;")
    fea += ["} mark;"]+lm+[f"table GDEF {{ GlyphClassDef [{' '.join(list(bases)+list(tops))}], , [{' '.join(list(marks)+list(mt_)+list(mb_))}], ; }} GDEF;"]

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(order); fb.setupCharacterMap(cmap); fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(metrics); fb.setupHorizontalHeader(ascent=1100, descent=-300, lineGap=0)
    bold = style == 'Bold'; ps, nd = K.names(FAMILY, style, VERSION, True); fb.setupNameTable(nd)
    lift = max([bb[3] for _, bb, _ in bases.values()])-715
    top = int(max(ymax, max(m[3] for m in marks.values())+lift+30))+20
    fb.setupOS2(sTypoAscender=1100, sTypoDescender=-300, sTypoLineGap=0, usWinAscent=max(1100, top), usWinDescent=max(300, int(-ymin)+10),
        usWeightClass=weight, fsType=0, fsSelection=(0x20 if bold else 0x40) | 0x80, version=4, sxHeight=680, sCapHeight=680, achVendID="NONE")
    fb.setupPost(); fb.font['head'].macStyle = 1 if bold else 0; fb.font['head'].fontRevision = float(VERSION)
    fea += K.kern_fea(K.kern(fb.font, groups, 70, hand.SLANT, 80, 5), groups)
    K.add_features(fb.font, ps, '\n'.join(fea)); K.finish(fb.font, ps, VERSION, (1260, 300))

build('Regular', 54, 400); build('Bold', 82, 700)
