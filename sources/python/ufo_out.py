"""Write an editable UFO source next to every built font."""
import os, sys, glob, shutil, ufoLib2
from fontTools.ttLib import TTFont
def convert(ttf, fea, out):
    t = TTFont(ttf); u = ufoLib2.Font(); gs = t.getGlyphSet(); rev = {}
    for c, n in t.getBestCmap().items(): rev.setdefault(n, []).append(c)
    for n in t.getGlyphOrder():
        g = u.newGlyph(n); g.width = gs[n].width; g.unicodes = sorted(rev.get(n, [])); gs[n].draw(g.getPen())
        if len(g.unicodes) and g.unicodes[0] in (0x1E130,): pass
    i = u.info; nm = t['name'].getDebugName; o = t['OS/2']; h = t['hhea']; italic = t['post'].italicAngle
    i.familyName = nm(16) or nm(1); i.styleName = nm(17) or nm(2); i.styleMapFamilyName = nm(1); i.styleMapStyleName = nm(2).lower(); i.postscriptFontName = nm(6); i.postscriptFullName = nm(4)
    i.unitsPerEm = t['head'].unitsPerEm; i.versionMajor, i.versionMinor = (int(v) for v in f"{t['head'].fontRevision:.3f}".split('.')); i.copyright = nm(0); i.openTypeNameDesigner = nm(9); i.openTypeNameLicense = nm(13); i.openTypeNameLicenseURL = nm(14); i.italicAngle = italic
    i.ascender = o.sTypoAscender; i.descender = o.sTypoDescender; i.xHeight = o.sxHeight; i.capHeight = o.sCapHeight
    i.openTypeOS2TypoAscender, i.openTypeOS2TypoDescender, i.openTypeOS2TypoLineGap = o.sTypoAscender, o.sTypoDescender, o.sTypoLineGap; i.openTypeOS2WinAscent, i.openTypeOS2WinDescent = o.usWinAscent, o.usWinDescent
    i.openTypeHheaAscender, i.openTypeHheaDescender, i.openTypeHheaLineGap = h.ascent, h.descent, h.lineGap; i.openTypeOS2WeightClass = o.usWeightClass; i.openTypeOS2Type = []; i.openTypeOS2Selection = [7]
    i.openTypeGaspRangeRecords = [dict(rangeMaxPPEM=65535, rangeGaspBehavior=[0, 1, 2, 3])]
    u.features.text = open(fea).read(); u.lib['public.glyphOrder'] = t.getGlyphOrder(); shutil.rmtree(out, ignore_errors=True); u.save(out, overwrite=True)
if __name__ == '__main__':
    src, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True)
    for f in sorted(glob.glob(f'{src}/*.ttf')): b = os.path.basename(f)[:-4]; convert(f, f'{src}/{b}.fea', f'{dst}/{b}.ufo'); print('UFO', b)
