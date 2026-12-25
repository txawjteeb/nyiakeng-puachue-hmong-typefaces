"""Shared last step for every Nyiakeng Puachue Hmong family: English/Latin letters, kerning, and Google Fonts housekeeping."""
import os, sys, numpy as np, unicodedata as U
import styles as S, latin as L, pixel as P, real as R, hand, future as F
from fontTools import agl
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables import ttProgram
OUT=os.environ.get('NPH_OUT','final'); REPO=os.environ.get('NPH_REPO','https://github.com/txawjteeb/nyiakeng-puachue-hmong-typefaces')
AZ=L.CAPS+L.CAPS.lower(); TOP=[0x300,0x301,0x302,0x303,0x304,0x306,0x307,0x308,0x30A,0x30B,0x30C]; LOW=[0x326,0x327,0x328]
have=set('0123456789 !"\'(),-./:;?–—‘’“”…\u00a0')
def gname(cp): n=agl.UV2AGL.get(cp); return n if n and cp<0x2200 else f'uni{cp:04X}'
def chars(): return [c for c in L.H if c not in have]+list(L.SPACING)+[chr(c) for c in L.ACCENTED]
isl=lambda c:U.category(c)[0]=='L'
YT,YB=560,0
def cx_h(c):
    x0,x1=S.ext(L.H[c]); up=c in S.UP or c=='l'
    cx={'ı':85,'ȷ':140,'a':195,'d':200,'u':190,'L':110,'l':90,'g':190,'n':195,'h':195}.get(c,(x0+x1)/2); return cx+(18 if up else 6),215 if up or c in'bdfhktþđħłß' else 0,(x0+x1)/2
def cx_g(c):
    x0,x1=S.gext(L.G[c]); up=c in S.UP or c=='l'; cx={'ı':38,'ȷ':130,'L':140,'l':60}.get(c,(x0+x1)/2); return cx,200 if up or c in'bdfhktþđħłß' else 0,(x0+x1)/2
def anchors(style,c):
    """(top x,y),(bottom x,y) of a base letter, in drawing units, for marks whose own anchors sit at (0,YT) and (0,YB)."""
    if style in('hand','handbold','pen'): cx,dy,cb=cx_h(c); sl=S.SL[style]; return (cx+sl*dy,YT+dy),(cb,YB)
    cx,dy,cb=cx_g(c); sl=S.SL[style]; return (cx*F.XS+sl*dy,YT+dy),(cb*F.XS,YB)
def pxanch(style,c):
    w16=style=='px16'; px=50 if w16 else 100; s=S.cells_of(c,w16); xs=[x for x,_ in s]; m=min(xs)+(max(xs)-min(xs)+1)//2; return (m*px,(max(y for _,y in s)+2)*px),(m*px,0)
def pxmark(style,m):
    w16=style=='px16'; px=50 if w16 else 100; k=P.cells(S.M16[m],2,2) if w16 else P.cells(L.BM[m],1,1); xs=[x for x,_ in k]; c=min(xs)+(max(xs)-min(xs)+1)//2; return k,(c*px,min(y for _,y in k)*px if m in TOP else 0)
def upright_bounds(c): F.SK=0; a,_,b,_=fbody(c).bounds; return a,b
def fbody(c,sk=0):
    F.SK=sk; from shapely.ops import unary_union; from shapely.geometry import Polygon, box
    try:
        if c=='•': return Polygon([(p[0]+sk*(p[1]-350),p[1]) for p in np.array(box(20,240,230,450).buffer(-40).buffer(40,quad_segs=12).exterior.coords)])
        if c in L.SPACING: return F.shape(S.gshift(L.GM[L.SPACING[c]],150,0),w=62,r=60)
        if c in L.G: return F.shape(L.G[c],w={'®':56,'©':60,'™':52,'ª':52,'º':52,'°':54,'%':66,'§':70,'*':62,'@':66}.get(c,78),r={'©':200,'®':200}.get(c,88))
        t=S.compose_g(c).split(';'); n=len(L.G[L.parts(ord(c))[0]].split(';')); return unary_union([F.shape(';'.join(t[:n])),F.shape(';'.join(t[n:]),w=62,r=60)])
    finally: F.SK=0
def fmark(m,sk=0):
    F.SK=sk
    try: return F.shape(L.GM[m],w=62,r=60)
    finally: F.SK=0
# ------------------------------------------------------------------ feature code
def latin_fea(tops,bots,mtop,mbot,dotless):
    f=[f"markClass {n} <anchor {x} {y}> @LTOP;" for n,(x,y) in mtop.items()]+[f"markClass {n} <anchor {x} {y}> @LLOW;" for n,(x,y) in mbot.items()]
    ccmp=["lookup SPLIT { sub iogonek by dotlessi uni0328; } SPLIT;","lookup NODOT { "+' '.join(f"sub {a} by {b};" for a,b in dotless)+" } NODOT;","feature ccmp {","  lookupflag 0;","  sub iogonek' lookup SPLIT @LTOP;"]
    ccmp+=[f"  sub {a}' lookup NODOT @LTOP;\n  sub {a}' lookup NODOT @LLOW @LTOP;" for a,b in dotless]+["} ccmp;"]
    m=["feature mark {"]+[f"  pos base {n} <anchor {tops[n][0]} {tops[n][1]}> mark @LTOP <anchor {bots[n][0]} {bots[n][1]}> mark @LLOW;" for n in tops]+["} mark;"]
    return f,ccmp,m
def rows(font,n,h=20):
    """Left and right edge of a glyph in bands of height h (outline sampled)."""
    from fontTools.pens.recordingPen import DecomposingRecordingPen; gs=font.getGlyphSet(); import fontlib
    g=fontlib.poly(gs,n); return g
def kern(font,groups,target,slant,cap,step,k=.62):
    """Optical kerning: close pairs whose nearest edges are further apart than a normal pair."""
    import shapely, fontlib; u=font['head'].unitsPerEm/1000; gs=font.getGlyphSet(); E={}; N=60; ys=np.arange(-220,960,20)*u
    for nm in groups:
        g=fontlib.poly(gs,nm); L_=np.full(len(ys),np.inf); R_=np.full(len(ys),-np.inf); x0,_,x1,_=g.bounds
        for i,y in enumerate(ys):
            q=g.intersection(shapely.LineString([(x0-10,y+3),(x1+10,y+3)]))
            if not q.is_empty: a,_,b,_=q.bounds; L_[i]=a-slant*y; R_[i]=b-slant*y
        w=4; l=np.array([L_[max(0,i-w):i+w+1].min() for i in range(len(ys))]); r=np.array([R_[max(0,i-w):i+w+1].max() for i in range(len(ys))]); E[nm]=(l,r,gs[nm].width)
    out={}
    for a in groups:
        for b in groups:
            gap=np.min(E[a][2]-E[a][1]+E[b][0]); v=(gap-target*u)*k
            v=min(v,cap*u) if np.isfinite(v) else cap*u*.6
            v=int(round(v/step))*step
            if v>=max(step,12*u): out[a,b]=-int(v)
    return out
def kern_fea(pairs,groups):
    ls=[a for a in groups if any((a,b) in pairs for b in groups)]; rs=[b for b in groups if any((a,b) in pairs for a in groups)]
    f=["feature kern {","  lookupflag 0;"]
    for a in ls:
        for b in rs:
            if (a,b) in pairs: f.append(f"  pos [{' '.join(groups[a])}] [{' '.join(groups[b])}] {pairs[a,b]};")
    return f+["} kern;"]
# ------------------------------------------------------------------ housekeeping
LIC='This Font Software is licensed under the SIL Open Font License, Version 1.1. This license is available with a FAQ at: https://openfontlicense.org'
DESIGNER='Nyiakeng Puachue Mhong Committee'     # the group's own spelling
NOTO='Copyright 2022 The Noto Project Authors (https://github.com/notofonts/nyiakeng-puachue-hmong)'
def names(family,style,version,traced=False):
    ps=f"{family.replace(' ','')}-{style}"; c=f'Copyright 2026 The {family} Project Authors ({REPO})'+(', '+NOTO if traced else '')
    fam={} if len(family)<=31 else dict(typographicFamily=family,typographicSubfamily=style)     # long names: short fallback for old Windows programs
    return ps,dict(familyName=family if not fam else 'NP Hmong '+family.split()[-1],styleName=style,**fam,uniqueFontIdentifier=f'{version};{ps}',fullName=f'{family} {style}',psName=ps,version=f'Version {version}',copyright=c,designer=DESIGNER,licenseDescription=LIC,licenseInfoURL='https://openfontlicense.org')
def circle(font_gl,n,sl,upm):
    """Latin accent anchors for the dotted circle: centred, just above and just below."""
    g=font_gl[n]; xs=[p[0] for p in g.coordinates]; ys=[p[1] for p in g.coordinates]; m=(min(xs)+max(xs))//2; return m,max(ys),min(ys)
def add_features(font,ps,text):
    from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
    os.makedirs(OUT,exist_ok=True); open(f'{OUT}/{ps}.fea','w').write(text); addOpenTypeFeaturesFromString(font,text)
def link_italic(font,it):
    from fontTools.otlLib.builder import buildStatTable
    buildStatTable(font,[dict(tag='wght',name='Weight',values=[dict(value=400,name='Regular',flags=2,linkedValue=700)]),dict(tag='ital',name='Italic',values=[dict(value=1,name='Italic') if it else dict(value=0,name='Roman',flags=2,linkedValue=1)])],macNames=False)
def finish(font,ps,version='1.000',win=None):
    prep=newTable('prep'); prep.program=ttProgram.Program(); prep.program.fromAssembly(['PUSHW[]','511','SCANCTRL[]','PUSHB[]','4','SCANTYPE[]']); font['prep']=prep; font['maxp'].maxStackElements=max(font['maxp'].maxStackElements,2)
    gp=newTable('gasp'); gp.gaspRange={0xFFFF:0xF}; gp.version=1; font['gasp']=gp
    me=newTable('meta'); me.data={'dlng':'Hmnp','slng':'Hmnp, Latn'}; font['meta']=me
    o=font['OS/2']; o.recalcUnicodeRanges(font); o.recalcCodePageRanges(font); font['head'].fontRevision=float(version); font['head'].flags|=8
    gs=font['glyf']; cm=font.getBestCmap(); o.sxHeight=gs[cm[ord('x')]].yMax; o.sCapHeight=gs[cm[ord('H')]].yMax
    top=max(getattr(gs[g],'yMax',0) for g in gs.keys()); low=min(getattr(gs[g],'yMin',0) for g in gs.keys()); o.usWinAscent=max(o.usWinAscent,top); o.usWinDescent=max(o.usWinDescent,-low)
    if win: assert win[0]>=o.usWinAscent and win[1]>=o.usWinDescent; o.usWinAscent,o.usWinDescent=win
    os.makedirs(OUT,exist_ok=True); font.save(f'{OUT}/{ps}.ttf'); w=TTFont(f'{OUT}/{ps}.ttf'); w.flavor='woff2'; w.save(f'{OUT}/{ps}.woff2')
    print(ps,len(font.getGlyphOrder()),'glyphs',os.path.getsize(f'{OUT}/{ps}.ttf')//1024,'KB ttf',os.path.getsize(f'{OUT}/{ps}.woff2')//1024,'KB woff2, tallest',top,'lowest',low)
