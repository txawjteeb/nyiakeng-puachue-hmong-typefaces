"""One interface over all NPH pens: glyph(style, char) -> contours, left, right (font units, 1000 per em)."""
import re, math, functools, numpy as np
from shapely.geometry import box, MultiPolygon, Polygon
from shapely.ops import unary_union
import latin as L, strokes, hand, real as R, future as F, pixel as P
SLH=hand.SLANT; SLB=R.SL; SK=math.tan(math.radians(12))
def shift(p,dx,dy):
    pre=''
    if p.startswith('w'): pre,p=p.split(':',1); pre+=':'
    n=iter(range(10**6)); return pre+re.sub(r'-?\d+(?:\.\d+)?',lambda m:f"{float(m.group())+(dx if next(n)%2==0 else dy):.1f}",p)
def gshift(s,dx,dy): return ';'.join(re.match(r'[o=#]*',t).group()+'>'.join(('*' if q.startswith('*') else '')+' '.join(f'{v:g}' for v in (float(q.lstrip('*').split()[0])+dx,float(q.lstrip('*').split()[1])+dy)) for q in t.lstrip('o=#').split('>')) for t in s.split(';'))
def ext(paths): 
    v=[np.vstack([hand.parse(p.split(':',1)[1] if p.startswith('w') else p)[0]]) for p in paths]; a=np.vstack(v); return a[:,0].min(),a[:,0].max()
UP=set(L.CAPS+'ÆŒØÐĐÞĦŁẞ')
ALT_H={'d':430,'l':185,'t':250,'L':255}; ALT_G={'d':540,'l':150,'t':275,'L':190}
def compose_h(c):
    b,m=L.parts(ord(c)); base=L.H[b]; x0,x1=ext(base); up=b in UP or b=='l'
    cx={'ı':85,'ȷ':140,'a':195,'d':200,'u':190,'L':110,'l':90,'g':190,'n':195,'h':195}.get(b,(x0+x1)/2)
    if m=='alt': return base+[shift(p,ALT_H[b],-25 if b=='t' else 0) for p in L.HM[m]]
    if m==0x328: cx={'a':335,'e':240,'u':335,'i':85,'A':385,'E':330,'I':140,'U':260}[b]
    if m in(0x326,0x327,0x328): return base+[shift(p,cx,0) for p in L.HM[m]]
    return base+[shift(p,cx+(18 if up else 6),(215 if up else 0)) for p in L.HM[m]]
def gext(s): v=[float(q.lstrip('o=#*').split()[0]) for t in s.split(';') for q in t.split('>')]; return min(v),max(v)
def compose_g(c):
    b,m=L.parts(ord(c)); s=L.G[b]; x0,x1=gext(s); up=b in UP or b=='l'; cx={'ı':38,'ȷ':130,'L':140,'l':60}.get(b,(x0+x1)/2)
    if m=='alt': return s+';'+gshift(L.GM[m],ALT_G[b],45 if b=='t' else 0)
    if m==0x328: cx={'a':400,'e':300,'u':330,'i':38,'A':450,'E':400,'I':38,'U':300}[b]
    if m in(0x326,0x327,0x328): return s+';'+gshift(L.GM[m],cx,0)
    return s+';'+gshift(L.GM[m],cx,200 if up else 0)
B16={'K':"0 12>0 0;=0 6>3 6>9 12;=3 6>9 0",'R':"0 0>0 12>10 12>10 5>0 5;=5 5>10 0",'Q':"0 6>0 12>10 12>10 0>0 0>0 6;=6 4>11 -1",'X':"=0 12>0 11>10 1>10 0;=10 12>10 11>0 1>0 0",'k':"0 12>0 0;=0 4>3 4>7 8;=3 4>7 0",'x':"=0 8>8 0;=8 8>0 0",'Z':"=0 12>10 12>10 11>0 1>0 0>10 0",'z':"=0 8>8 8>0 0>8 0",
'ð':"=2 0>6 0>8 2>8 5>6 7>2 7>0 5>0 2>2 0;=8 5>8 9>5 12>2 12;5 10>11 10",'*':"=4 12>4 6;=0 11>8 7;=8 11>0 7",'@':"=12 3>12 10>10 12>2 12>0 10>0 2>2 0>11 0;=12 3>5 3>4 4>4 7>5 8>8 8>8 3",'¥':"=0 12>0 10>5 6>10 10>10 12;5 6>5 0;1 4>9 4;1 1>9 1",
'™':"1:0 13>4 13;2 13>2 7;6 7>6 13;=6 13>9 10>12 13;12 13>12 7",'®':"0 6>0 14>15 14>15 -1>0 -1>0 6",'©':"0 6>0 14>15 14>15 -1>0 -1>0 6;=11 10>7 10>5 8>5 5>7 3>11 3",'º':"=2 6>3 6>5 8>5 10>3 12>2 12>0 10>0 8>2 6",'ª':"=1 12>4 12>5 11>5 6>1 6>0 7>0 8>1 9>5 9",'°':"=1 8>3 8>4 9>4 11>3 12>1 12>0 11>0 9>1 8",
'‹':"=4 8>0 4>4 0",'›':"=0 8>4 4>0 0",'«':"=4 8>0 4>4 0;=10 8>6 4>10 0",'»':"=0 8>4 4>0 0;=6 8>10 4>6 0",'<':"=8 11>1 6>8 1",'>':"=0 11>7 6>0 1",'„':"=1 0>1 -1>0 -2;=6 0>6 -1>5 -2",'§':"9 13>0 13>0 8>9 8>9 3;0 8>0 3>9 3>9 -2>0 -2",'×':"=0 9>6 3;=6 9>0 3",'^':"=0 8>4 12>8 8"}
R16="1:6 3>6 10;=6 10>9 10>10 9>10 8>9 7>6 7;=8 7>11 3"
                                 # hand corrections for the 16-pixel grid
def spec16(c):
    if c in B16: return B16[c]
    if c=='•': return '0 5>3 5;0 7>3 7;0 8>3 8'
    out=[]
    for t in L.G[c].split(';'):
        if t.startswith('#'): x,y=map(float,t[1:].split()); X,Y=round((x-38)/44),round((y-38)/52); out.append(f'{X} {Y}>{X} {Y}'); continue
        out.append(P.snap(t))
    return ';'.join(out)
M16={0x300:"=0 13>2 11",0x301:"=0 11>2 13",0x302:"=0 11>2 13>4 11",0x303:"=0 11>1 12>2 12>4 11>5 11>6 12",0x304:"0 11>4 11",0x306:"=0 13>0 12>1 11>3 11>4 12>4 13",0x307:"0 11>0 11",0x308:"0 11>0 11;4 11>4 11",0x30A:"=1 11>2 11>3 12>3 13>2 14>1 14>0 13>0 12>1 11",0x30B:"=0 11>1 13;=3 11>4 13",0x30C:"=0 13>2 11>4 13",
0x326:"=1 -3>1 -4>0 -5",0x327:"=2 -1>2 -2>3 -3>3 -4>1 -5>0 -5",0x328:"=2 -1>1 -2>0 -3>0 -4>1 -5>3 -5",'alt':"=1 12>1 11>0 9",'turn':"=0 11>0 12>1 13"}
def compose_px(c,w16):
    b,m=L.parts(ord(c)); cells=(lambda t:P.cells(t,2,2)) if w16 else (lambda t:P.cells(t,1,1))
    s=cells(spec16(b) if w16 else L.B[b]); k=cells((M16 if w16 else L.BM)[m]); xs=[x for x,_ in s]; mx=[x for x,_ in k]; w=max(xs)-min(xs)+1; mw=max(mx)-min(mx)+1; up=b in UP or b=='l'; x=min(xs)+(w-mw)//2
    if b=='L' or b=='l': x=min(xs)+(0 if w16 else 0)
    if b=='ȷ': x=max(xs)-mw//2-(1 if w16 else 0)+(1 if mw%2==0 else 0)
    if m=='alt': x={'d':max(xs)+2,'t':max(xs)+(1 if w16 else 0),'l':max(xs)-(1 if w16 else 0)+1,'L':max(xs)-(4 if w16 else 2)}[b]; y=2 if (b=='t' and w16) else 0
    elif m==0x328: x=max(xs)-mw+1; y=0
    elif m in(0x326,0x327): y=0
    else: y=max((4 if w16 else 3) if up else 0, max(q for _,q in s)+2-min(q for _,q in k))      # always one clear row
    return s|{(a-min(mx)+x,q+y) for a,q in k}
def cells_of(c,w16):
    o=ord(c)
    if o in P.E: return P.glyph16(o) if w16 else P.glyph8(o)
    if o in P.EM: return P.glyph16(o) if w16 else P.glyph8(o)
    if c in L.B:
        if not w16: return P.cells(L.B[c],1,1)
        z=spec16(c); s=P.cells(z[2:],1,1) if z.startswith('1:') else P.cells(z,2,2)
        return s|P.cells(R16[2:],1,1) if c=='®' else s
    if c in L.SPACING: return P.cells(M16[L.SPACING[c]],2,2) if w16 else P.cells(L.BM[L.SPACING[c]],1,1)
    if o in L.ACCENTED: return compose_px(c,w16)
    return P.glyph16(o) if w16 else P.glyph8(o)
def polys(g): return [np.array(r.coords) for q in (g.geoms if isinstance(g,MultiPolygon) else [g]) for r in [q.exterior]+list(q.interiors)]
def hand_paths(c):
    if c in L.H: return L.H[c]
    if c in L.SPACING: return [shift(p,130,0 if L.SPACING[c]!=0x327 else 0) for p in L.HM[L.SPACING[c]]]
    if ord(c) in L.ACCENTED: return compose_h(c)
SYM=set(L.H)-set('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzßæœøðþđħłıȷÆŒØÐĐÞĦŁẞ&$%£¥€@§')
@functools.lru_cache(None)
def glyph(style,c,ver=0):
    o=ord(c)
    if style in('hand','handbold'):
        w=54 if style=='hand' else 82; keep=L.HM[0x30B]
        if style=='handbold': L.HM[0x30B]=["M -14 665 L -108 560","M 152 667 L 58 560"]      # bold needs more air between the two strokes
        hp=hand_paths(c); L.HM[0x30B]=keep
        if hp:
            conts,(a,b)=hand.outline(hp,w,o*7+1+ver*1000003,loose=.85 if ver==0 else 1.1,small=c in SYM or c in L.SPACING); return conts,a,b
        src=strokes.G[o][1] if o in strokes.G else strokes.M.get(o) or strokes.P[o]; mk=o in strokes.M; dg=0x30<=o<=0x39
        conts,(a,b)=hand.outline(src,min(w*.96,64) if mk else w,o*7+1+ver*1000003 if o in strokes.G else o,loose=.8 if o not in strokes.G else 1.0,small=mk or 0x1E137<=o<0x1E13C or (o in strokes.P and not dg)); return conts,a,b
    if style=='pen':
        hp=hand_paths(c)
        if hp and o not in R.S: R.S[o]=hp; (R.SIGN.add(o) if c in SYM or c in L.SPACING else None)
        return R.outline(o,ver,loose=.85 if ver==0 else 1.05,step=6.0)
    if style in('future','futureit'):
        F.SK=0
        def bod():
            if c=='•': return Polygon([(p[0]+F.SK*(p[1]-350),p[1]) for p in np.array(box(20,240,230,450).buffer(-40).buffer(40,quad_segs=12).exterior.coords)])
            if c in L.SPACING: return F.shape(gshift(L.GM[L.SPACING[c]],150,0),w=62,r=60)
            if c in L.G: s=L.G[c]; return F.shape(s,w={'®':56,'©':60,'™':52,'ª':52,'º':52,'°':54,'%':66,'§':70,'*':62,'@':66}.get(c,78),r={'©':200,'®':200}.get(c,88))
            if o in L.ACCENTED:
                full=compose_g(c); n=len(L.G[L.parts(o)[0]].split(';')); t=full.split(';'); return unary_union([F.shape(';'.join(t[:n])),F.shape(';'.join(t[n:]),w=62,r=60)])
            return F.body(o)
        g=bod(); a,_,b,_=g.bounds
        if style=='futureit': F.SK=SK; g=bod(); F.SK=0
        return polys(g),a,b
    w16=style=='px16'; px=50 if w16 else 100; s=cells_of(c,w16); g=unary_union([box(x*px,y*px,(x+1)*px,(y+1)*px) for x,y in s]); return polys(g),min(x for x,_ in s)*px,(max(x for x,_ in s)+1)*px
GAP={'hand':70,'handbold':74,'pen':56,'future':84,'futureit':84,'px8':100,'px16':100}; SPC={'hand':250,'handbold':260,'pen':240,'future':290,'futureit':290,'px8':400,'px16':350}
SL={'hand':SLH,'handbold':SLH,'pen':SLB,'future':0,'futureit':SK,'px8':0,'px16':0}
def layout(style,text):
    out=[];x=0;prev=None;seen={}
    for c in text:
        if c==' ': x+=SPC[style]; continue
        n=seen.get(c,0); seen[c]=n+1; o,a,b=glyph(style,c,n%3 if style in('hand','handbold','pen') else 0)
        if 0x1E130<=ord(c)<=0x1E136:
            q=np.vstack(o); m=(q[:,0].min()+q[:,0].max())/2; X=prev-m+SL[style]*(530 if style!='futureit' else 400)
            if style.startswith('px'): u=100 if style=='px8' else 50; X=round(X/u)*u
            out.append((o,X)); continue
        out.append((o,x-a)); prev=x+(b-a)/2; x+=b-a+GAP[style]
    return out,x-GAP[style]
