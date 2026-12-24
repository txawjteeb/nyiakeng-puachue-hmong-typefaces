import math, os, numpy as np, future as F
from shapely.geometry import MultiPolygon
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.ttLib import TTFont, newTable
import gfkit as K, latin as LT
FAMILY='Nyiakeng Puachue Hmong Future'; VERSION='1.000'; SIDE=44; ANG=12

def segs(P):
    """Closed polygon -> true curves. Edges are labelled by the circle they lie on, so arcs and straights separate cleanly."""
    P=np.array(P); P=P[:-1] if np.allclose(P[0],P[-1]) else P; P=P[np.linalg.norm(P-np.roll(P,1,axis=0),axis=1)>.02]
    while True:                                                   # drop points in the middle of straight runs
        A,B=P-np.roll(P,1,axis=0),np.roll(P,-1,axis=0)-P; cr=A[:,0]*B[:,1]-A[:,1]*B[:,0]; ok=np.abs(cr)/(np.linalg.norm(A,axis=1)*np.linalg.norm(B,axis=1))>1e-4
        if ok.all(): break
        P=P[ok]
    n=len(P); E=np.roll(P,-1,axis=0)-P; L=np.linalg.norm(E,axis=1); D=E/L[:,None]
    turn=np.array([math.atan2(D[i-1][0]*D[i][1]-D[i-1][1]*D[i][0], float(D[i-1]@D[i])) for i in range(n)])
    small=np.abs(turn)<math.radians(10)
    # an edge belongs to an arc when it bends gently into a neighbour of equal length
    def mate(i,j,v): return small[v] and abs(L[i]-L[j])<.06*max(L[i],L[j])
    arc=np.array([mate(i,(i+1)%n,(i+1)%n) or mate(i,i-1,i) for i in range(n)])
    same=lambda i,j,v: small[v] and max(L[i],L[j])<32 and max(L[i],L[j])<1.7*min(L[i],L[j]) and abs(turn[v])>math.radians(.8)
    brk=[i for i in range(n) if not same((i-1)%n,i,i) or (same((i-2)%n,(i-1)%n,(i-1)%n) and turn[i]*turn[i-1]<0)]
    if len(brk)<2: brk=sorted({0,n//4,n//2,3*n//4})
    # partial end edges of an arc cut by another shape: absorb them
    out=[]
    for a,b in zip(brk,brk[1:]+[brk[0]+n]):
        idx=[j%n for j in range(a,b+1)]
        if len(idx)==2: out.append(('l',P[idx[-1]])); continue
        step=turn[idx[1]]; T=step*(len(idx)-1); h=step/2            # each chord spans one step of the circle
        def rot(v,t): c,q=math.cos(t),math.sin(t); return np.array([v[0]*c-v[1]*q,v[0]*q+v[1]*c])
        dirs=[rot(D[idx[0]],-h)]+[rot(D[idx[j]],-h) for j in range(1,len(idx)-1)]+[rot(D[idx[-2]],h)]
        k=max(1,math.ceil(abs(T)/math.radians(24)-.05)); cuts=[round(q*(len(idx)-1)/k) for q in range(k+1)]
        ctrl=[]
        for q in range(k):
            A_,B_=P[idx[cuts[q]]],P[idx[cuts[q+1]]]; u,v=dirs[cuts[q]],dirs[cuts[q+1]]; den=u[0]*v[1]-u[1]*v[0]
            w=B_-A_; ctrl.append((A_+B_)/2 if abs(den)<.01 else A_+u*((w[0]*v[1]-w[1]*v[0])/den))
        out.append(('q',ctrl,P[idx[-1]]))
    return P[brk[0]],out

def glyph(body,dx):
    tp=TTGlyphPen(None)
    if body is None: return tp.glyph()
    R=lambda p:(int(round((p[0]+dx)*2)),int(round(p[1]*2)))
    for g in (body.geoms if isinstance(body,MultiPolygon) else [body]):
        for ring,hole in [(g.exterior,False)]+[(i,True) for i in g.interiors]:
            c=list(ring.coords); cw=not ring.is_ccw
            if cw==hole: c=c[::-1]
            st,ss=segs(c); tp.moveTo(R(st))
            for s in ss[:-1] if ss[-1][0]=='l' else ss: tp.lineTo(R(s[1])) if s[0]=='l' else tp.qCurveTo(*[R(q) for q in s[1]],R(s[2]))
            tp.closePath()
    return tp.glyph()

def build(style):
    it=style=='Italic'; sk=math.tan(math.radians(ANG)) if it else 0
    order=[];gl={};mt={};cm={};bases={};marks={};bb={}
    def add(name,body,adv,cp=None,dx=0):
        order.append(name); gl[name]=glyph(body,dx); b=body.bounds if body is not None else (0,0,0,0); mt[name]=(int(adv*2),int(round((b[0]+dx)*2)))
        if cp is not None: cm[cp]=name
        bb[name]=(b[0]+dx,b[1],b[2]+dx,b[3])
    F.SK=sk; add('.notdef',F.shape('o38 662>430 662>430 38>38 38',w=50),560)
    for nm,cp in (('space',0x20),('nbspace',0xA0),('uni200B',0x200B),('uni200C',0x200C),('uni200D',0x200D)): add(nm,None,290 if cp in (0x20,0xA0) else 0,cp)
    for cp in sorted(list(F.F)+list(F.SG)+[0x1E14F,0x25CC])+sorted(F.PN):
        F.SK=0; b0=F.body(cp); x0,_,x1,_=b0.bounds; F.SK=sk; b=F.body(cp)          # space by the upright shape
        if cp in (0x1E14F,0x25CC) and it:
            from shapely import affinity as A; b=A.affine_transform(b0,[1,sk,0,1,-sk*350,0])
        nm=f'u{cp:05X}' if cp>0xFFFF else f'uni{cp:04X}'
        if 0x30<=cp<=0x39: adv=660; dx=(adv-x0-x1)/2
        else: adv=int(round(x1-x0+2*SIDE)); dx=SIDE-x0
        add(nm,b,adv,cp,dx)
        if cp>0x1E000 or cp==0x25CC: bases[nm]=dx+(x0+x1)/2
    for cp in sorted(F.MK): nm=f'u{cp:05X}'; F.SK=sk; add(nm,F.body(cp),0,cp); marks[nm]=-300*F.XS
    tops,bots,mt_,mb_={},{},{},{}; groups={}
    for ch in K.chars():
        x0,x1=K.upright_bounds(ch); nm=K.gname(ord(ch)); dx=42-x0; add(nm,K.fbody(ch,sk),int(round(x1-x0+84)),ord(ch),dx)
        if ch in LT.G and K.isl(ch): (tx,ty),(bx,by)=K.anchors('futureit' if it else 'future',ch); tops[nm]=(int(round((tx+dx)*2)),int(ty*2)); bots[nm]=(int(round((bx+dx)*2)),int(by*2))
        if ch in K.AZ: groups[nm]=[nm]
    for m in K.TOP+K.LOW: nm=K.gname(m); add(nm,K.fmark(m,sk),0,m,-280); (mt_ if m in K.TOP else mb_)[nm]=(-560,int((K.YT if m in K.TOP else K.YB)*2))
    F.SK=sk
    for q in (0x2E,0x2C,0x2019,0x201D): groups[f'uni{q:04X}']=[f'uni{q:04X}']
    m,hi_,lo_=K.circle(gl,'uni25CC',sk,2000); tops['uni25CC']=(int(m+sk*(hi_-700)),int(hi_+60)); bots['uni25CC']=(int(m-sk*700),int(lo_-20))
    lf,lc,lm=K.latin_fea(tops,bots,mt_,mb_,[('i','dotlessi'),('j','uni0237')])
    top=max(bb[n][3] for n in marks); lifts={n:max(0,bb[n][3]-705) for n in bases}
    fea=["languagesystem DFLT dflt;","languagesystem hmnp dflt;","languagesystem latn dflt;"]+lf+lc+[f"markClass {n} <anchor {int(round((x+sk*400)*2))} 1500> @T;" for n,x in marks.items()]+["feature mark {"]
    fea+=[f"  pos base {n} <anchor {int(round((x+sk*(400+lifts[n]))*2))} {int(round((758+lifts[n])*2))}> mark @T;" for n,x in bases.items()]+["} mark;"]+lm+[f"table GDEF {{ GlyphClassDef [{' '.join(list(bases)+list(tops))}], , [{' '.join(list(marks)+list(mt_)+list(mb_))}], ; }} GDEF;"]
    fb=FontBuilder(2000,isTTF=True); fb.setupGlyphOrder(order); fb.setupCharacterMap(cm); fb.setupGlyf(gl); fb.setupHorizontalMetrics(mt)
    cs=dict(caretSlopeRise=1000,caretSlopeRun=int(sk*1000)) if it else {}
    fb.setupHorizontalHeader(ascent=2200,descent=-600,lineGap=0,**cs); ps,nd=K.names(FAMILY,style,VERSION); fb.setupNameTable(nd)
    win=int(top+8+max(lifts.values()))+15
    fb.setupOS2(sTypoAscender=2200,sTypoDescender=-600,sTypoLineGap=0,usWinAscent=max(2200,win*2),usWinDescent=600,usWeightClass=400,fsType=0,fsSelection=(0x01 if it else 0x40)|0x80,version=4,sxHeight=1400,sCapHeight=1400,achVendID='NONE')
    fb.setupPost(italicAngle=-ANG if it else 0); fb.font['head'].macStyle=2 if it else 0; fb.font['head'].fontRevision=1.0
    fea+=K.kern_fea(K.kern(fb.font,groups,84,sk,90,10),groups)
    K.add_features(fb.font, ps, '\n'.join(fea)); K.link_italic(fb.font,it); K.finish(fb.font,ps,VERSION)
build('Regular'); build('Italic')
