"""Builds Brush (smooth ink) and DryBrush (bristle streaks), each Regular (9 degrees) and Italic (21 degrees)."""
import sys, math, numpy as np, strokes, hand, real as R, brush as B, gfkit as K, latin as LT
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
NV=3; SIDE=29; U=2; WID=118; L=sorted(strokes.G); WIN=(2680,760)
area=lambda c:np.sum(c[:,0]*np.roll(c[:,1],-1)-np.roll(c[:,0],-1)*c[:,1])/2
def build(fam,dry,deg,style):
    it=style=='Italic'; B.SL=SL=math.tan(math.radians(deg)); B.outline.cache_clear(); order,gl,mt,cm,base,mark=[],{},{},{},{},{}; ext=[0,0]
    out=lambda cp,v=0:B.outline(cp,v,WID,0 if cp==0x7C else dry,**(dict(step=24.0) if cp==0x7C else {}))      # the plain bar keeps long, simple curves
    def add(n,conts,adv,cp=None,dx=0):
        tp=TTGlyphPen(None); order.append(n); bb=(0,0,0,0)
        if conts:
            big=area(max(conts,key=lambda c:abs(area(c))))
            for c in conts:
                c=c if big<0 else c[::-1]; c=np.roll(c,-int(np.argmin(c[:,1])),0); z=[(int(round((x+dx)*U)),int(round(y*U))) for x,y in c]
                if n=='bar': tp.moveTo(z[0]); [tp.lineTo(p) for p in z[1:]]; tp.closePath()      # straight sides
                else: tp.qCurveTo(*z,None); tp.closePath()
            q=np.vstack(conts); bb=(q[:,0].min()+dx,q[:,1].min(),q[:,0].max()+dx,q[:,1].max()); ext[0]=min(ext[0],bb[1]); ext[1]=max(ext[1],bb[3])
        gl[n]=tp.glyph(); mt[n]=(int(round(adv*U)),int(round(bb[0]*U)))
        if cp is not None: cm[cp]=n
        return bb
    tp=TTGlyphPen(None)
    for c in ([(60,0),(60,1320),(840,1320),(840,0)],[(140,80),(760,80),(760,1240),(140,1240)]): tp.moveTo(c[0]); [tp.lineTo(p) for p in c[1:]]; tp.closePath()
    order.append('.notdef'); gl['.notdef']=tp.glyph(); mt['.notdef']=(900,60)
    for n,cp in (('space',0x20),('nbspace',0xA0),('uni200B',0x200B),('uni200C',0x200C),('uni200D',0x200D)): add(n,[],240 if cp in(0x20,0xA0) else 0,cp)
    vn=lambda n,v:n+(f'.v{v}' if v else '')
    for v in range(NV):
        for cp in L: o,a,b=out(cp,v); n=vn(f'u{cp:05X}',v); bb=add(n,o,b-a+2*SIDE,None if v else cp,SIDE-a); base[n]=(SIDE+(b-a)/2,bb[3])
    for cp in sorted(strokes.P):
        if cp==0x25CC: o,(a,b)=hand.outline(strokes.P[cp],44,cp,loose=.3,small=True,slant=0); bb=add('uni25CC',o,b-a+90,cp,45-a); base['uni25CC']=(45+(b-a)/2-SL*790,bb[3]); continue
        o,a,b=out(cp); d=0x30<=cp<=0x39; add(f'uni{cp:04X}',o,450 if d else b-a+84,cp,(450-a-b)/2 if d else 42-a)
    for cp in sorted(strokes.M): o,a,b=out(cp); q=np.vstack(o); mark[f'u{cp:05X}']=(add(f'u{cp:05X}',o,0,cp),(q[:,0].min()+q[:,0].max())/2)
    tops,bots,mt_,mb_={},{},{},{}; groups={}; LN=[]
    for ch in K.chars():
        az=ch in K.AZ; g0=K.gname(ord(ch))
        if az: LN.append(g0); groups[g0]=[vn(g0,v) for v in range(NV)]
        for v in range(NV if az else 1):
            o,a,b=out(ord(ch),v); n=vn(g0,v); add(n,o,b-a+2*SIDE,None if v else ord(ch),SIDE-a)
            if ch in LT.H and K.isl(ch): cx,dy,cb=K.cx_h(ch); tops[n]=(int(round((cx+SL*(K.YT+dy)+SIDE-a)*U)),int((K.YT+dy)*U)); bots[n]=(int(round((cb+SIDE-a)*U)),0)
    for m in K.TOP+K.LOW: R.S[m]=LT.HM[m]; R.SIGN.add(m); o,a,b=out(m); n=K.gname(m); add(n,o,0,m,-230); y=K.YT if m in K.TOP else K.YB; (mt_ if m in K.TOP else mb_)[n]=(int(round((SL*y-230)*U)),int(y*U))
    for q in (0x2E,0x2C,0x2019,0x201D): groups[f'uni{q:04X}']=[f'uni{q:04X}']
    m,hi_,lo_=K.circle(gl,'uni25CC',SL,2000); tops['uni25CC']=(m,int(hi_+60)); bots['uni25CC']=(m,int(lo_-20))
    lf,lc,lm=K.latin_fea(tops,bots,mt_,mb_,[('i','dotlessi'),('j','uni0237')])
    fea=["languagesystem DFLT dflt;","languagesystem hmnp dflt;","languagesystem latn dflt;"]+lf+lc+[f"@V{v} = [{' '.join(vn(f'u{c:05X}',v) for c in L)} {' '.join(vn(n,v) for n in LN)}];" for v in range(NV)]+[f"lookup TO{v} {{ sub @V0 by @V{v}; }} TO{v};" for v in range(1,NV)]
    fea+=["feature calt {","  lookupflag IgnoreMarks;"]
    for sp in (''," [space nbspace]"):
        fea.append(f"  ignore sub @V{NV-1}{sp} @V0';")
        for v in range(NV-2,-1,-1): fea.append(f"  sub @V{v}{sp} @V0' lookup TO{v+1};")
    fea.append("} calt;")
    for n,(bb,mid) in mark.items(): fea.append(f"markClass {n} <anchor {int(round(mid*U))} {750*U}> @T;")
    fea+=["feature mark {","  lookupflag 0;"]; hi=0; mh=max(b[3] for b,_ in mark.values())
    for n,(mid,t) in base.items(): lift=max(6,t-696); fea.append(f"  pos base {n} <anchor {int(round((mid+SL*(790+lift))*U))} {int(round((750+lift)*U))}> mark @T;"); hi=max(hi,mh+lift)
    fea+=["} mark;"]+lm+[f"table GDEF {{ GlyphClassDef [{' '.join(list(base)+list(tops))}], , [{' '.join(list(mark)+list(mt_)+list(mb_))}], ; }} GDEF;"]
    fb=FontBuilder(1000*U,isTTF=True); fb.setupGlyphOrder(order); fb.setupCharacterMap(cm); fb.setupGlyf(gl); fb.setupHorizontalMetrics(mt)
    fb.setupHorizontalHeader(ascent=1120*U,descent=-300*U,lineGap=0,**(dict(caretSlopeRise=1000,caretSlopeRun=int(round(SL*1000))) if it else {}))
    ps,nd=K.names(fam,style,'1.000',True); fb.setupNameTable(nd)
    fb.setupOS2(sTypoAscender=1120*U,sTypoDescender=-300*U,sTypoLineGap=0,usWinAscent=2240,usWinDescent=600,usWeightClass=400,fsType=0,fsSelection=(1 if it else 0x40)|0x80,version=4,sxHeight=880,sCapHeight=1310,achVendID='NONE')
    fb.setupPost(italicAngle=-float(deg) if it else 0); fb.font['head'].macStyle=2 if it else 0
    fea+=K.kern_fea(K.kern(fb.font,groups,2*SIDE,SL,80,10),groups); print(ps,'tallest mark',int(hi*U),'extent',[int(e*U) for e in ext])
    K.add_features(fb.font,ps,'\n'.join(fea)); K.link_italic(fb.font,it); K.finish(fb.font,ps,'1.000',WIN)
N='Nyiakeng Puachue Hmong '
for d in (sys.argv[1:] or '01'): 
    for deg,st in ((9,'Regular'),(21,'Italic')): build(N+('DryBrush' if d=='1' else 'Brush'),int(d),deg,st)
