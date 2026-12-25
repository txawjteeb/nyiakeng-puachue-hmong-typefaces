import os, sys, numpy as np, real as R, strokes, hand
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.ttLib import TTFont, newTable
import gfkit as K, latin as LT, styles as ST
FAM='Nyiakeng Puachue Hmong Pen'; NV=5; SIDE=29; U=2; L=sorted(strokes.G)
order,gl,mt,cm,base,mark=[],{},{},{},{},{}
def area(c): return np.sum(c[:,0]*np.roll(c[:,1],-1)-np.roll(c[:,0],-1)*c[:,1])/2
def add(n,conts,adv,cp=None,dx=0):
    tp=TTGlyphPen(None); order.append(n)
    if conts:
        big=area(max(conts,key=lambda c:abs(area(c))))
        for c in conts:
            c=c if big<0 else c[::-1]; tp.qCurveTo(*[(int(round((x+dx)*U)),int(round(y*U))) for x,y in c],None); tp.closePath()
        q=np.vstack(conts); bb=(q[:,0].min()+dx,q[:,1].min(),q[:,0].max()+dx,q[:,1].max())
    else: bb=(0,0,0,0)
    gl[n]=tp.glyph(); mt[n]=(int(round(adv*U)),int(round(bb[0]*U)))
    if cp is not None: cm[cp]=n
    return bb
box=lambda a,b,c,d:np.array([(a,b),(c,b),(c,d),(a,d)],float)
tp=TTGlyphPen(None)
for c in ([(60,0),(60,1320),(840,1320),(840,0)],[(140,80),(760,80),(760,1240),(140,1240)]):
    tp.moveTo(c[0]); [tp.lineTo(p) for p in c[1:]]; tp.closePath()
order.append('.notdef'); gl['.notdef']=tp.glyph(); mt['.notdef']=(900,60)
for n,cp in (('space',0x20),('nbspace',0xA0),('uni200B',0x200B),('uni200C',0x200C),('uni200D',0x200D)): add(n,[],250 if cp in (0x20,0xA0) else 0,cp)
top=0; low=0
for v in range(NV):
    for cp in L:
        o,a,b=R.outline(cp,v,loose=.9 if v==0 else 1.05,step=9.0); n=f'u{cp:05X}'+(f'.v{v}' if v else ''); r=np.random.RandomState(cp+v*977).uniform(-5,6)
        bb=add(n,o,b-a+2*SIDE+r,cp if v==0 else None,SIDE+r/2-a); low=min(low,bb[1]); base[n]=((SIDE+r/2)+(b-a)/2,bb[3])
for cp in sorted(strokes.P):
    if cp==0x25CC:
        o,(a,b)=hand.outline(strokes.P[cp],44,cp,loose=.3,small=True,slant=0); bb=add('uni25CC',o,b-a+90,cp,45-a); base['uni25CC']=(45+(b-a)/2-R.SL*200,bb[3]); continue
    o,a,b=R.outline(cp,0,loose=.8,step=9.0); d=0x30<=cp<=0x39
    bb=add(f'uni{cp:04X}',o,480 if d else b-a+84,cp,(480-a-b)/2 if d else 42-a); low=min(low,bb[1])
for cp in sorted(strokes.M):
    o,a,b=R.outline(cp,0,loose=.8,step=9.0); q=np.vstack(o); mark[f'u{cp:05X}']=(add(f'u{cp:05X}',o,0,cp),(q[:,0].min()+q[:,0].max())/2)
tops,bots,mt_,mb_={},{},{},{}; groups={}; LN=[]
for ch in K.chars():
    ST.glyph('pen',ch); az=ch in K.AZ; g0=K.gname(ord(ch)); LN+=[g0] if az else []; groups.update({g0:[g0]+[f'{g0}.v{v}' for v in range(1,NV)]} if az else {})
    for v in range(NV if az else 1):
        o,a,b=R.outline(ord(ch),v,loose=.85 if v==0 else 1.05,step=9.0); n=g0+(f'.v{v}' if v else ''); bb=add(n,o,b-a+56,ord(ch) if v==0 else None,28-a); low=min(low,bb[1])
        if ch in LT.H and K.isl(ch): (tx,ty),(bx,by)=K.anchors('pen',ch); tops[n]=(int(round((tx+28-a)*U)),int(ty*U)); bots[n]=(int(round((bx+28-a)*U)),int(by*U))
for m in K.TOP+K.LOW:
    R.S[m]=LT.HM[m]; R.SIGN.add(m); o,a,b=R.outline(m,0,loose=.8,step=9.0); n=K.gname(m); add(n,o,0,m,-230); y=K.YT if m in K.TOP else K.YB; (mt_ if m in K.TOP else mb_)[n]=(int(round((R.SL*y-230)*U)),int(y*U))
tops={n:(int(round(x+R.SL*K.YT*U)),y) for n,(x,y) in tops.items()}
for q in (0x2E,0x2C,0x2019,0x201D): groups[f'uni{q:04X}']=[f'uni{q:04X}']
m,hi_,lo_=K.circle(gl,'uni25CC',R.SL,2000); tops['uni25CC']=(m,int(hi_+60)); bots['uni25CC']=(m,int(lo_-20))
lf,lc,lm=K.latin_fea(tops,bots,mt_,mb_,[('i','dotlessi'),('j','uni0237')])
S=lambda v:'@V%d'%v
fea=["languagesystem DFLT dflt;","languagesystem hmnp dflt;","languagesystem latn dflt;"]+lf+lc+[f"@V{v} = [{' '.join(f'u{c:05X}'+(f'.v{v}' if v else '') for c in L)} {' '.join(n+(f'.v{v}' if v else '') for n in LN)}];" for v in range(NV)]+[f"lookup TO{v} {{ sub @V0 by @V{v}; }} TO{v};" for v in range(1,NV)]
fea+=["feature calt {","  lookupflag IgnoreMarks;"]
for sp in (''," [space nbspace]"):
    fea.append(f"  ignore sub @V{NV-1}{sp} @V0';")
    for v in range(NV-2,-1,-1): fea.append(f"  sub @V{v}{sp} @V0' lookup TO{v+1};")
fea.append("} calt;")
for n,(bb,mid) in mark.items(): fea.append(f"markClass {n} <anchor {int(round(mid*U))} {750*U}> @T;")
fea+=["feature mark {","  lookupflag 0;"]; hi=0; mh=max(b[3] for b,_ in mark.values())
for n,(mid,t) in base.items():
    lift=max(6,t-700); fea.append(f"  pos base {n} <anchor {int(round((mid+R.SL*(530+lift*.9))*U))} {int(round((750+lift)*U))}> mark @T;"); hi=max(hi,mh+lift)
fea+=["} mark;"]+lm+[f"table GDEF {{ GlyphClassDef [{' '.join(list(base)+list(tops))}], , [{' '.join(list(mark)+list(mt_)+list(mb_))}], ; }} GDEF;"]
fb=FontBuilder(1000*U,isTTF=True); fb.setupGlyphOrder(order); fb.setupCharacterMap(cm); fb.setupGlyf(gl); fb.setupHorizontalMetrics(mt); fb.setupHorizontalHeader(ascent=1120*U,descent=-300*U,lineGap=0)
PS,nd=K.names(FAM,'Regular','1.200',True); fb.setupNameTable(nd)
fb.setupOS2(sTypoAscender=1120*U,sTypoDescender=-300*U,sTypoLineGap=0,usWinAscent=int(max(1120,hi+15))*U,usWinDescent=int(max(300,-low+10))*U,usWeightClass=400,fsType=0,fsSelection=0xC0,version=4,sxHeight=680*U,sCapHeight=680*U,achVendID='NONE'); fb.setupPost(); fb.font['head'].fontRevision=1.0
fea+=K.kern_fea(K.kern(fb.font,groups,56,R.SL,80,10),groups)
K.add_features(fb.font, PS, '\n'.join(fea)); K.finish(fb.font,PS,'1.200')
