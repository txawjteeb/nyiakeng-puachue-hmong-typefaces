"""Builds Sans, Rounded, Book, Block, Narrow, Outline, Shadow, Neon, Stitch, Chalk, Crayon, Wobble, Marker, Carved and Tracing:  python3 build_styles.py [Sans Rounded ...]"""
import os, sys, math, functools
from pen import *; import tracer as TR, gfkit as K, styles as ST, unicodedata as UD, copy
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.pens.cu2quPen import Cu2QuPen
U=2; N='Nyiakeng Puachue Hmong '; VERSION='1.000'
HMG=sorted(strokes.G); TONE=sorted(strokes.M); SMALL=set(range(0x1E137,0x1E13C))
PUNCT=[c for c in sorted(strokes.P) if c!=0x25CC]; CH=[ord(c) for c in K.chars()]; ASC=set('bdfhklþđħłß')
rot2=lambda p,c,a:np.c_[(p[:,0]-c[0])*math.cos(a)-(p[:,1]-c[1])*math.sin(a)+c[0],(p[:,0]-c[0])*math.sin(a)+(p[:,1]-c[1])*math.cos(a)+c[1]]
def bounds(m): c,x0,y0,a,b=crop(m); h=c.shape[0]-8; return a,b,Y1-(y0+4+h)/S_,Y1-(y0+4)/S_
def move(m,dx,dy): return cv2.warpAffine(m,np.float32([[1,0,dx*S_],[0,1,-dy*S_]]),(m.shape[1],m.shape[0]),flags=cv2.INTER_LINEAR)
# ------------------------------------------------------------------ grain for Chalk and Crayon (same recipe as the pictures)
def nz(s,seed,asp=1):
    r=np.random.default_rng(seed); h,w=GH*S_,GW*S_; n=r.standard_normal((int(h/s)+3,int(w/s)+3)).astype(np.float32); n=cv2.resize(n,(w,h),interpolation=cv2.INTER_CUBIC); n=n if asp==1 else cv2.GaussianBlur(n,(0,0),sigmaX=s*.45,sigmaY=s*.45*asp); return (n-n.mean())/n.std()
@functools.lru_cache(None)
def field(kind,v):
    if kind=='chalk': return nz(26,100+v)*.75+nz(58,200+v)*.55+nz(16,300+v)*.35
    return nz(26,400+v)*.8+nz(50,500+v)*.5+nz(24,600+v,4)*.9
def grain(m,kind,seed):
    F_=field(kind,seed%3); h,w=m.shape; a_,b_=(seed*337)%max(1,F_.shape[0]-h),(seed*811)%max(1,F_.shape[1]-w); f=F_[a_:a_+h,b_:b_+w]; L=m.astype(np.float32)
    if kind=='chalk': e=cv2.GaussianBlur(L,(0,0),30)/255; a=(f*.95+2.3*e-.22)*1.5
    else: e=cv2.GaussianBlur(L,(0,0),24)/255; a=(f*1.0+2.6*e-.42)*1.25
    return np.clip(cv2.GaussianBlur(np.clip(a,0,1)*L,(0,0),2.2),0,255).astype(np.uint8)
# ------------------------------------------------------------------ styles
def S(**k): return dict(dict(nv=1,post=None,sx=1.0,xs=None,cap=680,gap=78,sp=325,rough=False,w=400,traced=True,mode='clean',tol=.5),**k)
FONTS={'Sans':S(f=lambda o,v:mono(o,72,1.0,tr=24)),
'Rounded':S(f=lambda o,v:mono(o,94,1.06,True,30 if o>0x1E000 else 0,mw=.78,tr=6),gap=58,sp=315,sx=1.06),
'Book':S(f=lambda o,v:nibbed(o,'book'),gap=62,sp=315),'Block':S(f=lambda o,v:blk(o),gap=42,sp=305,cap=800,mode='grid',xs=(1.24,136),traced=False),
'Narrow':S(f=lambda o,v:narrow(o),gap=48,sp=245,cap=700,mode='grid',xs=(.66,70),traced=False),
'Outline':S(f=lambda o,v:obase(o),post=lambda m:hollow(m,21),logo=lambda m:hollow(m,14),gap=30,sp=315,sx=1.2),'Outline Fill':S(f=lambda o,v:obase(o),gap=30,sp=315,sx=1.2),
'Shadow':S(mlift=48,f=lambda o,v:blk(o),post=lambda m:np.maximum(shade(m,78,13),hollow(m,15)),logo=lambda m:np.maximum(shade(m,34,9),hollow(m,10)),gap=78,sp=325,cap=800,mode='grid',xs=(1.24,136),traced=False),'Shadow Fill':S(mlift=48,f=lambda o,v:blk(o),gap=78,sp=325,cap=800,mode='grid',xs=(1.24,136),traced=False),
'Neon':S(f=lambda o,v:tube(o),gap=92,sp=345),'Chalk':S(f=lambda o,v:written(o,v+11,rnib(29,27,20,pw=2),.75,.05),post=lambda m,s:grain(m,'chalk',s),rough=True,nv=3,gap=70,sp=335,mode='hand',sl=.05),
'Crayon':S(f=lambda o,v:written(o,v+21,rnib(41,37,30,pw=2),1.15,.0,16,40),post=lambda m,s:grain(m,'crayon',s),rough=True,nv=3,gap=56,sp=335,mode='hand',sl=0.),
'Marker':S(f=lambda o,v:written(o,v+3,rnib(*((56,30) if o!=0x1E14E else (48,27)),42,pw=5),.8,.05,22 if o>0x1E000 else 0,42),nv=3,gap=34,sp=305,mode='hand',sl=.05,tol=.8),
'Carved':S(f=lambda o,v:nibbed(o,'carved',1.06),gap=72,sp=355,sx=1.06),'Tracing':S(f=lambda o,v:tube(o),gap=112,sp=365,dots=True)}
FONTS['Wobble']=dict(FONTS['Crayon'],wobble=True)      # Crayon, with every other letter leaning the other way
# ------------------------------------------------------------------ Tracing: stroke order for English letters
T_={'A':["M 250 672 L 40 8","M 250 672 L 460 8","M 118 222 L 382 222"],'E':["M 90 652 L 90 28","M 90 652 L 430 652","M 90 350 L 390 350","M 90 28 L 440 28"],'F':["M 90 652 L 90 8","M 90 652 L 425 652","M 90 335 L 375 335"],'M':["M 90 672 L 90 8","M 90 672 L 315 190 L 540 672 L 540 8"],'N':["M 90 672 L 90 8","M 90 672 L 440 8","M 440 672 L 440 8"],
'T':["M 250 652 L 250 8","M 30 652 L 470 652"],'a':[CL._d,"M 365 472 L 365 8"],'d':[CL._d,"M 365 712 L 365 8"],'q':[CL._d,"M 365 472 L 365 -190"],'1':["M 115 535 L 285 660 L 285 8"],'4':["M 330 672 L 45 185 L 460 185","M 330 672 L 330 8"],'5':["M 122 652 L 98 345 C 135 395 185 420 250 420 C 362 420 428 345 428 225 C 428 100 355 28 240 28 C 148 28 85 70 62 150","M 122 652 L 400 652"],
'3':["M 70 535 C 95 615 155 652 240 652 C 345 652 402 600 402 512 C 402 418 340 365 240 365 C 360 365 428 300 428 195 C 428 85 350 28 240 28 C 140 28 78 75 58 165"],'8':["M 250 652 C 145 652 90 600 90 512 C 90 420 150 365 250 365 C 370 365 435 300 435 190 C 435 85 370 28 250 28 C 130 28 65 85 65 190 C 65 300 130 365 250 365 C 350 365 410 420 410 512 C 410 600 355 652 250 652"],
'9':["M 428 445 C 425 570 365 652 245 652 C 135 652 70 580 70 465 C 70 350 135 280 240 280 C 345 280 422 350 428 445 C 440 200 380 28 235 28 C 165 28 115 60 95 125"]}
def circ(c,r,n=8):
    t=-np.arange(n)*2*math.pi/n; R_=r/math.cos(math.pi/n); return ('q',np.c_[c[0]+R_*np.cos(t),c[1]+R_*np.sin(t)])
def dotted(o):
    """Dots along each stroke; letters also get a big dot where the pen starts and an arrow where it stops."""
    keep=EN.get(chr(o)); EN.update({chr(o):T_[chr(o)]} if chr(o) in T_ else {}); L=[(dens(p,2),t) for p,m,k,t in paths(o,56)]; 
    if keep is not None: EN[chr(o)]=keep
    if o==0x1E10B: L=[(dens(np.vstack([L[1][0][::-1],L[0][0]]),2),'line')]
    mark=o in MARK or o in LMK; show=(o>0x1E000 and not mark) or (chr(o).isalnum() and o<0x1E000 and not mark); out=[]; seen=[]; heads=[]
    for q,t in L:
        s=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))]; T=s[-1]
        if T<12: out.append(circ(q.mean(0),20 if show else 17)); seen.append(q.mean(0)); continue
        at=lambda u:np.array([np.interp(u,s,q[:,0]),np.interp(u,s,q[:,1])]); n=max(2,int(round(T/33))+1); e=at(T)
        if show:
            out.append(circ(at(0),28,10)); heads.append((at(0),46)); v=unit_(e-at(max(0,T-20))); w=np.array([-v[1],v[0]]); a=30; tri=np.array([e+v*a*.75,e-v*a*.6-w*a*.72,e-v*a*.6+w*a*.72]); out.append(('p',tri[::-1] if (lambda p,q:p[0]*q[1]-p[1]*q[0])(tri[1]-tri[0],tri[2]-tri[1])>0 else tri)); heads.append((e,38))
        for u in np.linspace(0,T,n):
            c=at(u)
            if any(np.hypot(*(c-x))<r for x,r in heads) or any(np.hypot(*(c-x))<25 for x in seen): continue
            seen.append(c); out.append(circ(c,11,6))
    return out
# ------------------------------------------------------------------ outlines
def outlines(mask,sty,o,v):
    if sty.get('dots'): return None
    ys,xs=np.nonzero(mask>40); P_=200; y_,x_=max(0,ys.min()-P_),max(0,xs.min()-P_); m=np.ascontiguousarray(mask[y_:ys.max()+P_,x_:xs.max()+P_])
    m=sty['logo'](m) if o==0x1E14F and sty.get('logo') else m if sty['post'] is None else sty['post'](m,(o*7+v*3)%997) if sty['rough'] else sty['post'](m)
    c,x0,y0,a,b=crop(m); x0+=x_; y0+=y_
    if sty['rough']: return [('q',q) for q in TR.rough(c,x0/S_+X0,Y1-y0/S_,step=8.0,turd=70,S=S_)]
    return [('c',q) for q in TR.trace(c,x0/S_+X0,Y1-y0/S_,tol=sty['tol'],S=S_,turd=30)]
def mapo(C,f):
    out=[]
    for k,q in C:
        if k in 'qp': out.append((k,f(np.asarray(q,float)))); continue
        z=[tuple(f(np.array([q[0]],float))[0])]
        for s in q[1:]: z.append((s[0],*[tuple(r) for r in f(np.array(s[1:],float))]))
        out.append((k,z))
    return out
def pts(C):
    return np.vstack([q if k in 'qp' else np.array([q[0]]+[p for s in q[1:] for p in s[1:]],float) for k,q in C])
def ttglyph(C,dx):
    tp=TTGlyphPen(None); cp=Cu2QuPen(tp,max_err=.9,reverse_direction=False)
    r=lambda p:(int(round((p[0]+dx)*U)),int(round(p[1]*U)))
    for k,q in C:
        if k=='q': 
            z=[r(p) for p in q]; z=[p for i,p in enumerate(z) if p!=z[i-1]]
            if len(z)>2: tp.qCurveTo(*z,None); tp.closePath()
        elif k=='p': z=[r(p) for p in q]; tp.moveTo(z[0]); [tp.lineTo(p) for p in z[1:]]; tp.closePath()
        else:
            z=[r(q[0])]; cp.moveTo(z[0])
            for s in q[1:]:
                p=r(s[-1])
                if s[0]=='l':
                    if p!=z[-1]: cp.lineTo(p)
                else: cp.curveTo((( s[1][0]+dx)*U,s[1][1]*U),((s[2][0]+dx)*U,s[2][1]*U),p)
                z.append(p)
            cp.closePath()
    return tp.glyph()
def recess(m,side,lo,hi):
    """How open a letter is on one side: average distance from its edge, in units."""
    a,b,_,_=bounds(m); r=m[int((Y1-hi)*S_):int((Y1-lo)*S_)]>127; r=r[::8]
    if not r.any(): return 0
    e=np.where(r.any(1),(r.argmax(1)/S_+X0-a) if side=='l' else (b-((r.shape[1]-1-r[:,::-1].argmax(1))/S_+X0)),110); return float(np.minimum(e,110).mean())
def accent_at(c,sty,solid,top):
    """Where accents sit over and under an English base letter: x above, rise above small-letter height, x below."""
    a,b,lo,hi=bounds(solid(ord(c))); up=c.isupper() or c in 'l'; sx=sty['sx']
    if sty['mode']=='grid':
        xs,w=sty['xs']; f=lambda v:v*xs+(w/2-38*xs if v>=38 else 0); x0,x1=ST.gext(LT.G[c]); cx={'ı':38,'ȷ':130,'L':140,'l':60}.get(c,(x0+x1)/2); cx=f(cx)
        og={'a':430,'e':300,'u':430,'i':38,'A':480,'E':400,'I':38,'U':300}.get(c); ob=f(og) if og is not None else cx
    else: cx={'ı':85,'ȷ':110,'L':110,'l':95,'g':205,'d':215,'h':85,'b':85,'k':85,'r':150}.get(c); cx=cx*sx if cx else (a+b)/2; og={'a':345,'e':265,'u':345,'i':85,'A':430,'E':370,'I':90,'U':275}.get(c); ob=og*sx if og else cx
    rise=(top['H'] if c.isupper() else top['l'] if c in 'bdhklłđħþß' else top['x'])-top['x']
    under={'r':85*sx,'l':95*sx,'k':200*sx,'h':215*sx}.get(c,(a+b)/2) if sty['mode']!='grid' else (a+b)/2
    return cx,rise,under,ob,a,b
def composed(sty,solid,cp,top):
    b,m=LT.parts(cp); cx,rise,un,ob,a,e=accent_at(b,sty,solid,top); mk={'alt':0xF001,'turn':0xF002}.get(m,m); M=solid(mk); g=0
    if m=='alt': dx={'d':e+34,'l':e+34,'L':a+.52*(e-a)+40,'t':e-12}[b]; ma=bounds(M)[0]; return np.maximum(solid(ord(b)),move(M,dx-ma,{'t':top['x']+190,'L':top['H']+6}.get(b,top['l']+4)-bounds(M)[3]))
    if m==0x328: return np.maximum(solid(ord(b)),move(M,ob,0))
    if m in(0x326,0x327): return np.maximum(solid(ord(b)),move(M,un,0))
    return np.maximum(solid(ord(b)),move(M,cx,rise))
def build(name):
    sty=FONTS[name]; wob=sty.get('wobble',False); NV=sty['nv']; SIDE=sty['gap']/2; hand_=sty['mode']=='hand'; SL=sty.get('sl',0); cap=sty['cap']; dots=sty.get('dots')
    order,gl,mt,cm,base,mark=[],{},{},{},{},{}; pen={}; W0={}
    if hand_:
        B.paths('A'); 
        for m in K.TOP+K.LOW: R.S[m]=LT.HM[m]; R.SIGN.add(m)
    @functools.lru_cache(16)
    def solid(o,v=0): return sty['f'](o,v)
    top={c:bounds(solid(ord(c)))[3] for c in 'xHl'}
    def mask(o,v=0):
        c=chr(o)
        if c in LT.SPACING and not hand_: return solid(LT.SPACING[c])
        if o in LT.ACCENTED and not hand_: return composed(sty,solid,o,top)
        return solid(o,v)
    def art(o,v=0):
        """(outlines, ink left, ink right, mask)"""
        m=mask(o,v); a,b,lo,hi=bounds(m)
        if dots:
            c=chr(o)
            if o in LT.ACCENTED:
                bb,mm=LT.parts(o); cx,rise,un,ob,a1,e=accent_at(bb,sty,solid,top); mk={'alt':0xF001,'turn':0xF002}.get(mm,mm); f=(lambda dx,dy:mapo(dotted(mk),lambda p:p+np.array([dx,dy])))
                C=dotted(ord(bb))+(f((a1+.52*(e-a1)+40 if bb=='L' else e+34 if bb!='t' else e-12)+16,{'t':-12,'L':-14}.get(bb,20)) if mm=='alt' else f(ob,0) if mm==0x328 else f(un,0) if mm in(0x326,0x327) else f(cx,rise))
            else: C=dotted(LT.SPACING.get(c,o))
            z=pts(C); return C,min(a,z[:,0].min()),max(b,z[:,0].max()),m
        return outlines(m,sty,o,v),a,b,m
    def add(n,C,adv,cp=None,dx=0):
        order.append(n); gl[n]=ttglyph(C,dx) if C else TTGlyphPen(None).glyph(); mt[n]=(int(round(adv*U)),0)
        if cp is not None: cm[cp]=n
    tp=TTGlyphPen(None)
    for c in ([(60,0),(60,1320),(840,1320),(840,0)],[(140,80),(760,80),(760,1240),(140,1240)]): tp.moveTo(c[0]); [tp.lineTo(p) for p in c[1:]]; tp.closePath()
    order.append('.notdef'); gl['.notdef']=tp.glyph(); mt['.notdef']=(900,60); sp=sty['sp']-sty['gap']
    for n,cp in (('space',0x20),('nbspace',0xA0),('uni200B',0x200B),('uni200C',0x200C),('uni200D',0x200D)): add(n,[],sp if cp in(0x20,0xA0) else 0,cp)
    vn=lambda n,v:n+(f'.v{v}' if v else ''); groups={}; NS=2*NV if wob else NV; ang=math.radians(12); lean=lambda s:(-ang if s%2==0 else ang) if wob else 0      # odd versions lean left, and every word starts with one
    tops,bots,mt_,mb_={},{},{},{}; LN=[]; tl=[]
    def letter(o,n0,states,cy,sb=lambda m,a,b:(SIDE,SIDE)):
        for s in range(states):
            v=s//2 if wob else s
            if (o,v) in pen: C,a,b,yt=pen[o,v]; l=r=0
            else:
                C,a,b,m=art(o,v); yt=bounds(m)[3]; l,r=sb(m,a,b)
                if wob: pen[o,v]=(C,a,b,yt)
            mid=(a+b)/2
            if wob: C=mapo(C,lambda p:rot2(p,(mid,cy),lean(s))); z=pts(C); a,b=z[:,0].min(),z[:,0].max(); l=r=2
            add(vn(n0,s),C,b-a+l+r,None if s else o,l-a); yield vn(n0,s),l-a,mid,yt,(a,b),s
    # Hmong letters
    for o in HMG:
        cy=520 if o in SMALL else 330; n0=f'u{o:05X}'
        for n,dx,mid,yt,ab,s in letter(o,n0,NS,cy): lift=max(0,yt-(cap+10)); base[n]=(mid,lift,dx,cy,s); wob and (groups.setdefault(n0+('' if s%2==0 else '.R'),[])).append(n)
    # digits and punctuation; digits share one width
    D={o:art(o)[:3] for o in range(0x30,0x3A)}; dw=max(b-a for _,a,b in D.values())+SIDE*1.2+(12 if SIDE<20 else 0)
    for o in PUNCT:
        C,a,b=D.get(o) or art(o)[:3]; n=f'uni{o:04X}'
        if o in D: add(n,C,dw,o,(dw-a-b)/2)
        else: s_=SIDE*(.92 if chr(o) not in '.,:;…‚„' else .8)+(4 if SIDE<20 else 0); add(n,C,b-a+2*s_,o,s_-a)
    # tone marks
    for o in TONE:
        C,a,b,m=art(o); n=f'u{o:05X}'; mid=(a+b)/2; hi=bounds(m)[3]; lo=bounds(m)[2]
        if wob:
            add(n,mapo(C,lambda p:rot2(p,(mid,750),-ang)),0,o); add(n+'.R',mapo(C,lambda p:rot2(p,(mid,750),ang)),0)
        else: add(n,C,0,o)
        mark[n]=(mid,hi); W0[o]=lo
    # dotted circle
    o,(a,b)=hand.outline(strokes.P[0x25CC],44,0x25CC,loose=0,small=True,slant=0); add('uni25CC',[('q',np.asarray(c)[::1]) for c in o],b-a+90,0x25CC,45-a); yy=np.vstack(o)[:,1]; base['uni25CC']=((a+b)/2,max(0,yy.max()-cap-10),45-a,330,None)
    # English and European letters
    acc=set(LT.ACCENTED)
    for o in CH:
        c=chr(o); az=c in K.AZ; n0=K.gname(o); isl=K.isl(c); b0=LT.parts(o)[0] if o in acc else c
        zone=(0,top['x']) if (b0.islower() or b0 in 'ıȷ') and b0 not in 'l' else (0,cap)
        def sb(m,a,b):
            if not isl: return SIDE*.9,SIDE*.9
            m=solid(ord(b0)) if o in acc else m; q=lambda s:SIDE+5-.42*recess(m,s,*zone); return max(SIDE*.35,q('l')),max(SIDE*.35,q('r'))
        if az: LN.append(n0)
        cy=230 if b0.islower() and b0 not in 'bdfhklt' else 330
        if o in acc and not hand_ or o in acc and dots:                          # keep the base letter's own spacing, accents hang over
            C,a,b,m=art(o); _,ba,bb_,bm=art(ord(b0)); l,r=sb(bm,ba,bb_); bb_=max(bb_,b-SIDE-6) if LT.parts(o)[1]=='alt' and b0!='L' else bb_; add(n0,C,bb_-ba+l+r,o,l-ba); D0=(ba,bb_,l-ba)
            it=[(n0,l-ba,(ba+bb_)/2,0,(ba,bb_),0)]
        else: it=list(letter(o,n0,NS if az else 1,cy,sb))
        for n,dx,mid,yt,ab,s in it:
            if az: groups.setdefault(n0+('' if s%2==0 or not wob else '.R'),[]).append(n)
            if c in LT.H and isl:
                if hand_: cx,dy,cb=K.cx_h(c); X,Y=cx+SL*(K.YT+dy),K.YT+dy; q=np.array([[X,Y],[cb,0]]); q=rot2(q,(mid,cy),lean(s)) if wob else q; (X,Y),(X2,Y2)=q
                else: cx,rise,un,ob,_,_=accent_at(c,sty,solid,top); X,Y,X2,Y2=cx,K.YT+rise,un,0
                tops[n]=(int(round((X+dx)*U)),int(round(Y*U))); bots[n]=(int(round((X2+dx)*U)),int(round(Y2*U)))
    for m in K.TOP+K.LOW:
        C=art(m)[0]; n=K.gname(m); add(n,C,0,m,-230); y=K.YT if m in K.TOP else 0; (mt_ if m in K.TOP else mb_)[n]=(int(round((SL*y-230)*U)),int(y*U))
    for q in (0x2E,0x2C,0x2019,0x201D): groups[f'uni{q:04X}']=[f'uni{q:04X}']
    m,hi_,lo_=K.circle(gl,'uni25CC',0,1000*U); tops['uni25CC']=(m,int(hi_+60)); bots['uni25CC']=(m,int(lo_-20))
    lf,lc,lm=K.latin_fea(tops,bots,mt_,mb_,[('i','dotlessi'),('j','uni0237')]); fea=["languagesystem DFLT dflt;","languagesystem hmnp dflt;","languagesystem latn dflt;"]+lf+lc
    if NS>1:
        cl=lambda v:f"[{' '.join(vn(f'u{c:05X}',v) for c in HMG)} {' '.join(vn(n,v) for n in LN)}]"
        fea+=[f"@V{v} = {cl(v)};" for v in range(NS)]+[f"lookup TO{v} {{ sub @V0 by @V{v}; }} TO{v};" for v in range(1,NS)]
        if wob: fea+=["lookup LEAN { lookupflag IgnoreMarks;",f"  ignore sub @V{NS-1} @V0';"]+[f"  sub @V{v} @V0' lookup TO{v+1};" for v in range(NS-2,-1,-1)]+[f"  sub @V{v} [space nbspace] @V0' lookup TO{((v//2+1)*2+1)%NS};" for v in range(NS-1,-1,-1)]+["  sub @V0' lookup TO1;","} LEAN;"]
        else:
            fea+=["lookup TURN { lookupflag IgnoreMarks;"]
            for g in (''," [space nbspace]"): fea+=[f"  ignore sub @V{NS-1}{g} @V0';"]+[f"  sub @V{v}{g} @V0' lookup TO{v+1};" for v in range(NS-2,-1,-1)]
            fea+=["} TURN;"]
        if wob:
            T=[f'u{o:05X}' for o in TONE]; fea+=[f"lookup MR {{ sub [{' '.join(T)}] by [{' '.join(t+'.R' for t in T)}]; }} MR;","lookup LEANMARK { lookupflag 0;",f"  sub [{' '.join('@V%d'%v for v in range(1,NS,2))}] [{' '.join(T)}]' lookup MR;","} LEANMARK;"]
            for f in ('calt','rclt'): fea+=[f"feature {f} {{ lookup LEAN; lookup LEANMARK; }} {f};"]
        else: fea+=["feature calt { lookup TURN; } calt;"]
    tall=0
    for n,(mid,hi) in mark.items():
        for x in ((n,n+'.R') if wob else (n,)): fea.append(f"markClass {x} <anchor {int(round(mid*U))} {750*U}> @T;")
    fea+=["feature mark {","  lookupflag 0;"]; mh=max(h for _,h in mark.values())
    for n,(mid,lift,dx,cy,s) in base.items():
        lift+=sty.get('mlift',0); q=np.array([[mid+SL*(400+lift),750+lift]]); q=rot2(q,(mid,cy),lean(s)) if wob and s is not None else q; x,y=q[0]; fea.append(f"  pos base {n} <anchor {int(round((x+dx)*U))} {int(round(y*U))}> mark @T;"); tall=max(tall,y-750+mh)
    ms=[x for n in mark for x in ((n,n+'.R') if wob else (n,))]
    fea+=["} mark;"]+lm+[f"table GDEF {{ GlyphClassDef [{' '.join(list(base)+list(tops))}], , [{' '.join(ms+list(mt_)+list(mb_))}], ; }} GDEF;"]
    for n in order:
        g=gl[n]; g.recalcBounds(None) if g.numberOfContours else None; mt[n]=(mt[n][0],getattr(g,'xMin',0) if g.numberOfContours else 0)
    fb=FontBuilder(1000*U,isTTF=True); fb.setupGlyphOrder(order); fb.setupCharacterMap(cm); fb.setupGlyf(gl); fb.setupHorizontalMetrics(mt); asc=max(1120,int(math.ceil((tall+12)/20)*20)); fam=N+name; asc=1300 if name in('Crayon','Wobble') else asc
    fb.setupHorizontalHeader(ascent=asc*U,descent=-300*U,lineGap=0); st='Regular'; ps,nd=K.names(fam,st,VERSION,sty['traced'])
    if len(fam)>31: nd['familyName']='NP Hmong '+name
    fb.setupNameTable(nd); fb.setupOS2(sTypoAscender=asc*U,sTypoDescender=-300*U,sTypoLineGap=0,usWinAscent=asc*U,usWinDescent=300*U,usWeightClass=400,fsType=0,fsSelection=0xC0,version=4,sxHeight=960,sCapHeight=1360,achVendID='NONE')
    fb.setupPost()
    fea+=wobble_kern(fb.font,groups,sty['gap']+6) if wob else K.kern_fea(K.kern(fb.font,groups,2*SIDE,SL,80,10),groups)
    K.add_features(fb.font,ps,'\n'.join(fea))
    K.finish(fb.font,ps,VERSION); return ps
def wobble_kern(font,groups,target):
    """Wobble: even gaps between the inks themselves, whichever way two neighbours lean."""
    import fontlib, shapely; gs=font.getGlyphSet(); ys=np.arange(-230,1000,15)*U; E={}
    for n in groups:
        q=[]
        for g in groups[n]:
            z=np.array([p for p in font['glyf'][g].coordinates],float); L_=np.full(len(ys),np.inf); R_=np.full(len(ys),-np.inf); i=np.clip(np.round((z[:,1]-ys[0])/(15*U)).astype(int),0,len(ys)-1); np.minimum.at(L_,i,z[:,0]); np.maximum.at(R_,i,z[:,0]); q.append((L_,R_,gs[g].width))
        L_=np.min([a for a,_,_ in q],0); R_=np.max([b-w for _,b,w in q],0); w=3; E[n]=(np.array([L_[max(0,i-w):i+w+1].min() for i in range(len(ys))]),np.array([R_[max(0,i-w):i+w+1].max() for i in range(len(ys))]))
    out={}; R1=lambda n:n.endswith('.R'); pn=lambda n:n.startswith('uni')
    for a in groups:
        for b in groups:
            if not pn(a) and not pn(b) and R1(a)==R1(b): continue
            gap=np.min(E[b][0]-E[a][1]); gap=gap if np.isfinite(gap) else 150*U
            box=E[b][0].min()-E[a][1].max(); v=target*U-gap; v=max(v,-60*U-box if False else -110*U); v=int(round(v/8)*8)
            if v: out[a,b]=v
    return K.kern_fea(out,groups)
def build_stitch():
    """Cross-stitch: every square of the 16-pixel drawing becomes one X."""
    import pixel as PX; from shapely.geometry import LineString as LS
    px=50*U; c=px; p=.17*c; X=unary_union([LS([(p,p),(c-p,c-p)]).buffer(.145*c,quad_segs=2),LS([(p,c-p),(c-p,p)]).buffer(.145*c,quad_segs=2)])
    order,gl,mt,cm,base,mark=[],{},{},{},{},{}; top=14; get=lambda o:PX.cells('=0 12>1 10'+(';=4 12>5 10' if o==0x201C else ''),2,2) if o in(0x2018,0x201C) else PX.glyph16(o)
    def xs(z): return min(x for x,_ in z),max(x for x,_ in z)
    def put(tp,pts): tp.moveTo(pts[0]); [tp.lineTo(q) for q in pts[1:]]; tp.closePath()
    def add(n,z,adv,cp=None,dx=0):
        tp=TTGlyphPen(gl); order.append(n)
        for x,y in sorted(z): tp.addComponent('stitch',(1,0,0,1,(x+dx)*px,y*px))
        gl[n]=tp.glyph(); mt[n]=(adv*px,(min(x for x,_ in z)+dx)*px+XM if z else 0)
        if cp is not None: cm[cp]=n
    tp=TTGlyphPen(None); put(tp,[(60,0),(60,1320),(840,1320),(840,0)]); put(tp,[(140,80),(760,80),(760,1240),(140,1240)]); order.append('.notdef'); gl['.notdef']=tp.glyph(); mt['.notdef']=(900,60)
    q=[(int(round(a_)),int(round(b_))) for a_,b_ in list(X.exterior.coords)[:-1]]; q=q if not X.exterior.is_ccw else q[::-1]; tp=TTGlyphPen(None); put(tp,q); order.append('stitch'); gl['stitch']=tp.glyph(); XM=min(a_ for a_,_ in q); mt['stitch']=(c,XM)
    for n,cp in (('space',0x20),('nbspace',0xA0),('uni200B',0x200B),('uni200C',0x200C),('uni200D',0x200D)): add(n,set(),6 if cp in(0x20,0xA0) else 0,cp)
    dig=max(xs(get(o))[1]-xs(get(o))[0]+1 for o in range(0x30,0x3A)); hi=lo=0
    for cp in HMG+sorted(strokes.P):
        z=get(cp); a,b=xs(z); w=b-a+1; n=f'u{cp:05X}' if cp>0xFFFF else f'uni{cp:04X}'; d=0x30<=cp<=0x39; add(n,z,dig+2 if d else w+2,cp,1+((dig-w)//2 if d else 0)-a); lo=min(lo,min(y for _,y in z))
        if cp>0xFFFF or cp==0x25CC: base[n]=(w,max(y for _,y in z)+1)
    for cp in TONE:
        z=get(cp); a,b=xs(z); w=b-a+1; n=f'u{cp:05X}'; back=-(7*top//8+2)//2-w//2; add(n,z,0,cp,back-a); mark[n]=(back,w); hi=max(hi,max(y for _,y in z)+1)
    tops,bots,mt_,mb_={},{},{},{}
    for ch in K.chars():
        z=ST.cells_of(ch,True); a,b=xs(z); n=K.gname(ord(ch)); add(n,z,b-a+3,ord(ch),1-a); lo=min(lo,min(y for _,y in z))
        if ch in LT.H and K.isl(ch): t_,b_=K.pxanch('px16',ch); tops[n]=((t_[0]//50+1-a)*px,t_[1]//50*px); bots[n]=((b_[0]//50+1-a)*px,b_[1]//50*px)
    for m in K.TOP+K.LOW: k,(ax,ay)=K.pxmark('px16',m); n=K.gname(m); d=-(top*3//8+2)-ax//50; add(n,k,0,m,d); (mt_ if m in K.TOP else mb_)[n]=((ax//50+d)*px,ay//50*px)
    w0,t0=base['uni25CC']; tops['uni25CC']=((1+w0//2)*px,(t0+1)*px); bots['uni25CC']=((1+w0//2)*px,0)
    lf,lc,lm=K.latin_fea(tops,bots,mt_,mb_,[('i','dotlessi'),('j','uni0237')]); fea=["languagesystem DFLT dflt;","languagesystem hmnp dflt;","languagesystem latn dflt;"]+lf+lc; by={}
    for n,(back,w) in mark.items(): by.setdefault(w%2,[]).append((n,back,w))
    for k,v in by.items(): fea+=[f"markClass {n} <anchor {(back+w//2)*px} {top*px}> @T{k};" for n,back,w in v]
    fea.append("feature mark {"); lift=max(max(0,t-top) for _,t in base.values())
    for n,(w,t) in base.items(): fea.append(f"  pos base {n} "+' '.join(f"<anchor {(1+((w-1)//2 if k else w//2))*px} {(top+max(0,t-top))*px}> mark @T{k}" for k in by)+";")
    fea+=["} mark;"]+lm+[f"table GDEF {{ GlyphClassDef [{' '.join(list(base)+list(tops))}], , [{' '.join(list(mark)+list(mt_)+list(mb_))}], ; }} GDEF;"]
    asc=max(1120,(hi+lift)*50); desc=max(300,-lo*50); fb=FontBuilder(1000*U,isTTF=True); fb.setupGlyphOrder(order); fb.setupCharacterMap(cm); fb.setupGlyf(gl); fb.setupHorizontalMetrics(mt); fb.setupHorizontalHeader(ascent=asc*U,descent=-desc*U,lineGap=0)
    ps,nd=K.names(N+'Stitch','Regular',VERSION); fb.setupNameTable(nd); fb.setupOS2(sTypoAscender=asc*U,sTypoDescender=-desc*U,sTypoLineGap=0,usWinAscent=asc*U,usWinDescent=desc*U,usWeightClass=400,fsType=0,fsSelection=0xC0,version=4,sxHeight=960,sCapHeight=1360,achVendID='NONE'); fb.setupPost()
    K.add_features(fb.font,ps,'\n'.join(fea)); K.finish(fb.font,ps,VERSION); return ps
if __name__=='__main__':
    for a in sys.argv[1:] or list(FONTS)+['Stitch']:
        import time; t=time.time(); p=build_stitch() if a=='Stitch' else build(a); print(p,round(time.time()-t),'s',flush=True)
