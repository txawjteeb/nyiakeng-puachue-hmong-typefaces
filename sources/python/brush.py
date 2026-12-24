"""Paintbrush calligraphy: a soft slanted brush with pressure, pointed exits and drying ink."""
import math, random, functools, numpy as np, cv2
from skimage.measure import find_contours
import strokes, real as R, styles as ST, latin as LT
from hand import resample
STEP=4.0; SC=1.6; X0,Y1=-420,1180; W,H=int(1900*SC),int(1640*SC)
SL=math.tan(math.radians(9)); NIB=math.radians(27); FLAT=.31      # brush tip: slanted 27 degrees, about a third as thick as it is wide
SYM=ST.SYM
for c_,(a_,b_) in {0x1E10E:('w0.8:M 110 674 L 112 440','M 140 622 C 180 645 230 652 300 652 C 430 652 491 600 491 480 L 491 200 C 491 82 430 28 300 28 C 170 28 103 78 103 160 C 103 212 112 242 136 246 Q 156 250 170 238'),
    0x1E115:('w0.8:M 110 674 L 112 440','M 140 622 C 180 645 240 652 310 652 C 440 652 505 612 505 525 C 505 440 440 405 360 368 C 222 302 112 248 112 160 L 112 8')}.items(): R.S[c_][:2]=[a_,b_]
FOUR="M 60 215 L 445 215","M 300 655 C 240 500 160 340 60 215","M 345 420 L 330 10"
R.S[0x34]=list(FOUR)
def smooth(v,k):
    k=int(k)|1
    if k<3 or len(v)<3: return v
    w=np.hanning(k+2)[1:-1]; w/=w.sum(); return np.convolve(np.pad(v,k//2,mode='edge'),w,mode='valid')
def paths(c):
    o=ord(c); hp=ST.hand_paths(c)
    if hp and o not in R.S: R.S[o]=hp; (R.SIGN.add(o) if c in SYM or c in LT.SPACING else None)
def halfwidth(a): return np.sqrt((np.sin(a-NIB))**2+(FLAT*np.cos(a-NIB))**2)
def write(cp,seed,wid,loose=.8):
    """Brush path: list of (points in final slanted space, size of the brush at each point, random)."""
    paths(chr(cp)); ls,lean=R.lines(cp,seed,loose); mk=cp in strokes.M; small=cp in R.SIGN or mk; r=random.Random(cp*13+seed*101+5); out=[]
    base=wid*(.60 if mk else .72 if small else 1)
    P=[]
    for p,m,u,ph in ls:
        p,_=resample(p,STEP); q=np.c_[p[:,0]+(SL+lean*.5)*p[:,1],p[:,1]]; e=np.c_[smooth(q[:,0],17),smooth(q[:,1],17)]; t=np.clip(np.minimum(np.arange(len(q)),np.arange(len(q))[::-1])/9,0,1)[:,None]; P.append(q*(1-t)+e*t)
    for i,((p,m,u,ph),q) in enumerate(zip(ls,P)):
        n=len(q); s=np.arange(n)*STEP; T=s[-1]; d=np.gradient(q,axis=0); a=smooth(np.unwrap(np.arctan2(d[:,1],d[:,0])),13); k=np.ones(n)*(m if m==1 else min(1.45,m)); hw=halfwidth(a)
        k*=1+.10*np.sin(s/210+ph)
        if 46<=T<160 and cp not in strokes.G and cp not in strokes.M: k*=min(1,.56/hw.mean())      # accents and commas stay light
        #                                       # the hand breathes
        # keep counters open: never paint closer than a hair to another part of the letter
        lim=np.full(n,9e9)
        for j,o in enumerate(P):
            D=np.linalg.norm(q[:,None]-o[None],axis=2); so=np.arange(len(o))*STEP
            if j==i:
                D[np.abs(s[:,None]-so[None])<150]=9e9
            near=D.min(1)
            if j!=i:                                                     # touching strokes are joins, not counters
                hit=near<34; d2=np.full(n,9e9)
                if hit.any(): sh=s[hit]; d2=np.min(np.abs(s[:,None]-sh[None]),axis=1)
                near=near+1.15*np.clip(190-d2,0,190)
            else:
                hit=near<30; 
                if hit.any(): near=near+1.15*np.clip(190-np.min(np.abs(s[:,None]-s[hit][None]),axis=1),0,190)
            lim=np.minimum(lim,near)
        dot=T<46; rad=base/2*k*hw
        # curl radius: a loop's inside must stay open too
        da=np.gradient(np.unwrap(a))/STEP; cur=smooth(np.abs(da),15); lim2=np.where(cur>1e-4,.60/np.maximum(cur,1e-4),9e9)
        cap=np.minimum(np.maximum((lim-26)/2,13),np.maximum(lim2,15)); f=np.minimum(1,cap/np.maximum(rad,1)); g=np.pad(f,9,mode='edge'); f=np.array([g[i:i+19].min() for i in range(n)]); k*=smooth(f,37)
        if not small and T>60:
            for end in (0,1):
                t=s if end==0 else T-s; y=q[0 if end==0 else -1,1]; v=abs(math.sin(a[3] if end==0 else a[-4]))
                L=min(150,T*.34)
                on=any(np.linalg.norm(o-q[0 if end==0 else -1],axis=1).min()<34 for j,o in enumerate(P) if j!=i)
                if on and end==0 and y>120: k*=.9+.1*np.clip(t/60,0,1)
                elif y<120 and v>.7: lo=.16 if v>.93 or cp in strokes.G else .46; k*=lo+(1-lo)*np.clip(t/L,0,1)**.62      # lifts away at the foot
                elif y>520 and v>.7: k*=1+.24*np.exp(-(t/34)**2)         # presses in at the head
                elif end==1 or v<.7: k*=.26+.74*np.clip(t/min(130,T*.28),0,1)**.8
                elif any(np.linalg.norm(o-q[0],axis=1).min()<36 for j,o in enumerate(P) if j!=i): pass
                else: k*=.50+.50*np.clip(t/min(110,T*.25),0,1)**.8          # a curl opens from a fine tip
        elif T>46: k*=(.72+.28*np.clip(s/22,0,1))*(.45+.55*np.clip((T-s)/min(60,T*.5),0,1)**.8)
        k=smooth(k,17); out.append((q,k*base/2*(.62 if dot else 1),a,.72 if dot else FLAT))
    return out,small
def P2(p): return np.round(np.c_[(p[:,0]-X0)*SC,(Y1-p[:,1])*SC]*16).astype(np.int32)
def paint(cp,seed,wid,dry,loose=.8):
    ws,small=write(cp,seed,wid,loose); img=np.zeros((H,W),np.uint8); r=random.Random(cp*7+seed*977+3)
    ca,sa=math.cos(NIB),math.sin(NIB); th=np.linspace(0,2*math.pi,28,endpoint=False)
    for q,k,a,u in ws:
        E=np.c_[np.cos(th),u*np.sin(th)]; E=np.c_[E[:,0]*ca-E[:,1]*sa,E[:,0]*sa+E[:,1]*ca]; m=np.zeros((H,W),np.uint8); n=len(q); s=np.arange(n)*STEP; T=s[-1]
        for i in range(n-1):
            c=np.vstack([q[i]+E*k[i],q[i+1]+E*k[i+1]]).astype(np.float32); cv2.fillConvexPoly(m,cv2.convexHull(P2(c)),255,cv2.LINE_AA,4)
        if dry and not small and T>170:
            nrm=np.c_[-np.sin(a),np.cos(a)]; hw=halfwidth(a)*k; cnt=int(T/105*dry*r.uniform(.7,1.25))
            for _ in range(cnt):
                L=r.uniform(90,380); e=T*r.betavariate(4.2,1.05); s0=max(40,e-L*.6); s1=min(T+20,s0+L); i0,i1=int(s0/STEP),min(n-1,int(s1/STEP))
                if i1-i0<10: continue
                v=r.uniform(-.86,.86); ii=np.arange(i0,i1+1); t=(ii-i0)/(i1-i0); lens=np.sin(np.pi*np.clip(t,0,1)**r.uniform(.6,1.3))**.75
                if s1>T-10: lens=np.minimum(1,t*4)**.8                       # streak runs out through the tip: split hairs
                w=(r.uniform(2.4,5.2) if r.random()<.72 else r.uniform(5.5,8.5))*lens*(1+.35*np.sin(ii*STEP/r.uniform(14,34)+r.uniform(0,6))); w=np.minimum(w,hw[ii]*.24)
                wob=v*hw[ii]+1.5*np.sin(ii*STEP/47+r.uniform(0,6)); c=q[ii]+nrm[ii]*wob[:,None]
                if hw[ii].mean()<15: continue
                cv2.fillPoly(m,[P2(np.vstack([c+nrm[ii]*w[:,None],(c-nrm[ii]*w[:,None])[::-1]]))],0,cv2.LINE_AA,4)
        img=np.maximum(img,m)
    return cv2.GaussianBlur(img,(0,0),1.5 if dry else 3.0),ws
@functools.lru_cache(None)
def outline(cp,seed=0,wid=118,dry=0,step=7.0,loose=.8):
    img,ws=paint(cp,seed,wid,dry,loose); out=[]
    ys,xs=np.where(img>60); x0,y0=max(0,xs.min()-4),max(0,ys.min()-4); sub=img[y0:ys.max()+5,x0:xs.max()+5].astype(np.float32)
    for c in find_contours(np.pad(sub,2),127.5):
        c=np.c_[(c[:,1]-2+x0)/SC+X0,Y1-(c[:,0]-2+y0)/SC]; ar=abs(np.sum(c[:-1,0]*c[1:,1]-c[1:,0]*c[:-1,1])/2)
        if ar<(70 if dry else 160): continue
        d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]; n=max(8,int(d[-1]/step)); t=np.linspace(0,d[-1],n,endpoint=False); out.append(np.c_[np.interp(t,d,c[:,0]),np.interp(t,d,c[:,1])])
    A=np.vstack(out); un=A[:,0]-SL*A[:,1]; return out,float(np.percentile(un,1)),float(np.percentile(un,99))
GAP=58; SPC=235
def layout(text,wid=118,dry=0):
    out=[];x=0;prev=0;seen={}
    for c in text:
        if c==' ': x+=SPC; continue
        o_=ord(c); n=seen.get(c,0); seen[c]=n+1; o,a,b=outline(o_,n%3,wid,dry)
        if 0x1E130<=o_<=0x1E136: q=np.vstack(o); m=(q[:,0].min()+q[:,0].max())/2; out.append((o,prev-m+SL*800)); continue
        out.append((o,x-a)); prev=x+(b-a)/2; x+=b-a+GAP
    return out,x-GAP
