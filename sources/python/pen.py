"""Pens for the drawn styles: turns the shared letter skeletons into large pictures of each letter, one style at a time."""
import sys, math, random, functools
import numpy as np, cv2
from scipy.ndimage import distance_transform_edt as edt
from shapely.geometry import LineString, LinearRing, Polygon, Point
from shapely.ops import unary_union
import strokes, hand, future as F, latin as LT, real as R, brush as B
X0,Y1,GW,GH=-480,1240,1980,1640                       # one pixel per font unit
C=lambda *a:''.join(map(chr,a))
HM=C(0x1E100,0x1E104,0x1E130,0x1E129); NM=C(0x1E110,0x1E126,0x1E132,0x1E124,0x1E10E,0x1E12B,0x1E130)+' '+C(0x1E11A,0x1E127,0x1E132,0x1E124,0x1E114,0x1E12C,0x1E131)
LET=[c for c in sorted(strokes.G) if c<=0x1E12C]; EXT=[c for c in sorted(strokes.G) if 0x1E137<=c<=0x1E13D]; DIG=[c for c in sorted(strokes.G) if 0x1E140<=c<=0x1E149]; SGN=[0x1E14E,0x1E14F]
EN={
'H':["M 90 672 L 90 8","M 430 672 L 430 8","M 90 345 L 430 345"],'N':["M 90 8 L 90 672 L 440 8 L 440 672"],'P':["M 90 672 L 90 8","M 90 652 L 270 652 C 380 652 440 590 440 490 C 440 390 380 328 270 328 L 90 328"],
'm':["M 85 472 L 85 8","M 85 270 C 95 400 150 452 215 452 C 290 452 325 405 325 310 L 325 8","M 325 270 C 335 400 390 452 455 452 C 530 452 565 405 565 310 L 565 8"],
'n':["M 85 472 L 85 8","M 85 270 C 95 400 155 452 225 452 C 310 452 350 400 350 300 L 350 8"],'h':["M 85 712 L 85 8","M 85 270 C 95 400 155 452 225 452 C 310 452 350 400 350 300 L 350 8"],
'u':["M 80 472 L 80 180 C 80 80 120 28 205 28 C 275 28 335 80 345 210","M 345 472 L 345 8"],'o':["M 230 452 C 110 452 65 355 65 240 C 65 125 110 28 230 28 C 350 28 395 125 395 240 C 395 355 350 452 230 452"],
'b':["M 85 712 L 85 8","M 85 240 C 85 370 140 452 235 452 C 345 452 385 355 385 240 C 385 125 345 28 235 28 C 140 28 85 110 85 240"],
'a':["M 90 372 C 112 430 160 452 215 452 C 300 452 345 410 345 325 L 345 8","M 345 268 L 215 260 C 115 253 70 210 70 143 C 70 70 120 28 190 28 C 275 28 345 90 345 190"],
'c':["M 368 350 C 342 420 295 452 235 452 C 115 452 65 355 65 240 C 65 125 115 28 235 28 C 295 28 342 60 368 130"],'e':["M 70 246 L 385 246 C 385 370 335 452 230 452 C 115 452 65 355 65 240 C 65 115 120 28 240 28 C 300 28 345 50 377 105"],
'g':["M 345 240 C 345 370 290 452 200 452 C 95 452 60 355 60 240 C 60 125 95 28 200 28 C 290 28 345 110 345 240","M 345 472 L 345 -60 C 345 -140 295 -180 205 -180 C 150 -180 110 -165 82 -130"],
'i':["M 85 472 L 85 8","dot 85 628"],'k':["M 85 712 L 85 8","M 345 472 L 85 205","M 168 290 L 355 8"],'y':["M 45 472 L 205 20","M 365 472 L 185 -40 C 155 -120 130 -170 45 -170"]}
import clean as CL
for _c,_p in CL.E.items(): EN.setdefault(_c,_p)
MARK=set(strokes.M); LMK=set(CL.MK); LOW=set(CL.LOWS)
HV={0x1E11A:['M 80 650 L 380 650 C 460 650 492 610 492 520 L 492 170 C 492 68 438 28 300 28 C 160 28 97 68 97 150 L 97 200','M 255 645 C 180 562 140 520 140 460 C 140 395 172 366 225 366 Q 285 366 285 425'],
0x1E129:['M 372 505 C 380 470 400 468 415 470 C 450 475 462 500 462 545 C 462 615 400 652 285 652 C 160 652 104 615 104 560 C 104 505 125 484 195 484','M 195 484 C 125 484 104 450 104 408 C 104 355 150 332 260 332 L 330 332 C 430 332 465 280 465 180 C 465 80 420 28 290 28 C 150 28 96 70 96 145 L 96 172'],
0x1E125:['M 90 566 C 92 590 96 605 104 615 C 130 648 180 652 250 652 C 380 652 412 608 412 532 C 412 450 370 412 270 412 L 110 412 L 110 180 C 110 75 165 28 265 28 C 360 28 408 70 408 135 C 408 210 375 245 340 245 Q 310 245 312 200'],
0x1E11D:['M 214 640 C 205 655 185 658 164 658 C 126 658 114 622 114 560 L 114 8']+strokes.G[0x1E11D][1][1:]}
HANG='M 292 645 C 244 578 196 508 196 442 C 196 382 220 350 256 350 '
FIX={0x1E11A:[strokes.G[0x1E11A][1][0],HANG+'L 290 350']}
_a=strokes.G[0x1E118][1][0]; FIX[0x1E118]=[_a[:_a.index('C 362 302')]+'C 368 306 308 264 301 212']
FIX[0x1E11C]=strokes.G[0x1E11C][1][:2]+['M 115 110 C 135 186 210 202 310 202 C 430 202 506 162 506 64']
FIX[0x1E144]=[strokes.G[0x1E144][1][0].replace('C 94 222 135 258 200 258 Q 232 258 232 215','C 94 238 135 280 200 280 Q 242 280 244 238')]
for _o in (0x1E118,0x1E11C,0x1E144): R.S[_o]=FIX[_o]
STEM12=' L 521 170 C 521 72 458 28 320 28 C 166 28 94 78 94 150 C 94 222 132 255 175 255 Q 215 255 208 208'
FIX[0x1E10B]=['M 521 675'+STEM12,'M 521 548 C 512 490 480 466 424 466 C 330 466 300 652 196 652 C 128 652 94 612 94 540 Q 94 478 118 440']
HV[0x1E10B]=['M 548 675'+STEM12.replace('521','548').replace('458 28 320','484 28 330'),'M 548 560 C 536 486 498 442 432 442 C 326 442 306 652 200 652 C 128 652 94 612 94 540 Q 94 500 104 470']
R.S[0x1E10B]=['M 118 440 Q 94 478 94 540 C 94 612 128 652 196 652 C 300 652 326 450 420 450 C 482 450 512 492 524 566','M 526 675'+STEM12]
FIX[0x1E12A]=['M 20 650 L 148 648 L 148 8','M 148 360 L 408 360','M 148 64 C 160 104 186 116 220 110 C 276 100 320 34 386 34 C 432 34 436 100 414 164']
R.S[0x1E12A]=['M 22 606 C 50 668 100 650 150 652 L 148 8','M 148 350 C 214 380 310 344 400 370','M 148 64 C 162 112 190 122 224 112 C 284 96 326 30 388 34 C 434 38 438 104 418 160']
FIX[0x1E12C]=[strokes.G[0x1E12C][1][0].replace('C 455 448 395 405 290 368 L 290 318 C 405 300 462 250 462 162','C 455 448 405 406 314 372 L 314 316 C 418 298 462 250 462 162')]; assert '314 316' in FIX[0x1E12C][0]
R.S[0x1E12C]=FIX[0x1E12C]
HV[0x1E149]=['M 178 458 L 160 458 C 126 458 90 490 90 548 C 90 612 130 652 200 652 C 285 652 335 608 335 515 C 335 375 250 303 90 260 L 90 220 C 205 176 320 106 405 28 L 575 672']
HV[0x1E11A][1]=HANG+'L 280 350'
R.S[0x1E11A]=[R.S[0x1E11A][0],HANG+'Q 304 350 304 398']
F.F[0x1E11A]='0 662>490 662>490 38>38 38>38 200;285 662>180 545>180 372>318 372'
OLD27=False
HEAVY=[False]; SOLID={0x1E12C,0x1E105,0x1E116,0x1E147,0x1E149}; PUN={0x2E:['dot 80 0'],0x21:['M 90 672 L 90 212','dot 90 0']}; R.SIGN|={0x2E,0x21}
def src(o,clean=True):
    if HEAVY[0] and o in HV: return HV[o]
    if o in FIX: return FIX[o]
    if o in LMK: return CL.MK[o]
    if clean and chr(o) in EN: return EN[chr(o)]
    if clean and o in PUN: return PUN[o]
    if o in strokes.P and chr(o) not in EN: return strokes.P[o]
    if o in strokes.G: return strokes.G[o][1]
    if o in strokes.M: return strokes.M[o]
    return LT.H[chr(o)]
def paths(o,w,sx=1.0,clean=True,cap=680):
    """Centre lines fitted so the outer edge always sits on the same guide lines, whatever the weight."""
    h=w/2; out=[]; low=chr(o) in LOW
    if o==0x1E14F:
        t=np.linspace(0,2*math.pi,241); out=[(np.c_[405+300*np.sin(t),340+300*np.cos(t)],min(1,58/w),[],'ring')]
        for s in strokes.G[o][1][1:]: p,k=hand.parse(s.split(':',1)[1]); out.append((p.astype(float).copy(),.62,k,'line'))
        return out
    xs=[-400,-180,8,28,452,472,628,712] if chr(o) in LOW|{'b','h'} else [-400,-212,8,28,652,672,815,1100]
    ys=[-400,-208+h if False else -200,0,h,480-h,480,628,720] if chr(o) in LOW|{'b','h'} else [-400,-212,0,h,cap-h,cap,cap+140,cap+425]
    for s in src(o,clean):
        m=1.0
        if s.startswith('dot'): x,y,*f_=map(float,s.split()[1:]); y=(w*.62 if w>=66 else 52) if y<60 else y; out.append((np.array([[x*(sx if o not in LMK else 1),y],[x*(sx if o not in LMK else 1)+.1,y]]),1.5*(f_[0] if f_ else 1),[],'dot')); continue
        if s.startswith('w'): a,s=s.split(':',1); m=float(a[1:])
        p,k=hand.parse(s); p=p.astype(float).copy()
        if o<0x1E000 and o not in LMK and not set('CQ')&set(s):       # straight strokes stay straight: only their ends move to the guide lines
            v=[0,*k,len(p)-1]; y_=np.interp(p[v,1],xs,ys); p[:,0]=np.interp(np.arange(len(p)),v,p[v,0]); p[:,1]=np.interp(np.arange(len(p)),v,y_)
        elif o not in MARK and o not in LMK: p[:,1]=np.interp(p[:,1],xs,ys)
        if o in MARK: p[:,1]+=(cap-680)+max(0,h-40)*.6
        p[:,0]*=sx if o not in MARK and o not in LMK else 1
        ring=np.linalg.norm(p[0]-p[-1])<60 and len(p)>60 and np.ptp(p,0).min()>100
        out.append((p,m,k,'ring' if ring else 'line'))
    return out
def trim(p,ext,rng=95,others=()):
    """Finish a tight curl where it runs level, so it can be cut straight."""
    if ext is None: return p
    q=dens(p,3)
    for end in (0,1):
        q=q[::-1]; n=int(rng/3)
        if len(q)<n*2.4 or not isfree(q[-1],others,34): continue
        d=np.gradient(q[-n-3:],axis=0); a=np.unwrap(np.arctan2(d[:,1],d[:,0]))
        if abs(a[-1]-a[0])<math.radians(48): continue
        lv=np.abs(np.sin(a)); i=int(np.argmin(lv+np.arange(len(lv))[::-1]*.0008))
        if lv[i]>.35: continue
        j=len(q)-n-3+i; t=np.array([np.sign(d[i,0]),0.0]); q=q[:j+1]
        if ext>0: q=np.vstack([q,q[-1]+t*np.linspace(0,ext,max(2,int(ext/3)))[1:,None]])
    return q
def level(img,L,cap,low):
    """Flat tops and feet: nothing pokes past the guide lines unless the letter really goes there."""
    P=np.vstack([p for p,*_ in L])
    if P[:,1].min()>-15: img[int((Y1+1)*S_):]=0
    if P[:,1].max()<cap+6: img[:int((Y1-cap-1)*S_)]=0
    return img
S_=2                                                # pixels per font unit
def blank(): return np.zeros((GH*S_,GW*S_),np.uint8)
def P2(p): return np.round((np.c_[p[:,0]-X0,Y1-p[:,1]]*S_-.5)*16).astype(np.int32)
import cairocffi as cairo
def pen_(img): c=cairo.Context(cairo.ImageSurface.create_for_data(memoryview(img.reshape(-1)),cairo.FORMAT_A8,img.shape[1],img.shape[0],img.shape[1])); c.set_antialias(cairo.ANTIALIAS_BEST); c.set_tolerance(.05); c.set_source_rgba(0,0,0,1); return c
def px_(p): return (np.asarray(p,float)[:,0]-X0)*S_,(Y1-np.asarray(p,float)[:,1])*S_
def ring_(c,p):
    x,y=px_(p); c.move_to(x[0],y[0])
    for a,b in zip(x[1:],y[1:]): c.line_to(a,b)
    c.close_path()
def polys(img,L):
    """Many pieces filled as one shape, no seams."""
    c=pen_(img)
    for p in L:
        p=np.asarray(p,float); a=np.sum(p[:,0]*np.roll(p[:,1],-1)-np.roll(p[:,0],-1)*p[:,1]); ring_(c,p if a>0 else p[::-1])
    c.fill()
def disc(img,q,r): c=pen_(img); x,y=px_(np.asarray(q,float).reshape(1,2)); c.arc(x[0],y[0],r*S_,0,2*math.pi); c.fill()
def quads(l,r): 
    out=[]
    for i in range(len(l)-1):
        q=np.array([l[i],l[i+1],r[i+1],r[i]]); d1=np.cross(q[1]-q[0],q[2]-q[1]) if False else 0; out+=[q[:3],q[[0,2,3]]]
    return out
def fillpoly(img,g,v=255):
    for q in (g.geoms if hasattr(g,'geoms') else [g]):
        if q.is_empty or q.geom_type!='Polygon': continue
        c=pen_(img); c.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        for r in [q.exterior,*q.interiors]: ring_(c,np.array(r.coords))
        c.fill()
def slits(lines,R_,g,ln=21):
    """Hairline gaps kept between strokes that run side by side, so heavy letters stay readable."""
    z=np.ones((GH//2,GW//2),np.uint8)
    for p in lines: cv2.polylines(z,[np.round(np.c_[p[:,0]-X0,Y1-p[:,1]]/2*16).astype(np.int32)],False,0,1,cv2.LINE_8,4)
    D,(iy,ix)=edt(z,return_indices=True); yy,xx=np.mgrid[:z.shape[0],:z.shape[1]]; u=iy-yy; v=ix-xx; r=np.zeros(z.shape,np.uint8); D2=D*2
    for dy,dx in ((0,1),(1,0)):
        a=(slice(0,z.shape[0]-dy),slice(0,z.shape[1]-dx)); b=(slice(dy,None),slice(dx,None))
        cos=(u[a]*u[b]+v[a]*v[b])/np.maximum(D[a]*D[b],1e-6); ok=(cos<-.55)&(D2[a]>1)&(D2[a]<R_+g/2+4); r[a]|=ok
    n,lb=cv2.connectedComponents(cv2.dilate(r,np.ones((3,3),np.uint8)),connectivity=8)       # a gap that runs into a join is not a gap
    sz=np.zeros((n,4)); st_=cv2.connectedComponentsWithStats(cv2.dilate(r,np.ones((3,3),np.uint8)),connectivity=8)[2]; big=np.hypot(st_[:,2],st_[:,3])>ln
    low=np.full(n,99.0); np.minimum.at(low,lb.ravel(),np.where(r.ravel()>0,D2.ravel(),99)); r=((low[lb]>g/2+7)&big[lb]&(r>0)).astype(np.uint8)
    k=max(1,int(round(g/2/2))); r=cv2.dilate(r,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1)))
    return cv2.resize(r*255,(GW*S_,GH*S_),interpolation=cv2.INTER_LINEAR)
def soften(m,s): return cv2.LUT(cv2.GaussianBlur(m,(0,0),s*S_),np.clip((np.arange(256)-127.5)*2.2*max(1,s/2)+127.5,0,255).astype(np.uint8)) if s else m
def mono(o,w,sx=1,round_=False,gap=0,cap=680,mw=None,smooth=0,clean=True,tr=None):
    if o==0x1E14F: w,sx,gap=min(w,84),1,0
    w=w*.82 if w>90 and 0x1E137<=o<=0x1E13B else w; HEAVY[0]=w>90; img=blank(); L=paths(o,w,sx,clean,cap); HEAVY[0]=False; ls=[]
    if round_ and o==0x1E12A: a_=L[1]; L[1]=(a_[0][a_[0][:,0]<=a_[0][:,0].max()-w*.42],)+a_[1:]
    for p,m,k,t in L:
        p0=p; ww=w*m*((mw or .92)*(.70 if o in (0x1E133,0x1E136) else 1) if o in MARK else (mw or .92) if o in LMK else 1)
        if t=='dot':
            x,y=p[0]; r=w*.62*m/1.5*(.92 if o in LMK else 1)
            if round_ or o==0x2022: disc(img,(x,y),r)
            else: fillpoly(img,Point(x,y).buffer(r*1.38,quad_segs=1).buffer(0) if False else Polygon([(x-r,y-r),(x+r,y-r),(x+r,y+r),(x-r,y+r)]))
            continue
        if len(p)>2 and np.linalg.norm(p[-1]-p[0])<8 and m>1 and t=='line' and np.ptp(p,0).max()<12: 
            c=p.mean(0); disc(img,c,ww*.42); continue
        if t=='line' and o not in MARK and o not in LMK and o!=0x1E14F and not (o==0x1E146 and p0 is L[1][0]): p=trim(p,tr,95,[x for x,*_ in L if x is not p0])
        if t=='ring': g=LineString(p).buffer(ww/2)
        elif o<0x1E000 and o not in LMK and len(p)>3:
            q=p; clip=[]
            for end in (0,1):
                q=q[::-1]; d=unit_(q[-1]-q[-3]); y=q[-1,1]
                if (.5<abs(d[1])<.985 or round_ and abs(d[1])>.5) and chr(o) not in '×*<>^«»‹›%#/' and True and min(abs(y-g_) for g_ in ((0,cap,480,720,-190) if round_ else (0,cap,480)))<4 and np.abs((q[-9:,0]-q[-1,0])*d[1]-(q[-9:,1]-y)*d[0]).max()<.5: q=np.vstack([q,q[-1]+d*ww]); clip.append((y,np.sign(d[1])))
            g=LineString(q).buffer(ww/2,cap_style='round' if round_ else 'flat',join_style='round' if round_ else 'mitre',mitre_limit=2.2)
            for y,sg in clip: g=g.intersection(Polygon([(-900,y),(2500,y),(2500,y-sg*2000),(-900,y-sg*2000)]))
        else: g=LineString(p).buffer(ww/2,cap_style='round' if round_ else 'flat',join_style='round' if round_ else 'mitre',mitre_limit=2.2)
        fillpoly(img,g); ls.append(p)
    if o not in MARK and o not in LMK and o!=0x1E14F: img=level(img,L,cap,0)
    if gap and o not in MARK and o>0x1E000 and o not in SOLID: img=cv2.subtract(img,slits(ls,w/2,gap))
    return soften(img,smooth)
def dens(p,step=5):
    q,_=hand.resample(p,step); return q
def angle(q):
    d=np.gradient(q,axis=0); return np.unwrap(np.arctan2(d[:,1],d[:,0]))
def sm(v,k):
    k=min(int(k)|1,max(1,(len(v)-1)|1)); 
    if k<3: return v
    w=np.hanning(k+2)[1:-1]; w/=w.sum(); return np.convolve(np.pad(v,k//2,mode='edge'),w,mode='valid')[:len(v)]
def ribbon(img,q,h,ends=(False,False)):
    a=angle(q); n=np.c_[-np.sin(a),np.cos(a)]; kk=sm(np.gradient(a)/np.maximum(np.r_[np.hypot(*np.diff(q,axis=0).T),5.0],.5),9); lim=.94/np.maximum(np.abs(kk),1e-5); hl=np.where(kk>0,np.minimum(h,lim),h); hr=np.where(kk<0,np.minimum(h,lim),h); l=q+n*hl[:,None]; r=q-n*hr[:,None]; s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; T=s[-1]
    polys(img,quads(l,r)); return
    for i in range(len(q)):
        if (s[i]>=h[i]*.98 or ends[0]) and (T-s[i]>=h[i]*.98 or ends[1]): cv2.circle(img,tuple(P2(q[i:i+1])[0]),int(h[i]*16*S_),255,-1,cv2.LINE_AA,4)
def split(p,k):
    c=[0]+list(k)+[len(p)-1]; return [p[a:b+1] for a,b in zip(c,c[1:]) if b-a>1]
def isfree(e,others,d=42): return all(np.linalg.norm(o-e,axis=1).min()>d for o in others)
def unit_(v): return v/(np.hypot(*v)+1e-9)
def disk_(r): k=int(round(r*S_)); return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1))
PLAIN=set('+-–—=−×÷<>*/\\[]|#^_~«»‹›(){}@%¬°©®™"\'·•…:;,.!‘’“”‚„'); PLAIN_ST={('t',0),('t',1),('f',1),('đ',2),('ħ',2),('Ħ',3),('ł',1),('Ł',1),('ø',1),('Ø',1),('ð',2),('ð',1),('Ð',2),('Đ',2),('4',0),('1',0),('7',0),('Q',1),('$',1),('¢',1),('&',0),('€',1),('€',2),('£',1),('¥',3),('¥',4),('¶',0),('¶',1),('¶',2),('A',1),('Æ',2),('ª',0),('ª',1),('ẞ',1)}
THINUP=set('AMNVWXYKvwxykÆ')
def comma(img,x,y,kind,turn=False):
    """A drop with a tail; its head sits on (x,y)."""
    if kind=='carved': p=np.array([[-34,52],[46,52],[-34,-108]],float)
    else:
        t=np.linspace(0,1,20)[:,None]; b=lambda a,b_,c,d:(1-t)**3*np.array(a)+3*(1-t)**2*t*np.array(b_)+3*(1-t)*t*t*np.array(c)+t**3*np.array(d)
        p=np.vstack([b((47,0),(52,-52),(24,-104),(-40,-128)),b((-46,-116),(-10,-94),(8,-66),(4,-40)),[[-20,0]]])
    q=[p]; s=-1 if turn else 1; polys(img,[np.array([x,y])+s*p]); 
    if kind!='carved': disc(img,(x,y),47)
def nibbed(o,kind,sx=1.0):
    """Book and Carved: thick and thin strokes with finished ends."""
    HEAVY[0]=kind=='carved' and o==0x1E11A; img=blank(); L=paths(o,40 if kind=='book' else 62,sx); HEAVY[0]=False; mk=o in MARK or o in LMK; en=chr(o) in EN and o<0x1E000
    pl=chr(o) in PLAIN and o<0x1E000; ch=chr(o)
    if ch in ",;‚„‘’“”":
        if ch in ',;‚„': [comma(img,85+i*150,(48 if kind=='book' else 40),kind) for i in range(2 if ch=='„' else 1)]
        else: [comma(img,85+i*150,(630 if ch in '’”' else 560),kind,ch in '‘“') for i in range(2 if ch in '“”' else 1)]
        if ch==';': (disc(img,(85,400),50) if kind=='book' else polys(img,[np.array([[85,460],[145,400],[85,340],[25,400]])]))
        return soften(img,1.0)
    if ch=='•': disc(img,(130,330),92); return soften(img,1.0)
    L=[((trim2(p,40,True,True,[x for x,*_ in L if x is not p]) if kind=='book' else p if (o==0x1E146 and p is L[1][0]) else trim(p,14,95,[x for x,*_ in L if x is not p])) if t=='line' and not mk and o!=0x1E14F and not k else p,m,k,t) for p,m,k,t in L]; pts=[p for p,*_ in L]
    thin,thick=(17,40) if kind=='book' else (28,45)
    if mk or o in LMK: thin,thick=thin*.95+3,thick*.78
    if pl and ch not in '(){}@%©®™!"\'': thin=thick=thick*(.62 if kind=='book' else .75)
    if o==0x1E14F: thin,thick=thin*.7,thick*.55
    for i,(p,m,k,t) in enumerate(L):
        if t=='dot' or np.ptp(p,0).max()<12:
            c=p.mean(0); r=(52 if t=='dot' else 40)*(.86 if o in LMK else 1)
            if kind=='carved': s=r*1.15; polys(img,[c+np.array([[0,s],[s,0],[0,-s],[-s,0]])])
            else: disc(img,c,r)
            continue
        parts=split(p,k); mm=m if m<1 else 1
        if len(k) and t=='line' and not mk and o!=0x1E14F: parts=[trim2(q,38 if kind=='book' else 60,j==0,j==len(parts)-1,[x for z,x in enumerate(pts) if z!=i]) for j,q in enumerate(parts)]
        E_={}
        for j,q in enumerate(parts):
            q=dens(q)
            if len(q)<4: continue
            a=angle(q); h=(thin+(thick-thin)*np.abs(np.sin(a-math.radians(16)))**1.35)*mm; h=sm(h,31); s=np.arange(len(q))*5.0; T=s[-1]
            st=q[-1]-q[0]; bend=np.abs((q[:,0]-q[0,0])*st[1]-(q[:,1]-q[0,1])*st[0]).max()/max(1,np.hypot(*st))
            if en and ch in THINUP and bend<3:
                if (abs(st[0])>30 and st[0]*st[1]>0) or (abs(st[0])<5 and (ch=='N' or ch=='M' and j==0)): h=np.full(len(q),thin*(1.35 if kind=='book' else 1.05)*mm)
                elif abs(st[1])>60: h=np.full(len(q),thick*.97*mm)
            if 0<j<len(parts)-1 and T<80 and not en: h=np.full(len(q),thin*1.0)       # a short link between two bowls stays slim
            E_[j,0]=(unit_(q[1]-q[0]),h[0]); E_[j,1]=(unit_(q[-1]-q[-2]),h[-1]); cuts=[]
            others=[x for z,x in enumerate(pts) if z!=i]; first=j==0 and t!='ring'; last=j==len(parts)-1 and t!='ring'
            for end in (0,1):
                if not (first if end==0 else last): continue
                e=q[0] if end==0 else q[-1]
                if not isfree(e,others,46): continue
                if en and T>400 and np.linalg.norm((q[:-60] if end==1 else q[60:])-e,axis=1).min()<(80 if kind=='carved' else 46): continue
                d=q[0]-q[min(4,len(q)-1)] if end==0 else q[-1]-q[-min(5,len(q))]; d=d/np.linalg.norm(d); u=s if end==0 else T-s; hh=h[0 if end==0 else -1]
                if o==0x21 or pl or (ch,i) in PLAIN_ST: continue
                if kind=='carved': h=h*(1+(.62 if not mk and not (en and bend<3 and abs(d[1])<.93 and abs(d[0])<.93) else .3)*np.exp(-(u/52)**1.3)); cuts.append((e,d,1.62*hh)); continue
                if mk: h=h*(.72+.28*np.clip(u/40,0,1)); continue
                dg=en and (bend<3 or ch=='y' and end==0) and abs(d[1])>.55; vert=abs(d[1])>.93 or dg; hor=abs(d[0])>.95; base=e[1]<30; top=e[1]>640 or (en and (abs(e[1]-480)<12 or e[1]>690))
                far=q[0 if end==1 else -1]; turn=abs(a[-1]-a[0]) if T<260 else abs((a[-1]-a[-52]) if end==1 else (a[51]-a[0]))
                if vert and (base or top):
                    y=(0 if e[1]>-20 else e[1]) if base else e[1]; sg=1 if base else -1; x=e[0]; hb=hh/max(.6,abs(d[1])) if dg else hh; W_=hb+42; H_=20
                    two=ch.isupper() or ch.isdigit() or abs(d[1])<.985 or ch=='¥'; lft=W_ if not(en and base and ch in 'adu') else hb; rgt=W_ if base or not en or two else hb; tt=np.linspace(0,1,14); tl=(d[0]/d[1] if dg else 0); cuts.append((np.array([x,y],float),np.array([0.,-sg]),hb+60)) if dg else None; H_=16 if dg else 20
                    c_=[(x-lft,y)]+[(x-hb+tl*sg*(H_+v*44)-(lft-hb)*(1-v)**2.4,y+sg*(H_+v*44)) for v in tt]+[(x+hb+tl*sg*(H_+v*44)+(rgt-hb)*(1-v)**2.4,y+sg*(H_+v*44)) for v in tt[::-1]]+[(x+rgt,y)]
                    fillpoly(img,Polygon(c_).buffer(0))
                elif not isfree(e,others,74): continue
                elif turn<math.radians(40) and (hor or vert):                # straight arms end in a small wedge
                    w_=np.array([-d[1],d[0]]); v=np.linspace(0,1,12); H_=16; ext=36
                    side=lambda sg:[e-d*(H_+x*40)+w_*sg*(hh+ext*(1-x)**2.2) for x in v]
                    fillpoly(img,Polygon([e+w_*(hh+ext)]+side(1)+side(-1)[::-1]+[e-w_*(hh+ext)]).buffer(0))
                elif en:                                                      # English curls swell into a drop
                    R_=33; w_=np.array([-d[1],d[0]]); z=q[min(18,len(q)-1)]-e if end==0 else q[-min(19,len(q))]-e; sd=w_ if w_@z>0 else -w_; ex=2*max(0,R_-hh)*np.exp(-(u/40)**2); nn=np.c_[-np.sin(a),np.cos(a)]; nn*=np.sign(np.sum(nn*sd,1))[:,None]; nn=np.where((u<150)[:,None],nn,0)
                    q=q+nn*(ex/2)[:,None]; h=h+ex/2; disc(img,q[0] if end==0 else q[-1],R_)
                else:                                                         # curls end in a ball
                    r=35; w_=np.array([-d[1],d[0]]); z=q[min(18,len(q)-1)]-e if end==0 else q[-min(19,len(q))]-e; sd=w_ if w_@z>0 else -w_
                    h=h*(.66+.34*np.clip(u/46,0,1)); c=e+sd*max(0,r-hh)*.9; disc(img,c,r)
            if cuts:
                t_=blank(); ribbon(t_,q,h)
                for e,d,w_ in cuts:
                    n_=np.array([-d[1],d[0]]); z_=blank(); polys(z_,[np.array([e+n_*(w_+9),e+n_*(w_+9)+d*34,e-n_*(w_+9)+d*34,e-n_*(w_+9)])]); t_=cv2.subtract(t_,z_)
                np.maximum(img,t_,out=img)
            else: ribbon(img,q,h)
        if len(parts)>1 and t!='ring':
            for j,c in enumerate(k):
                if (j,1) not in E_ or (j+1,0) not in E_: disc(img,p[c],thin*mm); continue
                (d1,h1),(d2,h2)=E_[j,1],E_[j+1,0]; D=abs(d1[0]*d2[1]-d1[1]*d2[0]); disc(img,p[c],min(h1,h2))
                if D>.62:
                    A=np.array([[-d1[1],d1[0]],[-d2[1],d2[0]]]); polys(img,[np.array([p[c]+np.linalg.solve(A,[u*h1,v*h2]) for u,v in ((1,1),(1,-1),(-1,-1),(-1,1))])])
    if kind=='book' and not mk: img=level(img,L,680,0)
    elif kind=='carved' and not mk and np.vstack([p for p,*_ in L])[:,1].min()>-15: img[int((Y1+1)*S_):]=0
    if kind=='carved' and en and ch in 'AMN4': img[:int((Y1-681)*S_)]=0
    img=cv2.morphologyEx(img,cv2.MORPH_CLOSE,disk_(5))
    if kind=='book': img=cv2.morphologyEx(img,cv2.MORPH_OPEN,disk_(4))
    return soften(img,1.0)
def trim2(q,am,a,b,others=()):
    z=dens(q,4); n=20
    for end in (0,1):
        z=z[::-1]
        if not (a if end==0 else b) or len(z)<n*2.6 or not isfree(z[-1],others,34): continue
        g=np.unwrap(np.arctan2(*np.gradient(z[-n:],axis=0).T[::-1]))
        if abs(g[-1]-g[0])>math.radians(48): z=z[:-int(am/4)]
    return z
WF={'ª':.55,'*':.58,'™':.66,'®':.72,'©':.72,'%':.8,'º':.7,'°':.75,'@':.82,'§':.85,'ð':.85,'&':.9,'¶':.8,'#':.85,'$':.9,'€':.92,'¥':.88,'£':.95}
FUTB={'R':'38 0>38 662>480 662>480 290>38 290;262 290>478 0','Q':'o38 662>500 662>500 38>38 38;352 232>560 -44'}
BD='38 0>38 662>360 662>480 542>480 158>360 38>38 38'
FUTX={**{o:LT.GM[o] for o in LMK if o in LT.GM},0xF001:LT.GM['alt'],0xF002:LT.GM['turn']}
def fut(o,w,xs,r,cap=700,gap=0,smooth=0,ret=False):
    """Built from the squared skeleton of NPH Future, re-weighted."""
    ch=chr(o); w=w*(1-(1-WF.get(ch,1))*(1 if w>100 else .4))
    if ch=='•': img=blank(); disc(img,(130,330),95); return img
    spec=FUTX.get(o) or F.F.get(o) or F.SG.get(o) or F.MK.get(o) or F.PN.get(o) or LT.G.get(ch); mk=o in F.MK or o in LMK; h=w/2; img=blank(); ls=[]
    if o==0x1E14F: 
        from shapely import affinity as AF; fillpoly(img,AF.scale(F.body(o),xs/1.14,1,origin=(0,0))); return img
    fx=lambda v:v*xs if not mk else v
    ymap=lambda y: y if mk else float(np.interp(y,[-300,-180,0,38,662,700,840,1100],[-300,-190,0,h,cap-h,cap,cap+130,cap+390]))
    for s in spec.split(';'):
        ring=s.startswith('o'); dot=s.startswith('#'); q=[]
        for t in s.lstrip('o#=').split('>'):
            st='*' if t.startswith('*') else ''; x,y=map(float,t.lstrip('*').split()); q.append((st,fx(x)+(0 if mk else h-38*xs if x>=38 else 0),ymap(y)+(cap-700+w*.12 if mk else 0)))
        ww=w*(.6 if mk else 1)
        if dot: x,y=q[0][1:]; e=ww*.62; fillpoly(img,Polygon([(x-e,y-e),(x+e,y-e),(x+e,y+e),(x-e,y+e)])); continue
        sp=('o' if ring else '')+'>'.join(f'{"*" if r<1 else a}{x:.2f} {y:.2f}' for a,x,y in q); p,_=F.path(sp,min(r,40) if mk else r,1.0)
        g=(LinearRing(p[:-1]) if ring else LineString(p)).buffer(ww/2,cap_style='flat',join_style='mitre',mitre_limit=2.4); fillpoly(img,g); ls.append(p)
    if not mk and ls and (o>0x1E000 or ch.isalnum()): img=level(img,[(p,) for p in ls],cap,0)
    if gap and not mk: img=cv2.subtract(img,slits([dens(p) for p in ls],w/2,gap))
    return soften(img,smooth)
def nibhull(img,q,poly):
    polys(img,[cv2.convexHull(np.vstack([poly+a,poly+b]).astype(np.float32))[:,0] for a,b in zip(q,q[1:])] if len(q)>1 else [poly+q[0]])
def rnib(a,b,deg,n=28,pw=3.2):
    t=np.linspace(0,2*np.pi,n,endpoint=False); x=np.sign(np.cos(t))*np.abs(np.cos(t))**(2/pw)*a; y=np.sign(np.sin(t))*np.abs(np.sin(t))**(2/pw)*b; r=math.radians(deg); return np.c_[x*math.cos(r)-y*math.sin(r),x*math.sin(r)+y*math.cos(r)]
def written(o,seed,nib,loose=.8,sl=.06,gap=0,rad=40):
    B.paths(chr(o)); ls,lean=R.lines(o,seed,loose); img=blank(); mk=o in MARK; L=[]
    for p,m,u,ph in ls:
        q=dens(p,6); q=np.c_[q[:,0]+(sl+lean*.5)*q[:,1],q[:,1]+(18 if mk else 0)]; L.append(q); nibhull(img,q,nib*(.72 if mk else 1)*(min(m,1.25)))
    if gap and not mk: img=cv2.subtract(img,slits(L,rad,gap,40 if o!=0x1E14E else 18))
    return img
def bubble(o): return mono(o,132,1.2,True,40,cap=760,mw=.62,smooth=3,tr=6)
def hollow(m,t):
    M=(m>127).astype(np.uint8); d=cv2.distanceTransform(M,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)-.5; inner=np.clip((d-t*S_)*127+127.5,0,255).astype(np.uint8); return cv2.subtract(m,cv2.GaussianBlur(inner,(0,0),1.2))
F35=["M 330 720 C 372 712 392 690 392 650 C 392 580 292 500 94 452","M 94 440 L 470 440 C 270 400 96 300 96 172 C 96 70 170 28 300 28 C 440 28 496 68 496 140 C 496 210 466 238 432 238 Q 402 238 402 205"]
def obase(o):
    if o==0x1E122:
        FIX[o]=F35
        try: return bubble(o)
        finally: FIX.pop(o)
    return bubble(o) if o in MARK or o>0x1E000 else mono(o,112,1.12,True,0,smooth=2)
def ringed(o,t=21):
    m=obase(o); return hollow(m,t)
def blk(o):
    if o<0x1E000 and chr(o) in FUTB: FUTX[o]=FUTB[chr(o)]
    if chr(o) in 'DÐĐ' and o<0x1E000: FUTX[o]=BD+('' if chr(o)=='D' else ';-60 350>230 350')
    if o==0x1E122: FUTX[o]='425 712>38 560>38 490>*412 490>38 270>38 38>490 38>490 215>350 215'
    else: FUTX.pop(0x1E122,None)
    return fut(o,136,1.24,.01,cap=800,gap=30 if o in (0x1E119,0x1E149,0x1E10C,0x1E125) else 0,smooth=1.2)
def narrow(o):
    if o==0x1E122: FUTX[o]='255 716>372 716>372 600>38 506>38 440>*438 440>38 235>38 38>490 38>490 250>365 250'
    return fut(o,70,.66,58,gap=0)
def cast(o,dep=78,hair=13):
    m=blk(o)
    return shade(m,dep,hair)
def shade(m,dep,hair):
    """Everything the letter sweeps over when it slides down and to the right, minus the letter and a thin gap around it."""
    e=m.copy(); L=dep*S_; done=0; step=1
    while done<L:
        t=min(step,L-done); q=np.zeros_like(e); q[t:,t:]=e[:-t,:-t]; e=np.maximum(e,q); done+=t; step=done+1
    d=cv2.distanceTransform((m<128).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)-.5; keep=np.clip((d-hair*S_)*127+127.5,0,255).astype(np.uint8); return np.minimum(e,keep)
def tube(o,w=30,back=42):
    img=blank(); back=back if o>0x1E000 else 0; L=paths(o,60); 
    for i,(p,m,k,t) in enumerate(L):
        p=dens(p,4)
        if np.ptp(p,0).max()<12 or t=='dot': disc(img,p.mean(0),w*.75*(m/1.5 if t=='dot' else 1)); continue
        oth=[x for z,(x,*_) in enumerate(L) if z!=i]
        if t!='ring' and o not in MARK:
            for end in (0,1):
                p=p[::-1]
                if len(p)>40 and not isfree(p[-1],oth,36): 
                    p1=p; cut=0
                    while len(p)>30 and cut<16 and not isfree(p[-1],oth,back): p=p[:-1]; cut+=1
                    if cut>=16: p=p1                       # this stroke runs along another one: leave it joined
        elif t=='ring': p=p[:max(8,len(p)-12)]
        if o not in MARK and o!=0x1E14F and not (o==0x1E146 and i==1): p=trim(p,6,95,oth)
        fillpoly(img,LineString(p).buffer(w/2*(.62 if m<1 else 1)))
    return img
STY={
 'obase':dict(f=lambda o,n:obase(o),gap=30,sp=315),'outline':dict(f=lambda o,n:ringed(o),gap=30,sp=315),'shadow':dict(f=lambda o,n:cast(o),gap=78,sp=325),
 'sans':dict(f=lambda o,n:mono(o,72,1.0,tr=24),gap=78,sp=325),
 'light':dict(f=lambda o,n:mono(o,34,1.0,tr=22),gap=90,sp=325),
 'bold':dict(f=lambda o,n:mono(o,120,1.14,gap=32,mw=.68,smooth=1.5,tr=34),gap=52,sp=305),
 'round':dict(f=lambda o,n:mono(o,94,1.06,True,30,mw=.78,smooth=1.5,tr=6),gap=58,sp=315),
 'book':dict(f=lambda o,n:nibbed(o,'book'),gap=62,sp=315),
 'carved':dict(f=lambda o,n:nibbed(o,'carved',1.06),gap=72,sp=355),
 'block':dict(f=lambda o,n:blk(o),gap=42,sp=305),
 'narrow':dict(f=lambda o,n:fut(o,70,.66,58,gap=0,smooth=1),gap=48,sp=245),
 'bubble':dict(f=lambda o,n:bubble(o),gap=44,sp=315),
 'marker':dict(f=lambda o,n:written(o,n+3,rnib(*((56,30) if o!=0x1E14E else (48,27)),42,pw=5),.8,.05,22,42),gap=34,sp=305),
 'chalk':dict(f=lambda o,n:written(o,n+11,rnib(29,27,20,pw=2),.75,.05),gap=70,sp=335),
 'crayon':dict(f=lambda o,n:written(o,n+21,rnib(41,37,30,pw=2),1.15,.0,16,40),gap=56,sp=335),
 'tube':dict(f=lambda o,n:tube(o),gap=92,sp=345)}
@functools.lru_cache(64)
def glyph(st,o,n=0):
    return crop(STY[st]['f'](o,n))
def crop(m):
    ys,xs=np.nonzero(m>127); x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1
    return m[y0-4:y1+4,x0-4:x1+4].copy(),x0-4,y0-4,x0/S_+X0,x1/S_+X0
VAR={'marker','chalk','crayon'}
def layout(st,text,gap=None):
    """[(char, variant, x offset, x position of its left ink edge)], width"""
    out=[];x=0;mid=0;seen={}; g=STY[st]['gap'] if gap is None else gap
    for c in text:
        if c==' ': x+=STY[st]['sp']-g; continue
        o=ord(c); n=seen.get(c,0) if st in VAR else 0; seen[c]=n+1; n%=3; _,_,_,a,b=glyph(st,o,n)
        if o in MARK: out.append((o,n,mid-(a+b)/2)); continue
        out.append((o,n,x-a)); mid=x+(b-a)/2; x+=b-a+g
    return out,x-g
def paste(L,st,o,n,ox,oy,k,mx=None):
    m,x0,y0,_,_=glyph(st,o,n); X=ox+(x0+X0)*k; Y=oy-(Y1-y0)*k; ix,iy=math.floor(X),math.floor(Y); w=int(math.ceil(m.shape[1]*k))+2; h=int(math.ceil(m.shape[0]*k))+2
    ss=2 if k<.5 else 1
    A=np.array([[k*ss,0,(X-ix)*ss],[0,k*ss,(Y-iy)*ss]]); mm=m
    if k*ss<.5: mm=cv2.GaussianBlur(m,(0,0),.32/(k*ss))
    r=cv2.warpAffine(mm,A,(w*ss,h*ss),flags=cv2.INTER_LINEAR); r=cv2.resize(r,(w,h),interpolation=cv2.INTER_AREA) if ss>1 else r
    a,b,c,d=max(iy,0),min(iy+h,L.shape[0]),max(ix,0),min(ix+w,L.shape[1])
    if b>a and d>c: t=L[a:b,c:d]; np.maximum(t,r[a-iy:b-iy,c-ix:d-ix],out=t)
def line(L,st,text,x,y,k,maxw=None,mid=False,gap=None):
    o,w=layout(st,text,gap)
    if maxw: k=min(k,maxw/w)
    if mid: x-=w*k/2
    for c,n,dx in o: paste(L,st,c,n,x+dx*k,y,k)
    return x,x+w*k,k
def grid(L,st,cps,x,y,w,cols,rh,k):
    for i,c in enumerate(cps): _,_,_,a,b=glyph(st,c,0); paste(L,st,c,0,x+(i%cols+.5)*w/cols-(a+b)/2*k,y+(i//cols)*rh,k)
