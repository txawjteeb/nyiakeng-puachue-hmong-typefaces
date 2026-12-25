"""Turns a letter picture (one pixel per font unit) into clean curves: sharp corners, true straight stems, points at the extremes."""
import numpy as np, cv2
from skimage.measure import find_contours
def bez(P,t):
    u=1-t; return (u**3)[:,None]*P[0]+(3*u*u*t)[:,None]*P[1]+(3*u*t*t)[:,None]*P[2]+(t**3)[:,None]*P[3]
def unit(v): return v/(np.hypot(*v)+1e-12)
def fit1(q,ta,tb,it=5):
    """Best cubic through q[0]..q[-1] with fixed end directions."""
    a,b=q[0],q[-1]; L=np.hypot(*(b-a)); d=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))]; t=d/d[-1]; P=None
    for k in range(it):
        u=1-t; b0=u**3; b1=3*u*u*t; b2=3*u*t*t; b3=t**3; A1=b1[:,None]*ta; A2=b2[:,None]*tb; r=q-((b0+b1)[:,None]*a+(b2+b3)[:,None]*b)
        c00=(A1*A1).sum(); c01=(A1*A2).sum(); c11=(A2*A2).sum(); x0=(A1*r).sum(); x1=(A2*r).sum(); D=c00*c11-c01*c01
        if abs(D)>1e-9: al,be=(x0*c11-x1*c01)/D,(c00*x1-c01*x0)/D
        else: al=be=L/3
        if al<L*.02 or be<L*.02 or al>L*2.5 or be>L*2.5: al=be=L/3 if k==0 else max(L*.05,min(L,(al+be)/2 if al>0 and be>0 else L/3))
        P=np.array([a,a+ta*al,b+tb*be,b]); z=bez(P,t); e=z-q
        if k==it-1: break
        d1=3*((u*u)[:,None]*(P[1]-P[0])+(2*u*t)[:,None]*(P[2]-P[1])+(t*t)[:,None]*(P[3]-P[2])); d2=6*(u[:,None]*(P[2]-2*P[1]+P[0])+t[:,None]*(P[3]-2*P[2]+P[1]))
        den=(d1*d1).sum(1)+(e*d2).sum(1); st=np.where(np.abs(den)>1e-9,(e*d1).sum(1)/np.where(np.abs(den)>1e-9,den,1),0); t=np.clip(t-st,0,1); t[0]=0; t[-1]=1
        if (np.diff(t)<0).any(): t=np.maximum.accumulate(t)
    er=np.hypot(e[:,0],e[:,1]); return P,er.max(),int(er.argmax())
def tangent(q,i,k=7):
    a,b=max(0,i-k),min(len(q)-1,i+k); return unit(q[b]-q[a])
def curves(q,ta,tb,tol,out,depth=0):
    if len(q)<4 or np.hypot(*(q[-1]-q[0]))<1.2 and depth>6: out.append(('l',q[-1])); return
    P,e,i=fit1(q,ta,tb)
    if e<=tol or depth>9 or len(q)<9 or (len(q)<20 and e<tol*2): out.append(('c',P[1],P[2],P[3])); return
    i=min(max(i,4),len(q)-5); t=tangent(q,i); curves(q[:i+1],ta,-t,tol,out,depth+1); curves(q[i:],t,tb,tol,out,depth+1)
def corners(p,k=6,deg=30):
    """Indices where the outline really turns, on a closed ring of about one point per unit."""
    n=len(p); a=p-np.roll(p,k,0); b=np.roll(p,-k,0)-p; ang=np.degrees(np.abs(np.arctan2(a[:,0]*b[:,1]-a[:,1]*b[:,0],(a*b).sum(1))))
    a2=p-np.roll(p,3*k,0); b2=np.roll(p,-3*k,0)-p; big=np.degrees(np.abs(np.arctan2(a2[:,0]*b2[:,1]-a2[:,1]*b2[:,0],(a2*b2).sum(1))))
    r=[]; 
    for i in np.nonzero(ang>deg)[0]:
        w=[(i+j)%n for j in range(-k,k+1)]
        if ang[i]>=ang[w].max()-1e-9 and not any(min(abs(i-x),n-abs(i-x))<k for x in r):
            if big[i]<ang[i]*1.55+6: r.append(int(i))                  # a tight round turn keeps turning further out; a corner does not
    return r
def ring(c):
    """Even spacing of one unit around a closed contour."""
    d=np.r_[0,np.cumsum(np.hypot(*np.diff(c,axis=0).T))]; n=max(8,int(round(d[-1]))); s=np.linspace(0,d[-1],n,endpoint=False); return np.c_[np.interp(s,d,c[:,0]),np.interp(s,d,c[:,1])]
def lsline(q):
    m=q.mean(0); u,s,v=np.linalg.svd(q-m,full_matrices=False); d=v[0]; d=d if d@(q[-1]-q[0])>0 else -d; return m,d
def straights(q,minlen=60,tol=.25):
    """Longest straight runs inside an open piece: [(i,j)]"""
    n=len(q); out=[]; i=0
    while i<n-minlen:
        j=i+minlen
        def ok(j): 
            z=q[i:j+1]; d=z[-1]-z[0]; L=np.hypot(*d); return np.abs((z[:,0]-z[0,0])*d[1]-(z[:,1]-z[0,1])*d[0]).max()/L<=tol
        if not ok(j): i+=3; continue
        st=minlen
        while j<n-1:
            k=min(n-1,j+st)
            if ok(k): j=k
            elif st>1: st//=2
            else: break
        out.append((i,j)); i=j+1
    return out
def snap(d,L):
    if abs(d[0])*L<1.2 and abs(d[0])<.03: return np.array([0,np.sign(d[1])])
    if abs(d[1])*L<1.2 and abs(d[1])<.03: return np.array([np.sign(d[0]),0])
    return d
def cross(m1,d1,m2,d2):
    D=d1[0]*d2[1]-d1[1]*d2[0]
    if abs(D)<.12: return None
    t=((m2[0]-m1[0])*d2[1]-(m2[1]-m1[1])*d2[0])/D; return m1+d1*t
def piece(q,tol):
    """One stretch between two corners -> segments, plus the direction lines at both ends."""
    n=len(q); segs=[]
    if n<5: return [('l',q[0],q[-1])]
    cut=min(4,n//5); z=q[cut:n-cut] if n>14 else q; st=straights(z,min(60,max(8,int(len(z)*.75))),.25 if len(z)>=60 else .3); st=[(a+(cut if n>14 else 0),b+(cut if n>14 else 0)) for a,b in st]
    k=0
    for a,b in st:
        a=0 if a<=cut+3 else a; b=n-1 if b>=n-cut-4 else b
        if a>k: segs.append(('c',k,a))
        segs.append(('s',a,b)); k=b
    if k<n-1: segs.append(('c',k,n-1))
    return segs
def outline(p,tol=.55,deg=30):
    p=ring(p); n=len(p); cs=sorted(corners(p,deg=deg)); closed=False
    if not cs: cs=[int(p[:,0].argmin())]; closed=True
    S=[]                                                     # ('s',m,d,pts) or ('c',pts)
    for a,b in zip(cs,cs[1:]+[cs[0]+n]):
        q=p[np.arange(a,b+1)%n]
        for s in piece(q,tol):
            if s[0]=='l': S.append(('s',*(lambda m,d:(m,snap(d,np.hypot(*(q[-1]-q[0])))))(*lsline(q)),q)); continue
            z=q[s[1]:s[2]+1]
            if s[0]=='s':
                e=min(5,len(z)//6); w=z[e:len(z)-e] if len(z)>12 else z; m,d=lsline(w); S.append(('s',m,snap(d,np.hypot(*(z[-1]-z[0]))),z))
            elif len(z)>1: S.append(('c',None,None,z))
        S.append(('|',))                                     # corner
    if closed: S.pop()
    # drop corner marks into joints
    seg=[]; cor=[]
    for s in S:
        if s[0]=='|': cor[-1]=True
        else: seg.append(s); cor.append(False)
    m=len(seg); J=[None]*m                                   # joint after segment i
    for i in range(m):
        a,b=seg[i],seg[(i+1)%m]; e=a[3][-1]
        if a[0]=='s' and b[0]=='s':
            x=cross(a[1],a[2],b[1],b[2]); J[i]=x if x is not None and np.hypot(*(x-e))<6 else e
        elif a[0]=='s': J[i]=a[1]+a[2]*((e-a[1])@a[2])
        elif b[0]=='s': J[i]=b[1]+b[2]*((e-b[1])@b[2])
        else: J[i]=e
        if cor[i] and J[i] is e and a[0]!=b[0]: pass
    out=[J[m-1]]
    for i in range(m):
        s=seg[i]; a,b=J[i-1],J[i]
        if s[0]=='s':
            if np.hypot(*(b-a))>.4: out.append(('l',b))
            continue
        q=s[3].copy(); q[0]=a; q[-1]=b
        if len(q)<5: out.append(('l',b)); continue
        pr,nx=seg[i-1],seg[(i+1)%m]
        ta=pr[2] if pr[0]=='s' and not cor[i-1] else tangent(q[1:] if len(q)>8 else q,0,6); tb=-nx[2] if nx[0]=='s' and not cor[i] else -tangent(q[:-1] if len(q)>8 else q,len(q)-1 if len(q)<=8 else len(q)-2,6)
        if closed and m==1: ta=np.array([0,np.sign(tangent(q,3,3)[1])]); tb=-ta
        # split at the extremes
        d=np.gradient(q,axis=0); w=9 if len(q)>30 else 3
        if len(q)>w: d=np.c_[np.convolve(d[:,0],np.ones(w)/w,'same'),np.convolve(d[:,1],np.ones(w)/w,'same')]
        ks=[]
        for ax in (0,1):
            g=np.sign(d[:,ax]); z=np.nonzero(g[1:]*g[:-1]<0)[0]
            for k in z:
                if 10<k<len(q)-11 and all(abs(k-x)>10 for x,_ in ks): t=np.zeros(2); t[1-ax]=np.sign(tangent(q,k,4)[1-ax]); ks.append((int(k)+1,t))
        ks.sort(key=lambda x:x[0]); pt=[(0,ta)]+ks+[(len(q)-1,None)]
        for (k0,t0),(k1,t1) in zip(pt,pt[1:]): curves(q[k0:k1+1],t0,tb if t1 is None else -t1,tol,out)
    return out
def area(c):
    v=np.array([c[0]]+[s[-1] for s in c[1:]]); return np.sum(v[:,0]*np.roll(v[:,1],-1)-np.roll(v[:,0],-1)*v[:,1])/2
def trace(m,x0,y1,tol=.55,turd=60,deg=30,S=1):
    """mask, x of its left pixel, y of its top pixel -> closed contours in font units, dark side on the right (outer ones clockwise)."""
    m=np.pad(m,4).astype(np.float32); m=cv2.GaussianBlur(m,(0,0),.55*S); out=[]
    for c in find_contours(m,127.5,positive_orientation='high'):
        c=np.c_[(c[:,1]-4+.5)/S+x0,y1-(c[:,0]-4+.5)/S]
        if abs(np.sum(c[:-1,0]*c[1:,1]-c[1:,0]*c[:-1,1])/2)<turd: continue
        out.append(outline(c[::-1],tol,deg))
    return out
def rough(m,x0,y1,step=6.0,turd=40,S=1):
    """For grainy styles: rings of control points."""
    m=np.pad(m,3).astype(np.float32); out=[]
    for c in find_contours(m,127.5,positive_orientation='high'):
        c=np.c_[(c[:,1]-3+.5)/S+x0,y1-(c[:,0]-3+.5)/S][::-1]
        if abs(np.sum(c[:-1,0]*c[1:,1]-c[1:,0]*c[:-1,1])/2)<turd: continue
        d=np.r_[0,np.cumsum(np.hypot(*np.diff(c,axis=0).T))]; n=max(5,int(round(d[-1]/step))); s=np.linspace(0,d[-1],n,endpoint=False); out.append(np.c_[np.interp(s,d,c[:,0]),np.interp(s,d,c[:,1])])
    return out
