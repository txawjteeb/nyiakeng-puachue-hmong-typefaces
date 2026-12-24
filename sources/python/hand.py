"""Right-handed handwriting pen model (v0.2)."""
import math, re, random
import numpy as np, cv2
from skimage.measure import find_contours

SLANT = 0.215            # about 12 degrees, a common right-hander's slant
STEP = 4.0
SC = 2.0; X0, Y1 = -700, 1250
W, H = int(1900*SC), int(1700*SC)

def parse(path):
    """Return polyline points and the indices of true corners."""
    tok = re.findall(r'[MLQC]|-?\d+(?:\.\d+)?', path)
    i, cur, pts, corners, tin = 0, None, [], [], None
    def num(n):
        nonlocal i
        v = [float(t) for t in tok[i:i+n]]; i += n
        return [np.array(v[k:k+2]) for k in range(0, n, 2)]
    def unit(v): return v/(np.linalg.norm(v)+1e-9)
    while i < len(tok):
        c = tok[i]; i += 1
        if c == 'M': cur = num(2)[0]; pts.append(cur); continue
        if c == 'L':
            p, = num(2); seg = [cur+(p-cur)*t for t in np.linspace(0, 1, max(3, int(np.linalg.norm(p-cur)/3)))[1:]]
            a = unit(p-cur); b = a
        elif c == 'Q':
            q, p = num(4); seg = [(1-t)**2*cur+2*(1-t)*t*q+t*t*p for t in np.linspace(0, 1, 50)[1:]]
            a, b = unit(q-cur), unit(p-q)
        else:
            q, r, p = num(6)
            seg = [(1-t)**3*cur+3*(1-t)**2*t*q+3*(1-t)*t*t*r+t**3*p for t in np.linspace(0, 1, 110)[1:]]
            a, b = unit(q-cur), unit(p-r)
        if tin is not None and float(np.dot(tin, a)) < math.cos(math.radians(38)): corners.append(len(pts)-1)
        pts += seg; tin = b; cur = p
    return np.array(pts), corners

def resample(p, step):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = np.linspace(0, d[-1], max(3, int(d[-1]/step)+1))
    return np.c_[np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])], d

def relax(p, amax, curl_guard=True):
    """Diffuse the line so boxy turns become round; small curls are protected."""
    n = len(p)
    if n < 5: return p
    s = np.arange(n)*STEP
    end = np.minimum(s, s[::-1])
    k = np.zeros(n)
    d1 = np.gradient(p, axis=0); d2 = np.gradient(d1, axis=0)
    k = np.abs(d1[:, 0]*d2[:, 1]-d1[:, 1]*d2[:, 0])/(np.linalg.norm(d1, axis=1)**3+1e-9)
    k = np.convolve(np.pad(k, 6, mode='edge'), np.ones(13)/13, mode='valid')
    a = np.clip(end/170, 0.02, 1)**1.3/(1+(k*52)**4)
    a = 0.48*np.convolve(np.pad(a, 6, mode='edge'), np.ones(13)/13, mode='valid')
    N = int((min(amax, n*STEP/9)/STEP)**2)
    q = p.copy()
    for _ in range(N):
        q[1:-1] += a[1:-1, None]*(q[:-2]-2*q[1:-1]+q[2:])
    return q

def soften(p, sigma):
    """Light uniform smoothing, ends held in place (rounds true corners)."""
    n = len(p); q = p.copy()
    for _ in range(int((sigma/STEP)**2)): q[1:-1] += 0.48*(q[:-2]-2*q[1:-1]+q[2:])
    return q

def centerlines(strokes):
    """Rounded pen paths, rescaled so the letter keeps its original size."""
    raw, out, mul = [], [], []
    for st in strokes:
        m = 1.0
        if st.startswith('w'): h, st = st.split(':', 1); m = float(h[1:])
        p, corners = parse(st)
        cuts = [0]+corners+[len(p)-1]; parts = []
        for a, b in zip(cuts, cuts[1:]):
            if b <= a: continue
            r, _ = resample(p[a:b+1], STEP); parts.append(relax(r, 46))
        q = np.vstack([parts[0]]+[x[1:] for x in parts[1:]])
        raw.append(p); out.append(soften(q, 14 if len(q) > 20 else 1)); mul.append(m)
    A, B = np.vstack(raw), np.vstack(out)
    for ax in (0, 1):
        la, ha, lb, hb = A[:, ax].min(), A[:, ax].max(), B[:, ax].min(), B[:, ax].max()
        if hb-lb > 40:
            f = (ha-la)/(hb-lb)
            for q in out: q[:, ax] = la+(q[:, ax]-lb)*f
    return out, mul

def write(strokes, width, seed, loose=1.0, small=False):
    """One act of writing: returns [(points, radii)] with slant and natural slips."""
    r = random.Random(seed); g = lambda s: max(-1.8*s, min(1.8*s, r.gauss(0, s)))
    lines, mul = centerlines(strokes)
    A = np.vstack(lines); cx, cy = (A[:, 0].min()+A[:, 0].max())/2, (A[:, 1].min()+A[:, 1].max())/2
    hw = max(60, (A[:, 0].max()-A[:, 0].min())/2)
    q = 0.4 if small else 1.0
    rot = math.radians(g(1.1)*loose*q); sx, sy = 1+g(.028)*loose, 1+g(.02)*loose
    drop = g(9)*loose*q; lean = g(.022)*loose
    res = []
    for k, (p, m) in enumerate(zip(lines, mul)):
        p, _ = resample(p, STEP); n = len(p); s = np.arange(n)*STEP; L = s[-1]
        x, y = p[:, 0].copy(), p[:, 1].copy()
        # slow drift of the hand along the stroke
        d = np.gradient(p, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True)+1e-9
        amp = min(1, L/420)*loose
        off = sum(a*amp*np.sin(s/(l*r.uniform(.8, 1.25))*2*math.pi+r.uniform(0, 6.28)) for a, l in ((6.0, 620), (2.6, 300)))
        x += -d[:, 1]*off; y += d[:, 0]*off
        # each stroke lands a touch off target
        x += g(3.5)*loose*q; y += g(3.5)*loose*q
        # scale and rotate the whole letter
        dx, dy = (x-cx)*sx, (y-cy)*sy
        x = cx+dx*math.cos(rot)-dy*math.sin(rot); y = cy+dx*math.sin(rot)+dy*math.cos(rot)+drop
        # wrist arc of a right hand: stems bow, cross-strokes climb to the right
        if not small:
            t = (y-340)/340; u = (x-cx)/hw
            x = x+15*np.clip(t, -1.7, 1.7)**2
            y = y+0.035*(x-cx)-7*np.clip(u, -1.4, 1.4)**2
        P = np.c_[x, y]
        # pressure: chisel-ish contrast, fuller landing, quick lift at the end
        d = np.gradient(np.c_[x+SLANT*y, y], axis=0); ang = np.arctan2(d[:, 1], d[:, 0])
        rad = width*m/2*(0.93+0.12*np.sin(ang-math.radians(38))**2)
        rad *= 1+0.05*np.sin(s/520*2*math.pi+r.uniform(0, 6.28))
        rad *= 1+0.09*np.exp(-(s/38)**2)
        if L > 90:
            tail = min(95, L*.3); e = np.clip((s-(L-tail))/tail, 0, 1); rad *= 1-0.40*e**1.6
        rad = np.convolve(np.pad(rad, 4, mode='edge'), np.ones(9)/9, mode='valid')
        res.append((P, rad))
    return res, lean

def raster(res, lean, slant=SLANT):
    img = np.zeros((H, W), np.uint8); F = 16
    for P, rad in res:
        px = (P[:, 0]+(slant+lean)*(P[:, 1]-340)-X0)*SC; py = (Y1-P[:, 1])*SC; R = rad*SC
        C = np.c_[px, py]
        for i in range(len(C)):
            cv2.circle(img, tuple(int(round(v*F)) for v in C[i]), int(round(R[i]*F)), 255, -1, cv2.LINE_AA, 4)
            if i:
                v = C[i]-C[i-1]; n = np.array([-v[1], v[0]])/(np.linalg.norm(v)+1e-9)
                quad = np.array([C[i-1]+n*R[i-1], C[i]+n*R[i], C[i]-n*R[i], C[i-1]-n*R[i-1]])
                cv2.fillConvexPoly(img, np.round(quad*F).astype(np.int32), 255, cv2.LINE_AA, 4)
    return cv2.GaussianBlur(img, (0, 0), 2.6)

def outline(strokes, width, seed, loose=1.0, small=False, slant=SLANT, spacing=14.0):
    res, lean = write(strokes, width, seed, loose, small)
    img = raster(res, lean, slant)
    out = []
    for c in find_contours(img.astype(np.float32), 127.5, positive_orientation='high'):
        c = np.c_[c[:, 1]/SC+X0, Y1-c[:, 0]/SC]
        a = np.sum(c[:-1, 0]*c[1:, 1]-c[1:, 0]*c[:-1, 1])/2
        if abs(a) < 130: continue
        n = max(8, int(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1))/spacing))
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        t = np.linspace(0, d[-1], n, endpoint=False)
        out.append((np.c_[np.interp(t, d, c[:, 0]), np.interp(t, d, c[:, 1])], a))
    big = max(out, key=lambda o: abs(o[1]))[1]           # sign of an outer contour
    conts = [p if big < 0 else p[::-1] for p, _ in out]   # TrueType: outer contours clockwise
    # unslanted extents, for even spacing between slanted letters
    xs = np.concatenate([P[:, 0]-rad for P, rad in res]+[P[:, 0]+rad for P, rad in res])
    return conts, (float(xs.min()), float(xs.max()))
