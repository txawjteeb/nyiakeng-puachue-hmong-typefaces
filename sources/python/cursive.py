"""Connected cursive: loops at the notches, broad-nib contrast, joins at a fixed height."""
import math, random, numpy as np, cv2
from skimage.measure import find_contours
import strokes, hand
from hand import parse, resample, soften, STEP

SLANT = 0.30; J = 118.0; ANG = math.radians(44)      # join height and join angle
LIG = [c for c in strokes.G if 0x1E100 <= c <= 0x1E12C]
S = {c: list(strokes.G[c][1]) for c in strokes.G}
# notches become small pen loops, as in a cursive E or 3
S[0x1E105] = ["M 262 632 C 150 676 88 620 92 540 C 96 440 150 376 214 370 C 316 362 318 470 250 470 C 188 470 190 396 172 350 C 116 318 90 250 90 160 C 90 72 140 28 224 28 C 326 28 352 80 372 150 L 462 540 C 480 620 506 652 566 652 C 634 652 648 602 648 515 L 648 8"]
S[0x1E116] = ["M 214 604 C 184 676 84 644 86 540 C 88 440 146 376 206 370 C 300 362 304 466 240 466 C 182 466 184 396 166 350 C 110 318 84 250 84 170 C 84 68 180 28 310 28 C 480 28 594 68 594 170 L 594 515 C 594 610 554 652 486 652 C 412 652 376 610 376 540 C 376 470 408 430 446 430 Q 480 430 476 478"]
S[0x1E111] = ["M 412 486 Q 410 440 450 436 C 500 434 516 470 516 525 C 516 612 430 654 306 654 C 180 654 90 600 92 510 C 94 420 160 370 232 366 C 338 362 336 468 268 468 C 204 468 206 392 186 346 C 122 320 88 270 88 195 C 88 80 180 28 300 28 C 445 28 512 75 512 145 C 512 215 476 248 442 248 Q 402 248 402 202"]
S[0x1E12C] = ["M 188 484 Q 195 434 158 434 C 122 434 86 474 86 545 C 86 618 160 654 282 654 C 404 654 468 612 468 535 C 468 440 400 392 318 386 C 222 380 214 292 284 290 C 344 290 338 346 372 372 C 440 340 470 262 468 170 C 466 70 394 28 280 28 C 160 28 88 68 88 140 C 88 210 122 248 158 248 Q 192 248 188 202"]
S[0x1E127] = ["M 66 622 C 110 678 210 640 296 646 C 350 650 390 658 440 672 C 412 580 370 480 316 398 C 226 392 214 300 284 296 C 344 294 340 350 372 376 C 440 344 466 262 464 175 C 462 72 392 28 280 28 C 160 28 88 70 88 140 C 88 210 125 248 160 248 Q 195 248 190 202"]
S[0x1E129] = ["M 372 506 C 380 470 400 466 418 468 C 456 474 470 502 470 548 C 470 618 400 654 288 654 C 156 654 96 612 96 558 C 96 496 140 462 194 462 C 290 460 288 566 222 566 C 162 566 164 500 150 452 C 110 434 96 414 96 388 C 96 336 150 318 260 318 L 330 318 C 434 318 470 270 470 172 C 470 76 420 28 290 28 C 150 28 92 70 92 145 Q 92 210 120 235"]
S[0x1E109] = ["M 84 628 C 130 676 210 640 290 644 C 380 648 440 668 500 664 C 510 540 440 468 350 420 C 210 345 90 290 90 172 C 90 72 168 28 300 28 C 438 28 494 68 494 138 C 494 212 455 250 418 250 Q 386 250 388 202"]
S[0x1E122] = ["M 332 692 C 402 678 406 628 362 580 C 300 520 205 470 122 452 C 82 446 92 410 128 420 C 230 452 350 452 478 456 C 300 405 97 302 97 170 C 97 68 170 28 300 28 C 440 28 500 68 500 135 C 500 205 466 245 436 245 Q 402 245 402 200"]
S[0x1E121] = ["M 188 478 Q 195 430 160 430 C 128 430 100 470 100 540 C 100 620 170 652 300 652 C 430 652 495 612 495 525 C 495 440 430 405 350 350 C 260 285 180 190 118 72 C 90 20 130 8 170 40 C 230 85 320 30 400 24 C 470 20 492 80 492 212"]
S[0x1E125] = ["M 82 560 C 82 632 160 654 256 654 C 384 654 420 608 420 534 C 420 446 370 418 270 412 C 210 410 160 414 112 424 C 106 350 108 260 108 180 C 108 75 165 28 268 28 C 366 28 414 70 414 135 C 414 210 378 245 343 245 Q 312 245 314 200"]
S[0x1E100] = ["M 113 8 L 113 545 C 113 620 145 646 225 646 C 330 646 460 632 572 672 C 490 640 462 580 478 505 C 495 430 562 300 562 170 C 562 70 520 28 430 28 C 345 28 310 75 310 135 C 310 205 340 245 378 245 Q 412 245 408 198"]
S[0x1E11A] = ["M 56 612 C 100 678 200 640 300 648 C 440 658 494 610 494 520 L 494 170 C 494 68 438 28 300 28 C 160 28 97 68 97 150 C 97 208 106 240 130 246 Q 152 250 168 238",
  "M 270 645 C 190 575 146 500 146 425 C 146 355 178 326 230 326 Q 290 326 290 390"]
S[0x1E11B] = ["M 72 612 C 118 678 230 640 340 648 C 500 658 548 610 548 520 L 548 8",
  "M 285 645 C 180 502 101 360 101 200 C 101 80 150 28 240 28 C 328 28 368 72 368 135 C 368 205 332 248 296 248 Q 266 248 268 206"]
S[0x1E117] = ["M 24 612 C 70 678 200 640 330 648 C 480 658 532 640 516 560 C 500 470 442 290 436 170 C 430 62 462 26 538 36",
  "M 172 645 L 172 -95 C 172 -175 142 -208 102 -208 Q 64 -208 56 -178"]
S[0x1E11E] = ["M 112 8 L 112 540 C 112 620 150 646 240 646 C 340 646 460 634 574 672 L 448 580 C 360 535 325 478 325 370 L 325 198 C 325 75 355 28 436 28 C 520 28 549 75 549 198 L 549 370 C 549 490 515 550 430 596"]
S[0x1E12B] = ["M 34 612 C 78 676 150 638 236 644 C 290 648 330 656 386 674 L 250 575 C 160 530 132 470 132 370 L 132 180 C 132 75 165 28 238 28 C 322 28 350 75 350 180 L 350 370 C 350 475 318 545 228 594"]
S[0x1E12A] = ["M 30 606 C 60 668 100 650 150 652 L 148 8",
  "M 148 335 C 220 372 330 330 452 362",
  "M 148 110 C 178 185 220 165 285 120 C 345 75 370 28 418 34 C 455 40 456 100 442 152"]
EXT = {0x1E10F: (-1, 128), 0x1E114: (-1, 120), 0x1E117: (0, 110), 0x1E123: (-1, 110)}   # already end in a foot

def relax(p, amax):
    n = len(p)
    if n < 5: return p
    s = np.arange(n)*STEP; end = np.minimum(s, s[::-1])
    d1 = np.gradient(p, axis=0); d2 = np.gradient(d1, axis=0)
    k = np.abs(d1[:, 0]*d2[:, 1]-d1[:, 1]*d2[:, 0])/(np.linalg.norm(d1, axis=1)**3+1e-9)
    f = lambda v: np.convolve(np.pad(v, 8, mode='edge'), np.ones(17)/17, mode='valid')
    a = .48*f(np.clip(end/170, .02, 1)**1.3/(1+(f(k)*68)**6)); q = p.copy()
    for _ in range(int((min(amax, n*STEP/9)/STEP)**2)): q[1:-1] += a[1:-1, None]*(q[:-2]-2*q[1:-1]+q[2:])
    return q

def bez(a, b, c, d, n=60):
    t = np.linspace(0, 1, n)[:, None]
    return (1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t*t*c+t**3*d

def lines_of(cp, loose, seed):
    r = random.Random(seed); g = lambda s: max(-1.7*s, min(1.7*s, r.gauss(0, s)))
    raw, out = [], []
    for st in S[cp]:
        if st.startswith('w'): st = st.split(':', 1)[1]
        p, corners = parse(st); cuts = [0]+corners+[len(p)-1]; parts = []
        for a, b in zip(cuts, cuts[1:]):
            if b > a: parts.append(relax(resample(p[a:b+1], STEP)[0], 64))
        q = np.vstack([parts[0]]+[x[1:] for x in parts[1:]])
        raw.append(p); out.append(soften(q, 9 if len(q) > 40 else 8 if len(q) > 12 else 1))
    A, B = np.vstack(raw), np.vstack(out)
    for ax in (0, 1):
        la, ha, lb, hb = A[:, ax].min(), A[:, ax].max(), B[:, ax].min(), B[:, ax].max()
        if hb-lb > 40:
            for q in out: q[:, ax] = la+(q[:, ax]-lb)*(ha-la)/(hb-lb)
    A = np.vstack(out); cx = (A[:, 0].min()+A[:, 0].max())/2
    rot = math.radians(g(.8)*loose); sy = 1+g(.018)*loose
    res = []
    for q in out:
        x, y = q[:, 0], q[:, 1]*sy; t = (y-340)/340
        x2 = cx+(x-cx)*math.cos(rot)-(y-340)*math.sin(rot)+18*np.clip(t, -1.6, 1.6)**2
        y2 = y+(x-cx)*math.sin(rot)+.02*(x-cx); res.append(np.c_[x2, y2])
    return res

def letter(cp, seed=0, loose=1.0, joins=True, first=False):
    """-> centerlines with entry/exit strokes, and the x of each join."""
    L = lines_of(cp, loose, cp*7+seed)
    if not joins or cp not in LIG:
        A = np.vstack(L); return L, A[:, 0].min()-75, A[:, 0].max()+75
    d = np.array([math.cos(ANG), math.sin(ANG)]); A = np.vstack(L)
    # ---- exit ----
    if cp in EXT:
        k, cut = EXT[cp]; p = L[k]; j = len(p)-1
        while j > 5 and p[j, 1] < cut and p[j, 0] >= p[j-1, 0]-3: j -= 1
        low = j+int(np.argmin(p[j:, 1])); p = p[:low+1]; e = p[-1]; R = np.array([e[0]+118, J])
        L[k] = np.vstack([p, bez(e, e+[46, -2], R-d*62, R)[1:]])
    else:
        best = None                                    # rightmost place the pen passes low down
        for k, p in enumerate(L):
            m = np.where((p[:, 1] > 130) & (p[:, 1] < 215))[0]
            if len(m):
                i = m[np.argmax(p[m, 0])]
                if best is None or p[i, 0] > best[0]: best = (p[i, 0], k, i)
        x, k, i = best; p = L[k]; dy = p[min(i+4, len(p)-1), 1]-p[max(i-4, 0), 1]
        for rev in (False, True):                      # a stem standing on the baseline, drawn either way
            z = p[::-1] if rev else p
            if z[-1, 1] < 45 and abs(z[-1, 0]-x) < 70 and z[-30 if len(z) > 30 else 0, 1] > z[-1, 1]+60:
                L[k] = p = z; i = np.where(p[:, 1] > 175)[0][-1]; dy = -1; break
        if dy < 0:                 # pen is coming down: swing out in a foot
            a = p[i]; b = np.array([a[0]+70, 24.0]); R = np.array([b[0]+98, J])
            foot = np.vstack([bez(a, a+[-9, -92], b-[46, 0], b), bez(b, b+[44, 0], R-d*50, R)[1:]])
            if np.min(p[i:, 1]) < 40 and p[-1, 1] < 60 and abs(p[-1, 0]-x) < 70 and p[-1, 1] < p[max(0, len(p)-25), 1]: L[k] = np.vstack([p[:i], foot])
            else: L.append(foot)
        else:                                          # pen is on its way round: leave along the bottom
            m = np.arange(max(0, i-160), i); j = m[np.argmin(p[m, 1])]
            j = min(j+6, i); a = p[j]; R = np.array([x+92, J]); w = R[0]-a[0]
            L.append(bez(a, a+[w*.45, -8], R-d*w*.34, R, 90))
    if R[0] < A[:, 0].max()+34:                        # keep clear of the next letter
        q = L[k] if abs(L[k][-1, 0]-R[0]) < 1 else L[-1]; ext = A[:, 0].max()+34-R[0]
        w = np.clip((np.arange(len(q))-(len(q)-45))/44, 0, 1)**1.4; q[:, 0] += w*ext; R = R+[ext, 0]
    # ---- entry ----
    m = (A[:, 1] > 150) & (A[:, 1] < 275); i = np.where(m)[0][np.argmin(A[m, 0])]; e = A[i]
    x0 = min(e[0]-62, A[:, 0].min()-26); E = np.array([x0, J]); g = e[0]-x0
    if first: return L, A[:, 0].min()-40, R[0]
    L.insert(0, bez(E, E+d*(g*.55), e+[-5, -46], e, 60))
    return L, E[0], R[0]

NIB = math.radians(33)
def pen(p, width):
    n = len(p); s = np.arange(n)*STEP; T = s[-1]
    d = np.gradient(np.c_[p[:, 0]+SLANT*p[:, 1], p[:, 1]], axis=0); a = np.arctan2(d[:, 1], d[:, 0])
    rad = width/2*(.40+.66*np.abs(np.sin(a-NIB))**1.25)
    k = 13; rad = np.convolve(np.pad(rad, k//2, mode='edge'), np.ones(k)/k, mode='valid')
    return rad

def outline(cp, width=59, seed=0, loose=1.0, joins=True, first=False, last=False):
    L, x0, x1 = letter(cp, seed, loose, joins, first)
    if last and cp in LIG:                            # closing flourish at the end of a word
        for q, p in enumerate(L):
            if abs(p[-1, 0]-x1) < 1:
                R = p[-1]; d = np.array([math.cos(ANG), math.sin(ANG)])
                L[q] = np.vstack([p, bez(R, R+d*75, R+[105, 118], R+[205, 92])[1:]])
    res = []
    for q, p in enumerate(L):
        p, _ = resample(p, STEP); r = pen(p, width)
        joined = joins and cp in LIG and (abs(p[0, 0]-x0) < 1 or abs(p[-1, 0]-x1) < 1)
        if joined:                                    # both sides of a join share one width
            jw = width/2*.44; k = min(14, len(p)); f = np.linspace(1, 0, k)
            if abs(p[0, 0]-x0) < 1: r[:k] = r[:k]*(1-f)+jw*f
            if abs(p[-1, 0]-x1) < 1: r[-k:] = r[-k:]*(1-f[::-1])+jw*f[::-1]
        else:
            s = np.arange(len(p))*STEP; t = min(80, s[-1]*.3)
            r = r*(1-.35*np.clip((s-(s[-1]-t))/max(t, 1), 0, 1)**1.5)
        res.append((p, r))
    return trace(res), x0, x1

def trace(res, slant=SLANT, area=70, step=4.0):
    img = hand.raster(res, 0, slant); out = []
    for c in find_contours(img.astype(np.float32), 127.5):
        c = np.c_[c[:, 1]/hand.SC+hand.X0, hand.Y1-c[:, 0]/hand.SC]
        a = abs(np.sum(c[:-1, 0]*c[1:, 1]-c[1:, 0]*c[:-1, 1])/2)
        if a > area:
            n = max(24, int(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1))/step)); u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
            t = np.linspace(0, u[-1], n, endpoint=False); c = np.c_[np.interp(t, u, c[:, 0]), np.interp(t, u, c[:, 1])]
            w = np.exp(-(np.arange(-5, 6)/2.0)**2/2); w /= w.sum()
            out.append(sum(np.roll(c, int(j), axis=0)*v for j, v in zip(range(-5, 6), w)))
    return out

def mark(cp, width=56):
    res = []
    for st in strokes.M[cp]:
        m = 1.0
        if st.startswith('w'): h, st = st.split(':', 1); m = float(h[1:])
        p, _ = parse(st); p, _ = resample(p, STEP); res.append((p, pen(p, width*m) if m == 1 else np.full(len(p), width*m/2*.8)))
    c = trace(res); a = np.vstack(c); return c, (a[:, 0].min()+a[:, 0].max())/2
