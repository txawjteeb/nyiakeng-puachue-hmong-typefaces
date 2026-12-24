"""Realistic right-hand writing: fast ballpoint, uneven letters, no two copies alike."""
import math, random, numpy as np
import strokes, hand, cursive
from hand import parse, resample, soften, STEP
from cursive import relax, trace

SL = math.tan(math.radians(20))                      # v0.2 leaned 12 degrees
S = {c: list(strokes.G[c][1]) for c in strokes.G}
# how a hand shortcuts the printed shapes: bars swing, corners roll, hooks stay quick
def use(cp, *p): S[cp] = list(p)
use(0x1E104, "M 188 478 Q 195 430 160 430 C 128 430 93 470 93 540 C 93 610 125 652 205 652 C 300 652 347 615 347 520 L 347 170 C 347 62 302 28 215 28 C 125 28 93 70 93 140 C 93 205 125 248 160 248 Q 195 248 190 202",
    "M 347 505 C 352 600 395 652 465 652 C 540 652 581 612 581 515 L 578 8")
use(0x1E124, "M 180 478 Q 182 430 150 430 C 115 430 72 465 72 540 C 72 602 122 652 215 652 C 312 652 362 610 362 500 L 358 8")
use(0x1E100, "M 113 640 L 113 8", "M 116 560 C 130 630 170 652 250 650 C 340 648 450 640 566 664 C 492 625 462 580 478 505 C 495 430 562 300 562 170 C 562 70 520 28 430 28 C 345 28 310 75 310 135 C 310 205 340 245 378 245 Q 412 245 408 198")
use(0x1E102, "M 113 650 L 113 8", "M 114 610 C 130 664 188 664 212 596 L 368 135 C 392 55 420 28 485 28 C 560 28 590 75 590 170 L 590 515 C 590 610 550 652 485 652 C 405 652 370 610 370 540 C 370 470 402 430 438 430 Q 472 430 468 478")
use(0x1E106, "M 114 675 L 114 8", "M 114 170 C 135 235 170 255 215 255 C 278 255 302 220 302 150 C 302 60 340 28 430 28 C 545 28 576 75 576 170 L 576 515 C 576 610 535 652 466 652 C 392 652 360 610 360 540 C 360 470 392 430 428 430 Q 462 430 458 478")
use(0x1E10C, "M 114 650 L 112 8", "M 116 648 L 298 405 L 398 590 C 420 632 445 652 482 652 C 540 652 561 610 561 520 L 561 170 C 561 65 512 28 430 28 C 346 28 314 75 314 135 C 314 205 345 248 385 248 Q 418 248 414 200")
use(0x1E10D, "M 495 425 Q 508 450 505 505 C 500 605 430 652 290 652 C 175 652 112 605 112 500 L 112 8", "M 112 120 C 130 198 200 218 300 218 C 440 218 505 170 505 62 L 503 8")
use(0x1E11E, "M 112 590 L 112 8", "M 112 520 C 116 620 160 650 240 648 C 340 646 460 638 570 664 L 448 580 C 360 535 325 478 325 370 L 325 198 C 325 75 355 28 436 28 C 520 28 549 75 549 198 L 549 370 C 549 490 515 550 430 592")
use(0x1E12B, cursive.S[0x1E12B][0]); use(0x1E12A, *cursive.S[0x1E12A]); use(0x1E109, cursive.S[0x1E109][0]); use(0x1E122, cursive.S[0x1E122][0])
use(0x1E11A, *cursive.S[0x1E11A]); use(0x1E11B, *cursive.S[0x1E11B]); use(0x1E117, *cursive.S[0x1E117])
use(0x1E127, "M 74 628 C 130 672 230 640 300 646 C 350 650 390 656 432 662 C 390 590 345 535 300 480 C 285 440 290 405 320 392 C 410 365 460 285 458 185 C 458 78 390 28 280 28 C 160 28 90 70 90 140 C 90 210 125 248 160 248 Q 195 248 190 202")
use(0x1E10B, "M 118 440 Q 94 478 94 540 C 94 598 132 652 222 652 C 332 650 388 515 455 482 C 490 466 515 480 521 520", "M 526 675 L 521 170 C 521 72 458 28 320 28 C 166 28 94 78 94 150 C 94 222 132 255 175 255 Q 215 255 208 208")
use(0x1E112, "M 188 478 Q 195 430 160 430 C 128 430 94 470 94 545 C 94 612 126 652 215 652 C 302 652 348 615 348 520 L 348 170 C 348 60 302 28 215 28 C 125 28 93 70 93 140 C 93 205 125 248 160 248 Q 195 248 190 202", "M 348 340 L 546 352", "M 546 675 L 544 8")
use(0x1E128, "M 235 652 C 130 652 111 590 111 500 L 111 180 C 111 85 130 28 228 28 C 325 28 345 85 345 180 L 345 500 C 345 590 330 655 215 648", "M 345 340 L 542 350", "M 542 675 L 540 8")

SIGN = set(range(0x1E137, 0x1E13C))
def rbf(r, amp):
    """A smooth random distortion of the whole letter, so proportions change from copy to copy."""
    c = [(x, y, r.gauss(0, amp), r.gauss(0, amp*.8)) for x in (60, 320, 580) for y in (40, 340, 640)]
    def f(p):
        q = p.copy()
        for x, y, u, v in c:
            w = np.exp(-((p[:, 0]-x)**2+(p[:, 1]-y)**2)/(2*175**2)); q[:, 0] += w*u; q[:, 1] += w*v
        return q
    return f

def lines(cp, seed, loose=1.0):
    """Centerlines before slant, plus pen pressure."""
    r = random.Random(cp*31+seed*7919); g = lambda s: max(-1.7*s, min(1.7*s, r.gauss(0, s)))*loose
    small = cp in SIGN or cp in strokes.M; q = .35 if small else 1.0; raw = []; out = []
    for st in (S.get(cp) or strokes.M.get(cp) or strokes.P[cp]):
        m = 1.0
        if st.startswith('w'): h, st = st.split(':', 1); m = float(h[1:])
        p, corners = parse(st); cuts = [0]+corners+[len(p)-1]; parts = []
        for a, b in zip(cuts, cuts[1:]):
            if b > a: parts.append(relax(resample(p[a:b+1], STEP)[0], 78))
        z = np.vstack([parts[0]]+[x[1:] for x in parts[1:]]); raw.append(p)
        out.append((soften(z, 19 if len(z) > 60 else 9 if len(z) > 14 else 1), m))
    A, B = np.vstack(raw), np.vstack([o for o, _ in out])
    for ax in (0, 1):
        la, ha, lb, hb = A[:, ax].min(), A[:, ax].max(), B[:, ax].min(), B[:, ax].max()
        if hb-lb > 40:
            for z, _ in out: z[:, ax] = la+(z[:, ax]-lb)*(ha-la)/(hb-lb)
    A = np.vstack([o for o, _ in out]); cx = (A[:, 0].min()+A[:, 0].max())/2
    warp = rbf(r, 17*loose*q); sx = .90*(1+g(.045)*q); sy = 1+g(.045)*q; rot = math.radians(g(1.6)*q); drop = g(13)*q; lean = g(.035); res = []
    for z, m in out:
        z = warp(z) if not small else z.copy(); n = len(z); L = n*STEP
        z = z+np.array([g(6), g(6)])*q
        # strokes start early, stop late, or fall a bit short
        if n > 40 and not small:
            for end in (0, -1):
                k = 9; d = z[0]-z[k] if end == 0 else z[-1]-z[-1-k]; d = d/(np.linalg.norm(d)+1e-9); e = g(15); t = np.arange(n)*STEP; t = t if end == 0 else t[::-1]
                z = z+d*(e*np.clip(1-t/90, 0, 1)**2)[:, None]
        x, y = z[:, 0], z[:, 1]; t = (y-340)/340
        x2 = cx+((x-cx)*math.cos(rot)-(y-340)*math.sin(rot))*sx; y2 = (y-0)*sy+(x-cx)*math.sin(rot)+drop
        if not small:
            x2 = x2+(20+g(6))*np.clip(t, -1.6, 1.6)**2; y2 = y2+.045*(x-cx)-9*np.clip((x-cx)/260, -1.4, 1.4)**2
        # quick flick as the pen leaves a downstroke
        if n > 70 and not small and abs(z[-1, 0]-z[-14, 0]) < 26 and z[-1, 1] < 60 and z[-14, 1] > z[-1, 1]:
            f = np.clip(1-np.arange(n)[::-1]*STEP/80, 0, 1)**2; x2 = x2+f*(12+g(12)); y2 = y2+f*g(5)
        # faint tremor
        s = np.arange(n)*STEP; x2 = x2+.9*loose*np.sin(s/61+r.uniform(0, 6)); y2 = y2+.9*loose*np.sin(s/53+r.uniform(0, 6))
        res.append((np.c_[x2, y2], m, r.random(), r.uniform(0, 6.28)))
    return res, lean

def pressure(p, w, u, ph, lean, small):
    n = len(p); s = np.arange(n)*STEP; T = s[-1]; q = np.c_[p[:, 0]+(SL+lean)*p[:, 1], p[:, 1]]
    d = np.gradient(q, axis=0); a = np.arctan2(d[:, 1], d[:, 0]); down = np.clip(-np.sin(a), 0, 1)
    k = np.abs(np.gradient(np.unwrap(a)))/STEP; k = np.convolve(np.pad(k, 8, mode='edge'), np.ones(17)/17, mode='valid')
    rad = w/2*(.80+.24*down+.16*np.clip(k*45, 0, 1)+.07*np.sin(s/260+ph))      # firm going down, slower in curves
    rad *= 1+.16*np.exp(-(s/16)**2)                                            # ink pools where the pen lands
    if T > 60 and not small:
        tail = 60+90*u; f = np.clip((s-(T-tail))/tail, 0, 1); rad *= 1-(.62 if u > .35 else .25)*f**1.5
    return np.convolve(np.pad(rad, 5, mode='edge'), np.ones(11)/11, mode='valid')

def outline(cp, seed=0, w=44, loose=1.0, step=4.0):
    ls, lean = lines(cp, seed, loose); small = cp in SIGN or cp in strokes.M or cp in strokes.P and not 0x30 <= cp <= 0x39; res = []
    for p, m, u, ph in ls:
        p, _ = resample(p, STEP); res.append((p, pressure(p, w*m, u, ph, lean, small) if m == 1 else np.full(len(p), w*m/2)))
    xs = np.concatenate([p[:, 0]-r for p, r in res]+[p[:, 0]+r for p, r in res])
    return trace([(p+np.array([0, 0]), r) for p, r in res], SL+lean, step=step), float(xs.min()), float(xs.max())
