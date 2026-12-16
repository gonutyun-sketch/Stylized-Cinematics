"""Lay the ink over the rendered film frames.

python film_comp.py <renderdir> <outdir> [shot first last step]

The slash is never placed by hand: the band is the surface the blade edge swept
(sub-frame samples from the motion solver), and the travelling cut stands in the
same plane the blade moved in.
"""
import sys, glob, time

from comp import *
import comp
import film_time as ft

D, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
HIT = 3.245
Shot.raw = True


def tex(name):
    if name not in comp._tex: comp._tex[name] = img(os.path.join(TEX, name + '.png'))
    return comp._tex[name]


def seeded(n): return np.random.default_rng(n)


def mono(b, k):
    return b * (1 - k) + b.mean(-1, keepdims=True) * k


def swept(S, trail, name, span=(0, 1), gain=1.):
    """Texture the surface swept by the edge. rows = time (old to new), cols = hilt to tip."""
    H, W = S.shape; G = np.asarray(trail, float)[..., :2]
    n, m = 700, 420
    G = np.stack([np.stack([np.interp(np.linspace(0, G.shape[1] - 1, m), np.arange(G.shape[1]), G[i, :, k]) for k in (0, 1)], -1) for i in range(len(G))])
    G = np.stack([catmull(G[:, j], n) for j in range(m)], 1)
    u, v = np.linspace(0, 1, n), np.linspace(0, 1, m)
    k = v >= span[0]; G = G[:, k]; v = (v[k] - span[0]) / (1 - span[0])
    T = tex(name); hs, wt = T.shape
    T = gaussian_filter(T, (1.2, 1.2))
    V, U = np.meshgrid(v, u)
    # taper: the old end of the band thins toward the tip's path
    thin = 1 - (1 - U) ** 1.9 * .80
    q = 1 - (1 - V) / np.maximum(thin, .03)
    val = np.where(q >= 0, map_coordinates(T, [np.clip(q, 0, 1) * (hs - 1), (.04 + .90 * U) * (wt - 1)], order=1), 0)
    X, Y = G[..., 0].ravel(), G[..., 1].ravel(); val = val.ravel(); age = U.ravel()
    ok = (X > 0) & (X < W - 1.01) & (Y > 0) & (Y < H - 1.01)
    X, Y, val, age = X[ok], Y[ok], val[ok], age[ok]; i, j = Y.astype(int), X.astype(int); a, b = Y - i, X - j
    num, den, ag = (np.zeros(H * W) for _ in range(3))
    for di, dj, w in ((0, 0, (1 - a) * (1 - b)), (0, 1, (1 - a) * b), (1, 0, a * (1 - b)), (1, 1, a * b)):
        z = (i + di) * W + j + dj
        num += np.bincount(z, w * val, minlength=H * W); den += np.bincount(z, w, minlength=H * W); ag += np.bincount(z, w * age, minlength=H * W)
    d = np.maximum(den, .02)
    return np.clip(num / d, 0, 1).reshape(H, W) * (den.reshape(H, W) > 0), (ag / d).reshape(H, W)


def over(o, ink, occ=0):
    return o * (1 - (np.clip(ink, 0, 1) * (1 - occ))[..., None])


def light(o, w, occ=0, glow=5, a=.35):
    w = np.clip(w, 0, 1) * (1 - occ)
    return np.maximum(o, w[..., None]) + bloom(w, glow, a)[..., None]


# ------------------------------------------------------------------ shots
def base(name, f, drain=0.):
    S = Shot(D, '%s_%04d' % (name, f)); b = grade(S.b, .015, 1.0, 1.14)
    b = np.where(b > .46, .46 + (1 - np.exp(-(b - .46) / .34)) * .34, b)                       # shoulder: the figure stays matte grey
    return S, mono(b, drain)


def opening(f):
    """Draw and raise. No effect except a thread of light on the edge leaving the scabbard."""
    S, o = base('S1', f); t = S.pt['t']
    K = np.array(S.pt['K'])[:, :2]
    g = float(np.interp(t, [1.60, 1.80, 2.10, 2.35], [0, 1, .8, 0]))
    if g > 0:
        H, W = S.shape; c = K[4]; yy, xx = np.mgrid[0:H, 0:W]
        r = np.hypot((xx - c[0]) * .7, yy - c[1]) / S.s
        o = o + (np.exp(-(r / 9) ** 1.1) * .55 * g)[..., None]
    return o


def cut(f):
    """The swing, then the cut leaving the blade and running the ground to the mountain."""
    t = ft.cut_time(f); sec = t - HIT
    k = float(np.clip((t - 3.03) / (HIT - 3.03), 0, 1)) ** 1.5
    S, o = base('S2', f, k); s = S.s
    o = o * (1 - .34 * k)                                        # the air darkens as colour leaves
    fig = np.clip(S.fig, 0, 1); body = np.clip(S.body + S.sheath, 0, 1)
    tr = S.pt.get('trail')
    if tr and sec < .075:
        P = np.array(tr); fade = float(np.interp(sec, [.01, .075], [1, 0]))
        mv = np.hypot(*(P[-1, -1, :2] - P[0, -1, :2]))
        if mv > 6 * s:
            g = min(1, mv / (70 * s)) * fade
            black, age = swept(S, tr, 'stroke_great', (.10, 1)); dry, _ = swept(S, tr, 'stroke_dry', (.0, 1)); edge, _ = swept(S, tr, 'stroke_wet', (.80, 1))
            halo = ss(.03, .4, gaussian_filter(black, 3.2 * s)) * .62
            occ = body * .92
            o = np.maximum(o, (halo * g * (1 - occ))[..., None])
            o = over(o, np.maximum(black, dry * .8) * g * ss(.0, .25, age), occ)
            o = light(o, edge * g * ss(.10, .55, age), occ, 5 * s, .5)
    if sec > 0:
        o = flight(S, o, max(sec, .0), fig)
    return o


def flight(S, o, sec, fig):
    s = S.s; H, W = S.shape; pt = S.pt
    y = np.array(pt['worldy']); M = (np.array(pt['left'])[:, :2] + np.array(pt['right'])[:, :2]) / 2
    yf = pt['front']; k = y <= yf
    near = np.clip(1 - fig * 1., 0, 1)
    # the wound already in the ground
    if k.sum() > 4:
        P = M[k]; ix = np.linspace(0, len(P) - 1, 12).astype(int); P = P[ix]
        w = np.clip(60 / (y[k][ix] + 3), .55, 9) * s * float(np.interp(sec, [0, .06, .2], [.6, 1, 1.25]))
        dark = brush(S.shape, 'stroke_dry', P, w * 4.2); core = brush(S.shape, 'stroke_wet', P, w * 1.3)
        o = over(o, dark * .96, fig); o = light(o, core, fig, 6 * s, .45)
    # strike point: ink thrown forward
    a = float(np.interp(sec, [0, .03, .2], [.25, 1, .85]))
    sp = stamp(S.shape, 'burst_b', M[0][0] - 12 * s, M[0][1], (170 + 320 * a) * s, 172, .26)
    o = over(o, sp * .95 * a, fig)
    # the flying cut itself
    if 'arc' in pt and sec < .20:
        A = np.array(pt['arc'], float); A = A[np.isfinite(A).all(1) & (A[:, 2] > .1)][:, :2]
        if len(A) < 4: return o                                  # still held on the blade
        h = np.hypot(*(A[-1] - A[0])); q = np.linspace(0, 1, len(A))
        prof = np.interp(q, [0, .25, .7, 1], [.55, 1., .62, .06]) * np.clip(h * .085, 7 * s, 30 * s)
        back = np.array([1., .12]); back /= np.linalg.norm(back)                 # drag, away from travel
        for i, (off, nm, wd, al) in enumerate(((.55, 'stroke_dry', 2.1, .75), (.22, 'stroke_great', 1.7, .97))):
            m = brush(S.shape, nm, A + back * (prof * off)[:, None] * 1.6, prof * wd, flipv=True)
            if i: o = np.maximum(o, (ss(.02, .4, gaussian_filter(m, 4 * s)) * .34 * (1 - fig))[..., None])
            o = over(o, m * al, fig)
        o = light(o, brush(S.shape, 'stroke_wet', A, prof * .42), fig, 9 * s, .8)
    return o


_im = {}


def impact(i):
    """One clean passage, not a strobe: paper, the severed frame, night."""
    if not _im:
        import frames as fr
        S = Shot(D, 'IM_0000'); L, R = S.fault(); M = (L + R) / 2
        S.lean = float(np.clip((M[3][0] - M[0][0]) / max(M[0][1] - M[3][1], 1e-3), -9, 9))
        _im.update(white=fr.frame_white(S), split=fr.frame_split(S), black=fr.frame_black(S))
    return _im['white' if i < 3 else 'split' if i < 8 else 'black']


def open_world(f):
    """Ground and mountain part. Drawn at first; the drawing dries back to the edge of the fault."""
    n = f / 113; sec = .30 + f / 60
    S, o = base('S3', f, float(np.interp(sec, [.45, 1.6], [1, 0])))
    s = S.s; fig = np.clip(S.fig, 0, 1)
    import frames as fr
    R = float(np.interp(sec, [.3, .55, 1.0, 1.7, 2.1], [420, 300, 150, 60, 0]))
    L_, R_ = S.fault(); mid = (L_ + R_) / 2; wd = np.hypot(*(R_ - L_).T)
    v = np.clip(S.void * (1 - S.rock), 0, 1); white = float(np.clip(1 - (sec - 1.45) / .75, 0, 1))
    if R > 1:
        d = distance_transform_edt(S.void < .5) if S.void.max() > .5 else distance_transform_edt(~binary_dilation(np.zeros(S.shape, bool) | (np.abs(S.side()[0]) < 2)))
        nz = S.noise(6, 46, 31, 5); n2 = np.where(S.flat > .5, S.noise(170, 8, 34, 3) * 1.9 - .45, S.noise(12, 150, 33, 3))
        land = np.clip(S.top + S.wall, 0, 1)
        zone = ss(0, .05, 1 - d / (R * s) + (nz - .5) * 1.2 + (n2 - .5) * .75) * land
        ink, line = S.ink(.03, 50), S.lines(1.0, 6)
        dr = 1 - land * (1 - S.flat) * np.maximum(ink, line)
        dr = np.where(S.flat > .5, 1 - np.maximum(fr.grid_ink(S), ss(.50, .58, S.noise(190, 7, 60, 3)) * ss(R * s, R * s * .3, d)), dr) * .95
        zone = zone * (1 - S.flat)
        o = o * (1 - zone[..., None]) + dr[..., None] * zone[..., None]
        # the floor stays a floor: only its grid is picked out, fading away from the wound
        o = np.maximum(o, (fr.grid_ink(S) * np.exp(-d / (R * .55 * s)) * .9)[..., None])
    k = float(np.interp(sec, [.3, 1.1, 2.0], [1, .9, 0]))
    if k > 0:
        lip, up, _, _ = fr.strokes_fault(S, 1.1)
        o = over(o, up * k, fig)
        core = fr.brush_core(S, mid, wd * float(np.interp(sec, [.3, 2.0], [1, .25])))
        o = np.maximum(o, (core * k)[..., None]); o = over(o, lip * .97 * k, np.maximum(fig, v))
    o = o * (1 - v[..., None]) + np.maximum(o, (v * white)[..., None]) * v[..., None]
    o = over(o, S.rock * ss(.45, .25, S.lit) * .9 * k)
    hal = ss(.04, .22, gaussian_filter(fig, 1.6 * s)) * k
    o = np.maximum(o * (1 - hal[..., None]), hal[..., None] * .95); o = o * (1 - fig[..., None]) + np.clip(S.b * .8, 0, 1) * fig[..., None]
    return o + bloom(v * white, 7 * s, .20)[..., None] * (1 - fig[..., None] * .6)


_drift = {}


def after(f):
    """Ink lifts off the fault and thins; the blade comes down."""
    S, o = base('S4', f); s = S.s; fig = np.clip(S.fig, 0, 1); H, W = S.shape
    L_, R_ = S.fault(); M = (L_ + R_) / 2; w = np.hypot(*(R_ - L_).T); u = f / 131
    ink = np.zeros(S.shape)
    for i, (t, wd, ht) in enumerate(((.12, 230, 1.2), (.34, 200, 1.45), (.60, 160, 1.6), (.85, 120, 1.5))):
        k = int(t * (len(M) - 1)); z = wd * s * (1 + .35 * u); rise = z * ht * (.22 + .40 * u)
        p = stamp(S.shape, 'bleed_%d' % (i % 3), M[k][0] + (i % 2 - .5) * z * .12 + 14 * s * math_sin(i * 2 + u * 2.4), M[k][1] - rise, z, (-8, 10, 4, -6)[i] + 7 * u, ht)
        ink = 1 - (1 - ink) * (1 - p * (.80 - .12 * i) * (1 - u) ** 1.5)
    if 'm' not in _drift:
        r = seeded(9); n = 190; k = r.integers(0, len(M), n)
        _drift['m'] = (k, r.normal(size=n) * .8, np.abs(r.normal(size=n)), r.uniform(.5, 1.9, n), r.uniform(.3, 1, n), r.random(n) < .55)
    k, dx, dy, rad, sp, wh = _drift['m']; dots = np.zeros((2,) + S.shape); t = f / 60
    yy, xx = np.mgrid[-5:6, -5:6]
    for a, b, c, q, v, z in zip(k, dx, dy, rad, sp, wh):
        x = M[a, 0] + b * (w[a] * .8 + 16 * s) + 5 * s * math_sin(t * v * 2 + b * 9); y = M[a, 1] - c * (w[a] * .9 + 34 * s) + (8 if z else -13) * v * t * s
        i, j = int(round(y)), int(round(x))
        if 5 < i < H - 6 and 5 < j < W - 6:
            e = np.clip(q * s * 1.25 + .5 - np.hypot(yy + i - y, xx + j - x), 0, 1) * (1 - u) ** .7
            e = e * float(np.clip(q * s * 2.2, 0, 1)); g = dots[int(z), i - 5:i + 6, j - 5:j + 6]; np.maximum(g, e, out=g)
    o = over(o, ink * .93, fig); o = over(o, dots[0] * .9, fig)
    return light(o, dots[1] * .9, fig, 3 * s, .4)


def math_sin(x): return float(np.sin(x))


# ------------------------------------------------------------------ edit
EDIT = [('S1', i) for i in range(142)] + [('S2', i) for i in range(ft.N)] + [('IM', i) for i in range(11)] + [('S3', i) for i in range(114)] + [('S4', i) for i in range(132)]
IDX = {n: next(i for i, e in enumerate(EDIT) if e[0] == n) for n in ('S1', 'S2', 'IM', 'S3', 'S4')}
STRIKE = IDX['S2'] + ft.STRIKE


def shake(x):
    """Camera knock at screen frame x: dx, dy in frame widths, roll in degrees, push in.
    The strike drives the frame down, the world opening hits again and rumbles out."""
    dx = dy = ro = am = 0.
    for k0, a, tau, per, sd in ((STRIKE, .046, 8., 6.6, 1), (IDX['IM'], .028, 9., 6.0, 2), (IDX['S3'], .036, 17., 7.4, 3), (IDX['S3'] + 6, .010, 34., 9.5, 4)):
        k = x - k0
        if k < 0: continue
        e = a * np.exp(-k / tau) * min(1, (k + .6) / 1.2); w = 2 * np.pi * k / per
        dy += e * np.cos(w); dx += e * .45 * np.sin(w * .83 + sd * 1.7); ro += e * 17 * np.sin(w * .71 + sd * 2.3); am += e
    return dx, dy, ro, am


def knock(o, i):
    if i < STRIKE or shake(i)[3] < 4e-4: return o
    H, W = o.shape[:2]; y, x = np.mgrid[0:H, 0:W].astype(np.float32); out = 0
    Q = np.linspace(-.16, .16, 7) if EDIT[i][0] != 'IM' else [0.]   # short shutter; the inked frames stay crisp
    for q in Q:
        dx, dy, ro, am = shake(max(i + q, STRIKE)); z = 1 / (1 + 2.1 * am + abs(ro) * .022); a = np.radians(ro)
        u, v = (x - W / 2) * z, (y - H / 2) * z
        sx, sy = u * np.cos(a) - v * np.sin(a) + W / 2 - dx * W, u * np.sin(a) + v * np.cos(a) + H / 2 - dy * W
        out = out + np.stack([map_coordinates(o[..., c], [sy, sx], order=1, mode='nearest') for c in range(3)], -1)
    return out / len(Q)


FN = dict(S1=opening, S2=cut, IM=impact, S3=open_world, S4=after)

if __name__ == '__main__':
    part, parts = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) == 5 else (0, 1)
    pick = None
    if len(sys.argv) > 5: pick = sys.argv[3]; a, b, c = map(int, sys.argv[4:7])
    for i, (n, f) in enumerate(EDIT):
        if pick and not (n == pick and a <= f <= b and (f - a) % c == 0): continue
        if not pick and i % parts != part: continue
        q = os.path.join(D, 'IM_0000.json' if n == 'IM' else '%s_%04d.json' % (n, f))
        while not os.path.exists(q): time.sleep(2)
        if not pick and os.path.exists(os.path.join(OUT, '%04d.png' % i)): continue
        o = FN[n](f)
        if n == 'S4': o = o * float(np.interp(f, [108, 131], [1, 0]))                  # close to black
        if n == 'S1': o = o * float(np.interp(f, [0, 14], [0, 1]))
        o = knock(np.clip(o, 0, 1), i)
        save(o, os.path.join(OUT, '%04d.png' % i))
    print('COMP', part)
