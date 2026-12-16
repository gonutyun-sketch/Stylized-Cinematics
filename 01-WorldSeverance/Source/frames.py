"""Phase 01 style frames: three impact frames, the key frame, charge and residue."""
import sys
from comp import *

D, OUT, WANT = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(OUT, exist_ok=True)


def strokes_fault(S, scale=1., sky=True):
    """The one great stroke: two wet lips and, above the summit, a single mark."""
    L, R = S.fault(); s = S.s
    k = np.linspace(0, len(L) - 1, 14).astype(int)
    a, b = L[k], R[k]
    w = np.hypot(*(b - a).T)
    lip = np.zeros(S.shape)
    wl = np.clip(w * .30, 3 * s, 30 * s) * scale
    lip = np.maximum(lip, brush(S.shape, 'stroke_wet', a - np.c_[wl * .55, wl * 0], wl * 1.2))
    lip = np.maximum(lip, brush(S.shape, 'stroke_dry', b + np.c_[wl * .7, wl * 0], wl * 1.5, flipv=True))
    up = np.zeros(S.shape)
    if sky:
        t = (a[-1] + b[-1]) / 2; d = (a[-1] + b[-1]) / 2 - (a[-5] + b[-5]) / 2; d /= np.linalg.norm(d)
        n = t[1] / max(-d[1], .2) + 60 * s
        q = np.linspace(-.25, 1.0, 7)[:, None]
        P = t + d * n * q + np.c_[6 * s * np.sin(q * 5), 0 * q]
        up = brush(S.shape, 'stroke_fly', P, np.interp(q[:, 0], [-.25, .0, .5, 1], [w[-1] * .55, w[-1] * .95, w[-1] * 1.35, w[-1] * 1.7]))
    return lip, up, (a + b) / 2, w


def grid_ink(S, seed=5):
    """Pull the render grid out of the beauty pass and redraw it as fine brush line."""
    g = S.b.mean(-1); h = g - gaussian_filter(g, 4 * S.s)
    l = ss(.006, .022, h / (gaussian_filter(g, 9 * S.s) + .12)) * S.top * (S.depth * 3 < 1.9)
    return l * ss(.36, .56, S.noise(12, 14, seed, 4))


def frame_split(S):
    """SEVERED FRAME: the picture plane itself is cut. West = ink on paper,
    east = chalk on black, and the east half has slipped along the fault."""
    side, x = S.side(); H, W = S.shape; s = S.s
    slip = 26 * s
    ink, line, grid = S.ink(.02), S.lines(1.1), grid_ink(S)
    land = np.clip(S.top + S.wall + S.rock, 0, 1)
    near = np.clip(1 - (S.depth * 3 - 1.2) / 1.2, 0, 1)
    flat = S.flat
    # west: paper
    w = 1 - land * ink * (1 - flat)
    w = np.minimum(w, 1 - line * land); w = np.minimum(w, 1 - grid * .9)
    w = np.where(flat > .5, 1 - np.maximum(grid * .95, ss(.12, .05, S.lit) * ss(.35, .5, S.noise(30, 120, 8, 3))), w)
    # east: black, only what the light touches is drawn
    e = land * (1 - flat) * ss(.40, .55, S.lit * 1.05 + (S.noise(7, 190, 12, 3) - .5) * .55)
    e = np.maximum(e, line * land * .95); e = np.maximum(e * (1 - flat), flat * grid)
    e = np.roll(e, int(slip), 0); e[:int(slip) + 2] = 0
    far = ss(2.46, 2.62, S.depth * 3) * land
    east = ss(-.8 * s, .8 * s, side)
    out = w * (1 - east) + e * east
    lip, up, mid, wd = strokes_fault(S)
    out = np.where(east > .5, np.maximum(out, 0), out)
    out = out * (1 - up * (side < 0)); out = np.maximum(out, up * (side >= 0))
    out = out * (1 - lip * (side < 0) * .98)
    v = np.clip(S.void, 0, 1)
    # the division below the strike point is itself a dragged stroke
    ys = np.linspace(mid[0][1] - 6 * s, H * 1.03, 7)
    P = np.stack([np.interp(ys, np.arange(H), x), ys], 1)
    seam = brush(S.shape, 'stroke_fly', P, np.array([10, 20, 30, 38, 46, 54, 60]) * s)
    out = np.where(side < 14 * s, np.minimum(out, 1 - seam), out)
    out = np.maximum(out * (1 - v), v)
    out = out * (1 - S.rock * ss(.5, .35, S.lit))
    k = stamp(S.shape, 'burst_b', mid[0][0], mid[0][1], 620 * s, 20, .42) * (side < 0)
    out = out * (1 - k * (1 - v))
    spr = stamp(S.shape, 'burst_a', mid[0][0] + 30 * s, mid[0][1], 760 * s, 70, .40) * (side > 0)
    out = np.maximum(out, spr * .0 + out)
    # figure last: solid, with a chalk contour where it crosses black
    f = np.clip(S.body + S.sheath, 0, 1)
    halo = gaussian_filter(np.clip(S.fig, 0, 1), 1.6 * s); halo = ss(.06, .30, halo)
    out = out * (1 - halo) + halo
    out = out * (1 - f)
    rim = S.body * ss(.30, .42, S.lit)
    out = np.maximum(out, rim * .0)
    out = np.where(S.sword > .3, out * (1 - S.sword), out)
    return np.repeat(out[..., None], 3, 2)


def frame_white(S):
    """Paper frame: the world is bleached, weight sits in the figure alone."""
    s = S.s; side, _ = S.side()
    lip, up, mid, wd = strokes_fault(S, 1.5)
    ink, line = S.ink(-.02, 40), S.lines(.9, 9)
    land = np.clip(S.top + S.wall, 0, 1); flat = S.flat
    fade = ss(30 * s, 360 * s, np.abs(side) * (.75 + .5 * S.noise(5, 40, 4, 4)))
    out = 1 - land * (1 - flat) * ink * ss(.0, .05, S.noise(12, 300, 44, 3) * 1.15 - .12 - fade * .85)
    out = np.minimum(out, 1 - line * land * .9 * (1 - flat))
    out = np.minimum(out, 1 - grid_ink(S) * flat)
    out = out * (1 - up) * (1 - lip)
    out = np.maximum(out * (1 - S.void), S.void)
    b = stamp(S.shape, 'burst_a', mid[0][0], mid[0][1] + 4 * s, 900 * s, 8, .36)
    out = out * (1 - b * (1 - S.void * .9))
    out = out * (1 - S.rock)
    halo = ss(.06, .30, gaussian_filter(np.clip(S.fig, 0, 1), 2.2 * s))
    out = out * (1 - halo) + halo
    out = out * (1 - np.clip(S.fig, 0, 1))
    return np.repeat(out[..., None], 3, 2)


def frame_black(S):
    """Night frame: nothing but the cut, the blade and what their light touches."""
    s = S.s; side, _ = S.side()
    lip, up, mid, wd = strokes_fault(S)
    d = np.abs(side)
    reach = np.exp(-d / (190 * s)) * 1.15
    land = np.clip(S.top + S.wall + S.rock, 0, 1); flat = S.flat
    hair = S.noise(10, 260, 21, 3)
    e = land * (1 - flat) * ss(.50, .58, reach * (.55 + .75 * hair) + S.lit * .22)
    e = np.maximum(e, S.lines(.8, 4) * land * ss(.10, .5, reach))
    g = flat * np.maximum(grid_ink(S, 8) * ss(.02, .30, reach), ss(.66, .72, np.exp(-np.hypot((np.arange(S.W)[None] - mid[0][0]) / (330 * s), (np.arange(S.H)[:, None] - mid[0][1]) / (80 * s))) * (.45 + 1.1 * S.noise(150, 9, 22, 3))))
    out = np.maximum(e * (1 - flat), g)
    out = np.maximum(out, up)
    out = np.maximum(out, S.void)
    out = out * (1 - S.rock * ss(.75, .55, S.void + .4))
    f = np.clip(S.body + S.sheath, 0, 1)
    out = out * (1 - ss(.05, .3, gaussian_filter(f, 1.2 * s)))
    # rim on the figure from the side that faces the fault
    g1 = np.roll(f, -int(round(5 * s)), 1); g2 = np.roll(f, -int(round(2 * s)), 1)
    rim = f * (1 - g1) * ss(.25, .5, S.noise(40, 10, 5, 3) + .25) + f * (1 - g2)
    out = np.maximum(out, np.clip(rim, 0, 1))
    out = np.maximum(out, S.sword)
    return np.repeat(out[..., None], 3, 2)


def key_frame(S, strength=1.):
    """The 3D world turning into drawing where the energy passes."""
    s = S.s; side, _ = S.side()
    b = grade(S.b, .02)
    lip, up, mid, wd = strokes_fault(S, 1.15)
    d = distance_transform_edt(S.void < .5)
    n = S.noise(6, 46, 31, 5)
    R = (150 * s) * strength
    flat = S.flat
    n2 = np.where(flat > .5, S.noise(170, 8, 34, 3) * 1.9 - .45, S.noise(12, 150, 33, 3))
    zone = ss(.0, .05, 1 - d / R + (n - .5) * 1.2 + (n2 - .5) * .75)
    ink, line = S.ink(.03, 50), S.lines(1.1, 6)
    land = np.clip(S.top + S.wall, 0, 1); flat = S.flat
    drawn = 1 - land * (1 - flat) * np.maximum(ink, line)
    drawn = np.where(flat > .5, 1 - np.maximum(grid_ink(S), ss(.50, .58, S.noise(190, 7, 60, 3)) * ss(R, R * .3, d)), drawn)
    zone = zone * land
    out = b * (1 - zone[..., None]) + (drawn * .97)[..., None] * zone[..., None]
    out = out * (1 - (up * 1.0)[..., None])
    core = brush_core(S, mid, wd)
    out = np.maximum(out, core[..., None])
    out = out * (1 - lip[..., None] * .97)
    v = S.void * (1 - S.rock)
    out = np.maximum(out * (1 - v[..., None]), v[..., None])
    out = out * (1 - (S.rock * ss(.45, .25, S.lit) * .9)[..., None])
    sp = stamp(S.shape, 'burst_b', mid[0][0] - 5 * s, mid[0][1], 400 * s, 12, .36)
    out = out * (1 - (sp * .96 * (1 - v))[..., None])
    f = np.clip(S.fig, 0, 1)[..., None]
    hal = ss(.04, .22, gaussian_filter(f[..., 0], 2.0 * s))[..., None]
    out = np.maximum(out * (1 - hal), hal * .97)
    out = out * (1 - f) + np.clip(b * .62, 0, 1) * f
    out = out + bloom(np.maximum(S.void, core * .8) * (1 - S.fig), 7 * s, .20)[..., None] * (1 - f * .6)
    out = np.maximum(out, (S.sword * .0)[..., None])
    return out


def brush_core(S, mid, wd):
    t = mid[-1]; d = mid[-1] - mid[-5]; d /= np.linalg.norm(d)
    n = t[1] / max(-d[1], .2) * .78
    q = np.linspace(-.12, 1.0, 6)[:, None]
    P = t + d * n * q + np.c_[4 * S.s * np.sin(q * 5), 0 * q]
    return brush(S.shape, 'stroke_great', P, np.interp(q[:, 0], [-.12, .1, 1], [wd[-1] * .72, wd[-1] * .52, wd[-1] * .10]))


def charge(S):
    """Ink drawn out of the shadow toward the sheath; white appears where hair splits."""
    s = S.s; b = grade(S.b, .02, 1.12, 1.0)
    K = np.array(S.pt['S'])[:, :2]; g = K[6]                       # guard
    H, W = S.shape; rng = np.random.default_rng(12)
    f = np.clip(S.fig, 0, 1)
    back, front, white = np.zeros(S.shape), np.zeros(S.shape), np.zeros(S.shape)
    by = S.pt['body']; foot = [np.mean([p[0] for p in by]), max(p[1] for p in by)]
    # orbiting strokes: each is an arc that tightens into the guard
    for i, (a0, sw, r0, sq, wd, nm, fr) in enumerate((
            (200, 250, 500, .46, 46, 'stroke_fly', 0), (20, -215, 440, .55, 34, 'stroke_great', 0), (150, 300, 330, .34, 25, 'stroke_dry', 1),
            (300, 240, 270, .62, 17, 'stroke_wet', 0), (70, -260, 360, .28, 15, 'stroke_thin', 1), (255, 200, 600, .40, 22, 'stroke_dry', 0))):
        q = np.linspace(0, 1, 11)
        th = np.radians(a0 + sw * q); r = r0 * s * (1 - q) ** 1.25 + 10 * s
        P = np.stack([g[0] + r * np.cos(th), g[1] + r * np.sin(th) * sq + (1 - q) * 40 * s], 1)
        w = wd * s * np.interp(q, [0, .3, 1], [1.25, 1., .16])
        m = brush(S.shape, nm, P, w, flip=True, flipv=i % 2 == 0)
        if fr: front = np.maximum(front, m)
        else: back = np.maximum(back, m)
    for i in range(6):
        a0 = rng.uniform(0, 360); sw = rng.choice([-1, 1]) * rng.uniform(120, 230); r0 = rng.uniform(170, 430)
        q = np.linspace(0, 1, 9); th = np.radians(a0 + sw * q); r = r0 * s * (1 - q) ** 1.2 + 6 * s
        P = np.stack([g[0] + r * np.cos(th), g[1] + r * np.sin(th) * .45], 1)
        white = np.maximum(white, brush(S.shape, 'stroke_thin', P, rng.uniform(2.2, 5.) * s * np.interp(q, [0, .5, 1], [.6, 1, .5]), flip=True))
    pool = stamp(S.shape, 'bleed_0', foot[0] + 10 * s, foot[1] - 18 * s, 760 * s, 0, .26)
    beads = splash_around(S, g, rng)
    back = np.clip(back, 0, 1)
    o = b * (1 - (pool * (1 - f) * .94)[..., None])
    o = o * (1 - (back * (1 - f) * .98)[..., None])
    halo = ss(.0, .5, gaussian_filter(back, 2.4 * s)) * (1 - ss(.2, .8, back))
    o = np.maximum(o, (halo * (1 - f) * .42)[..., None])
    o = np.maximum(o, (white * (1 - f * .55))[..., None])
    o = o * (1 - (front * .98)[..., None])
    o = o * (1 - (beads * (1 - ss(0, .2, gaussian_filter(f, 2 * s))) * .97)[..., None])
    fl = np.exp(-(np.hypot(*(np.mgrid[0:H, 0:W] - np.array([g[1], g[0]])[:, None, None])) / (26 * s)) ** 1.2)
    o = o + (fl * .55)[..., None]
    return o + bloom(white, 5 * s, .25)[..., None]


def splash_around(S, g, rng):
    from ws_ink import splash
    H, W = S.shape
    return splash(77, S.shape, 260, lambda n, r: (g[0] / W + r.normal(size=n) * .20, g[1] / H + r.normal(size=n) * .15),
                  (.7 * S.s, 7 * S.s), 2.6, lambda u, v: np.arctan2(g[1] / H - v, g[0] / W - u))


def residue(S):
    """Aftermath: ink dissolves upward out of the fault, white motes sink back."""
    s = S.s; b = grade(S.b, .02, 1.05)
    L, R = S.fault(); M = (L + R) / 2; w = np.hypot(*(R - L).T)
    f = np.clip(S.fig, 0, 1); ink = np.zeros(S.shape); wh = np.zeros(S.shape); rng = np.random.default_rng(6)
    base = M[0]
    # tall plumes climbing out of the fault, thinning as they rise
    for i, (t, wd, ht, al) in enumerate(((.10, 300, 1.15, .95), (.30, 250, 1.5, .85), (.50, 210, 1.7, .7), (.72, 170, 1.8, .55), (.90, 130, 1.6, .4))):
        k = int(t * (len(M) - 1)); z = wd * s
        p = stamp(S.shape, 'bleed_%d' % (i % 3), M[k][0] + (i % 2 - .5) * z * .12, M[k][1] - z * ht * .30, z, (-8, 10, 4, -6, 9)[i], ht)
        fade = np.clip((np.arange(S.H)[:, None] - (M[k][1] - z * ht * .75)) / (z * ht * .9), .12, 1)
        ink = 1 - (1 - ink) * (1 - gaussian_filter(p, .8 * s) * al * fade)
    from ws_ink import splash
    H, W = S.shape
    pick = lambda n, r: r.integers(0, len(M), n)
    def pl(n, r):
        k = pick(n, r); return (M[k, 0] + r.normal(size=n) * (w[k] * .8 + 20 * s)) / W, (M[k, 1] - np.abs(r.normal(size=n)) * (w[k] * .9 + 40 * s)) / H
    drops = splash(5, S.shape, 420, pl, (.6 * s, 4.5 * s), .5)
    motes = splash(9, S.shape, 260, pl, (.5 * s, 2.2 * s), .1)
    occ = np.clip(f, 0, 1)
    o = b * (1 - (ink * (1 - occ) * .95)[..., None])
    o = o * (1 - (drops * (1 - occ) * .95)[..., None])
    o = np.maximum(o, (motes * (1 - occ) * .95)[..., None])
    return o + bloom(motes * (1 - occ), 3.5 * s, .5)[..., None]


JOBS = dict(split=('impact', frame_split), white=('impact', frame_white), black=('impact', frame_black), keyimpact=('impact', lambda S: key_frame(S, 1.0)),
            key=('wide', lambda S: key_frame(S, .95)), widesplit=('wide', frame_split), charge=('ready', charge), residue=('after', residue))
if __name__ == '__main__':
    cache = {}
    for j in WANT:
        n, fn = JOBS[j]
        if n not in cache: cache[n] = Shot(D, n)
        save(fn(cache[n]), os.path.join(OUT, j + '.png')); print(j)
