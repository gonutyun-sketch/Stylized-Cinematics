"""Original textures for Phase 01, synthesised with numpy / scipy only."""
import numpy as np, os, sys
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, zoom

ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def noise1(n, cells, rng):
    k = rng.random(cells + 4)
    return map_coordinates(k, [np.linspace(1, cells + 1, n)], order=3)


def noise2(shape, cells, rng, order=3):
    g = rng.random((int(cells[0]) + 4, int(cells[1]) + 4))
    y = np.linspace(1, cells[0] + 1, shape[0])
    x = np.linspace(1, cells[1] + 1, shape[1])
    return map_coordinates(g, np.meshgrid(y, x, indexing='ij'), order=order)


def fbm1(n, cells, rng, oct=6, gain=.5, ridged=False):
    a, s, w = np.zeros(n), 0, 1.
    for _ in range(oct):
        v = noise1(n, cells, rng)
        if ridged:
            v = 1 - np.abs(2 * v - 1)
        a += w * v; s += w; w *= gain; cells *= 2
    return a / s


def fbm2(shape, cells, rng, oct=5, gain=.5):
    a, s, w = np.zeros(shape), 0, 1.
    cy, cx = cells
    for _ in range(oct):
        a += w * noise2(shape, (cy, cx), rng); s += w; w *= gain; cy *= 2; cx *= 2
    return a / s


def blade(path, seed=11, W=8192, H=512):
    """R silver edge whose border is a mountain ridgeline, G strata inlay, B haze."""
    rng = np.random.default_rng(seed)
    v = np.linspace(0, 1, H)[:, None]                      # 0 spine, 1 edge
    r = fbm1(W, 13, rng, 7, .52, True)
    r = (r - r.min()) / (r.max() - r.min())
    edge = .80 - .20 * r ** 1.5
    silver = ss(-.006, .006, v - edge)
    lines = np.zeros((H, W))
    for i in range(1, 7):
        sm = gaussian_filter1d(r, 14 * i ** 1.6) ** 1.5
        y = .80 - .20 * sm - .052 * i - .018 * fbm1(W, 9, rng, 3)
        th = (.0052 - .0005 * i) * (.35 + 1.1 * fbm1(W, 46, rng, 3))
        gate = ss(.47, .55, fbm1(W, 10 + 3 * i, rng, 3)) if i > 1 else 1
        lines = np.maximum(lines, ss(1.25, .65, np.abs(v - y) / th) * gate * (y > .27))
    haze = fbm2((H, W), (2, 240), rng, 4, .5)
    haze = (haze - haze.min()) / np.ptp(haze) * .45
    Image.fromarray((np.dstack([silver, lines * (1 - silver), haze]) * 255).astype(np.uint8)).save(path)


def sigil(path, seed=8, W=8192, H=512, mm=(800., 33.5)):
    """Script that only shows when the blade wakes: rings, each cut once and slipped, strung on a broken line.
    R the script, G how late it wakes (0 at the guard, 1 at the tip)."""
    rng = np.random.default_rng(seed); X, Y = np.meshgrid((np.arange(W) + .5) / W * mm[0], (np.arange(H) + .5) / H * mm[1]); out = np.zeros((H, W)); aa = .05
    line = lambda d, w: ss(w + aa, w - aa, np.abs(d))
    x = 34.; k = 0
    while x < 735:
        R = (4.1 if k % 4 == 0 else 2.5 if k % 2 == 0 else 1.5) * (1 - .25 * x / 800); cy = 9.2 - 1.6 * x / 800; tilt = np.radians(62 + 8 * (k % 3)); slip = .30 * R * (1 if k % 2 else -1)
        a, b = max(0, int((x - 14) / mm[0] * W)), min(W, int((x + 14) / mm[0] * W)); px, py = X[:, a:b] - x, Y[:, a:b] - cy; d = np.array([np.cos(tilt), np.sin(tilt)]); s = px * -d[1] + py * d[0]; sg = np.where(s > 0, .5, -.5)
        qx, qy = px - d[0] * slip * sg, py - d[1] * slip * sg; rr = np.hypot(qx, qy); g = line(rr - R, .15)
        if R > 2: g = np.maximum(g, line(rr - R * .62, .09)); g = np.maximum(g, line(rr - R * 1.28, .07) * (np.sin(np.arctan2(qy, qx) * 3 + k) > -.2))
        if R > 3: g = np.maximum(g, ss(R * .25 + aa, R * .25 - aa, rr)); g = np.maximum(g, line(qy, .08) * (rr > R * .62) * (rr < R))
        cut = line(s, .10) * (np.abs(px * d[0] + py * d[1]) < R * 1.75); g = np.maximum(g * (np.abs(s) > .22), cut); out[:, a:b] = np.maximum(out[:, a:b], g)
        nx = x + R * 1.35 + (6.5 if k % 4 == 3 else 4.2) + rng.uniform(0, 2.2); nR = (4.1 if (k + 1) % 4 == 0 else 2.5 if (k + 1) % 2 == 0 else 1.5) * (1 - .25 * nx / 800); n2 = nx + nR * 1.35
        c0, c1 = x + R * 1.42, n2 - nR * 1.42                                         # the thread between two rings, stepped once
        m = (X > c0) & (X < c1); st = np.where(X > (c0 + c1) / 2, .45, -.45); out = np.maximum(out, line(Y - cy - st, .085) * m); x = n2; k += 1
    late = (X / mm[0] + .035 * (fbm1(W, 40, rng, 3)[None] - .5)).clip(0, 1); Image.fromarray((np.dstack([out, late, out * 0]) * 255).astype(np.uint8)).save(path)


def rock(path, seed=5, N=1024):
    """Tileable-enough scratch/grit map used for lacquer micro surface."""
    rng = np.random.default_rng(seed)
    g = rng.random((N, N)) > .9988
    s = gaussian_filter(g.astype(float), (0.4, 14)) + gaussian_filter((rng.random((N, N)) > .9988).astype(float), (9, .4))
    s = np.clip(s / s.max() * 1.6, 0, 1)
    Image.fromarray((s * 255).astype(np.uint8)).save(path)


if __name__ == '__main__':
    d = sys.argv[1]
    os.makedirs(d, exist_ok=True)
    if not os.path.exists(os.path.join(d, 'blade.png')): blade(os.path.join(d, 'blade.png'))
    sigil(os.path.join(d, 'sigil.png'))
    if not os.path.exists(os.path.join(d, 'micro.png')): rock(os.path.join(d, 'micro.png'))
