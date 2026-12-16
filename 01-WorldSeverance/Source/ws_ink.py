"""Procedural brush and ink: every mark is simulated, nothing is sampled.

stroke()  bristle model on a strip (u along, v across) -> coverage
splash()  thrown ink: beads, tails, satellites
bleed()   ink dispersing in water, for residual energy
"""
import numpy as np, os, sys
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from ws_textures import fbm1, fbm2, noise2, noise1, ss


def stroke(seed, W=4096, H=1024, press=((0, .0), (.04, .55), (.12, .42), (.5, .30), (.8, .46), (1, .02)),
           load=((0, 1.5), (.25, 1.2), (.6, .72), (.85, .38), (1, .05)), rough=.05, spray=1., split=.0):
    """press: half width profile, load: remaining ink (under ~.8 the brush breaks into flying white)."""
    r = np.random.default_rng(seed)
    u = np.linspace(0, 1, W); v = np.linspace(-1, 1, H)[:, None]
    pu, pw = zip(*press); lu, lw = zip(*load)
    half = gaussian_filter1d(np.interp(u, pu, pw), W * .012)
    drift = (fbm1(W, 4, r, 3) - .5) * .16 * half
    # two independent outlines: slow hand tremor + fast hair fringe
    def edge():
        return half * (1 + (fbm1(W, 9, r, 4) - .5) * .42) + (fbm1(W, 90, r, 5, .62) - .5) * rough * 2.2
    top, bot = edge(), edge()
    x = np.where(v < drift, (v - drift) / np.maximum(top, 1e-4), (v - drift) / np.maximum(bot, 1e-4))
    body = 1 - np.abs(x)
    # bristles converge and spread with the brush: noise in normalised v
    k = 210
    rows = np.clip((x * .5 + .5), 0, 1)
    tab = np.stack([fbm1(W, 7, r, 5, .55) for _ in range(k)])            # ink along each hair bundle
    tab = tab - tab.mean(1, keepdims=True) * .55
    hair = r.random(k)[:, None] * .75 + .25 * gaussian_filter1d(r.random(k), 3)[:, None]
    tab = tab * 1.15 + hair * .85
    tab = gaussian_filter(tab, (.35, 2))
    uu = np.broadcast_to(np.arange(W)[None], (H, W))
    dry = map_coordinates(tab, [rows * (k - 1), uu], order=1, mode='nearest')
    fine = fbm2((H, W), (240, 26), r, 2)
    ink = np.interp(u, lu, lw)[None] + .28 * np.clip(body, 0, 1) - .10
    if split:                                                             # a river of white down the middle
        c = (fbm1(W, 6, r, 4) - .5) * .5
        ink = ink - split * np.exp(-((x - c) / (.10 + .22 * fbm1(W, 8, r, 4))) ** 2) * ss(.02, .2, u)
    cov = ss(-.035, .035, ink - dry * .78 - (fine - .5) * .42 + .06)
    paper = fbm2((H, W), (260, 1000), r, 2)
    cov = cov * ss(.0, .05, body + (paper - .5) * .10)
    # fibres that leave the body at the fringe
    fr = ss(.80, .90, fbm2((H, W), (190, 12), r, 2) / .75) * ss(-.34, -.02, body) * (half > .015)
    cov = np.maximum(cov, fr * ss(.95, .6, np.abs(v)))
    if spray:
        cov = np.maximum(cov, splash(seed + 99, (H, W), int(230 * spray), lambda n, q: (
            np.clip(q.random(n) ** .8, 0, 1), np.clip(.5 + (q.normal(size=n) * .20), .02, .98)), (1.2, 10), stretch=2.4))
    e = ss(0, .012, u) * ss(1, .985, u)
    return np.clip(cov * e * ss(1, .93, np.abs(v)), 0, 1)


def splash(seed, shape, n, place, size=(2, 26), stretch=1.6, ang=None):
    """Beads with surface tension tails. place(n, rng) -> (u, v) in 0..1."""
    r = np.random.default_rng(seed)
    H, W = shape
    out = np.zeros(shape, np.float32)
    us, vs = place(n, r)
    for i in range(n):
        s = size[0] + (size[1] - size[0]) * r.random() ** 4.5
        a = (r.normal() * .35) if ang is None else ang(us[i], vs[i]) + r.normal() * .12
        L = s * (1 + stretch * r.random() ** 2 * 3)
        R = int(L * 2.2 + 4)
        cx, cy = us[i] * W, vs[i] * H
        x0, x1, y0, y1 = int(max(cx - R, 0)), int(min(cx + R, W)), int(max(cy - R, 0)), int(min(cy + R, H))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        Y, X = np.mgrid[y0:y1, x0:x1]
        dx, dy = X - cx, Y - cy
        p = dx * np.cos(a) + dy * np.sin(a); q = -dx * np.sin(a) + dy * np.cos(a)
        th = np.arctan2(q, p)
        w = 1 + .07 * np.sin(3 * th + r.random() * 6) + .04 * np.sin(5 * th + r.random() * 6)
        t = np.clip((p + s * .5) / (L + s), 0, 1)                      # bulb to tail
        rad = s * w * np.where(t < .22, 1, (1 - np.clip((t - .22) / .78, 0, 1)) ** 1.6 * .8 + .2 * (1 - t))
        d = np.minimum(np.hypot(p, q) - s * w, np.where((p > 0) & (p < L + s), np.abs(q) - rad * .86, 9.))
        out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], ss(.8, -.8, d))
    return out


def burst(seed, S=2048, rays=46):
    """Radial splash of a struck brush: lobes, spikes and thrown beads."""
    r = np.random.default_rng(seed)
    Y, X = np.mgrid[0:S, 0:S] / (S / 2) - 1
    R = np.hypot(X, Y); T = np.arctan2(Y, X)
    n = 4096
    sp = np.zeros(n)
    a = np.linspace(-np.pi, np.pi, n, endpoint=False)
    for _ in range(rays):
        c, w, h = r.uniform(-np.pi, np.pi), r.uniform(.006, .05), r.random() ** 2.2 * .62 + .05
        d = np.abs((a - c + np.pi) % (2 * np.pi) - np.pi)
        sp = np.maximum(sp, h * np.clip(1 - d / w, 0, 1) ** 1.7)
    base = .22 + .10 * np.interp(a, np.linspace(-np.pi, np.pi, 15), np.append(k := r.random(14), k[0])) + sp
    lim = np.interp(T, a, gaussian_filter1d(base, 2, mode='wrap'))
    g = ss(.006, -.006, R - lim - (fbm2((S, S), (40, 40), r, 3) - .5) * .03)
    g = np.maximum(g, splash(seed + 7, (S, S), 420, lambda m, q: (
        (lambda th, rr: (.5 + .5 * rr * np.cos(th), .5 + .5 * rr * np.sin(th)))(q.uniform(-np.pi, np.pi, m), .28 + .62 * q.random(m) ** 1.2)),
        (1.5, 22), 3.0, lambda u, v: np.arctan2(v - .5, u - .5)))
    return g


def bleed(seed, S=2048, aspect=1.0):
    """Plume of ink in water: repeatedly folded noise, hard front, soft tail."""
    r = np.random.default_rng(seed)
    H, W = S, int(S * aspect)
    y, x = np.mgrid[0:H, 0:W].astype(float)
    y /= H; x /= H
    qx, qy = x.copy(), y.copy()
    for o in range(5):
        c = 2.2 * 1.9 ** o
        p = fbm2((H, W), (c, c * aspect), r, 2)
        gy, gx = np.gradient(gaussian_filter(p, 2)); s = H / c
        qx += gy * s * .115 / 1.35 ** o; qy -= gx * s * .115 / 1.35 ** o   # curl: folds, never compresses
    d = np.hypot((qx - aspect / 2) / aspect, (qy - .5) * 1.15) * 2
    f = map_coordinates(fbm2((H, W), (9, 9 * aspect), r, 6, .6), [np.clip(qy, 0, 1) * (H - 1), np.clip(qx / aspect, 0, 1) * (W - 1)], order=1, mode='reflect')
    v = .86 - d + (f - .5) * 1.5
    core = ss(.18, .42, v)
    veil = ss(-.02, .5, v) * .55
    rim = np.exp(-((v - .13) / .035) ** 2) * .55
    return np.clip(np.maximum(core * .96, np.maximum(veil, rim)) * ss(1.0, .86, d) * ss(1.0, .80, np.maximum(np.abs(x / aspect * 2 - 1), np.abs(y * 2 - 1)) + (f - .5) * .5), 0, 1)


def save(a, path):
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(path)


if __name__ == '__main__':
    d = sys.argv[1]; os.makedirs(d, exist_ok=True)
    j = lambda n: os.path.join(d, n)
    save(stroke(1, 6144, 1024, split=.55), j('stroke_great.png'))
    save(stroke(2, 4096, 768, press=((0, 0), (.05, .30), (.5, .52), (.9, .30), (1, .0)), load=((0, 1.1), (.4, .8), (1, .25)), rough=.08), j('stroke_dry.png'))
    save(stroke(3, 4096, 512, press=((0, 0), (.1, .16), (.6, .34), (1, .0)), load=((0, 1.6), (.7, 1.0), (1, .3)), rough=.09, spray=.6), j('stroke_thin.png'))
    save(stroke(4, 4096, 1024, press=((0, 0), (.02, .20), (.35, .62), (.8, .74), (1, .55)), load=((0, 1.2), (.3, .70), (.7, .34), (1, .0)), rough=.10), j('stroke_fly.png'))
    save(stroke(5, 4096, 768, press=((0, 0), (.06, .5), (.3, .36), (.7, .22), (1, .0)), load=((0, 1.7), (.5, 1.1), (1, .4)), rough=.06, split=.2), j('stroke_wet.png'))
    save(burst(6), j('burst_a.png')); save(burst(16, rays=70), j('burst_b.png'))
    for i in range(3):
        save(bleed(30 + i, 1400), j('bleed_%d.png' % i))
    for i in range(4):
        q = np.random.default_rng(70 + i)
        y, x = np.mgrid[-1:1:768j, -1:1:768j]
        n = fbm2((768, 768), (3.5, 3.5), q, 6, .58); n = (n - n.min()) / np.ptp(n)
        save(np.clip((n * 1.5 - .25 - np.hypot(x, y) * .95), 0, 1) ** 1.2 * ss(1, .55, np.hypot(x, y)), j('dust_%d.png' % i))
