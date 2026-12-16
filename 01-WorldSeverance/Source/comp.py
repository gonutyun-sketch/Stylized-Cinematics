"""Ink compositor: turns render passes into drawn black-and-white frames.

No colour inversion anywhere - each frame is inked again from light, depth and
silhouette, then strokes are laid along the projected fault.
"""
import sys, os, json
import numpy as np
from PIL import Image
from scipy.ndimage import (gaussian_filter, gaussian_filter1d, map_coordinates, distance_transform_edt,
                           maximum_filter, minimum_filter, binary_dilation, zoom)
from ws_textures import fbm2, noise2, fbm1, ss

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, 'Textures', 'ink')


def img(p):
    a = np.asarray(Image.open(p)).astype(np.float32)
    return a / (65535. if a.max() > 255 else 255.)


def load16(p):
    """16-bit RGB PNG reader (Pillow truncates those to 8 bits)."""
    import zlib, struct
    b = open(p, 'rb').read(); i = 8; d = b''
    while i < len(b):
        n, k = struct.unpack('>I4s', b[i:i + 8]); c = b[i + 8:i + 8 + n]; i += 12 + n
        if k == b'IHDR': w, h, bd, ct = struct.unpack('>IIBB', c[:10])
        if k == b'IDAT': d += c
    ch = {0: 1, 2: 3, 6: 4}[ct]; bpp = ch * bd // 8
    raw = np.frombuffer(zlib.decompress(d), np.uint8).reshape(h, w * bpp + 1)
    out = np.zeros((h, w * bpp), np.uint8); prev = np.zeros(w * bpp, np.uint8)
    for y in range(h):
        f, r = raw[y, 0], raw[y, 1:].copy()
        if f == 2: r = r + prev
        elif f == 1:
            r = np.add.accumulate(r.reshape(w, bpp), 0, dtype=np.uint8).ravel()
        elif f in (3, 4):
            r = r.tolist(); p_ = prev.tolist()
            for x in range(len(r)):
                a = r[x - bpp] if x >= bpp else 0; u = p_[x]
                if f == 3: r[x] = (r[x] + (a + u >> 1)) & 255
                else:
                    c_ = p_[x - bpp] if x >= bpp else 0
                    q = a + u - c_; pa, pb, pc = abs(q - a), abs(q - u), abs(q - c_)
                    r[x] = (r[x] + (a if pa <= pb and pa <= pc else u if pb <= pc else c_)) & 255
            r = np.array(r, np.uint8)
        out[y] = r; prev = r
    a = out.reshape(h, w, ch, bd // 8)
    a = (a[..., 0].astype(np.float32) * 256 + a[..., 1]) / 65535. if bd == 16 else a[..., 0] / 255.
    return a[..., :3].astype(np.float32)


def save(a, path, q=95):
    a = np.clip(a, 0, 1)
    a = a + (np.random.default_rng(1).random(a.shape) - .5) / 255        # dither, no visible grain
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8))
    im.save(path, quality=q) if path.endswith('jpg') else im.save(path)


def catmull(P, n):
    P = np.asarray(P, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    t = np.linspace(0, len(P) - 3 - 1e-6, n); i = t.astype(int); f = (t - i)[:, None]
    a, b, c, d = P[i], P[i + 1], P[i + 2], P[i + 3]
    return .5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)


_tex = {}


def brush(shape, name, pts, width, flip=False, flipv=False, trim=(0, 1), wobble=0.):
    """Lay a strip texture along a path. width: px, scalar or per control point."""
    if name not in _tex:
        _tex[name] = img(os.path.join(TEX, name + '.png'))
    T = _tex[name]
    if flip: T = T[:, ::-1]
    if flipv: T = T[::-1]
    H, W = shape
    P = np.asarray(pts, float)
    wd = np.broadcast_to(np.asarray(width, float), (len(P),))
    C = catmull(np.column_stack([P[:, :2], wd]), 600)
    L = np.hypot(*np.diff(C[:, :2], axis=0).T).sum()
    n, m = int(min(L * 1.6, 9000)) + 8, int(min(C[:, 2].max() * 2.2, 5000)) + 8
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(C[:, :2], axis=0).T))] / L
    u = np.linspace(0, 1, n)
    c = np.stack([np.interp(u, s, C[:, k]) for k in range(3)], 1)
    t = np.gradient(c[:, :2], axis=0); t = gaussian_filter1d(t, n / 60, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    nn = np.stack([-t[:, 1], t[:, 0]], 1)
    v = np.linspace(-1, 1, m)
    X = c[:, None, 0] + nn[:, None, 0] * v[None] * c[:, None, 2]
    Y = c[:, None, 1] + nn[:, None, 1] * v[None] * c[:, None, 2]
    uu = trim[0] + (trim[1] - trim[0]) * u
    hs, ws_ = T.shape
    k = max(1, int(hs / m / 1.3))
    if k > 1:
        T = gaussian_filter(T, (k * .4, 0))
    S = map_coordinates(T, np.meshgrid((v * .5 + .5) * (hs - 1), uu * (ws_ - 1), indexing='ij'), order=1).T
    ok = (X > 0) & (X < W - 1.01) & (Y > 0) & (Y < H - 1.01)
    X, Y, S = X[ok], Y[ok], S[ok]
    i, j = Y.astype(int), X.astype(int); a, b = Y - i, X - j
    num = np.zeros(H * W); den = np.zeros(H * W)
    for di, dj, w in ((0, 0, (1 - a) * (1 - b)), (0, 1, (1 - a) * b), (1, 0, a * (1 - b)), (1, 1, a * b)):
        q = (i + di) * W + j + dj
        num += np.bincount(q, w * S, minlength=H * W); den += np.bincount(q, w, minlength=H * W)
    return np.clip((num / np.maximum(den, .05)).reshape(H, W), 0, 1)


def stamp(shape, name, cx, cy, size, rot=0, sy=1.):
    if name not in _tex:
        _tex[name] = img(os.path.join(TEX, name + '.png'))
    T = _tex[name]; H, W = shape
    k = max(1, T.shape[0] / size / 1.2)
    T = gaussian_filter(T, k * .45) if k > 1.2 else T
    Y, X = np.mgrid[0:H, 0:W].astype(float)
    a = np.radians(rot); dx, dy = (X - cx) / size, (Y - cy) / (size * sy)
    u, v = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
    return map_coordinates(T, [(v + .5) * (T.shape[0] - 1), (u + .5) * (T.shape[1] - 1)], order=1, cval=0)


class Shot:
    lean = .62
    raw = False                                                   # data passes stored linear (film) or sRGB encoded (Phase 01 stills)

    def __init__(self, d, name):
        self.b = load16(os.path.join(d, name + '.png'))
        self.H, self.W = self.b.shape[:2]; self.s = self.W / 1080
        self.shape = (self.H, self.W)
        f = lambda k: load16(os.path.join(d, name + k + '.png')) if self.raw else (lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4))(load16(os.path.join(d, name + k + '.png')))
        if os.path.exists(os.path.join(d, name + '_id.png')):
            self.lit = f('_lit').mean(-1); self.depth = f('_depth').mean(-1); i = f('_id')
            R, G, B = i[..., 0], i[..., 1], i[..., 2]
            self.body = ss(.6, .9, R); self.rock = ss(.2, .4, R) * ss(.75, .6, R)
            self.sword = ss(.6, .9, G); self.sheath = ss(.2, .4, G) * ss(.8, .6, G)
            self.void = ss(.6, .9, B); self.wall = ss(.30, .42, B) * ss(.7, .58, B); self.top = ss(.1, .2, B) * ss(.42, .30, B)
            self.fig = np.clip(self.body + self.sword + self.sheath, 0, 1)
            self.flat = self.top * ss(2.13, 2.06, self.depth * 3)
            self.sky = np.clip(1 - self.fig - self.rock - self.void - self.wall - self.top, 0, 1)
        self.pt = json.load(open(os.path.join(d, name + '.json')))

    def noise(self, cy, cx, seed, o=4):
        return fbm2(self.shape, (cy, cx), np.random.default_rng(seed), o)

    def lines(self, w=1.0, seed=1):
        """Contours whose weight swells and breaks like a loaded brush."""
        d = self.depth * 3; g = []
        for r in (1, 2, 3):
            q = max(1, int(round(r * self.s))); y, x = np.mgrid[-q:q + 1, -q:q + 1]
            fp = x * x + y * y <= (q + .3) ** 2                   # round nib
            e = maximum_filter(d, footprint=fp) - minimum_filter(d, footprint=fp)
            g.append(ss(.012 * (1 + .4 * r), .030 * (1 + .4 * r), e))
        n = self.noise(26, 26, seed, 4)
        sel = np.clip((n - .28) / .40, 0, 1) * 3 * w
        L = np.where(sel < 1, g[0] * np.clip(sel * 1.8, 0, 1), np.where(sel < 2, g[1], g[2]))
        loose = ss(.0, .25, gaussian_filter(self.rock, 2.6 * self.s))      # stones are inked as masses, not outlines
        return gaussian_filter(L, .45 * self.s) * (1 - loose)

    def ink(self, bias=0., seed=3):
        """Tone to brush: solid black, dragged dry hair, bare paper. 1 = ink."""
        sh = self.noise(8, 150, seed, 3); hair = self.noise(14, 420, seed + 1, 2); blot = self.noise(9, 9, seed + 2, 5)
        t = self.lit * 1.15 + (sh - .5) * .42 + (blot - .5) * .30 + bias
        solid = ss(.335, .30, t)
        drag = ss(.62, .56, t) * ss(.50, .56, hair)
        return np.clip(np.maximum(solid, drag * .97), 0, 1)

    def fault(self):
        """Mid line of the opening in pixels, foot to summit, extended into the sky."""
        L, R = np.array(self.pt['left']), np.array(self.pt['right'])
        z = np.array(self.pt['worldz'])
        e = int(np.argmax(z)) + 1
        return L[:e, :2], R[:e, :2]

    def side(self):
        """Signed: <0 west of the fault, >0 east (fault extended above and below)."""
        L, R = self.fault(); M = (L + R) / 2
        y = M[:, 1]; o = np.argsort(y)
        pl = np.array(self.pt['plane'])[:, :2]
        top = pl[pl[:, 1] < y.min()]
        ys = np.r_[top[::-1, 1], y[o]]; xs = np.r_[top[::-1, 0] + (M[o][0, 0] - np.interp(y.min(), pl[::-1, 1], pl[::-1, 0])), M[o][:, 0]]
        # below the strike point the division runs on, under the figure, off the frame
        b = M[0]; ext = np.linspace(0, 1, 8)[1:]
        ys = np.r_[ys, b[1] + (self.H * 1.05 - b[1]) * ext]
        xs = np.r_[xs, b[0] - (self.H * 1.05 - b[1]) * self.lean * ext ** .9]
        o = np.argsort(ys)
        yy = np.arange(self.H)
        x = np.interp(yy, ys[o], xs[o])
        return np.arange(self.W)[None] - x[:, None], x


def grade(b, black=.012, gamma=1.0, gain=1.06, cool=.0):
    b = np.clip((b - black) / (1 - black) * gain, 0, 1) ** gamma
    s = b * b * (3 - 2 * b)
    return b * .55 + s * .45


def bloom(m, r, a):
    return a * (gaussian_filter(m, r) * .6 + gaussian_filter(m, r * 3.2) * .4)
