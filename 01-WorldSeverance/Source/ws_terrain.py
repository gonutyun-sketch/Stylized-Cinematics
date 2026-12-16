"""Eroded mountain range for World Severance (numpy / scipy, system Python).

Writes terrain.npz: height raster over x[-420,420] y[40,640], metres.
"""
import numpy as np, sys, time
from scipy.ndimage import gaussian_filter, map_coordinates
from ws_textures import fbm2, noise2, ss

N = 1900
X0, X1, Y0, Y1 = -420., 420., 40., 640.
rng = np.random.default_rng(2005)

# x, y, height, radius x, radius y - placed by hand for the silhouette
PEAKS = [
    (22, 300, 212, 118, 120),        # the summit that gets severed
    (-38, 285, 128, 70, 80), (74, 292, 141, 62, 80),
    (-118, 330, 150, 88, 95), (-178, 300, 96, 80, 85), (150, 345, 128, 84, 90),
    (205, 300, 92, 78, 78), (-258, 365, 138, 98, 98), (282, 380, 140, 105, 100),
    (-60, 455, 150, 110, 80), (95, 470, 172, 120, 85), (-350, 330, 84, 90, 90), (365, 320, 78, 85, 85),
    (-195, 480, 168, 110, 80), (230, 500, 160, 130, 90),
]


def ridged(shape, cells, rng, oct=7, gain=.52):
    a, w, prev, s = np.zeros(shape), 1., 1., 0
    for _ in range(oct):
        v = 1 - np.abs(2 * noise2(shape, cells, rng) - 1)
        v = v ** 2 * prev
        a += w * v; s += w
        prev = np.clip(v * 1.7, 0, 1); w *= gain
        cells = (cells[0] * 2.03, cells[1] * 2.03)
    return a / s


def gullies(px, py, dx, dy, seed):
    """Directional waves running down-slope, blended over jittered cells.

    (dx, dy) is the across-slope direction (already scaled). Returns height and
    its derivative, so finer octaves can branch off the coarser ones."""
    ix, iy = np.floor(px), np.floor(py)
    fx, fy = px - ix, py - iy
    H = X = Y = W = 0.
    for i in range(-2, 3):
        for j in range(-2, 3):
            k = ((ix + i).astype(np.int64) * 73856093 ^ (iy + j).astype(np.int64) * 19349663 ^ seed * 83492791)
            k = (k ^ (k >> 13)) * 1274126177
            r1 = (k & 1023) / 1023.; r2 = ((k >> 11) & 1023) / 1023.
            qx, qy = fx - i - .15 - .7 * r1, fy - j - .15 - .7 * r2
            w = np.exp(-2.0 * (qx * qx + qy * qy))
            ph = 2 * np.pi * (qx * dx + qy * dy)
            c, s = np.cos(ph), np.sin(ph)
            H = H + c * w; X = X - s * dx * w; Y = Y - s * dy * w; W = W + w
    return H / W, X / W, Y / W


def carve(env, cell, x, y):
    """Branching ridge-and-gully relief on top of the hand placed massif."""
    g = gaussian_filter(env, 5.3 / cell)
    gy, gx = np.gradient(g, cell)
    sl = np.sqrt(gx ** 2 + gy ** 2) + 1e-6
    sx, sy = -gy / sl, gx / sl                                   # across the slope
    amt = ss(.10, .55, sl) * ss(2, 60, g)
    h = np.zeros_like(env); bx = by = 0.
    lam, amp = 62., 15.0
    X, Y = np.broadcast_to(x, env.shape), np.broadcast_to(y, env.shape)
    for o in range(8):
        dx, dy = sx - by * .62, sy + bx * .62                    # branch along the coarser gully
        n = np.sqrt(dx * dx + dy * dy) + 1e-6
        dx, dy = dx / n * .92, dy / n * .92
        v, vx, vy = gullies(X / lam + o * 7.3, Y / lam + o * 3.1, dx, dy, 11 + o)
        sharp = 1 - np.sqrt(np.clip((1 - v) * .5, 0, 1)) * 1.55  # knife ridges, rounded troughs
        h += amp * sharp * amt
        bx, by = bx * .45 + vx / (2 * np.pi), by * .45 + vy / (2 * np.pi)
        lam *= .53; amp *= .54
    return env + h


if __name__ == '__main__':
    t = time.time()
    y = np.linspace(Y0, Y1, N)[:, None]; x = np.linspace(X0, X1, N)[None]
    wx = (fbm2((N, N), (6, 8), rng, 5, .6) - .5) * 125; wy = (fbm2((N, N), (6, 8), rng, 5, .6) - .5) * 125
    env = np.zeros((N, N))
    for px, py, ph, rx, ry in PEAKS:
        d = np.sqrt(((x + wx - px) / rx) ** 2 + ((y + wy - py) / ry) ** 2)
        c = ph * np.clip(1 - d, 0, 1) ** 1.18
        c += ph * .20 * np.exp(-(d / .85) ** 2)
        env = np.maximum(env, c) + .16 * np.minimum(env, c)
    foot = ss(95, 205, y + wy * .5 - 26 * np.exp(-((x - 10) / 60) ** 2))
    r = ridged((N, N), (4.2, 5.6), rng, 3)
    r = (r - r.min()) / np.ptp(r)
    env = env * (.70 + .46 * r) * foot
    cell = (X1 - X0) / N
    e = carve(env, cell, x, y)
    e = np.maximum(e - 3, 0)
    print('carved', e.max(), time.time() - t)
    # hard strata: cliffs step where the layer stack is resistant
    band = 9.0 + 3 * fbm2((N, N), (3, 3), rng, 3)
    tilt = e + .10 * x + (fbm2((N, N), (6, 6), rng, 4) - .5) * 14
    q = tilt / band
    fr = q - np.floor(q)
    step = (np.floor(q) + ss(.18, .82, fr)) * band - tilt
    hi = ss(18, 70, e)
    e = e + step * .34 * hi
    e = np.maximum(e, 0) * ss(.0, 5., np.maximum(e, 0) + .6)
    print('done', e.max(), time.time() - t)
    c1 = (e - gaussian_filter(e, 1.3 / cell)) / 1.1
    c2 = (e - gaussian_filter(e, 6. / cell)) / 5.
    cav = np.clip(.5 * c1 + .5 * c2, -1, 1)
    np.savez_compressed(sys.argv[1], h=e.astype(np.float32), cav=cav.astype(np.float32), ext=np.array([X0, X1, Y0, Y1]))
    from PIL import Image
    gy, gx = np.gradient(e, cell)
    L = np.clip((-gx * .7 + gy * .5 + .45) / np.sqrt(gx ** 2 + gy ** 2 + 1), 0, 1)
    Image.fromarray((L[::-1] * 255).astype(np.uint8)).save(sys.argv[2])
