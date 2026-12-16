"""FINAL and PROCESS stacked into one vertical frame. python animatic.py <fr> <pr> <out> <part> <parts> | <fr> <pr> <out> pick i,j,k"""
import sys
from PIL import ImageDraw, ImageFont
import film_comp as fc
from scipy.ndimage import maximum_filter
from film_comp import *
from edit import EDIT, CUTS, N

FR, PR, OUT = sys.argv[1:4]; fc.D = FR; os.makedirs(OUT, exist_ok=True)
fc.EDIT[:] = EDIT; first = {n: EDIT.index((n, a)) for n, a, b in CUTS}
fc.IDX = first; fc.STRIKE = first['S2'] + ft.STRIKE
W, H, G = 720, 640, 2
try: FONT = ImageFont.truetype('segoeui.ttf', 19)                # the film uses Segoe UI from Windows; the font is not included
except OSError: FONT = ImageFont.load_default(19)

ARCS = ((200, 290, 1.00, .42, 40, 'stroke_fly', 0, .00), (20, -255, .90, .50, 30, 'stroke_great', 0, .10), (150, 330, .66, .33, 22, 'stroke_dry', 1, .18),
        (300, 280, .56, .58, 15, 'stroke_wet', 0, .30), (70, -300, .72, .28, 13, 'stroke_thin', 1, .26), (255, 240, 1.20, .38, 22, 'stroke_dry', 0, .36), (110, -260, .48, .40, 14, 'stroke_dry', 1, .48))


def charge(S, o, u, R, cx=None):
    """Ink pulled out of the air, round the body and into the mouth of the scabbard. u: 0 first wisp, 1 swallowed."""
    s = S.s; K = np.array(S.pt['K'])[:, :2]; g = K[3] if cx is None else np.asarray(cx); fig = np.clip(S.fig, 0, 1)
    back, front, white = (np.zeros(S.shape) for _ in range(3))
    for a0, sw, r0, sq, wd, nm, fr, lag in ARCS:
        h = (u - lag * .75) / .46                                # head of the stroke along its path
        if not .03 < h < 1.62: continue
        a, b = max(0, h - .62), min(1, h); q = np.linspace(a, b, 11)
        if b - a < .03: continue
        th = np.radians(a0 + sw * q); r = R * r0 * (1 - q) ** 1.25 + 3 * s
        P = np.stack([g[0] + r * np.cos(th), g[1] + r * np.sin(th) * sq + (1 - q) * R * .06], 1)
        v = np.linspace(0, 1, 11); w = wd * R / 330 * np.interp(v, [0, .35, 1], [.15, 1., .30]) * np.interp(q, [0, .6, 1], [1.1, 1, .25])
        m = brush(S.shape, nm, P, np.maximum(w, .8 * s), flip=True)
        if fr: front = np.maximum(front, m)
        else: back = np.maximum(back, m)
        white = np.maximum(white, brush(S.shape, 'stroke_thin', P + np.array([0, -1.]) * w[:, None] * .7, np.maximum(w * .13, .9 * s), flip=True))
    rim = ss(.0, .5, gaussian_filter(back, 2.0 * s)) * (1 - ss(.2, .8, back))
    o = np.maximum(o, (rim * (1 - fig) * .50)[..., None]); o = over(o, back * .97, fig); o = light(o, white, fig * .8, 4 * s, .3)
    o = np.maximum(o, (ss(0, .5, gaussian_filter(front, 1.6 * s)) * (1 - ss(.2, .8, front)) * .40)[..., None]); o = over(o, front * .97)
    # beads, each on its own spiral
    r = seeded(12); n = 90; a0, r0, w0, l0 = r.uniform(0, 6.28, n), r.uniform(.25, 1.15, n), r.uniform(.7, 2.3, n), r.uniform(0, .7, n); bead = np.zeros(S.shape); yy, xx = np.mgrid[-5:6, -5:6]
    for a, c, q, l in zip(a0, r0, w0, l0):
        h = (u - l * .7) / .5
        if not 0 < h < 1: continue
        rr = R * c * (1 - h) ** 1.4; x, y = g[0] + rr * np.cos(a + 3.2 * h), g[1] + rr * np.sin(a + 3.2 * h) * .45; i, j = int(round(y)), int(round(x))
        if 5 < i < S.H - 6 and 5 < j < S.W - 6:
            e = np.clip(q * s * R / 330 * 1.2 + .5 - np.hypot(yy + i - y, xx + j - x), 0, 1) * min(1, h * 6); t_ = bead[i - 5:i + 6, j - 5:j + 6]; np.maximum(t_, e, out=t_)
    o = over(o, bead * .95, fig)
    yy, xx = np.mgrid[0:S.H, 0:S.W]; k = np.clip(u, 0, 1) ** 2 * np.interp(u, [1, 1.35], [1, 0])
    return o + (np.exp(-(np.hypot(xx - g[0], yy - g[1]) / (R * .06)) ** 1.1) * .6 * k)[..., None]


def quiet(f): return base('A1', f)[1] * float(np.interp(f, [0, 18], [0, 1]))


def hands(f):
    """Close on the grip: the first ink is already on its way in."""
    S, o = base('CU', f); return charge(S, o, .05 + .42 * f / 39, 520 * S.s)


def draw(f):
    """Same camera as S1, with passes: the ink is swallowed as the edge comes out."""
    S, o = base('SD', f); u = .42 + (f - 59) / 60 * 1.12
    if u < 1.35: o = charge(S, o, u, 300 * S.s, np.array(S.pt['S'])[0, :2] if 'S' in S.pt else None)
    t = S.pt['t']; K = np.array(S.pt['K'])[:, :2]; g = float(np.interp(t, [1.60, 1.80, 2.10, 2.35], [0, 1, .8, 0]))
    if g > 0:
        yy, xx = np.mgrid[0:S.H, 0:S.W]; r = np.hypot((xx - K[4][0]) * .7, yy - K[4][1]) / S.s; o = o + (np.exp(-(r / 9) ** 1.1) * .5 * g)[..., None]
    return o


def opened(f):
    """The wide shot; toward its end the white leaves the mountain from the top down and only the ground still holds it."""
    o = fc.open_world(f); p = (f - 64) / 44
    if p <= 0: return o
    S = Shot(FR, 'S3_%04d' % f); s = S.s; yy = np.mgrid[0:S.H, 0:S.W][0]; v = np.clip(gaussian_filter(maximum_filter(S.void, 5), .7), 0, 1) * (1 - S.rock)
    hy = np.where((S.flat > .5).mean(1) > .5)[0][0]; top = np.where((v > .5).any(1))[0][0]; sky = np.where(S.sky > .5); low = sky[0] >= np.percentile(sky[0], 92)
    haze = o[sky[0][low], sky[1][low]].mean(0); line = top - 60 * s + (hy - top + 120 * s) * p
    gone = ss(16 * s, -16 * s, yy - line + (S.noise(9, 40, 61, 4) - .5) * 120 * s) * v * (yy < hy + 2)
    return o * (1 - gone[..., None]) + haze * np.interp(yy, [top, hy], [.62, 1.])[..., None] * gone[..., None]


def depth(f):
    """Over the chasm: the last of the white sinks out of sight and the strata are left."""
    from scipy.ndimage import label, distance_transform_edt, maximum_filter1d, binary_closing
    S, o = base('B1', f); u = f / 42
    if u >= 1: return o
    s = S.s; k = o.mean(-1); m = binary_closing(k < .035, np.ones((3, 3))); m[:int(S.H * .36)] = False; lb, n = label(m)
    if not n: return o
    m = lb == np.bincount(lb.ravel())[1:].argmax() + 1; d = distance_transform_edt(m); w = np.maximum(maximum_filter1d(d.max(1), int(21 * s)), 1)[:, None]
    q = ss(-.10, .10, d / w - u * 1.15 + (S.noise(16, 22, 71, 4) - .5) * .7 * min(1, u * 5) + .12 * (1 - u)) * m * (1 - u ** 3)
    return np.maximum(o, (gaussian_filter(q, .7) * .96)[..., None]) + (gaussian_filter(q, 16 * s) * .28 * (1 - u))[..., None] * (.25 + o)


PIC = dict(fc.FN, A1=quiet, CU=hands, SD=draw, S3=opened, B1=depth)


def label(im, t, y):
    d = ImageDraw.Draw(im); d.text((20, y + 14), t, font=FONT, fill=(236, 238, 242), stroke_width=1, stroke_fill=(20, 22, 26))


def frame(i):
    n, f = EDIT[i]; o = np.clip(PIC[n](f), 0, 1)
    if n == 'S4': o = o * float(np.interp(f, [108, 131], [1, 0]))
    q = {'SD': 'S1'}.get(n, n); p = np.asarray(Image.open(os.path.join(PR, '%s_%04d.png' % (q, 0 if n == 'IM' else f))).convert('RGB')).astype(np.float32) / 255
    if n == 'S4': p = p * float(np.interp(f, [108, 131], [1, 0]))
    if n == 'A1': p = p * float(np.interp(f, [0, 18], [0, 1]))
    out = np.full((2 * H, W, 3), .74, np.float32); out[:H - 1] = knock(p, i)[:H - 1]; out[H + 1:] = knock(o, i)[1:]
    out = np.clip(out + (np.random.default_rng(1).random(out.shape) - .5) / 255, 0, 1)
    im = Image.fromarray((out * 255 + .5).astype(np.uint8)); label(im, 'PROCESS', 0); label(im, 'FINAL', H + 1); return im


if __name__ == '__main__':
    todo = list(map(int, sys.argv[5].split(','))) if sys.argv[4] == 'pick' else range(int(sys.argv[4]), N, int(sys.argv[5]))
    for i in todo:
        n, f = EDIT[i]; need = (os.path.join(FR, '%s_%04d.json' % (n, 0 if n == 'IM' else f)), os.path.join(PR, '%s_%04d.json' % ({'SD': 'S1'}.get(n, n), 0 if n == 'IM' else f)))
        z = 0
        while not all(map(os.path.exists, need)):
            time.sleep(2); z += 1
            if z > 600: sys.exit('missing %s %s' % need)
        q = os.path.join(OUT, '%04d.png' % i)
        if sys.argv[4] != 'pick' and os.path.exists(q): continue
        frame(i).save(q, compress_level=2)
    print('ANIMATIC', sys.argv[4])
