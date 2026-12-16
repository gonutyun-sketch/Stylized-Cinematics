"""Animatic sound draft, synthesised from nothing: no samples, no recordings, no music.

python sound.py <outdir>   ->  nine layer WAVs + master (48 kHz, 24 bit, stereo)
Every cue time comes from edit.py, so picture and sound cannot drift apart.
"""
import sys, os
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, fftconvolve, resample_poly
import soundfile as sf
from edit import at, N, FPS

SR = 48000; L = int((N / FPS) * SR); OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(505)
tt = np.arange(L) / SR


def buf(): return np.zeros((L, 2))
def white(n): return rng.standard_normal(n)
def band(x, lo=None, hi=None, o=2):
    if lo and hi: s = butter(o, [lo, hi], 'band', fs=SR, output='sos')
    elif lo: s = butter(o, lo, 'high', fs=SR, output='sos')
    else: s = butter(o, hi, 'low', fs=SR, output='sos')
    return sosfilt(s, x, axis=0)


def put(b, x, t, g=1., pan=0.):
    """Equal power pan, sample accurate."""
    k = len(x) // 6; x = x.copy(); x[-k:] *= (np.cos(np.linspace(0, np.pi, k)) * .5 + .5).reshape(-1, *[1] * (x.ndim - 1))   # no cut tails
    if x.ndim == 1: a = (pan + 1) * np.pi / 4; x = np.stack([x * np.cos(a), x * np.sin(a)], 1) * 1.414
    i = int(round(t * SR)); j = max(0, -i); n = min(len(x), L - i)
    if n > j: b[i + j:i + n] += x[j:n] * g
    return b


def env(n, a, d, p=1.):
    t = np.arange(n) / SR; return np.clip(t / max(a, 1e-4), 0, 1) ** 1.5 * np.exp(-np.maximum(t - a, 0) / d) ** p


def sweep(n, lo, hi, curve=1.):
    """Phase of a gliding tone."""
    u = np.linspace(0, 1, n) ** curve; return 2 * np.pi * np.cumsum(lo * (hi / lo) ** u) / SR


def nm(x): return x / max(np.abs(x).max(), 1e-9)


def moving(x, cut, q=1.6):
    """State variable band filter whose centre moves: cut is an array in Hz."""
    out = np.empty_like(x); lo = bd = 0.; f = 2 * np.sin(np.pi * np.minimum(cut, 9000) / SR); d = 1 / q
    for i in range(len(x)):
        lo += f[i] * bd; hi = x[i] - lo - d * bd; bd += f[i] * hi; out[i] = bd
    return out


def hall(sec, dark, seed, pre=.012):
    """Room built from decaying noise: highs die first."""
    r = np.random.default_rng(seed); n = int(sec * SR); t = np.arange(n) / SR; h = np.zeros((n, 2))
    for lo, hi, k in ((60, 400, 1.), (400, 2000, .62), (2000, 9000, .62 * dark)):
        h += band(r.standard_normal((n, 2)), lo, hi) * np.exp(-6.9 * t / (sec * k))[:, None]
    h[:int(pre * SR)] = 0; return h / np.sqrt((h ** 2).sum(0)).max()


CAVE, PLATE = hall(3.4, .35, 1, .03), hall(1.5, .8, 2)


def wet(b, h, g):
    return b + np.stack([fftconvolve(b[:, c], h[:, c])[:L] for c in (0, 1)], 1) * g


def modal(f0, ratios, decays, amps, n, bend=0.):
    t = np.arange(n) / SR; o = np.zeros(n)
    for r, d, a in zip(ratios, decays, amps):
        o += a * np.exp(-t / d) * np.sin(2 * np.pi * f0 * r * (t + bend * np.exp(-t / .02) * .01) + rng.uniform(0, 6.28))
    return o


# cues ----------------------------------------------------------------------
GRIP, CHARGE, DRAW, RAISE = at('CU', 14), at('CU', 0), at('SD', 74), at('SD', 106)
STEP, SWING, HIT = at('S2', 6), at('S2', 22), at('S2', 32)
WHITE, SPLIT, BLACK, OPEN, DEEP, END = at('IM', 0), at('IM', 3), at('IM', 8), at('S3', 0), at('B1', 0), at('S4', 0)
LY = {}

# 1 ambient: cold wind over a great distance, and the air pressure of the valley
b = buf(); slow = lambda f, s: np.interp(tt, np.arange(0, tt[-1] + 2 / f, 1 / f), np.random.default_rng(s).uniform(.25, 1, len(np.arange(0, tt[-1] + 2 / f, 1 / f))))
for c in (0, 1):
    w = white(L); b[:, c] += moving(w, 320 + 420 * slow(.8, 3 + c), 2.2) * .050 * slow(.6, 5 + c) + band(w, 35, 110) * .10 + moving(white(L), 1500 + 900 * slow(1.1, 8 + c), 5) * .010 * slow(.9, 9 + c)
duck = np.interp(tt, [0, .5, CHARGE, DRAW, RAISE + .35, SWING - .12, SWING, HIT, END, END + 1, N / FPS], [0, 1, .9, .7, .5, .10, .05, .05, .55, .7, .2])
LY['01_Ambient'] = wet(b * duck[:, None], CAVE, .5)

# 2 charge: a resonance that sinks while its upper partials tighten
b = buf(); n = int((RAISE + .30 - CHARGE) * SR); u = np.linspace(0, 1, n); e = u ** 1.6 * np.clip((1 - u) / .10, 0, 1)
for k, (r, a, p) in enumerate(((1, 1, 0), (1.498, .5, -.4), (2.01, .42, .4), (3.03, .25, -.7), (4.07, .18, .7), (5.4, .10, 0))):
    ph = sweep(n, 118 * r, 62 * r * (1 + .02 * k), 1.3); fm = np.sin(ph * 1.005 + (.4 + 2.2 * u) * np.sin(ph * .5))
    put(b, fm * e * a * .16 * (1 + .35 * np.sin(2 * np.pi * (3 + 9 * u) * np.arange(n) / SR + k)), CHARGE, 1, p)
LY['02_EnergyCharge'] = wet(b, PLATE, .5)

# 3 metal: thumb on the guard, the edge leaving the scabbard, a shiver overhead
RAT, b = np.array([1, 1.83, 2.76, 3.91, 5.43, 7.12, 8.9, 11.3]), buf()
put(b, modal(1320, RAT, .50 / RAT ** .55, 1 / RAT ** .7, int(1.4 * SR), .4) * .10, GRIP, 1, .1); put(b, band(white(1400), 2500, 9000) * env(1400, .0005, .004) * .35, GRIP, 1, .1)
n = int((RAISE - DRAW) * SR); u = np.linspace(0, 1, n); rub = moving(white(n), 2400 + 3600 * u ** 1.4, 7.) * np.sin(np.pi * u) ** .7 * (1 + .5 * np.sign(np.sin(sweep(n, 70, 190))))
put(b, band(rub, 1200) * .075, DRAW, 1, -.1)
put(b, modal(1480, RAT * (1 + .004 * np.arange(8)), 1.25 / RAT ** .6, 1 / RAT ** .55, int(2.4 * SR), .7) * env(int(2.4 * SR), .012, 1.1) * .13, RAISE - .10, 1, .15)
put(b, modal(990, RAT, .9 / RAT ** .6, 1 / RAT ** .8, int(1.6 * SR)) * .10, HIT, 1, 0)
LY['03_Metal'] = wet(b, PLATE, .75)

# 4 ink: wet bristles dragged across paper, drawn in, then torn open
def bristle(d, f0, f1, g, seed, grit=.6):
    n = int(d * SR); u = np.linspace(0, 1, n); r = np.random.default_rng(seed); x = r.standard_normal(n)
    gr = band(np.repeat(r.random(n // 90 + 1) ** 3, 90)[:n], None, 900); o = moving(x * (1 - grit + grit * 3 * gr), f0 * (f1 / f0) ** u, 1.4)
    return nm(o * np.sin(np.pi * np.clip(u * 1.02, 0, 1) ** .6) ** 1.2) * g
b = buf()
for i, (t, d, f0, f1, g, p) in enumerate(((CHARGE + .05, .60, 420, 1500, .10, -.7), (CHARGE + .35, .62, 500, 1900, .12, .7), (DRAW - .28, .50, 600, 2400, .14, -.5), (DRAW, .55, 700, 2800, .12, .5))): put(b, bristle(d, f0, f1, g, 20 + i), t, 1.2, p)
put(b, bristle(.34, 260, 2600, .55, 31, .3), SWING - .05, 1, .35); put(b, bristle(.30, 1800, 300, .42, 32, .5), HIT - .03, 1, -.2)
put(b, bristle(.42, 2600, 240, .50, 33, .9), SPLIT - .02, 1, -.8); put(b, bristle(.42, 2200, 200, .50, 34, .9), SPLIT, 1, .8)
for i in range(7): put(b, bristle(rng.uniform(.5, .9), rng.uniform(300, 700), rng.uniform(900, 1600), .035, 40 + i), END + .05 + i * .16, 1, rng.uniform(-.8, .8))
LY['04_Ink'] = wet(b, PLATE, .35)

# 5 white energy: a glassy cluster with no low end, opening and closing like a shutter
b = buf(); n = int(1.5 * SR); t = np.arange(n) / SR
for k, f in enumerate((1870, 2493, 3121, 4207, 5610, 7333)):
    g = np.sin(2 * np.pi * f * t + 1.8 * np.sin(2 * np.pi * f * .251 * t) * np.exp(-t / .3)); put(b, g * env(n, .006, .42 / (1 + .25 * k)) * .060 / (1 + .35 * k), WHITE, 1, (-1) ** k * .6)
pre = int(.20 * SR); put(b, band(white(pre), 3000, 11000) * np.linspace(0, 1, pre) ** 4 * .20, WHITE - .20, 1, 0)
n = int((DEEP + .5 - OPEN) * SR); u = np.linspace(0, 1, n)
for c, p in ((0, -.7), (1, .7)): put(b, moving(white(n), 3800 - 2400 * u + 300 * np.sin(u * 30 + c), 12) * np.minimum(u * 14, 1) * (1 - u) ** 1.3 * .050, OPEN, 1, p)
LY['05_WhiteEnergy'] = wet(b, PLATE, .9)

# 6 impact: the strike, then the far larger arrival. A clear attack so phones can hear it too
def boom(f0, f1, d, g, drive):
    n = int(d * 3.2 * SR); t = np.arange(n) / SR; ph = 2 * np.pi * np.cumsum(f1 + (f0 - f1) * np.exp(-t / .055)) / SR
    return np.tanh(np.sin(ph) * np.exp(-t / d) * drive) / np.tanh(drive) * np.clip(t / .0015, 0, 1) * g
b = buf(); put(b, boom(190, 52, .24, .55, 2.2), HIT); n = int(.09 * SR); put(b, band(white(n), 180, 2400) * env(n, .001, .018) * .70, HIT); put(b, band(white(n), 1500, 7000) * env(n, .0005, .006) * .35, HIT)
put(b, boom(150, 34, .95, .80, 2.6), OPEN); put(b, boom(84, 47, .60, .30, 1.6), OPEN + .02, 1, 0)
n = int(.5 * SR)
for p in (-.6, .6): put(b, band(white(n), 90, 1100) * env(n, .002, .075) * .60, OPEN, 1, p)
sub = int(.55 * SR); put(b, np.sin(sweep(sub, 30, 62)) * np.linspace(0, 1, sub) ** 3 * .22, OPEN - .55)
LY['06_Impact'] = wet(b, CAVE, .13)

# 7 fracture: strata letting go, a chain of cracks that runs away from us toward the mountain
def crack(seed, f, d):
    r = np.random.default_rng(seed); n = int(d * 5 * SR); t = np.arange(n) / SR; x = r.standard_normal(n) * np.exp(-t / d)
    o = band(x, f * .5, f * 2.2) + .5 * band(x, 60, 240); rat = np.sort(r.uniform(1, 6, 7)); return nm(nm(o) + sum(np.sin(2 * np.pi * f * q * .4 * t + i) * np.exp(-t / (d * .6 / q)) for i, q in enumerate(rat)) * .10)
b = buf(); T0, T1 = HIT + .05, HIT + .30
for i in range(16): v = i / 15; put(b, crack(100 + i, 2200 - 1400 * v, .010 + .012 * v), T0 + (T1 - T0) * v ** .8, .34 - .18 * v, .5 - .9 * v)
for i in range(64):
    v = rng.random() ** 1.7; put(b, crack(200 + i, rng.uniform(220, 1700) * (1 - .5 * v), rng.uniform(.012, .07)), OPEN + .02 + v * 1.9, rng.uniform(.06, .30) * (1 - .75 * v), rng.uniform(-.9, .9))
n = int(2.9 * SR); u = np.linspace(0, 1, n)
for p in (-.8, .8): r = white(n); put(b, (band(r, 38, 170) * .50 + moving(r, 420 - 250 * u, 1.2) * .11) * np.minimum(u * 20, 1) * (1 - u) ** 1.7 * (1 + .5 * band(white(n), None, 11) * 12), OPEN, .75, p)
LY['07_Fracture'] = wet(b, CAVE, .30)

# 8 debris: single stones, small ones early and near, big ones late and far below
b = buf(); far = buf()
for i in range(150):
    size = rng.random() ** 2.2; t = OPEN + .35 + rng.gamma(2.2, .62) + size * .5; f = 2600 * (1 - size) ** 1.5 + 130; n = int((.03 + .22 * size) * 5 * SR); q = np.arange(n) / SR
    body = nm(band(white(n), max(60, f * .55), min(11000, f * 1.9)) * np.exp(-q / (.006 + .035 * size)))            # stone is mostly noise, hardly a pitch
    x = nm(body + .22 * sum(np.sin(2 * np.pi * f * r * q + rng.uniform(0, 6)) * np.exp(-q / (.004 + .018 * size)) for r in rng.uniform(.7, 2.6, 4)) + .5 * nm(band(white(n), 1500, 9000)) * np.exp(-q / .0025))
    g = rng.uniform(.04, .13) * (.5 + 1.5 * size); p = rng.uniform(-.85, .85); near = rng.random()
    for k in range(rng.integers(1, 4)): put(b if near < .55 else far, x, t + k * (.07 + .16 * size) * .8 ** k, g * .55 ** k, p)
LY['08_Debris'] = wet(b, PLATE, .22) + wet(band(far, None, 2200), CAVE, .7) * .8

# 9 aftermath: what the valley gives back, then nothing
b = buf(); n = int((N / FPS - DEEP) * SR); u = np.linspace(0, 1, n); x = np.zeros((n, 2))
for f, a in ((49, .5), (73.6, .34), (98.4, .22), (147.9, .14), (233, .06)):
    for c in (0, 1): x[:, c] += np.sin(2 * np.pi * f * (1 + .0018 * c) * np.arange(n) / SR + f) * a
put(b, x * (np.sin(np.pi * np.clip(u * 1.0, 0, 1) ** .45) ** 1.4)[:, None] * .060, DEEP); put(b, boom(70, 41, .5, .16, 1.2), DEEP + .75); put(b, boom(62, 38, .5, .09, 1.2), DEEP + 1.65)
LY['09_Aftermath'] = wet(band(b, None, 900), CAVE, .22)

# mix -----------------------------------------------------------------------
GAIN = {'01_Ambient': 2.6, '02_EnergyCharge': 1.2, '03_Metal': .62, '04_Ink': 1.35, '05_WhiteEnergy': 1.0, '06_Impact': .80, '07_Fracture': 1.25, '08_Debris': 1.15, '09_Aftermath': 1.2}
fade = np.clip(np.minimum(tt / .25, (N / FPS - tt) / .55), 0, 1)[:, None]; mix = buf()
for k in LY: LY[k] = sosfiltfilt(butter(2, 26, 'high', fs=SR, output='sos'), LY[k], axis=0) * GAIN[k] * fade; mix += LY[k]


def limit(x, ceil=.80, look=.004, rel=.14):
    """Look-ahead gain riding: transients stay, nothing crosses the ceiling."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    pk = np.abs(x).max(1); w = int(look * SR) * 2 + 1; need = np.minimum(1, ceil / np.maximum(maximum_filter1d(pk, w), 1e-9)); g = np.empty(L); c = 1.; k = np.exp(-1 / (rel * SR))
    for i in range(L): c = need[i] if need[i] < c else 1 - (1 - c) * k if need[i] >= 1 - (1 - c) * k else need[i]; g[i] = c
    return x * uniform_filter1d(g, w // 2)[:, None]


gate = np.interp(tt, [SWING - .26, SWING - .14, SWING - .05, SWING + .02], [1, .10, .10, 1])[:, None]        # the world holds its breath
for k in LY: LY[k] = LY[k] * gate
mix = sum(LY.values()); drive = 1.0; scale = min(1., .89 / max(np.abs(v).max() for v in LY.values())); mix = limit(mix * drive)
tp = np.abs(resample_poly(mix, 4, 1, axis=0)).max()
if tp > .89: mix *= .89 / tp                                       # -1 dBTP
for k, v in LY.items(): sf.write(os.path.join(OUT, k + '.wav'), v * scale, SR, 'PCM_24')
sf.write(os.path.join(OUT, 'Master.wav'), mix, SR, 'PCM_24')

# checks --------------------------------------------------------------------
db = lambda v: 20 * np.log10(max(v, 1e-9)); mono = mix.mean(1); side = (mix[:, 0] - mix[:, 1]) / 2
print('length %.3f  true peak %.2f dBTP  clipped %d' % (L / SR, db(np.abs(resample_poly(mix, 4, 1, axis=0)).max()), (np.abs(mix) >= .999).sum()))
kw = sosfilt(butter(2, 60, 'high', fs=SR, output='sos'), mix, axis=0); kw = kw + .58 * band(kw, 1700)
bl = int(.4 * SR); P = np.array([(kw[i:i + bl] ** 2).mean(0).sum() for i in range(0, L - bl, bl // 4)]); lk = -.691 + 10 * np.log10(np.maximum(P, 1e-12)); q = P[lk > -70]; q2 = P[lk > -.691 + 10 * np.log10(q.mean()) - 10]
print('loudness about %.1f LUFS (own approximation)' % (-.691 + 10 * np.log10(q2.mean())))
print('mono fold %.1f dB, correlation %.2f' % (db(np.sqrt((mono ** 2).mean())) - db(np.sqrt((mix ** 2).mean())), np.corrcoef(mix.T)[0, 1]))
ph = band(band(mono, 350), None, 12000); print('phone band keeps %.1f dB of the strike' % (db(np.abs(ph[int(HIT * SR):int((HIT + .1) * SR)]).max()) - db(np.abs(mono[int(HIT * SR):int((HIT + .1) * SR)]).max())))
for k, v in LY.items(): print('%-16s peak %6.1f  rms %6.1f  clipped %d' % (k, db(np.abs(v).max() * scale), db(np.sqrt((v ** 2).mean()) * scale), (np.abs(v * scale) >= 1).sum()))
on = lambda t: int(t * SR); e = np.convolve(np.abs(mono), np.ones(240) / 240, 'same'); print('per 0.5 s dB:', ' '.join('%.0f' % db(np.sqrt((mono[i:i + SR // 2] ** 2).mean())) for i in range(0, L - SR // 2, SR // 2)))
for nm, t in (('HIT', HIT), ('OPEN', OPEN)):
    seg = e[on(t) - 2400:on(t) + 4800]; print('%s at %.3f s, steepest rise %.1f ms away' % (nm, t, (np.argmax(np.diff(seg)) - 2400) / 48))
