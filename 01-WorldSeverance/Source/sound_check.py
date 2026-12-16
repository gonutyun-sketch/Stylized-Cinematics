"""Measures the rendered WAVs. python sound_check.py <dir>"""
import sys, glob, os
import numpy as np, soundfile as sf
from scipy.signal import lfilter, resample_poly, butter, sosfilt
from edit import at, N, FPS
D = sys.argv[1]; x, sr = sf.read(os.path.join(D, 'Master.wav')); db = lambda v: 20 * np.log10(max(float(v), 1e-9))


def lufs(x):                                                       # ITU-R BS.1770 weighting at 48 kHz, gated
    y = lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585], x, axis=0)
    y = lfilter([1, -2, 1], [1, -1.99004745483398, .99007225036621], y, axis=0); w = int(.4 * sr)
    P = np.array([(y[i:i + w] ** 2).mean(0).sum() for i in range(0, len(y) - w + 1, w // 4)]); L = -.691 + 10 * np.log10(np.maximum(P, 1e-12))
    a = P[L > -70]; b = P[(L > -70) & (L > -.691 + 10 * np.log10(a.mean()) - 10)]; return -.691 + 10 * np.log10(b.mean()), L.max()


l, m = lufs(x); mono = x.mean(1)
print('integrated %.1f LUFS, loudest 0.4 s %.1f LUFS, true peak %.2f dBTP, samples at full scale %d' % (l, m, db(np.abs(resample_poly(x, 8, 1, axis=0)).max()), (np.abs(x) > .999).sum()))
print('mono fold %.1f dB, correlation %.2f, DC %.5f, length %.3f s for %d frames' % (db(np.sqrt((mono ** 2).mean())) - db(np.sqrt((x ** 2).mean())), np.corrcoef(x.T)[0, 1], x.mean(), len(x) / sr, N))


def onset(y, t, w=.08):
    """Steepest rise of the envelope above 600 Hz: swells that lead into a hit do not count as the hit."""
    y = sosfilt(butter(2, 600, 'high', fs=sr, output='sos'), y.mean(1)); e = np.sqrt(np.convolve(y ** 2, np.ones(96) / 96, 'full')[:len(y)])
    i = int((t - w) * sr); return (np.argmax(e[i + 96:i + int(2 * w * sr)] - e[i:i + int(2 * w * sr) - 96]) / sr - w) * 1000


for nm, f, t in (('strike', '06_Impact', at('S2', 32)), ('arrival', '06_Impact', at('S3', 0)), ('guard', '03_Metal', at('CU', 4)), ('white frame', '05_WhiteEnergy', at('IM', 0))):
    print('%-12s frame %3d  onset %+.1f ms' % (nm, round(t * 60), onset(sf.read(os.path.join(D, f + '.wav'))[0], t)))
q = at('S2', 22); r = lambda a, b: db(np.sqrt((mono[int(a * sr):int(b * sr)] ** 2).mean())); print('breath %.1f dB, before %.1f dB, strike %.1f dB' % (r(q - .13, q - .06), r(q - .7, q - .3), r(at('S2', 32), at('S2', 32) + .1)))
print('last 0.1 s %.1f dB' % r(N / FPS - .1, N / FPS)); w = sr // 10; v = np.array([db(np.sqrt((mono[i:i + w] ** 2).mean())) for i in range(0, len(mono) - w, w)]); print('biggest rise in 0.1 s: %.1f dB at %.1f s' % (np.diff(v).max(), (np.argmax(np.diff(v)) + 1) / 10))
for f in sorted(glob.glob(os.path.join(D, '*.wav'))): i = sf.info(f); y = sf.read(f)[0]; print('%-20s %s %d Hz %d ch peak %.1f dB' % (os.path.basename(f), i.subtype, i.samplerate, i.channels, db(np.abs(y).max())))
