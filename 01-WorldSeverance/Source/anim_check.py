"""Numeric check and stick preview of ws_anim (runs outside Blender)."""
import sys, types, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for m in ('bpy', 'mathutils'):
    sys.modules[m] = types.ModuleType(m)
sys.modules['mathutils'].Matrix = sys.modules['mathutils'].Vector = object
import numpy as np
import ws_body as wb, ws_anim as wa, ws_sword as ws
from PIL import Image, ImageDraw
FPS = 60; ts = np.arange(0, 7.5, 1 / FPS)
R = []
for t in ts:
    p, K, S = wa.pose(t); B = wb.solve(p); R.append((p, K, S, B))
J = lambda n: np.array([r[3][n].o for r in R])
def seg(a, b, c, d):
    """distance between segment ab (blade) and capsule axis cd, sampled"""
    q = np.linspace(0, 1, 40)[:, None]; A = a + (b - a) * q; C = c + (d - c) * q
    return np.linalg.norm(A[:, None] - C[None], axis=-1).min()
er = {n: np.array([np.linalg.norm(r[3]['ha' + n].o - r[0]['hand' + n]) for r in R]) for n in 'RL'}
ef = {n: np.array([np.linalg.norm(r[3]['ft' + n].o - r[0]['foot' + n]) for r in R]) for n in 'RL'}
for n in 'RL':
    print('reach', n, 'max %.1f mm at %.2f' % (er[n].max() * 1e3, ts[er[n].argmax()]), '| foot max %.1f mm at %.2f' % (ef[n].max() * 1e3, ts[ef[n].argmax()]))
    b = ts[er[n] > .004]; print('   over 4mm:', np.round(b[[0, -1]], 2) if len(b) else 'none', len(b)); b = ts[ef[n] > .004]; print('   foot over 4mm:', np.round(b[[0, -1]], 2) if len(b) else 'none', len(b))
v = lambda X: np.linalg.norm(np.gradient(X, 1 / FPS, axis=0), axis=1)
hr, pel = v(J('haR')), v(J('pelvis')); tip = np.array([wa.on(r[1], ws.L_BLADE) for r in R]); vt = v(tip)
w = lambda a, b: (ts >= a) & (ts <= b)
print('hand: draw/raise peak %.1f | overhead min %.2f | cut peak %.1f at %.2f' % (hr[w(1.6, 2.7)].max(), hr[w(2.6, 3.05)].min(), hr[w(3, 3.5)].max(), ts[w(3, 3.5)][hr[w(3, 3.5)].argmax()]))
print('tip peak %.1f at %.2f | pelvis peak %.2f at %.2f | raise tip peak %.1f' % (vt.max(), ts[vt.argmax()], pel.max(), ts[pel.argmax()], vt[w(1.6, 2.8)].max()))
for nm in ('haR', 'haL', 'foR', 'foL', 'head', 'pelvis', 'shR', 'shL', 'chest'):
    a = np.linalg.norm(np.gradient(np.gradient(J(nm), 1 / FPS, axis=0), 1 / FPS, axis=0), axis=1); i = a[3:-3].argmax() + 3
    print('acc', nm, round(a[i]), 'at', round(ts[i], 2), end=' ; ')
print()
for nm, c in (('head', lambda B: (B['head'].to((0, 0, .05)), B['head'].to((0, 0, .16)), .095)), ('trunk', lambda B: (B['pelvis'].o, B['chest'].to((0, 0, .18)), .125)),
              ('thighL', lambda B: (B['thL'].o, B['shL'].o, .075)), ('thighR', lambda B: (B['thR'].o, B['shR'].o, .075)), ('upL', lambda B: (B['upL'].o, B['foL'].o, .05)), ('foL', lambda B: (B['foL'].o, B['haL'].o, .035)), ('upR', lambda B: (B['upR'].o, B['foR'].o, .05))):
    for what, k in (('blade', 1), ('sheath', 2)):
        d = []
        for r, t in zip(R, ts):
            a, b, rad = c(r[3]); M = r[k]
            lo = .10 if k == 1 else .30
            hi = ws.L_BLADE
            if k == 1 and t < wa.T['draw']: d.append(9); continue
            d.append(seg(wa.on(M, lo), wa.on(M, hi), a, b) - rad)
        d = np.array(d); print('%s-%s min %.0f mm at %.2f' % (what, nm, d.min() * 1e3, ts[d.argmin()]), end=' ; ')
print()
# angles: elbows, knees
for n in 'RL':
    e = [np.degrees(np.arccos(np.clip(np.dot(r[3]['up' + n].R[:, 2], r[3]['fo' + n].R[:, 2]), -1, 1))) for r in R]
    h = [np.degrees(np.arccos(np.clip(np.dot(r[3]['ha' + n].R[:, 2], r[3]['fo' + n].R[:, 2]), -1, 1))) for r in R]
    tw = [r[3]['tw' + n] for r in R]
    print(n, 'elbow flex %.0f..%.0f' % (min(e), max(e)), 'wrist bend max %.0f at %.2f' % (max(h), ts[int(np.argmax(h))]), 'forearm twist %.0f..%.0f (at %.2f/%.2f)' % (min(tw), max(tw), ts[int(np.argmin(tw))], ts[int(np.argmax(tw))]))
pl = [abs(np.dot(wa.on(r[1], q) - wa.V(wa.PLANE_X, 0, 0), wa.N)) for r, t in zip(R, ts) if wa.T['cut'] <= t <= 3.5 for q in (.1, .4, .8)]
print('blade off fault plane during cut: max %.2f mm' % (max(pl) * 1e3))
# sticks
def draw(d, r, ox, oy, s, view):
    pr = (lambda q: (ox - q[1] * s, oy - q[2] * s)) if view == 'side' else (lambda q: (ox + q[0] * s, oy - q[2] * s))
    B = r[3]
    for n, c in (('L', (120, 160, 220)), ('R', (240, 170, 110))):
        d.line([pr(B['chest'].to((0, 0, .21))), pr(B['up' + n].o), pr(B['fo' + n].o), pr(B['ha' + n].o)], fill=c, width=4)
        d.line([pr(B['pelvis'].o), pr(B['th' + n].o), pr(B['sh' + n].o), pr(B['ft' + n].o), pr(B['ft' + n].to((0, -.14, -.05)))], fill=c, width=4)
    d.line([pr(B[k].o) for k in ('pelvis', 'abdomen', 'chest', 'neck', 'head')], fill=(230, 230, 230), width=5)
    c = pr(B['head'].to((0, 0, .11))); d.ellipse([c[0] - .1 * s, c[1] - .12 * s, c[0] + .1 * s, c[1] + .12 * s], outline=(230, 230, 230), width=3)
    d.line([pr(wa.on(r[2], q)) for q in (0, .4, .82)], fill=(110, 110, 110), width=3)
    d.line([pr(wa.on(r[1], q)) for q in (-.25, 0)], fill=(255, 80, 80), width=5); d.line([pr(wa.on(r[1], q)) for q in np.linspace(0, .8, 6)], fill=(255, 255, 255), width=3)
if len(sys.argv) > 1:
    want = [float(x) for x in sys.argv[2].split(',')]; n = len(want); cols = 8; rows = -(-n // cols)
    im = Image.new('RGB', (cols * 250, rows * 560), (28, 30, 34)); d = ImageDraw.Draw(im)
    for i, t in enumerate(want):
        r = R[int(round(t * FPS))]; x, y = (i % cols) * 250, (i // cols) * 560
        py = r[3]['pelvis'].o[1]
        rr = r
        draw(d, r, x + 95 + py * 115, y + 265, 115, 'side'); draw(d, r, x + 125, y + 545, 115, 'front'); d.text((x + 8, y + 6), '%.2f' % t, fill=(255, 230, 0))
        d.line([(x, y + 265), (x + 250, y + 265)], fill=(70, 70, 70)); d.line([(x, y + 545), (x + 250, y + 545)], fill=(70, 70, 70))
    im.save(sys.argv[1])
wr = {n: np.array([np.degrees(np.arccos(np.clip(np.dot(r[3]['ha' + n].R[:, 2], r[3]['fo' + n].R[:, 2]), -1, 1))) for r in R]) for n in 'RL'}
print('t      ' + ' '.join('%5.2f' % t for t in np.arange(0, 5.9, .25)))
for n in 'RL': print('wrist' + n, ' '.join('%5.0f' % wr[n][int(t * 60)] for t in np.arange(0, 5.9, .25)))
hd = {n: np.array([r[3]['ha' + n].R[:, 0] for r in R]) for n in 'RL'}
for n in 'RL':
    sp = np.degrees(np.arccos(np.clip((hd[n][1:] * hd[n][:-1]).sum(1), -1, 1))); i = sp.argmax(); print('hand turn/frame', n, round(sp[i], 1), 'at', round(ts[i], 2))
    sp = np.array([np.linalg.norm(R[i + 1][3]['fo' + n].o - R[i][3]['fo' + n].o) for i in range(len(R) - 1)]); i = sp.argmax(); print('elbow step mm', n, round(sp[i] * 1e3), 'at', round(ts[i], 2))
