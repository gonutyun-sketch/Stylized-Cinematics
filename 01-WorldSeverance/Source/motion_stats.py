"""Reads the motion engine like an animator would: balance, arcs, rhythm, overlap, jitter. python motion_stats.py"""
import sys, types, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for m in ('bpy', 'mathutils'): sys.modules.setdefault(m, types.ModuleType(m))
sys.modules['mathutils'].Matrix = sys.modules['mathutils'].Vector = object
import numpy as np, ws_anim as wa, ws_body as wb, ws_sword as ws
FPS = 60; ts = np.arange(0, 7.5, 1 / FPS); R = []
for t in ts: p, M, S = wa.pose(t); R.append((p, M, S, wb.solve(p)))
J = lambda n: np.array([r[3][n].o for r in R]); MASS = dict(pelvis=.22, abdomen=.12, chest=.22, head=.08, foR=.04, foL=.04, haR=.015, haL=.015, shR=.10, shL=.10, ftR=.03, ftL=.03)
com = sum(J(k) * w for k, w in MASS.items()) / sum(MASS.values()); fr, fl = J('ftR'), J('ftL')
spd = lambda X: np.linalg.norm(np.gradient(X, 1 / FPS, axis=0), axis=1); acc = lambda X: np.linalg.norm(np.gradient(np.gradient(X, 1 / FPS, axis=0), 1 / FPS, axis=0), axis=1); jerk = lambda X: np.linalg.norm(np.diff(X, 3, axis=0), axis=1) * FPS ** 3
ang = lambda k: np.array([np.degrees(np.arccos(np.clip((np.trace(a[3][k].R.T @ b[3][k].R) - 1) / 2, -1, 1))) * FPS for a, b in zip(R[:-1], R[1:])])
if __name__ == '__main__':
    print('  t   com(x,y,z)           front-back%  hip  chest  hand  tip(m/s)')
    tip = np.array([wa.on(r[1], ws.L_BLADE) for r in R]); v = dict(hip=spd(J('pelvis')), chest=spd(J('chest')), hand=spd(J('haR')), tip=spd(tip))
    for i in range(0, len(ts), 9):
        a, b = fr[i, 1], fl[i, 1]; lo, hi = min(a, b) - .16, max(a, b) + .06; print('%.2f  %6.3f %6.3f %6.3f  %4.0f%%   ' % (ts[i], *com[i], (com[i, 1] - hi) / (lo - hi) * 100), '  '.join('%5.2f' % v[k][i] for k in v))
    w = (ts > 2.7) & (ts < 3.45)
    print('peak times in the cut:', {k: round(float(ts[w][v[k][w].argmax()]), 3) for k in v}, '| turning', {k: round(float(ts[:-1][w[:-1]][ang(k)[w[:-1]].argmax()]), 3) for k in ('pelvis', 'abdomen', 'chest', 'upR', 'foR', 'haR')})
    still = [(round(float(ts[i]), 2)) for i in range(1, len(ts) - 1) if max(v['hip'][i], v['chest'][i], v['hand'][i]) < .004]; print('dead-still frames', len(still), still[:1], still[-1:])
    for k in ('head', 'chest', 'pelvis', 'haR', 'haL', 'foR', 'foL', 'shR', 'shL'):
        q = jerk(J(k)); i = np.argsort(-q)[:40]; o = []
        for j in i:
            if all(abs(j - x) > 8 for x in o): o.append(j)
        print('jerk', k, [(round(float(ts[j + 1]), 2), int(q[j])) for j in o[:5]])
