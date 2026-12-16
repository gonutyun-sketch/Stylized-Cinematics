"""Close each finger on the prop until its skin touches. blender -b -P grip_fit.py -- <char.npz>  ->  grip.json"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import char_rig as cr, char_mesh as cm, ws_anim as wa, ws_body as wb
A = sys.argv[sys.argv.index('--') + 1:]; HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(A[0]); R, F0, p0 = cr.rest_bones(); W = cr.weights(d['P'], d['F'], d['reg'], R); PRESS = -.0007; NM = list(cm.REGIONS)


def gap(Q, M, kind):
    q = (Q - M[:3, 3]) @ M[:3, :3]; z = q[:, 2]; yc = cr_spine(z); rx, ry = ((.0122, .0166) if kind == 'handle' else (.0126, .0232))
    ok = (z < -.002) & (z > -.262) if kind == 'handle' else z > .002
    if kind == 'sheath': yc = yc * 0 + cr_spine(z)
    k0 = np.sqrt((q[:, 0] / rx) ** 2 + ((q[:, 1] - yc) / ry) ** 2); k1 = np.sqrt((q[:, 0] / rx ** 2) ** 2 + ((q[:, 1] - yc) / ry ** 2) ** 2); return np.where(ok, k0 * (k0 - 1) / np.maximum(k1, 1e-6), .05)


from ws_sword import spine_y as cr_spine


class Hand:
    def __init__(s, n, t, kind):
        s.n, s.sg, s.kind = n, (1 if n == 'L' else -1), kind; p, M, Sh = wa.pose(t); s.M = M if kind == 'handle' else Sh; B = wb.solve(p); s.h = B['ha' + n]; me = d['P'][:, 0] * s.sg > 0
        s.v = [np.nonzero(me & (d['reg'][:, NM.index('f%d' % i)] > .9))[0] for i in range(5)]; e = '.' + n; s.names = [['%s%d%s' % (cr.FN[i], j, e) for j in (1, 2, 3)] for i in range(5)]; h0 = F0['ha' + n]; s.Hm = cr.m4(s.h.R, s.h.o) @ np.linalg.inv(h0)

    def skin(s, i, ang):
        f = cm.fingers(s.h, s.sg, dict(ang=ang))[i]; v = s.v[i]; P = np.c_[d['P'][v], np.ones(len(v))]; w = W[v]; o = np.zeros((len(v), 3)); left = np.ones(len(v))
        for j in range(3):
            k = w[:, cr.DEFORM.index(s.names[i][j])]; T = cr.m4(f[j][0].R, f[j][0].o) @ np.linalg.inv(F0['%s%d%s' % (cr.FN[i], j, s.n)]); o += k[:, None] * (P @ T.T)[:, :3]; left -= k
        return o + left[:, None] * (P @ s.Hm.T)[:, :3], w

    def top(s, ang): Q, _ = s.skin(4, ang); return float(((Q - s.M[:3, 3]) @ s.M[:3, 2]).max())

    def g(s, i, ang, seg):
        Q, w = s.skin(i, ang); k = w[:, cr.DEFORM.index(s.names[i][seg])] > .5; q = gap(Q[k], s.M, s.kind); return float(q.min())


def solve(hand):
    A = cm.angles(wb.GRIP); LIM = ((8, 82), (4, 108), (4, 70))
    for i in range(4):
        A[i, :3] = (8, 4, 4)
        for j in range(3):                                         # a joint closes until the phalanx beyond it meets the prop
            best = LIM[j][0]
            for a in np.arange(LIM[j][0], LIM[j][1] + .1, 1.):
                A[i, j] = a
                if hand.g(i, A, j) < PRESS: break
                best = a
            A[i, j] = best
        # tighten: share the flexion so that neither middle nor tip stands off
        c = None
        for a0 in np.arange(max(8, A[i, 0] - 26), A[i, 0] + .1, 2.):
            for a1 in np.arange(20, 109, 2.):
                B = A.copy(); B[i, :2] = a0, a1; g1 = hand.g(i, B, 1)
                if min(g1, hand.g(i, B, 0)) < PRESS * 1.6: break
                for a2 in (15, 25, 35, 45, 55, 65):
                    B[i, 2] = a2; g2 = hand.g(i, B, 2)
                    if g2 < PRESS * 1.6: break
                    q = abs(hand.g(i, B, 0)) + abs(g1) * 1.3 + abs(g2) * 1.3 + 2e-5 * abs(a2 - .45 * a1 - 8)
                    if c is None or q < c[0]: c = (q, a0, a1, a2)
        if c: A[i, :3] = c[1:]
    c = None
    for sw in range(-78, 13, 6):
        for a in range(10 if hand.kind == 'handle' else -20, 61, 5):
            B = A.copy(); B[4] = sw, a, 0, 0
            if hand.g(4, B, 0) < -.001: continue
            for b in range(0, 46, 6):
                B[4, 2] = b
                if hand.g(4, B, 1) < -.001: break
                for e in range(0, 43, 7):
                    B[4, 3] = e; g2 = hand.g(4, B, 2)
                    if g2 < -.0012: break
                    if hand.kind == 'handle' and hand.top(B) > -.011: continue                    # the thumb stays behind the guard
                    q = abs(g2) * 1.5 + abs(hand.g(4, B, 1)) + 2.5e-5 * abs(sw + 34) + 1.5e-5 * (b + e)
                    if c is None or q < c[0]: c = (q, sw, a, b, e)
    if c: A[4] = c[1:]
    return A


if __name__ == '__main__':
    out = {}
    for key, n, t, kind in (('R0', 'R', 1.35, 'handle'), ('R', 'R', 2.9, 'handle'), ('L', 'L', 2.9, 'handle'), ('L1', 'L', 4.0, 'handle'), ('S', 'L', 1.0, 'sheath'), ('S1', 'L', 2.2, 'sheath')):
        H = Hand(n, t, kind); X = solve(H); out[key] = np.round(X, 1).tolist(); print('>', key, kind)
        for i in range(5): print('>   %-6s' % cr.FN[i], out[key][i], 'gap mm', [round(H.g(i, X, j) * 1e3, 1) for j in range(3)])
    json.dump(out, open(os.path.join(HERE, 'grip.json'), 'w'), indent=1)
