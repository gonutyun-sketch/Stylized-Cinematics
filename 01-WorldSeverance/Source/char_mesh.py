"""Production mannequin: one all-quad mesh whose loops run around every joint.

1. The form is sculpted once, in an A-pose, as a signed distance field (no voxels: it is
   evaluated exactly at the points that need it).
2. A hand-planned cage (torso grid, arm and leg openings, thumb and finger sockets) is
   dropped on that form and fitted until its *subdivided* surface lies on it.

The skeleton keeps the segment lengths of ws_body, so the approved motion still applies.
python char_mesh.py <out.npz>
"""
import sys
import numpy as np
import ws_body as wb
from ws_body import V, norm, rot, Bone, Part, ell, lof, loft, smin

ARM_DIR = norm(V(.74, -.02, -.67))
REST_GRAB = dict(curl=(9, 13, 9), thumb=(10, 12, 10), spread=5)
HIP_Z = .9660


def rest_pose():
    S = V(.180, .010, HIP_Z + .245 + .212); H = S + ARM_DIR * (wb.UP + wb.FO - .0022)
    m = lambda v: v * V(-1, 1, 1)
    p = dict(pelvis=(0, 0, HIP_Z), handL=H, handR=m(H), elbowL=(0, 1, 0), elbowR=(0, 1, 0), fingersL=ARM_DIR, fingersR=m(ARM_DIR), thumbL=(0, -1, 0), thumbR=(0, -1, 0),
             footL=(.118, .012, .072), footR=(-.118, .012, .072), foot_rL=(0, 0, 8), foot_rR=(0, 0, -8), grabL=REST_GRAB, grabR=REST_GRAB)
    return p


def angles(c):
    """Every finger angle of a hand pose: four curls of three, then thumb (swing, flex, middle, tip)."""
    if 'ang' in c: return np.array(c['ang'], float)
    t = c['thumb']; return np.array([[q * (1 + .05 * i) for q in c['curl']] + [0] for i in range(4)] + [[-38 + t[0] * .25, t[0], t[1] * .55, t[2] * .55]], float)


def fingers(h, s, c):
    """Phalanx frames and lengths: index..little, then thumb. Same construction as the posing code."""
    inw = -s; out = []; A = angles(c)
    ys = (-.0300, -.0100, .0102, .0288); ls = ((.044, .026, .021), (.048, .030, .022), (.045, .028, .022), (.035, .021, .019))
    for i in range(4):
        o = h.to((-inw * .001, ys[i], -.089 - (.0, .003, .001, -.006)[i])); R = h.R @ rot('x', (1.5 - i) * -c.get('spread', 0)); f = []
        for j in range(3):
            R = R @ rot('y', -inw * A[i, j]); b = Bone(o, R); f.append((b, ls[i][j])); o = b.to((0, 0, -ls[i][j]))
        out.append(f)
    t = A[4]; o = h.to((inw * .008, -.028, -.022)); R = h.R @ rot('x', t[0]) @ rot('y', -inw * t[1]); f = []
    for j, l in enumerate((.042, .032, .025)):
        if j: R = R @ rot('x', t[j + 1]) @ rot('y', -inw * t[j + 1])
        b = Bone(o, R); f.append((b, l)); o = b.to((0, 0, -l))
    return out + [f]


ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def chain(b0, b1, l0, w, s, rx, rf, rb, cx=0, cy=0, k=.03, cap=None):
    """One loft running through a bent joint: no bulge where two segments would overlap."""
    s = np.asarray(s, float)

    def fn(P):
        W = np.stack(P, -1) @ b0.R.T + b0.o; A = np.stack(P, -1); B = (W - b1.o) @ b1.R - V(0, 0, l0)
        t = ss(l0 - w, l0 + w, -(A[..., 2] + B[..., 2]) / 2)[..., None]; Q = A * (1 - t) + B * t
        return loft(tuple(Q[..., i].astype(np.float32) for i in range(3)), -s, rx, rf, rb, cx, cy, cap)
    return Part(b0, k, (-.16, -.18, -s.max() - .1), (.16, .18, .12), fn)


# ---------------------------------------------------------------- the form
def torso(B):
    pe, ab, ch, ne, he = B['pelvis'], B['abdomen'], B['chest'], B['neck'], B['head']
    z = [-.075, -.02, .04, .10, .16, .23, .30, .37, .43, .475, .505]
    rx = [.112, .146, .150, .135, .125, .129, .141, .151, .146, .120, .085]
    rf = [.066, .084, .088, .085, .083, .089, .099, .104, .094, .072, .052]
    rb = [.076, .092, .085, .073, .069, .075, .089, .100, .098, .082, .062]
    cy = [.004, .004, .001, 0, 0, 0, .001, .004, .009, .015, .021]
    P = [Part(pe, .05, (-.26, -.22, -.2), (.26, .22, .62), lambda P: loft(P, z, rx, rf, rb, 0, cy, cap=.04)),
         ell(pe, (0, -.030, -.052), (.066, .046, .052), .05)]
    for s in (-1, 1):
        P += [ell(pe, (s * .072, .050, -.062), (.074, .070, .092), .05, (6, 0, s * 8)),          # gluteus
              ell(pe, (s * .128, .004, .010), (.026, .050, .060), .06),                            # iliac
              ell(ch, (s * .078, -.066, .138), (.088, .036, .058), .045, (6, s * 14, s * 16)),     # pectoral
              ell(ch, (s * .112, .030, .080), (.046, .066, .130), .07, (0, s * 13, 0)),            # latissimus
              ell(ch, (s * .084, .074, .156), (.062, .030, .078), .045, (0, s * -12, 0)),          # scapula
              ell(ch, (s * .066, .026, .234), (.104, .040, .036), .060, (0, s * 27, 0)),           # trapezius
              ell(ch, (s * .094, -.030, .228), (.086, .012, .010), .030, (0, s * 4, s * 14)),      # clavicle
              ell(ab, (s * .034, -.072, .030), (.030, .020, .105), .04),                           # rectus
              ell(ab, (s * .036, .056, .030), (.026, .022, .120), .04)]                            # erector
    for s in (-1, 1):
        P.append(ell(ne, (s * .030, -.030, .020), (.014, .016, .070), .025, (-14, s * -16, 0)))     # sternomastoid
    P += [lof(ne, [-.045, .02, .07, .115], [.078, .0605, .0565, .055], [.053, .054, .053, .048], [.064, .059, .057, .055], k=.05),
          ell(he, (0, .014, .134), (.0775, .0985, .0995), .03), ell(he, (0, -.026, .094), (.0645, .069, .087), .04),
          ell(he, (0, -.042, .046), (.050, .052, .046), .04), ell(he, (0, -.070, .024), (.022, .020, .017), .035),
          ell(he, (0, -.080, .090), (.012, .013, .034), .045), ell(he, (0, -.068, .130), (.048, .020, .015), .05)]
    for s in (-1, 1): P.append(ell(he, (s * .036, -.052, .082), (.020, .022, .016), .04))           # cheek planes
    return P


AS = [0, .07, .14, .21, .262, .288, .318, .355, .395, .440, .490, .530, .565]
ARX = [.041, .045, .0445, .0395, .0370, .0370, .0390, .0410, .0395, .0345, .0265, .0215, .0200]
ARF = [.048, .052, .0520, .0430, .0375, .0370, .0405, .0430, .0420, .0380, .0320, .0290, .0285]
ARB = [.050, .054, .0510, .0430, .0385, .0385, .0385, .0400, .0395, .0360, .0310, .0285, .0280]
ACY = [0, 0, 0, .003, .005, .006, .003, 0, 0, 0, 0, 0, 0]
LS = [0, .06, .15, .26, .36, .41, .437, .47, .52, .575, .65, .735, .80, .850]
LRX = [.076, .084, .0820, .0700, .0580, .0540, .0530, .0500, .0520, .0520, .0430, .0335, .0305, .0330]
LRF = [.074, .086, .0880, .0770, .0610, .0550, .0530, .0475, .0440, .0420, .0385, .0340, .0320, .0360]
LRB = [.078, .086, .0820, .0700, .0570, .0520, .0510, .0530, .0590, .0590, .0470, .0350, .0345, .0390]
LCX = [.006, .006, .004, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
LCY = [0, 0, 0, 0, 0, 0, .001, .005, .010, .012, .010, .010, .012, .012]


def arm(B, n, s):
    u, f, h = B['up' + n], B['fo' + n], B['ha' + n]
    return [chain(u, f, wb.UP, .035, AS, ARX, ARF, ARB, 0, ACY, .035),
            ell(u, (s * -.004, .001, -.042), (.051, .060, .088), .050, (0, s * -4, 0)),                # deltoid
            ell(u, (s * .016, .000, -.085), (.036, .046, .062), .045),
            ell(u, (0, -.024, -.148), (.032, .032, .076), .035), ell(u, (0, .024, -.120), (.035, .031, .088), .035),
            ell(f, (s * .010, -.010, -.060), (.028, .034, .085), .035), ell(f, (s * -.010, .004, -.075), (.028, .034, .090), .035),
            ell(u, (0, .032, -.286), (.015, .012, .018), .028),                                       # olecranon
            ell(f, (s * .010, .022, -.246), (.008, .008, .010), .020)]                                # ulna


def hand(B, n, s):
    h = B['ha' + n]; inw = -s; F = fingers(h, s, REST_GRAB)
    P = [lof(h, [.016, -.02, -.055, -.088], [.0200, .0178, .0158, .0128], [.0282, .0345, .0405, .0385], [.0275, .0330, .0385, .0375], k=.016, cap=.012),
         ell(h, (inw * .009, -.022, -.034), (.0165, .0205, .0360), .018, (14, 0, 0)), ell(h, (inw * .007, .022, -.040), (.0130, .0150, .0340), .016),
         ell(h, (inw * .002, -.036, -.050), (.0085, .0160, .0240), .020, (-24, 0, 0))]                # web of the thumb
    rs = (.0092, .0096, .0091, .0079)
    for i in range(4):
        for j, (b, l) in enumerate(F[i]):
            r0, r1 = rs[i] * (1.04, .95, .88)[j], rs[i] * (.93, .86, .72)[j]
            P.append(lof(b, [0, -l * .5, -l], [r0, (r0 + r1) / 2 * .97, r1], [r0, (r0 + r1) / 2 * .97, r1], [r0, (r0 + r1) / 2 * .97, r1], k=.006))
    for (b, l), r0, r1 in zip(F[4], (.0150, .0112, .0102), (.0118, .0100, .0078)): P.append(lof(b, [0, -l], [r0, r1], [r0, r1], [r0, r1], k=.010))
    return P


def leg(B, n, s):
    t, c, f = B['th' + n], B['sh' + n], B['ft' + n]; b = Bone(f.to((0, -.02, -.030)), f.R @ rot('x', -90))
    return [chain(t, c, wb.TH, .045, LS, LRX, LRF, LRB, [s * v for v in LCX], LCY, .045),
            ell(t, (s * .028, -.036, -.200), (.046, .044, .150), .04), ell(t, (s * -.026, -.032, -.335), (.030, .032, .058), .035), ell(t, (0, .030, -.230), (.055, .042, .140), .04),
            ell(c, (0, -.036, .010), (.027, .016, .034), .045),                                       # patella
            ell(c, (s * .017, .036, -.112), (.031, .034, .084), .035), ell(c, (s * -.020, .034, -.130), (.031, .035, .088), .035),
            ell(f, (0, .034, -.034), (.0315, .036, .040), .035), ell(f, (s * .030, .008, -.004), (.010, .014, .015), .02), ell(f, (s * -.030, -.002, .004), (.010, .014, .015), .02),
            lof(f, [.0, -.030], [.033, .035], [.040, .060], [.038, .038], cy=[.006, -.012], k=.045),
            lof(b, [0, -.055, -.110, -.150], [.034, .038, .043, .037], [.030, .027, .020, .0150], [.034, .030, .024, .0180], cx=[0, s * .002, s * .004, 0], cy=[.008, .014, .021, .025], k=.045, cap=.028)]


class Form:
    def __init__(self, B):
        self.B = B; self.T = torso(B); self.L = []
        for s, n in ((-1, 'R'), (1, 'L')):
            self.L += [(arm(B, n, s) + hand(B, n, s), B['up' + n].o, .072, .10, .22, None), (leg(B, n, s), B['th' + n].o, .046, .12, .30, B['ft' + n])]

    def parts(self, D, parts, X):
        for q in parts:
            m = q.k + .03; i = np.nonzero(((X > q.lo - m) & (X < q.hi + m)).all(1))[0]
            if len(i) == 0: continue
            Y = (X[i] - q.bone.o) @ q.bone.R; D[i] = smin(D[i], q.fn((Y[:, 0].astype(np.float32), Y[:, 1].astype(np.float32), Y[:, 2].astype(np.float32))).astype(np.float64), q.k)
        return D

    def __call__(self, X):
        X = np.asarray(X, float).reshape(-1, 3); D = self.parts(np.full(len(X), .25), self.T, X)
        for parts, j, k0, r0, r1, f in self.L:
            A = self.parts(np.full(len(X), .25), parts, X)
            if f is not None:
                near = ((X - f.o) ** 2).sum(1) < .28 ** 2; h = (X - f.o) @ f.R[:, 2] + .070; A = np.where(near, -smin(-A, h, .012), A)
            w = 1 - np.clip((np.linalg.norm(X - j, axis=1) - r0) / (r1 - r0), 0, 1); D = smin(D, A, np.maximum(k0 * w * w * (3 - 2 * w), .0015))
        return D

    def grad(self, X, e=.0006):
        d = self(np.concatenate([X + e * a for a in np.eye(3)] + [X - e * a for a in np.eye(3)])).reshape(6, -1); g = ((d[:3] - d[3:]) / (2 * e)).T
        return g

    def project(self, X, it=4, lim=.02):
        for _ in range(it):
            d = self(X); g = self.grad(X); st = g * (d / np.maximum((g ** 2).sum(1), .2))[:, None]; l = np.linalg.norm(st, axis=1, keepdims=True); X = X - st * np.minimum(1, lim / np.maximum(l, 1e-9))
        return X

    def ray(self, O, D, rmax, n=90):
        """First way out of the form, starting inside."""
        O, D = np.broadcast_to(O, D.shape), D / np.linalg.norm(D, axis=1, keepdims=True); rmax = np.broadcast_to(rmax, len(D)).astype(float)
        r = np.linspace(.004, 1, n)[None] * rmax[:, None]; d = self((O[:, None] + D[:, None] * r[..., None]).reshape(-1, 3)).reshape(len(D), n)
        out = d > 0; i = np.where(out.any(1), out.argmax(1), n - 1); q = r[np.arange(len(D)), i]; return O + D * q[:, None]


# ---------------------------------------------------------------- the cage
REGIONS = dict(torso=('', 'c'), arm=('arm',), hand=('hand', 'web'), f0=('fin0',), f1=('fin1',), f2=('fin2',), f3=('fin3',), f4=('thumb',), leg=('leg',), foot=('foot',))


class Cage:
    def __init__(self): self.P, self.F, self.tag = [], [], []

    def v(self, p, tag=''): self.P.append(np.asarray(p, float)); self.tag.append(tag); return len(self.P) - 1
    def ring(self, pts, tag=''): return [self.v(p, tag) for p in pts]

    def tube(self, a, b):
        n = len(a)
        for i in range(n): self.F.append((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))


def build_cage(S, B):
    C = Cage(); X, Y, Z = np.eye(3); rd = np.radians
    # torso: 9 columns from front centre round the left side to back centre
    th = np.arange(9) * np.pi / 8; mix = lambda f, s, b: np.where(th < np.pi / 2, f + (s - f) * np.sin(th) ** 2, b + (s - b) * np.sin(th) ** 2)
    rows = []
    fl = lambda z, c=(0, .004), rm=.22: S.ray(np.stack([np.full(9, c[0]), np.full(9, c[1]), z], 1), np.stack([np.sin(th), -np.cos(th), 0 * th], 1), rm)

    def sph(c, ph, rm=.2): ph = rd(ph); return S.ray(np.array(c), np.stack([np.cos(ph) * np.sin(th), -np.cos(ph) * np.cos(th), np.sin(ph)], 1), rm)
    rows.append(fl(np.array([.886, .893, .915, .948, .968, .950, .912, .880, .866]), rm=.17))
    for q in ((.932, 1.003, .922), (.985, 1.030, .978), (1.035, 1.060, 1.033), (1.085, 1.098, 1.085), (1.138, 1.143, 1.138), (1.192, 1.198, 1.192), (1.246, 1.262, 1.246), (1.294, 1.30, 1.298), (1.340, 1.34, 1.348), (1.384, 1.385, 1.394), (1.424, 1.43, 1.438)):
        rows.append(fl(mix(*q), rm=.18))
    rows.append(sph((0, .012, 1.400), mix(26, 32, 40))); rows.append(sph((0, .014, 1.405), mix(43, 57, 55)))
    rows.append(fl(mix(1.500, 1.520, 1.530), (0, .016), .1)); rows.append(fl(mix(1.533, 1.552, 1.566), (0, .010), .1))
    hc = (0, -.008, 1.686)
    for q in ((-60, -50, -41), (-45, -37, -29), (-27, -22, -15), (-9, -7, -2), (9, 9, 12), (27, 27, 28), (45, 45, 45), (63, 63, 63)): rows.append(sph(hc, mix(*q)))
    # arm opening
    f = B['upL']; h = B['haL']; fo = B['foL']; al = np.arange(12) * np.pi / 6
    c0 = V(.148, .012, 1.384); d0 = -np.cos(al)[:, None] * Z - np.sin(al)[:, None] * Y; rm = np.interp(al, rd([0, 60, 120, 180, 240, 300, 360]), [.072, .09, .09, .10, .09, .09, .072]); hole = S.ray(c0, d0, rm)
    order = [(7, 4), (7, 3), (8, 3), (9, 3), (10, 3), (11, 3), (11, 4), (11, 5), (10, 5), (9, 5), (8, 5), (7, 5)]
    T = {}
    for i, r in enumerate(rows):
        for j in range(9):
            if 8 <= i <= 10 and j == 4: continue
            p = r[j].copy()
            if (i, j) in order: p = hole[order.index((i, j))]
            if j in (0, 8): p[0] = 0
            T[i, j] = C.v(p, 'c' if j in (0, 8) else '')
    nr = len(rows)
    for i in range(nr - 1):
        for j in range(8):
            if 7 <= i <= 10 and j in (3, 4): continue
            C.F.append((T[i, j], T[i, j + 1], T[i + 1, j + 1], T[i + 1, j]))
    # crown: half of a 4 x 4 patch
    t = [T[nr - 1, j] for j in range(9)]; G = {(0, 2): t[0], (0, 3): t[1], (0, 4): t[2], (1, 4): t[3], (2, 4): t[4], (3, 4): t[5], (4, 4): t[6], (4, 3): t[7], (4, 2): t[8]}
    top = S.ray(np.array(hc), Z[None], .2)[0]
    for i in (1, 2, 3):
        for j in (2, 3): G[i, j] = C.v(top + V((j - 2) * .021, (i - 2) * .024, -.003 * ((j - 2) ** 2 + (i - 2) ** 2)), 'c' if j == 2 else '')
    for i in range(4):
        for j in (2, 3): C.F.append((G[i, j], G[i, j + 1], G[i + 1, j + 1], G[i + 1, j]))
    # arm
    prev = [T[q] for q in order]; d1 = norm(f.o - fo.o); d2 = norm(fo.o - h.o)
    for s in (.022, .052, .088, .128, .170, .210, .242, .267, .288, .309, .335, .370, .410, .450, .487, .518, .540):
        k = ss(wb.UP - .04, wb.UP + .04, s); c = (f.o - d1 * s) * (1 - k) + (fo.o - d2 * (s - wb.UP)) * k + Y * np.interp(s, AS, ACY)
        ax = norm((d1 * (1 - k) + d2 * k) * ss(-.02, .085, s) - X * (1 - ss(-.02, .085, s))); x = norm(np.cross(Y, ax)); y = np.cross(ax, x)
        r = C.ring(S.ray(c, -np.cos(al)[:, None] * x - np.sin(al)[:, None] * y, .075), 'arm'); C.tube(prev, r); prev = r
    # hand: thumb side k2-4, back of the hand k4-8, little finger side k8-10, palm k10-2
    hx, hy, hz = h.R.T
    def hring(z, hw, t0, yb=None):
        yb = np.array([-.86, -.43, 0, .43, .86]) * hw if yb is None else np.array(yb); q = np.zeros((12, 3))
        for a, k in enumerate((4, 5, 6, 7, 8)): q[k] = (t0, yb[a], z)
        for a, k in enumerate((2, 1, 0, 11, 10)): q[k] = (-t0, yb[a], z)
        q[3] = (0, yb[0] * 1.13, z); q[9] = (0, yb[4] * 1.13, z); return h.o + q @ h.R.T
    H = [prev]
    for z, hw, t0, yb in ((-.014, .033, .018, None), (-.036, .036, .016, None), (-.058, .0385, .015, None), (-.080, .040, .013, (-.038, -.020, 0, .0195, .0365)), (-.100, .040, .009, (-.0385, -.0200, .0003, .0198, .0368))):
        r = C.ring(hring(z, hw, t0, yb), 'hand'); H.append(r)
    for i in range(5):
        for k in range(12):
            if i in (1, 2) and k in (2, 3): continue
            C.F.append((H[i][k], H[i][(k + 1) % 12], H[i + 1][(k + 1) % 12], H[i + 1][k]))
    FG = fingers(h, 1, REST_GRAB); w = H[5]
    D, Pm = [w[k] for k in (4, 5, 6, 7, 8)], [w[k] for k in (2, 1, 0, 11, 10)]; M = [w[3]] + [C.v((C.P[D[i]] + C.P[Pm[i]]) / 2, 'web') for i in (1, 2, 3)] + [w[9]]
    be = rd([-30, 30, 90, 150, 210, 270])
    for i in range(4):
        prev = [D[i], D[i + 1], M[i + 1], Pm[i + 1], Pm[i], M[i]]; F = FG[i]; J = [F[0][0].o, F[1][0].o, F[2][0].o, F[2][0].to((0, 0, -F[2][1]))]; l = [q[1] for q in F]
        st = [(0, .018), (0, l[0] * .62), (0, l[0] - .0062), (1, 0), (1, .0062), (1, l[1] * .52), (1, l[1] - .0056), (2, 0), (2, .0056), (2, l[2] * .55), (2, l[2] * .90), (2, l[2] + .0035)]
        for j, (a, z) in enumerate(st):
            b = F[a][0]; R = b.R if z > 0 else (F[a - 1][0].R + b.R) / 2; c = J[a] - b.R[:, 2] * z
            r = C.ring(S.ray(c, np.cos(be)[:, None] * R[:, 0] + np.sin(be)[:, None] * R[:, 1], .0125) if j < len(st) - 1 else c + (np.cos(be)[:, None] * R[:, 0] + np.sin(be)[:, None] * R[:, 1]) * .0036, 'fin%d' % i); C.tube(prev, r); prev = r
        C.F += [(prev[5], prev[0], prev[1], prev[2]), (prev[2], prev[3], prev[4], prev[5])]
    # thumb
    prev = [H[1][3], H[1][4], H[2][4], H[3][4], H[3][3], H[3][2], H[2][2], H[1][2]]; F = FG[4]; an = rd([180, 135, 90, 45, 0, -45, -90, -135]); l = [q[1] for q in F]
    st = [(0, .028), (0, l[0] - .007), (0, l[0] - .001), (1, .005), (1, .011), (1, l[1] * .62), (1, l[1] - .0055), (2, 0), (2, .0060), (2, l[2] * .55), (2, l[2] * .88), (2, l[2] + .0025)]
    for j, (a, z) in enumerate(st):
        b = F[a][0]; ax = b.R[:, 2]; n = norm(hx - ax * np.dot(hx, ax)); m = np.cross(ax, n); m = m if np.dot(m, -hz) > 0 else -m; c = b.o - ax * z; d = np.cos(an)[:, None] * m + np.sin(an)[:, None] * n
        r = C.ring(S.ray(c, d, .018) if j < len(st) - 1 else c + d * .0040, 'thumb'); C.tube(prev, r); prev = r
    o = C.v(np.mean([C.P[q] for q in prev], 0) - F[2][0].R[:, 2] * .004, 'thumb'); C.F += [(prev[0], prev[1], prev[2], o), (o, prev[2], prev[3], prev[4]), (prev[6], o, prev[4], prev[5]), (prev[7], prev[0], o, prev[6])]
    # leg: torso columns, then the strip between the legs (back to front)
    cr = [C.v(p, 'c') for p in ((0, .050, .858), (0, .004, .850), (0, -.040, .860))]; prev = [T[0, j] for j in range(9)] + cr; t, c_, a = B['thL'], B['shL'], B['ftL']; ga = rd(-30 + 30 * np.arange(12)); d1, d2 = norm(t.o - c_.o), norm(c_.o - a.o)
    for s, tilt in ((.085, .55), (.125, .28), (.170, .08), (.222, 0), (.275, 0), (.325, 0), (.367, 0), (.402, 0), (.432, 0), (.460, 0), (.490, 0), (.530, 0), (.575, 0), (.625, 0), (.680, 0), (.732, 0), (.778, 0), (.812, 0)):
        k = ss(wb.TH - .05, wb.TH + .05, s); ax = norm(d1 * (1 - k) + d2 * k); c = (t.o - d1 * s) * (1 - k) + (c_.o - d2 * (s - wb.TH)) * k + Y * np.interp(s, LS, LCY); d = np.sin(ga)[:, None] * (X + Z * tilt) - np.cos(ga)[:, None] * Y
        r = C.ring(S.ray(c, d, np.where(abs(ga - rd(270)) < .6, .094 if s < .2 else .12, .13)), 'leg'); C.tube(prev, r); prev = r
    # foot: the tube turns under the instep, the heel is the outside of the turn
    fx, fy, fz = a.R.T
    for ps, py, pz, ln in ((22, -.040, .030, .10), (46, -.046, .021, .115), (70, -.052, .012, .10), (90, -.062, .004, .075), (90, -.086, -.006, .064), (90, -.110, -.016, .054), (90, -.134, -.026, .044), (90, -.156, -.033, .037), (90, -.174, -.038, .030)):
        v = np.cos(rd(ps)) * fy - np.sin(rd(ps)) * fz; c = a.to((0, py, pz)) + v * ln * .5; d = np.sin(ga)[:, None] * fx - np.cos(ga)[:, None] * v; r = C.ring(S.ray(c, d, .085), 'foot'); C.tube(prev, r); prev = r
    r = prev; m = [C.v((C.P[r[i]] + C.P[r[j]]) / 2 - fy * .012, 'foot') for i, j in ((0, 8), (1, 7), (2, 6))]; g = [[r[11], r[0], r[1], r[2], r[3]], [r[10], *m, r[4]], [r[9], r[8], r[7], r[6], r[5]]]
    for i in range(2):
        for j in range(4): C.F.append((g[i][j], g[i][j + 1], g[i + 1][j + 1], g[i + 1][j]))
    # mirror
    P = np.array(C.P); cen = np.array([q == 'c' for q in C.tag]); F = np.array(C.F); u, F = np.unique(F, return_inverse=True); F = F.reshape(-1, 4); P, cen = P[u], cen[u]; n = len(P); reg = np.array([[t in q for q in REGIONS.values()] for t in C.tag], float)[u]; mp = np.arange(n); mp[~cen] = n + np.arange((~cen).sum()); P = np.concatenate([P, P[~cen] * V(-1, 1, 1)])
    F = np.concatenate([F, mp[F][:, ::-1]]); mir = np.empty(len(P), int); mir[:n] = mp; mir[mp] = np.arange(n)
    return P, orient(P, F), mir, np.concatenate([reg, reg[~cen]])


def orient(P, F):
    """Make neighbours agree, then point outward."""
    from collections import defaultdict, deque
    E = defaultdict(list)
    for i, f in enumerate(F):
        for k in range(4): E[frozenset((f[k], f[(k + 1) % 4]))].append((i, f[k]))
    bad = [tuple(e) for e, v in E.items() if len(v) != 2]; assert not bad, ('open or non manifold edges', len(bad), P[[b[0] for b in bad[:6]]])
    flip = np.full(len(F), -1); flip[0] = 0; q = deque([0]); nb = defaultdict(list)
    for (i, a), (j, b) in E.values(): nb[i].append((j, a == b)); nb[j].append((i, a == b))
    while q:
        i = q.popleft()
        for j, same in nb[i]:
            if flip[j] < 0: flip[j] = flip[i] ^ int(same); q.append(j)
    assert (flip >= 0).all(), 'mesh is in pieces'
    F = np.where(flip[:, None] == 1, F[:, ::-1], F); c = P[F]; v = (np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]) * c[:, 0]).sum() + (np.cross(c[:, 2] - c[:, 0], c[:, 3] - c[:, 0]) * c[:, 0]).sum()
    return F if v > 0 else F[:, ::-1]


# ---------------------------------------------------------------- subdivision
class Topo:
    def __init__(self, F, n):
        self.F, self.n = F, n; e = np.sort(np.stack([F, np.roll(F, -1, 1)], -1).reshape(-1, 2), 1); self.E, inv = np.unique(e, axis=0, return_inverse=True); self.FE = inv.reshape(-1, 4)
        self.val = np.bincount(self.E.ravel(), minlength=n)

    def acc(self, idx, val, n): o = np.zeros((n, 3)); np.add.at(o, idx, val); return o

    def subdivide(self, P):
        f = P[self.F].mean(1); ef = self.acc(self.FE.ravel(), np.repeat(f, 4, 0), len(self.E)); e = (P[self.E].sum(1) + ef) / 4; m = P[self.E].mean(1); v = self.val[:, None]
        Fv = self.acc(self.F.ravel(), np.repeat(f, 4, 0), self.n) / v; Rv = self.acc(self.E.ravel(), np.repeat(m, 2, 0), self.n) / v; nv = (Fv + 2 * Rv + (v - 3) * P) / v
        a, b = self.n, self.n + len(self.E); F = self.F; Q = np.stack([F, a + self.FE, np.repeat(b + np.arange(len(F))[:, None], 4, 1), a + np.roll(self.FE, 1, 1)], -1).reshape(-1, 4)
        return np.concatenate([nv, e, f]), Q

    def around(self, P): return self.acc(self.E[:, 0], P[self.E[:, 1]], self.n) + self.acc(self.E[:, 1], P[self.E[:, 0]], self.n)

    def limit(self, P):
        v = self.val[:, None]; dg = self.acc(self.F.ravel(), P[np.roll(self.F, -2, 1)].reshape(-1, 3), self.n); return (v * v * P + 4 * self.around(P) + dg) / (v * (v + 5))


def normals(P, F):
    c = P[F]; n = np.cross(c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]); o = np.zeros_like(P); np.add.at(o, F.ravel(), np.repeat(n, 4, 0)); return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)


def relax(P, T, S, mir, it, w, log=''):
    """Slide vertices along the form toward an even flow, staying symmetric."""
    for i in range(it):
        n = normals(P, T.F); d = T.around(P) / T.val[:, None] - P; d -= n * (d * n).sum(1, keepdims=True); P = P + d * w; P = S.project(P, 2); P = (P + P[mir] * V(-1, 1, 1)) / 2
    return P


def build(level=1, log=True):
    B = wb.solve(rest_pose()); S = Form(B); P, F, mir, reg = build_cage(S, B); T = Topo(F, len(P)); P = relax(S.project(P, 6, .012), T, S, mir, 14, .45)
    if log: print('cage', len(P), 'verts', len(F), 'quads, valence', dict(zip(*np.unique(T.val, return_counts=True))))
    for _ in range(level):
        # mirror table of the next level: edges and faces map through the old one
        ek = {tuple(e): i for i, e in enumerate(map(tuple, T.E))}; em = np.array([ek[tuple(sorted((mir[a], mir[b])))] for a, b in T.E]); fk = {frozenset(f): i for i, f in enumerate(T.F)}; fm = np.array([fk[frozenset(mir[f])] for f in T.F])
        reg = np.concatenate([reg, reg[T.E].mean(1), reg[T.F].mean(1)]); nm = np.concatenate([mir, T.n + em, T.n + len(T.E) + fm]); P, F = T.subdivide(P); mir = nm; T = Topo(F, len(P)); P = relax(P, T, S, mir, 6, .35)
    G = P.copy()
    for i in range(12):                                              # fit the subdivided surface, not the control points
        L = T.limit(G); d = S(L); g = S.grad(L); st = g * (d / np.maximum((g ** 2).sum(1), .2))[:, None]; G = G - st * .9; G = (G + G[mir] * V(-1, 1, 1)) / 2
    d = np.abs(S(T.limit(G)));
    if log: print('mesh', len(G), 'verts', len(F), 'quads | surface to form: mean %.2f mm, 99%% %.2f mm, max %.2f mm' % (d.mean() * 1e3, np.percentile(d, 99) * 1e3, d.max() * 1e3))
    return dict(P=G, F=F, mir=mir, reg=reg), S, B, T


if __name__ == '__main__':
    import time; q = time.time(); M, S, B, T = build(); np.savez(sys.argv[1], **M); print('%.0f s' % (time.time() - q))
