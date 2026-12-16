"""World Severance - Phase 01 mannequin concept sculpt.

A seamless human mannequin described as one signed distance field.  Every muscle
mass lives in the local frame of a bone, so a pose is solved first (FK spine, IK
limbs) and the skin is extracted afterwards as a single continuous surface.

This is concept geometry: the production character gets its own topology,
armature and weights in Phase 03.
Runs inside Blender (numpy + the bundled openvdb module).
"""
import numpy as np

V = lambda *a: np.array(a, dtype=np.float64)


def norm(v):
    return v / (np.linalg.norm(v) + 1e-12)


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler(x=0, y=0, z=0):
    """Pitch, lean, then turn. +x bends forward (the body faces -Y)."""
    return rot('z', z) @ rot('y', y) @ rot('x', x)


def frame(z_axis, y_hint):
    z = norm(z_axis)
    y = norm(y_hint - z * np.dot(y_hint, z))
    return np.stack([np.cross(y, z), y, z], axis=1)


def two_bone(root, target, l1, l2, pole):
    d = target - root
    L = np.clip(np.linalg.norm(d), 0.05, (l1 + l2) * 0.9985)
    u = norm(d)
    p = norm(pole - u * np.dot(pole, u))
    a = (l1 * l1 - l2 * l2 + L * L) / (2 * L)
    h = np.sqrt(max(l1 * l1 - a * a, 0))
    return root + u * a + p * h, root + u * L


# --------------------------------------------------------------------------- SDF
class Field:
    def __init__(self, lo, hi, vox):
        self.lo, self.vox = np.array(lo), vox
        self.n = np.ceil((np.array(hi) - self.lo) / vox).astype(int) + 1
        self.d = np.full(self.n, 0.25, dtype=np.float32)

    def window(self, lo, hi):
        a = np.clip(np.floor((lo - self.lo) / self.vox).astype(int), 0, self.n - 1)
        b = np.clip(np.ceil((hi - self.lo) / self.vox).astype(int) + 1, a + 1, self.n)
        return a, b

    def coords(self, a, b):
        ax = [(self.lo[i] + np.arange(a[i], b[i]) * self.vox).astype(np.float32) for i in range(3)]
        return np.meshgrid(*ax, indexing='ij')


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * h * k / 6.0


def loft(P, t, rx, rf, rb, cx=0, cy=0, cap=None, twist=(0, 0)):
    """Swept ellipse along local z. rf / rb are front (-y) and back (+y) radii."""
    x, y, z = P
    t = np.asarray(t, float)
    order = np.argsort(t)
    ts = t[order]

    def prof(v):
        v = np.broadcast_to(np.asarray(v, float), t.shape)[order]
        if len(ts) < 3:
            return lambda q: np.interp(q, ts, v).astype(np.float32)
        # monotone cubic profile, so silhouettes have no kinks at the stations
        h, sl = np.diff(ts), np.diff(v) / np.diff(ts)
        m = np.zeros_like(v)
        ok = sl[:-1] * sl[1:] > 0
        m[1:-1][ok] = 2 * sl[:-1][ok] * sl[1:][ok] / (sl[:-1] + sl[1:])[ok]
        u = np.linspace(ts[0], ts[-1], 400)
        i = np.clip(np.searchsorted(ts, u) - 1, 0, len(h) - 1)
        w = (u - ts[i]) / h[i]
        c = ((1 + 2 * w) * (1 - w) ** 2 * v[i] + w * (1 - w) ** 2 * h[i] * m[i]
             + w * w * (3 - 2 * w) * v[i + 1] + w * w * (w - 1) * h[i] * m[i + 1])
        return lambda q: np.interp(q, u, c).astype(np.float32)
    q = np.clip(z, ts[0], ts[-1])
    if twist != (0, 0):
        w = (q - t[0]) / (t[-1] - t[0])
        w = w * w * (3 - 2 * w)
        th = np.radians(twist[0] + (twist[1] - twist[0]) * w)
        c, s = np.cos(th), np.sin(th)
        x, y = c * x + s * y, -s * x + c * y
    dx, dy, dz = x - prof(cx)(q), y - prof(cy)(q), z - q
    Rx = prof(rx)(q)
    Ry = np.where(dy < 0, prof(rf)(q), prof(rb)(q))
    Rz = np.float32(cap) if cap else np.minimum(Rx, Ry)
    k0 = np.sqrt((dx / Rx) ** 2 + (dy / Ry) ** 2 + (dz / Rz) ** 2) + 1e-6
    k1 = np.sqrt((dx / Rx ** 2) ** 2 + (dy / Ry ** 2) ** 2 + (dz / Rz ** 2) ** 2) + 1e-6
    return k0 * (k0 - 1) / k1


class Bone:
    def __init__(self, o, R):
        self.o, self.R = np.asarray(o, float), np.asarray(R, float)

    def to(self, p):
        return self.o + self.R @ np.asarray(p, float)


class Part:
    """One mass, bound to a bone. kind='ell' or 'loft'."""

    def __init__(self, bone, k, lo, hi, fn, cut=None):
        self.bone, self.k, self.fn, self.cut = bone, k, fn, cut
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        w = bone.o + c @ bone.R.T
        self.lo, self.hi = w.min(0), w.max(0)


def ell(bone, c, r, k=.03, e=(0, 0, 0)):
    c, r, E = np.array(c, float), np.array(r, float), euler(*e)
    sub = Bone(bone.to(c), bone.R @ E)
    return Part(sub, k, -r, r, lambda P: loft(P, [0, 1e-4], r[0], r[1], r[1], cap=r[2]))


def lof(bone, t, rx, rf, rb, cx=0, cy=0, k=.03, cap=None, twist=(0, 0)):
    m = max(np.max(rx), np.max(rf), np.max(rb)) + max(np.max(np.abs(cx)), np.max(np.abs(cy)))
    c = cap or m
    return Part(bone, k, (-m, -m, min(t) - c), (m, m, max(t) + c),
                lambda P: loft(P, t, rx, rf, rb, cx, cy, cap, twist))


# -------------------------------------------------------------------------- pose
UP, FO, TH, SH = .288, .262, .432, .425      # limb segment lengths (metres)

GRIP = dict(curl=(62, 88, 48), thumb=(34, 40, 30), spread=0, hand_off=.0)
REST = dict(curl=(16, 24, 14), thumb=(12, 14, 12), spread=3)
OPEN = dict(curl=(6, 9, 7), thumb=(4, 8, 8), spread=7)


def solve(p):
    """Pose dictionary -> bones. Positions are in body space, facing -Y."""
    B = {}
    R0 = euler(*p.get('pelvis_r', (0, 0, 0)))
    B['pelvis'] = Bone(p.get('pelvis', (0, 0, .955)), R0)
    R1 = R0 @ euler(*p.get('abdomen', (0, 0, 0)))
    B['abdomen'] = Bone(B['pelvis'].to((0, .0, .105)), R1)
    R2 = R1 @ euler(*p.get('chest', (0, 0, 0)))
    B['chest'] = Bone(B['abdomen'].to((0, .004, .140)), R2)
    R3 = R2 @ euler(*p.get('neck', (0, 0, 0)))
    B['neck'] = Bone(B['chest'].to((0, .022, .262)), R3 @ euler(x=13))
    R4 = R3 @ euler(*p.get('head', (0, 0, 0)))
    B['head'] = Bone(B['neck'].to((0, 0, .098)), R4)
    for s, n in ((-1, 'R'), (1, 'L')):
        cl = np.array(p.get('clav' + n, (0, 0, 0)), float)
        S = B['chest'].to(V(s * .180, .010, .212) + cl)
        T = np.array(p['hand' + n], float)
        E, W = two_bone(S, T, UP, FO, np.array(p.get('elbow' + n, (s * .4, 1, -.3)), float))
        u, f = norm(E - S), norm(W - E)
        fwd = f - u * np.dot(f, u)
        if np.linalg.norm(fwd) < .05:
            fwd = np.array(p.get('arm_front' + n, (0, -1, 0)), float)
        B['up' + n] = Bone(S, frame(-u, -fwd))
        B['fo' + n] = Bone(E, frame(-f, B['up' + n].R[:, 1] if abs(np.dot(f, B['up' + n].R[:, 1])) < .95 else u))
        # hand: 'fingers' direction and 'thumb' direction
        fd = norm(np.array(p.get('fingers' + n, f), float))
        td = np.array(p.get('thumb' + n, -B['fo' + n].R[:, 1]), float)
        H = frame(-fd, -td)
        B['ha' + n] = Bone(W, H)
        L = B['fo' + n].R.T @ H
        tw = np.degrees(np.arctan2(L[1, 0], L[0, 0]))
        B['tw' + n] = float((tw + 90) % 180 - 90)          # the wrist oval repeats every half turn: take the short way
        # leg
        Hp = B['pelvis'].to((s * .094, .0, -.040))
        A = np.array(p['foot' + n], float)
        Fr = euler(*p.get('foot_r' + n, (0, 0, s * 8)))
        K, A2 = two_bone(Hp, A, TH, SH, np.array(p.get('knee' + n, Fr @ V(0, -1, 0)), float))
        kp = np.array(p.get('knee' + n, Fr @ V(0, -1, 0)), float)
        B['th' + n] = Bone(Hp, frame(Hp - K, -kp))
        B['sh' + n] = Bone(K, frame(K - A2, -kp))
        B['ft' + n] = Bone(A2, Fr)
    B['hand_cfg'] = {'R': p.get('grabR', REST), 'L': p.get('grabL', REST)}
    return B


# -------------------------------------------------------------------------- body
def trunk(pe, ab, ch):
    """Pelvis to collar as one loft in a smoothly bent spine space (no seams)."""
    rest = [V(0, 0, 0), V(0, 0, .105), V(0, .004, .245)]
    z = [-.075, -.02, .04, .10, .16, .23, .30, .37, .43, .475, .505]
    rx = [.118, .150, .152, .138, .128, .132, .146, .158, .157, .136, .095]
    rf = [.070, .086, .089, .087, .085, .089, .098, .106, .100, .080, .056]
    rb = [.074, .090, .085, .074, .070, .075, .090, .102, .100, .084, .064]
    cy = [.004, .004, .001, 0, 0, 0, .001, .004, .009, .015, .021]

    def fn(P):
        W = [ab.o[i] + sum(ab.R[i, j] * P[j] for j in range(3)) for i in range(3)]
        L = []
        for b, r in zip((pe, ab, ch), rest):
            d = [W[i] - b.o[i] for i in range(3)]
            L.append([sum(b.R[i, j] * d[i] for i in range(3)) + r[j] for j in range(3)])
        h = L[1][2]
        sm = lambda a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((h - a) / (b - a), 0, 1))
        w2 = sm(.16, .33)
        w0 = 1 - sm(.02, .18)
        w1 = 1 - w0 - w2
        Q = [(L[0][j] * w0 + L[1][j] * w1 + L[2][j] * w2).astype(np.float32) for j in range(3)]
        return loft(Q, z, rx, rf, rb, 0, cy, cap=.04)
    return Part(ab, .05, (-.26, -.22, -.32), (.26, .22, .50), fn)


def torso(B):
    pe, ab, ch, ne, he = B['pelvis'], B['abdomen'], B['chest'], B['neck'], B['head']
    P = [
        trunk(pe, ab, ch),
        ell(pe, (0, -.034, -.050), (.070, .050, .056), .05),
    ]
    for s in (-1, 1):
        P += [
            ell(pe, (s * .074, .048, -.068), (.080, .072, .100), .05, (6, 0, s * 8)),
            ell(ch, (s * .080, -.064, .142), (.092, .038, .060), .05, (6, s * 14, s * 16)),
            ell(ch, (s * .118, .028, .085), (.048, .070, .130), .07, (0, s * 13, 0)),
            ell(ch, (s * .080, .072, .160), (.070, .034, .085), .05, (0, s * -10, 0)),
            ell(ch, (s * .088, .020, .238), (.100, .042, .030), .06, (0, s * 17, 0)),
            ell(ch, (s * .096, -.034, .232), (.088, .013, .011), .035, (0, s * 3, s * 13)),
        ]
    P += [
        lof(ne, [-.045, .02, .07, .115], [.072, .0545, .0515, .052], [.052, .051, .050, .046],
            [.062, .054, .052, .052], k=.05),
        ell(he, (0, .012, .136), (.0755, .097, .096), .03),
        ell(he, (0, -.028, .094), (.0625, .066, .084), .04),
        ell(he, (0, -.044, .042), (.047, .048, .044), .04),
        ell(he, (0, -.066, .020), (.024, .022, .018), .03),
        ell(he, (0, -.082, .088), (.012, .013, .032), .045),
        ell(he, (0, -.070, .132), (.046, .018, .014), .05),
    ]
    return P


def arm(B, n, s):
    u, f = B['up' + n], B['fo' + n]
    tw = B['tw' + n]
    return [
        ell(u, (s * .006, .002, -.038), (.054, .062, .092), .055, (0, s * -5, 0)),
        lof(u, [0, -.07, -.14, -.21, -.275], [.046, .047, .045, .039, .038], [.048, .052, .053, .042, .037],
            [.050, .054, .052, .044, .037], cy=[0, 0, 0, .003, .004], k=.035),
        ell(u, (0, -.022, -.150), (.034, .034, .078), .035),
        ell(u, (0, .024, -.125), (.037, .032, .090), .035),
        lof(f, [.005, -.05, -.095, -.16, -.215, -.250], [.039, .045, .043, .034, .0265, .0235],
            [.039, .046, .045, .037, .031, .0295], [.039, .045, .042, .035, .030, .0290],
            k=.03, twist=(0, tw)),
    ]


def hand(B, n, s):
    h, c = B['ha' + n], B['hand_cfg'][n]
    inw = -s                                     # palm faces the body midline
    P = [
        lof(h, [.012, -.02, -.055, -.088], [.0205, .0185, .0165, .0135], [.0285, .036, .0415, .0395],
            [.0280, .034, .0395, .0385], k=.016, cap=.012),
        ell(h, (inw * .010, -.024, -.036), (.0170, .0200, .0350), .016, (14, 0, 0)),
        ell(h, (inw * .008, .023, -.040), (.0130, .0150, .0330), .014),
    ]
    ys = (-.0300, -.0100, .0102, .0288)
    ls = ((.044, .026, .021), (.048, .030, .022), (.045, .028, .022), (.035, .021, .019))
    rs = (.0092, .0096, .0091, .0079)
    for i in range(4):
        o = h.to((-inw * .001, ys[i], -.089 + (.0, .003, .001, -.006)[i] * -1))
        R = h.R @ rot('x', (1.5 - i) * -c.get('spread', 0))
        for j in range(3):
            R = R @ rot('y', -inw * c['curl'][j] * (1 + .05 * i))
            b = Bone(o, R)
            r0, r1 = rs[i] * (1, .93, .86)[j], rs[i] * (.93, .86, .74)[j]
            P.append(lof(b, [0, -ls[i][j]], [r0, r1], [r0, r1], [r0, r1], k=.007))
            o = b.to((0, 0, -ls[i][j]))
    t = c['thumb']
    o = h.to((inw * .008, -.028, -.022))
    R = h.R @ rot('x', -38 + t[0] * .25) @ rot('y', -inw * t[0])
    for j, (l, r0, r1) in enumerate(((.042, .0150, .0118), (.032, .0112, .0100), (.025, .0100, .0080))):
        if j:
            R = R @ rot('x', t[j] * .55) @ rot('y', -inw * t[j] * .55)
        b = Bone(o, R)
        P.append(lof(b, [0, -l], [r0, r1], [r0, r1], [r0, r1], k=.010))
        o = b.to((0, 0, -l))
    return P


def leg(B, n, s):
    t, c, f = B['th' + n], B['sh' + n], B['ft' + n]
    heel = Bone(f.o, f.R @ rot('x', 90))        # local -z runs heel -> toe
    P = [
        lof(t, [.0, -.06, -.15, -.26, -.36, -.425], [.078, .086, .082, .070, .057, .053],
            [.074, .086, .088, .077, .060, .053], [.074, .084, .080, .068, .056, .052],
            cx=[s * .006, s * .006, s * .004, 0, 0, 0], k=.045),
        ell(t, (s * .028, -.036, -.200), (.048, .046, .150), .04),
        ell(t, (s * -.026, -.034, -.330), (.034, .034, .062), .035),
        ell(t, (0, .030, -.230), (.058, .046, .140), .04),
        ell(c, (0, -.022, .006), (.034, .029, .046), .045),
        lof(c, [.01, -.06, -.13, -.22, -.31, -.385, -.42], [.051, .052, .053, .045, .035, .0315, .033],
            [.047, .046, .044, .040, .035, .033, .036], [.048, .054, .056, .046, .036, .036, .040],
            cy=[.004, .010, .014, .012, .010, .012, .012], k=.035),
        ell(c, (s * .016, .040, -.115), (.034, .036, .088), .035),
        ell(c, (s * -.020, .038, -.135), (.034, .037, .092), .035),
        ell(f, (0, .034, -.034), (.0325, .038, .040), .035),
        ell(f, (s * .030, .008, -.004), (.010, .014, .015), .02),
        ell(f, (s * -.030, -.002, .004), (.010, .014, .015), .02),
        lof(f, [.0, -.030], [.034, .036], [.040, .060], [.040, .040], cy=[.006, -.012], k=.03),
    ]
    # instep to toes, local z axis along the foot
    b = Bone(f.to((0, -.02, -.030)), f.R @ rot('x', -90))
    P.append(lof(b, [0, -.055, -.110, -.150], [.035, .039, .044, .038], [.030, .027, .020, .0155],
                 [.034, .030, .024, .0180], cx=[0, s * .002, s * .004, s * .000], cy=[.008, .014, .021, .025], k=.03,
                 cap=.030))
    return P


def build(p, vox=.006):
    """Returns (verts, quads) of one continuous mannequin skin."""
    import openvdb as vdb
    B = solve(p)
    pts = np.array([b.o for b in B.values() if isinstance(b, Bone)])
    F = Field(pts.min(0) - .30, pts.max(0) + .30, vox)
    base = np.full(F.n, .25, np.float32)

    def add(D, parts):
        for q in parts:
            m = q.k + 6 * vox
            a, b = F.window(q.lo - m, q.hi + m)
            X, Y, Z = F.coords(a, b)
            X, Y, Z = X - q.bone.o[0], Y - q.bone.o[1], Z - q.bone.o[2]
            R = q.bone.R.astype(np.float32)
            L = (R[0, 0] * X + R[1, 0] * Y + R[2, 0] * Z,
                 R[0, 1] * X + R[1, 1] * Y + R[2, 1] * Z,
                 R[0, 2] * X + R[1, 2] * Y + R[2, 2] * Z)
            sl = tuple(slice(i, j) for i, j in zip(a, b))
            D[sl] = smin(D[sl], q.fn(L).astype(np.float32), q.k)
        return D

    def sole(D, f):
        a, b = F.window(f.o - .34, f.o + .34)
        X, Y, Z = F.coords(a, b)
        up = f.R[:, 2].astype(np.float32)
        h = (X - f.o[0]) * up[0] + (Y - f.o[1]) * up[1] + (Z - f.o[2]) * up[2] + .070
        near = (X - f.o[0]) ** 2 + (Y - f.o[1]) ** 2 + (Z - f.o[2]) ** 2 < .28 ** 2
        sl = tuple(slice(i, j) for i, j in zip(a, b))
        D[sl] = np.where(near, -smin(-D[sl], h, .010), D[sl])

    D = add(base.copy(), torso(B))
    for s, n in ((-1, 'R'), (1, 'L')):
        A = add(base.copy(), arm(B, n, s) + hand(B, n, s))
        G = add(base.copy(), leg(B, n, s))
        sole(G, B['ft' + n])
        for limb, joint, k0, r0, r1 in ((A, B['up' + n].o, .075, .10, .24), (G, B['th' + n].o, .050, .12, .30)):
            a, b = F.window(np.zeros(3) - 9, np.zeros(3) + 9)
            X, Y, Z = F.coords(a, b)
            r = np.sqrt((X - joint[0]) ** 2 + (Y - joint[1]) ** 2 + (Z - joint[2]) ** 2)
            w = 1 - np.clip((r - r0) / (r1 - r0), 0, 1)
            k = np.maximum(k0 * w * w * (3 - 2 * w), .0015).astype(np.float32)
            D = smin(D, limb, k)
        del A, G
    band = 3.5 * vox
    g = vdb.FloatGrid(band)
    g.copyFromArray(np.clip(D, -band, band))
    g.transform = vdb.createLinearTransform(vox)
    P, Q = g.convertToQuads(isovalue=0.0)
    return P.astype(np.float64) + F.lo, Q[:, ::-1], B


# ------------------------------------------------------------------- pose library
def grip_hand(handle_point, handle_dir, palm_from, s, pitch=0):
    """Solve wrist position so a 15 mm handle passes through the closed fist.

    handle_dir points to the guard; palm_from is the side the palm sits on."""
    thumb = norm(np.array(handle_dir, float))
    pn = np.array(palm_from, float)             # from handle toward the back of the hand
    pn = norm(pn - thumb * np.dot(pn, thumb))
    inw = -s
    # hand frame columns: x, y, z.  -y = thumb, inw*x = palm normal = -pn
    x = -pn * inw
    y = -thumb
    z = np.cross(x, y)
    R = np.stack([x, y, z], 1)
    wrist = np.array(handle_point, float) - R @ V(inw * .031, 0, -.078)
    return wrist, -z, thumb


NEUTRAL = dict(pelvis=(0, 0, .962), chest=(-3, 0, 0), abdomen=(2, 0, 0), head=(1, 0, 0),
               handR=(-.335, -.020, .905), handL=(.335, -.020, .905),
               elbowR=(-.25, 1, 0), elbowL=(.25, 1, 0),
               footR=(-.120, .015, .072), footL=(.120, .015, .072))
