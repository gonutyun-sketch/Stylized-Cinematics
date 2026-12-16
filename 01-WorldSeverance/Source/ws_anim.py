"""Draw, raise, cut: keyed in body space (facing -Y, right hand at -X).

The sword leads and the body follows: blade position and blade angle are keyed,
wrists are solved from the handle, arms from the wrists.

What the timing is built on
- Choi, Mukaida, Sekiguchi, Hachimura (ISBS 2008), motion capture of kirioroshi at
  60 Hz: the right hand peaks once while raising (about 4-5.5 m/s), nearly stops
  overhead, then spikes in the cut (about 11.5-15 m/s for trained subjects); the centre
  of gravity is already travelling before the hand spikes.
- Frame-by-frame viewing of real draws and cuts on bamboo (Wikimedia Commons,
  "Iaido 1.webm" and "Iaido 2.webm", CC BY 4.0): hand first and tip last out of the
  scabbard, hands above the brow with the blade level behind, hands travel forward
  while the blade still lags, blade vertical when the arms are extended, hands
  stopping at waist height, trunk upright throughout.
No footage or capture data is copied; all keys are authored here.
"""
import numpy as np, json, math, os
import ws_body as wb
import ws_sword as ws

V = wb.V
LEAN = math.tan(math.radians(9.0))          # same tilt as the fault in ws_env
PLANE_X = .190                              # body-space x of the cut plane at z = 0
T = dict(reach=.55, grip=1.25, push=1.42, draw=1.62, clear=2.14, top=2.72, cut=2.98, hit=3.245, stop=3.295, sink=3.385, rest=3.80, lower=5.70, low=6.75, end=7.6)


def pchip(ts, vs, t):
    """Monotone cubic through keys; holds flat at repeated values, so no drift or overshoot."""
    ts = np.asarray(ts, float); vs = np.asarray(vs, float)
    if t <= ts[0]: return vs[0]
    if t >= ts[-1]: return vs[-1]
    h = np.diff(ts); d = np.diff(vs, axis=0) / h.reshape((-1,) + (1,) * (vs.ndim - 1))
    m = np.zeros_like(vs)
    for i in range(1, len(ts) - 1):
        w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
        ok = d[i - 1] * d[i] > 0
        with np.errstate(divide='ignore', invalid='ignore'):
            q = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
        m[i] = np.where(ok, np.nan_to_num(q), 0)
    i = int(np.searchsorted(ts, t) - 1); u = (t - ts[i]) / h[i]
    return ((1 + 2 * u) * (1 - u) ** 2 * vs[i] + u * (1 - u) ** 2 * h[i] * m[i] + u * u * (3 - 2 * u) * vs[i + 1] + u * u * (u - 1) * h[i] * m[i + 1])


def catmull(ts, vs, t):
    """Smooth path through keys without stopping at them."""
    ts = np.asarray(ts, float); vs = np.asarray(vs, float)
    if t <= ts[0]: return vs[0]
    if t >= ts[-1]: return vs[-1]
    m = np.zeros_like(vs)
    for i in range(1, len(ts) - 1):
        a, b = (vs[i] - vs[i - 1]) / (ts[i] - ts[i - 1]), (vs[i + 1] - vs[i]) / (ts[i + 1] - ts[i])
        w = (ts[i + 1] - ts[i]) / (ts[i + 1] - ts[i - 1])
        m[i] = a * w + b * (1 - w)
    i = int(np.searchsorted(ts, t) - 1); h = ts[i + 1] - ts[i]; u = (t - ts[i]) / h
    return ((1 + 2 * u) * (1 - u) ** 2 * vs[i] + u * (1 - u) ** 2 * h * m[i] + u * u * (3 - 2 * u) * vs[i + 1] + u * u * (u - 1) * h * m[i + 1])


def ease(a, b, t):
    u = np.clip((t - a) / (b - a), 0, 1); return u * u * u * (u * (6 * u - 15) + 10)


def qfrom(R):
    w = math.sqrt(max(0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.sqrt(max(0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = math.sqrt(max(0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = math.sqrt(max(0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    q = np.array([w, math.copysign(x, R[2, 1] - R[1, 2]), math.copysign(y, R[0, 2] - R[2, 0]), math.copysign(z, R[1, 0] - R[0, 1])])
    return q / np.linalg.norm(q)


def qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(R0, R1, u):
    a, b = qfrom(R0), qfrom(R1); c = np.dot(a, b)
    if c < 0: b, c = -b, -c
    if c > .9995: q = a + (b - a) * u
    else:
        th = math.acos(c); q = (math.sin((1 - u) * th) * a + math.sin(u * th) * b) / math.sin(th)
    return qmat(q / np.linalg.norm(q))


def frame_of(o, d, e):
    z = wb.norm(V(*d)); y = -(V(*e) - z * np.dot(V(*e), z)); y = wb.norm(y)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = np.cross(y, z), y, z, o
    return M


def on(M, t):
    return (M @ np.array([0, ws.spine_y(t), t, 1]))[:3]


# ------------------------------------------------------------------ the cut plane
N = wb.norm(V(1, 0, LEAN))                  # normal; the plane is x = PLANE_X - LEAN * z
U = wb.norm(V(-LEAN, 0, 1))                 # 'up' inside the plane
F = V(0, -1, 0)                             # 'forward' inside the plane


def in_plane(fwd, z, th):
    """Sword with its guard on the plane; th = 0 blade up, 90 level forward, -90 level behind."""
    o = V(PLANE_X - LEAN * z, -fwd, z)
    a = math.radians(th)
    d = U * math.cos(a) + F * math.sin(a)
    e = -U * math.sin(a) + F * math.cos(a)
    return frame_of(o, d, e)


# cut: guard forward of the hips, guard height, blade angle - hands lead, blade lags, then whips over
CUT_T = [T['top'], 3.04, 3.100, 3.142, 3.170, 3.196, 3.221, T['hit'], T['stop'], 3.42]
CUT_F = [-.035, -.030, .060, .245, .430, .565, .645, .690, .695, .688]
CUT_Z = [1.805, 1.820, 1.805, 1.690, 1.490, 1.270, 1.075, .915, .838, .846]
CUT_A = [-95, -99, -90, -62, -26, 18, 62, 93, 108, 105]


def hips(t):
    return sum(w * pchip(TB, PEL, t + d) for d, w in ((-.030, .11), (-.015, .24), (0, .30), (.015, .24), (.030, .11)))


def adv(t):
    sw, br, _ = alive(t); k = ease(T['rest'] - .2, T['rest'] + .4, t); return V(0, hips(t)[1], 0) + (sw * .8 + V(0, 0, .0035 * br)) * k


def sheath(t):
    """Scabbard mouth, carried by the hips: angled for the draw, then pulled back (sayabiki)."""
    ts = [0, T['grip'], T['draw'], T['clear'] - .12, T['clear'] + .04, T['top'], T['lower'], T['low']]
    o = [(.190, -.215, .070), (.175, -.245, .075), (.165, -.245, .080), (.205, -.060, .050), (.212, -.025, .050), (.212, -.050, .050), (.205, -.100, .060), (.192, -.200, .065)]
    d = [(.06, .86, -.50), (.12, .88, -.42), (.17, .93, -.28), (.46, .66, -.58), (.50, .62, -.60), (.22, .84, -.50), (.12, .86, -.50), (.07, .86, -.52)]
    return frame_of(pchip(ts, o, t) + hips(t), pchip(ts, d, t), (0, .2, 1))


_rk = []


def raise_keys():
    if not _rk:
        c = T['clear']; B = in_plane(CUT_F[0], CUT_Z[0], CUT_A[0])
        pre = [sword(c - .05), sword(c)]
        ts = [c - .05, c, c + .17, c + .34, T['top']]
        P = [M[:3, 3] - adv(q) for M, q in zip(pre, ts)] + [V(*RAISE_P[0]), V(*RAISE_P[1]), B[:3, 3]]
        R = [M[:3, :3] for M in pre] + [frame_of((0, 0, 0), d, e)[:3, :3] for d, e in RAISE_D] + [B[:3, :3]]
        Q = [qfrom(x) for x in R]
        for i in range(1, len(Q)):
            if np.dot(Q[i], Q[i - 1]) < 0: Q[i] = -Q[i]
        _rk.extend([ts, np.array(P), np.array(Q)])
    return _rk


RAISE_P = [(.000, -.440, 1.665), (-.015, -.215, 1.815)]
RAISE_D = [((.60, .76, -.24), (.25, .12, .95)), ((.34, .94, -.02), (.10, .03, .99))]


def sword(t):
    S = sheath(t)
    if t <= T['draw']:
        M = S.copy(); M[:3, 3] -= S[:3, 2] * .022 * ease(T['push'] - .10, T['push'] + .04, t)      # thumb breaks the seal
        return M
    if t <= T['clear']:                                          # out along the scabbard, hand driving forward and up
        u = (t - T['draw']) / (T['clear'] - T['draw'])
        M = S.copy(); M[:3, 3] -= S[:3, 2] * (.022 + (ws.L_BLADE - .022) * u ** 2.0)
        return M
    if t <= T['top']:                                            # hilt past the brow, tip round the left ear, level behind
        KT, KP, KQ = raise_keys()
        M = np.eye(4); M[:3, 3] = catmull(KT, KP, t) + adv(t)
        q = catmull(KT, KQ, t); M[:3, :3] = qmat(q / np.linalg.norm(q))
        return M
    if t <= CUT_T[-1]:
        M = in_plane(catmull(CUT_T, CUT_F, t), catmull(CUT_T, CUT_Z, t), catmull(CUT_T, CUT_A, t)); M[:3, 3] += adv(t)
        return M
    E = in_plane(CUT_F[-1], CUT_Z[-1], CUT_A[-1])                # zanshin, then one hand lowers the blade to the right
    L = frame_of((-.370, -.170, .870), (-.22, -.66, -.72), (-.35, .62, -.70))
    u = ease(T['lower'], T['low'], t)
    M = np.eye(4); M[:3, :3] = slerp(E[:3, :3], L[:3, :3], u)
    M[:3, 3] = E[:3, 3] * (1 - u) + L[:3, 3] * u + V(-.06, -.06, .02) * math.sin(math.pi * u) + adv(t)
    return M


# ------------------------------------------------------------------ hands on things
def grip_at(M, n, t, palm, toward=1, tilt=0.):
    """tilt: degrees the handle lies diagonally across the palm, wrist toward the pommel."""
    s = -1 if n == 'R' else 1
    d = M[:3, 2] * toward
    w, f, th = wb.grip_hand(on(M, t), d, palm, s)
    if tilt:
        a = math.radians(tilt)
        w, f, th = wb.grip_hand(on(M, t), d * math.cos(a) - f * math.sin(a), palm, s)
    return w, f, th


def palm_world(M, v):
    return M[:3, :3] @ wb.norm(V(*v))


def held(M, n, t, natural_, keys):
    """Once a hand has closed on the handle it stays put: the palm keeps its place round the grip (degrees, in the handle's own frame)."""
    a = math.radians(float(pchip([k[0] for k in keys], [k[1] for k in keys], t))); q = M[:3, :3] @ V(math.cos(a), math.sin(a), 0); return q


ROLL_R = [(1.25, -110), (2.00, -110), (2.55, -131), (T['lower'], -131), (T['low'] - .15, -106)]
ROLL_L = [(2.30, -64), (T['lower'], -64), (T['lower'] + .45, -45)]
REST_R = (V(-.300, -.060, .905), V(.08, -.12, -1), V(.35, -1, 0))
REST_L = (V(.300, -.060, .905), V(-.08, -.12, -1), V(-.35, -1, 0))


def natural(M, n, at, toward, B, elbow):
    """Palm direction that lets the forearm run straight into the hand."""
    d = M[:3, 2] * toward; h = on(M, at)
    S = B['up' + n].o; e, _ = wb.two_bone(S, h, wb.UP, wb.FO + .05, np.array(elbow, float))
    z = e - h; z = wb.norm(z - d * np.dot(z, d))
    return np.cross(d, z) if n == 'R' else np.cross(z, d)


def turn(a, b, k):
    """Wrist travels straight, the hand rotates along the shortest arc."""
    F_ = lambda q: np.stack([wb.norm(q[1]), wb.norm(q[2] - wb.norm(q[1]) * np.dot(q[2], wb.norm(q[1]))), np.cross(wb.norm(q[1]), wb.norm(q[2] - wb.norm(q[1]) * np.dot(q[2], wb.norm(q[1]))))], 1)
    R_ = slerp(F_(a), F_(b), ease(0, .80, k))
    return a[0] * (1 - k) + b[0] * k, R_[:, 0], R_[:, 1]


def away(M, g, at):
    """From the handle's axis out through the wrist, square to the handle: the way an open palm arrives."""
    d = M[:3, 2]; v = g[0] - on(M, at); v = v - d * np.dot(v, d); n = wb.norm(np.cross(wb.norm(g[1]), wb.norm(g[2]))); n = n * (1 if np.dot(n, v) > 0 else -1); return wb.norm(n + .25 * wb.norm(v))


def stand(k): return .060 * ease(.10, .62, k) * (1 - ease(.66, .995, k))


def hand_R(t, M, B, el):
    """Right hand: hangs, finds the handle, leads the draw and the cut."""
    out = V(-1, -.10, .25); na = natural(M, 'R', -.080, 1, B, el)
    u = ease(1.30, T['clear'], t)
    g = grip_at(M, 'R', -.080, held(M, 'R', t, na, ROLL_R), 1, 12 + 16 * u)
    k = ease(T['reach'], T['grip'], t)
    arc = V(.0, -.10, .05) * math.sin(math.pi * k) + away(M, g, -.080) * stand(k)
    w = turn(REST_R, g, k)
    return (w[0] + arc, w[1], w[2]), k


def hand_L(t, M, S, B, el):
    """Left hand: scabbard mouth, joins the handle overhead, returns when the blade is lowered."""
    a = grip_at(S, 'L', .060, wb.norm(V(.9, -.2, -.55) * .5 + natural(S, 'L', .060, -1, B, el) * .5), -1)
    b = grip_at(M, 'L', -.198, held(M, 'L', t, None, ROLL_L), 1, 28)
    k = ease(T['clear'] + .16, T['top'] - .06, t) * (1 - ease(T['lower'], T['lower'] + .55, t))
    arc = (V(.10, -.16, .0) if t < T['lower'] else V(.15, .06, -.02)) * math.sin(math.pi * k) + away(M, b, -.198) * stand(k)          # joins from the front, leaves to the side
    w = turn(a, b, k)
    return (w[0] + arc, w[1], w[2]), k


# ------------------------------------------------------------------ body
TB = [0, T['grip'], T['draw'], T['clear'], T['top'] - .12, T['cut'], 3.11, T['hit'], T['stop'], T['sink'], T['rest'], T['lower'], T['low']]
#        stand              grip                 hips go             blade clears         raised               weight falls fwd      mid cut               hit                   settle               hold                                  rise
PEL = [(.015, .010, .955), (.010, .020, .915), (.005, .0, .890), (.005, -.170, .880), (.005, -.330, .905), (.005, -.440, .905), (.005, -.640, .865), (.005, -.790, .815), (.005, -.815, .800), (.005, -.828, .784), (.005, -.810, .806), (.005, -.810, .810), (.005, -.900, .930)]
PER = [(0, -1, 2), (4, 0, 8), (6, 0, 12), (5, 0, 14), (2, 0, 4), (0, 0, 1), (4, 0, 2), (6, 0, 3), (7, 0, 3), (9, 0, 3), (6, 0, 3), (6, 0, 3), (1, 0, -3)]
ABD = [(1, 1, -1), (3, 0, 4), (5, 0, 7), (2, 0, 10), (-3, 0, 2), (-4, 0, 0), (2, 0, 0), (5, 0, 0), (6, 0, 0), (8, 0, 0), (5, 0, 0), (5, 0, 0), (1, 0, -2)]
CHE = [(-2, 1, -2), (4, 0, 4), (6, 0, 9), (0, 0, 16), (-5, 0, 3), (-6, 0, 0), (1, 0, 0), (7, 0, 0), (8, 0, 0), (11, 0, 0), (7, 0, 0), (6, 0, 0), (0, 0, -3)]
NEC = [(2, 0, 0), (-2, 0, -6), (-5, 0, -12), (-3, 0, -18), (2, 0, -4), (3, 0, 0), (-2, 0, -1), (-6, 0, -1), (-7, 0, -1), (-8, 0, -1), (-6, 0, -1), (-5, 0, -1), (3, 0, 3)]
HEA = [(2, 0, 1), (-3, 0, -8), (-6, 0, -14), (-4, 0, -20), (3, 0, -4), (5, 0, -1), (-2, 0, -1), (-7, 0, -2), (-8, 0, -2), (-10, 0, -2), (-7, 0, -2), (-6, 0, -2), (4, 0, 4)]
CLR = [(0, 0, 0), (.005, -.015, 0), (.010, -.025, 0), (-.005, -.040, .010), (.012, -.005, .050), (.012, .0, .055), (.010, -.030, .030), (.008, -.045, .0), (.008, -.045, -.004), (.008, -.050, -.010), (.008, -.042, 0), (.008, -.040, 0), (0, -.005, 0)]
CLL = [(0, 0, 0), (0, 0, 0), (0, -.005, 0), (.005, .020, 0), (-.012, -.010, .045), (-.012, -.005, .050), (-.012, -.032, .028), (-.010, -.045, .0), (-.010, -.045, -.004), (-.010, -.050, -.010), (-.010, -.042, 0), (-.010, -.040, 0), (0, 0, 0)]
ELR = [(-.5, 1, 0), (-1, .6, -.2), (-1, .45, -.2), (-1, .3, -.5), (-1, -.15, -.1), (-1, -.20, -.1), (-1, .10, -.35), (-.75, .30, -.75), (-.7, .3, -.8), (-.7, .3, -.8), (-.7, .3, -.8), (-.7, .3, -.8), (-.7, 1, 0)]
ELL = [(.55, 1, -.1), (.7, 1, 0), (.7, 1, 0), (.7, 1, 0), (1, -.15, -.1), (1, -.20, -.1), (1, .10, -.35), (.75, .30, -.75), (.7, .3, -.8), (.7, .3, -.8), (.7, .3, -.8), (.7, .3, -.8), (.6, 1, -.1)]

FR0, FR1 = V(-.120, -.030, .070), V(-.115, -1.130, .070)       # right foot: one long step that lands with the cut
FL0, FL1 = V(.125, .060, .070), V(.130, -.360, .070)           # left foot: short step under the draw
FR_T, FL_T = (2.66, T['hit'] - .015), (1.74, 2.20)
RISE = (T['lower'] + .15, T['low'])


HEEL, BALL = V(0, .050, -.070), V(0, -.122, -.070)                # under the heel and under the toe joint, from the ankle


def foot_low(p, r):
    R = wb.euler(*r); return p[2] + min((R @ HEEL)[2], (R @ BALL)[2])


def step(t, a, b, win, lift, yaw0, yaw1):
    u = float(np.clip((t - win[0]) / (win[1] - win[0]), 0, 1)); v = ease(.10, 1, u) * .45 + .55 * (lambda q: q * q * (3 - 2 * q))(float(np.clip((u - .10) / .90, 0, 1)))
    yaw = yaw0 * (1 - v) + yaw1 * v; pitch = 17 * ease(0, .26, u) * (1 - ease(.24, .66, u)) - 7 * ease(.60, .84, u) * (1 - ease(.84, 1, u)); r = (pitch, 0, yaw)
    f0 = a + wb.euler(0, 0, yaw0) @ BALL; peel = f0 - wb.euler(*r) @ BALL; w = ease(.10, .30, u); p = peel * (1 - w) + (a * (1 - v) + b * v) * w if u < 1 else b
    p = p + (b - a) * v * (1 - w) + V(0, 0, lift * math.sin(math.pi * ease(.08, .98, u)) ** 1.3); clear = .012 * ease(.07, .17, u) * (1 - ease(.93, 1, u))
    return p + V(0, 0, max(0, clear - foot_low(p, r))), r


ARM = wb.UP + wb.FO


def soft(x, k=.018):
    return k * math.log1p(math.exp(min(x / k, 60)))


def fit(t, p, M, S):
    """Carry the sword back inside arm's reach; in the cut it may only slide within the plane."""
    q = dict(p, handR=V(-.3, 0, .9), handL=V(.3, 0, .9)); B = wb.solve(q); M = M.copy()
    free = t > T['clear']
    for _ in range(6 if free else 1):
        HR, HL = hand_R(t, M, B, p['elbowR']), hand_L(t, M, S, B, p['elbowL'])
        if not free: break
        d = V(0, 0, 0)
        for n, H in (('R', HR), ('L', HL)):
            v = H[0][0] - B['up' + n].o; L = np.linalg.norm(v)
            d -= v / L * soft(L - ARM * .975, .010) * (1 if n == 'R' else ease(.55, 1, H[1])) * .75
        if t >= T['top'] - 1e-6: d -= N * np.dot(d, N)
        M[:3, 3] += d * ease(T['clear'], T['clear'] + .10, t)
    return M, HR, HL


def angles(c):
    from char_mesh import angles as f
    return f(c)


def holds():
    """Finger angles solved against the prop (grip_fit.py); the old round numbers only if that file is missing."""
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'grip.json'); sg = dict(curl=(46, 66, 40), thumb=(20, 22, 18), spread=0); H = dict(R0=dict(wb.GRIP), R=dict(wb.GRIP), L=dict(wb.GRIP), L1=dict(wb.GRIP), S=sg, S1=dict(sg))
    if os.path.exists(f):
        for k, v in json.load(open(f)).items(): H[k]['ang'] = np.array(v)
    return H


HOLD = holds()


LEAD = .022                                                            # seconds between hips, waist, chest, head in the cut


def alive(t):
    """Nobody stands like a statue: slow sway of the hips, breath in the ribs, deeper right after the blow."""
    q = lambda f, a: math.sin(2 * math.pi * f * t + a); calm = 1 - ease(1.2, 1.7, t) * (1 - ease(T['rest'] - .3, T['rest'] + .3, t))
    sway = V(.0032 * q(.23, .4) + .0014 * q(.41, 2.), .0026 * q(.19, 1.7) + .0012 * q(.37, .2), 0) * calm
    x = t - T['stop']; heave = (math.exp(-max(x, 0) / 1.5) * .85 + .22) * ease(T['rest'] - .35, T['rest'] + .25, t) if x > 0 else 0.
    br = .30 * q(.31, 0) * (1 - ease(T['grip'] - .4, T['draw'], t)) + heave * math.sin(2 * math.pi * .52 * (t - 3.55)) ; return sway, br, calm


def pose(t):
    G_ = ((-.030, .11), (-.015, .24), (0, .30), (.015, .24), (.030, .11))
    def P(keys, lag=0.): return sum(w * pchip(TB, keys, t - lag + d) for d, w in G_)
    L_ = LEAD * ease(2.5, 2.9, t) * (1 - ease(3.9, 4.4, t)) + .012
    sway, br, calm = alive(t)
    p = dict(pelvis=P(PEL, -L_) + sway + V(0, 0, -.0016 * br), pelvis_r=P(PER, -L_) + V(0, 0, 120 * sway[0]), abdomen=P(ABD) + V(-.7 * br, 0, 0), chest=P(CHE, L_) + V(-1.5 * br, 0, -90 * sway[0]), neck=P(NEC, L_ * 1.6) + V(.8 * br, 0, 0),
             head=P(HEA, L_ * 2.2) + V(1.0 * br + 1.2 * calm * math.sin(2 * math.pi * .13 * t + .5), 0, 1.4 * calm * math.sin(2 * math.pi * .11 * t)),
             clavR=P(CLR) + V(0, 0, .0042 * br), clavL=P(CLL) + V(0, 0, .0042 * br), elbowR=P(ELR), elbowL=P(ELL))
    fr, rr = step(t, FR0, FR1, FR_T, .050, -12, -4)
    fl, rl = step(t, FL0, FL1, FL_T, .040, 14, 24)
    # rear heel: peels as the weight drives forward, stays on the ball of the foot
    peel = ease(2.95, T['hit'], t) * (1 - .55 * ease(*RISE, t))
    flat = fl + wb.euler(*rl) @ BALL; rl = (rl[0] + 30 * peel, 0, rl[2]); fl = flat - wb.euler(*rl) @ BALL
    # recovering: the rear foot is drawn up a little under the hips
    q = ease(*RISE, t); fl = fl + V(0, -.36 * q, .030 * math.sin(math.pi * q)); fl = fl + V(0, 0, max(0, .011 * ease(0, .03, q) * (1 - ease(.97, 1, q)) - foot_low(fl, rl)))
    p.update(footR=fr, footL=fl, foot_rR=rr, foot_rL=rl, kneeR=V(-.14, -1, 0), kneeL=V(.14 + .14 * ease(1.7, 2.2, t), -1, 0))
    S, M = sheath(t), sword(t); M, HR, HL = fit(t, p, M, S)
    (w, f, th), k = HR
    p['handR'], p['fingersR'], p['thumbR'] = w, f, th
    mixc = lambda a, b, k: dict(curl=tuple(x * (1 - k) + y * k for x, y in zip(a['curl'], b['curl'])), thumb=tuple(x * (1 - k) + y * k for x, y in zip(a['thumb'], b['thumb'])),
                                spread=a['spread'] * (1 - k) + b['spread'] * k, ang=angles(a) * (1 - k) + angles(b) * k)
    op2 = lambda k: .9 * ease(0, .25, k) * (1 - ease(.975, 1, k))       # fingers open on the way, close once the palm is there
    p['grabR'] = mixc(mixc(wb.REST, mixc(HOLD['R0'], HOLD['R'], ease(1.5, 2.1, t)), ease(.95, 1, k)), wb.OPEN, op2(k))
    p['holdR'] = k
    (w, f, th), k = HL
    p['holdL'] = k
    p['handL'], p['fingersL'], p['thumbL'] = w, f, th
    p['grabL'] = mixc(mixc(mixc(HOLD['S'], HOLD['S1'], ease(1.7, 2.2, t)), mixc(HOLD['L'], HOLD['L1'], ease(3.12, 3.30, t)), ease(.95, 1, k)), wb.OPEN, op2(k))
    return p, M, S


def travel(t):
    """The pose already walks in body space; nothing extra."""
    return V(0, 0, 0)
