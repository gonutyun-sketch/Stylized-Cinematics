"""Armature, weights, controls and correctives for the mannequin.

Deform bones split every long segment in three so twist is spread along the limb;
control bones give IK hands and feet with pole targets, FK everywhere, finger FK,
prop bones for sword and scabbard, and grip bones that keep a hand on either.
"""
import bpy, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from mathutils import Matrix, Vector
import ws_body as wb
import char_mesh as cm
from ws_body import V, norm, rot, Bone
from char_mesh import ss

FN = ('index', 'middle', 'ring', 'little', 'thumb')


def m4(R, o):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = o; return M


def along(a, b, zhint):
    """Bone matrix: y runs head to tail."""
    y = norm(b - a); z = norm(zhint - y * np.dot(zhint, y)); return m4(np.stack([np.cross(y, z), y, z], 1), a)


def bend(a, b, c):
    """Which way a limb is bent, square to the line from root to target."""
    u = norm(c - a); return norm((b - a) - u * np.dot(b - a, u))


def frames(p, cfg=None):
    """Every solver frame of a pose, as matrices, including phalanges and the clavicle line."""
    B = wb.solve(p); o = {}
    for k in ('pelvis', 'abdomen', 'chest', 'neck', 'head'): o[k] = m4(B[k].R, B[k].o)
    for s, n in ((-1, 'R'), (1, 'L')):
        for k in ('up', 'fo', 'ha', 'th', 'sh', 'ft'): o[k + n] = m4(B[k + n].R, B[k + n].o)
        for i, f in enumerate(cm.fingers(B['ha' + n], s, B['hand_cfg'][n])):
            for j, (b, l) in enumerate(f): o['%s%d%s' % (FN[i], j, n)] = m4(b.R, b.o)
        a = B['chest'].to(V(s * .026, -.030, .222)); o['clav' + n] = along(a, B['up' + n].o, B['chest'].R[:, 2])
    return o


def rest_bones():
    """name -> (solver frame it follows, rest matrix, length, parent)."""
    p = cm.rest_pose(); F = frames(p); R = {}
    P = {k: v[:3, 3] for k, v in F.items()}; Y = V(0, 1, 0); Z = V(0, 0, 1)
    def add(name, src, M, l, parent): R[name] = dict(src=src, M=M, l=l, parent=parent)
    add('root', None, along(V(0, 0, 0), V(0, -.3, 0), Z), .30, None)
    add('hips', 'pelvis', along(P['pelvis'], P['abdomen'], Y), .105, 'root'); add('spine', 'abdomen', along(P['abdomen'], P['chest'], Y), .14, 'hips')
    add('chest', 'chest', along(P['chest'], P['neck'], Y), .262, 'spine'); add('neck', 'neck', along(P['neck'], P['head'], Y), .098, 'chest'); add('head', 'head', along(P['head'], P['head'] + V(0, 0, .22), Y), .22, 'neck')
    for s, n in ((-1, 'R'), (1, 'L')):
        e = '.' + n; S, E, W = P['up' + n], P['fo' + n], P['ha' + n]; h = F['ha' + n]; H, K, A = P['th' + n], P['sh' + n], P['ft' + n]
        add('clavicle' + e, 'clav' + n, F['clav' + n], np.linalg.norm(S - P['clav' + n]), 'chest')
        add('upperarm' + e, 'up' + n, along(S, E, F['up' + n][:3, 1]), wb.UP, 'clavicle' + e); add('forearm' + e, 'fo' + n, along(E, W, F['fo' + n][:3, 1]), wb.FO, 'upperarm' + e)
        add('hand' + e, 'ha' + n, along(W, W - h[:3, 2] * .09, h[:3, 1]), .09, 'forearm' + e)
        for i in range(5):
            for j in range(3):
                k = '%s%d%s' % (FN[i], j, n); f = F[k]; l = ((.044, .026, .021), (.048, .030, .022), (.045, .028, .022), (.035, .021, .019), (.042, .032, .025))[i][j]
                add('%s%d%s' % (FN[i], j + 1, e), k, along(f[:3, 3], f[:3, 3] - f[:3, 2] * l, f[:3, 1]), l, 'hand' + e if j == 0 else '%s%d%s' % (FN[i], j, e))
        add('thigh' + e, 'th' + n, along(H, K, F['th' + n][:3, 1]), wb.TH, 'hips'); add('shin' + e, 'sh' + n, along(K, A, F['sh' + n][:3, 1]), wb.SH, 'thigh' + e)
        ft = F['ft' + n]; b = A + ft[:3, :3] @ V(0, -.122, -.052); add('foot' + e, 'ft' + n, along(A, b, ft[:3, 2]), np.linalg.norm(b - A), 'shin' + e)
        add('toe' + e, None, along(b, b - ft[:3, 1] * .075, ft[:3, 2]), .075, 'foot' + e)
        # twist segments (deform only)
        up, fo, th = R['upperarm' + e]['M'], R['forearm' + e]['M'], R['thigh' + e]['M']; sl = lambda M, d: M @ m4(np.eye(3), (0, d, 0))
        add('D_arm1' + e, None, up, .10, 'clavicle' + e); add('D_arm2' + e, None, sl(up, .10), .09, 'D_arm1' + e); add('D_arm3' + e, None, sl(up, .19), .098, 'upperarm' + e)
        rv = along(W, E, fo[:3, 2]); add('D_fore1' + e, None, fo, .09, 'forearm' + e); add('D_fore3' + e, None, rv, .085, 'hand' + e); add('D_fore2' + e, None, sl(rv, .085), .087, 'forearm' + e)
        add('D_thigh1' + e, None, th, .15, 'hips'); add('D_thigh2' + e, None, sl(th, .15), .14, 'D_thigh1' + e); add('D_thigh3' + e, None, sl(th, .29), .142, 'thigh' + e)
        # half joints: carry half of each bend, so elbows, knees, hips and shoulders keep their girth
        add('D_shoulder' + e, None, up, .06, 'clavicle' + e); add('D_elbow' + e, None, fo, .04, 'upperarm' + e)
        add('D_hip' + e, None, th, .08, 'hips'); add('D_knee' + e, None, R['shin' + e]['M'], .05, 'thigh' + e)
        # controls
        add('hand_ik' + e, 'ha' + n, R['hand' + e]['M'], .12, 'root'); add('foot_ik' + e, 'ft' + n, R['foot' + e]['M'], .16, 'root')
        add('elbow' + e, None, along(E + bend(S, E, W) * .45, E + bend(S, E, W) * .55, Z), .08, 'root'); add('knee' + e, None, along(K + bend(H, K, A) * .55, K + bend(H, K, A) * .65, Z), .08, 'root')
    add('sword', None, along(V(-.6, -.3, 1), V(-.6, -.3, 1.8), Y), .30, 'root'); add('sheath', None, along(V(.2, .05, .95), V(.2, .6, .6), Z), .30, 'hips')
    for n in 'RL': add('grip.' + n, None, R['hand.' + n]['M'], .07, 'sword')
    add('grip_sheath.L', None, R['hand.L']['M'], .07, 'sheath')
    return R, F, p


DEFORM = ['hips', 'spine', 'chest', 'neck', 'head'] + [k + '.' + n for n in 'LR' for k in ['clavicle', 'D_arm1', 'D_arm2', 'D_arm3', 'D_fore1', 'D_fore2', 'D_fore3', 'hand', 'D_thigh1', 'D_thigh2', 'D_thigh3', 'D_shoulder', 'D_elbow', 'D_hip', 'D_knee', 'shin', 'foot', 'toe'] + ['%s%d' % (f, j) for f in FN for j in (1, 2, 3)]]


def armature(R):
    ar = bpy.data.armatures.new('Rig'); ob = bpy.data.objects.new('Rig', ar); bpy.context.collection.objects.link(ob); bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for k, q in R.items():
        b = ar.edit_bones.new(k); b.head = (0, 0, 0); b.tail = (0, q['l'], 0); b.matrix = Matrix(q['M'].tolist()); b.use_deform = k in DEFORM
        if q['parent']: b.parent = ar.edit_bones[q['parent']]
    bpy.ops.object.mode_set(mode='POSE'); pb = ob.pose.bones; rt = pb['root']
    for b in pb: b.rotation_mode = 'QUATERNION'
    con = lambda b, t, **k: (lambda c: [setattr(c, a, v) for a, v in dict(target=ob, **k).items()] and c)(pb[b].constraints.new(t))

    def drive(c, prop, expr='v'):
        d = c.driver_add('influence').driver; v = d.variables.new(); v.name = 'v'; v.targets[0].id = ob; v.targets[0].data_path = 'pose.bones["root"]["%s"]' % prop; d.expression = expr
    for pr in ('arm_ik.L', 'arm_ik.R', 'leg_ik.L', 'leg_ik.R', 'hold_sword.L', 'hold_sword.R', 'hold_sheath.L'):
        rt[pr] = 1.0 if '_ik' in pr else 0.0; rt.id_properties_ui(pr).update(min=0., max=1., soft_min=0., soft_max=1.)
    iks = []
    for n in 'LR':
        e = '.' + n
        for up, lo, end, tgt, pole, pr in (('upperarm', 'forearm', 'hand', 'hand_ik', 'elbow', 'arm_ik'), ('thigh', 'shin', 'foot', 'foot_ik', 'knee', 'leg_ik')):
            c = con(lo + e, 'IK', subtarget=tgt + e, pole_target=ob, pole_subtarget=pole + e, chain_count=2, use_stretch=False, iterations=200); iks.append((c, up + e, lo + e, end + e))
            c = con(end + e, 'COPY_ROTATION', subtarget=tgt + e); drive(c, pr + e)
        con('D_arm1' + e, 'DAMPED_TRACK', subtarget='forearm' + e, track_axis='TRACK_Y'); con('D_arm2' + e, 'COPY_ROTATION', subtarget='upperarm' + e, influence=.5)
        con('D_fore3' + e, 'DAMPED_TRACK', subtarget='forearm' + e, track_axis='TRACK_Y'); con('D_fore2' + e, 'COPY_ROTATION', subtarget='D_fore3' + e, influence=.5)
        con('D_thigh1' + e, 'DAMPED_TRACK', subtarget='shin' + e, track_axis='TRACK_Y'); con('D_thigh2' + e, 'COPY_ROTATION', subtarget='thigh' + e, influence=.5)
    for e in ('.L', '.R'):
        for a, b in (('D_shoulder', 'D_arm1'), ('D_elbow', 'forearm'), ('D_hip', 'D_thigh1'), ('D_knee', 'shin')): con(a + e, 'COPY_ROTATION', subtarget=b + e, influence=.5)
    c = con('hand_ik.L', 'COPY_TRANSFORMS', subtarget='grip_sheath.L'); drive(c, 'hold_sheath.L')
    for n in 'LR': c = con('hand_ik.' + n, 'COPY_TRANSFORMS', subtarget='grip.' + n); drive(c, 'hold_sword.' + n)
    # pole angle: measured, so that switching IK on leaves the rest pose where it is
    def turned(c, up, lo, end):
        bpy.context.view_layer.update(); a, k = R[up]['M'][:3, 3], R[lo]['M'][:3, 3]; u = norm(R[end]['M'][:3, 3] - a); f = lambda q: norm((q - a) - u * np.dot(q - a, u)); x, y = f(k), f(np.array(pb[lo].matrix)[:3, 3]); return math.atan2(np.dot(np.cross(y, x), u), np.dot(x, y))
    for c, up, lo, end in iks:
        for _ in range(4):
            d = turned(c, up, lo, end)
            if abs(d) < 1e-5: break
            o = c.pole_angle; w = lambda v: (v + math.pi) % (2 * math.pi) - math.pi; c.pole_angle = w(o + d)
            if abs(turned(c, up, lo, end)) > abs(d): c.pole_angle = w(o - d)
        print('>', up, 'pole angle %.2f, left over %.4f deg' % (math.degrees(c.pole_angle), math.degrees(turned(c, up, lo, end)))); drive(c, dict(up='arm_ik', th='leg_ik')[up[:2]] + up[-2:])
    cols = dict(Controls=[k for k in R if k.split('.')[0] in ('root', 'hips', 'spine', 'chest', 'neck', 'head', 'clavicle', 'hand_ik', 'foot_ik', 'elbow', 'knee', 'toe', 'sword', 'sheath')],
                Fingers=[k for k in R if k[:-3] in FN], FK=[k for k in R if k.split('.')[0] in ('upperarm', 'forearm', 'hand', 'thigh', 'shin', 'foot')], Grips=[k for k in R if k.startswith('grip')], Twist=[k for k in R if k.startswith('D_')])
    for k, v in cols.items():
        c = ar.collections.new(k); [c.assign(ar.bones[b]) for b in v]; c.is_visible = k != 'Twist'
    bpy.ops.object.mode_set(mode='OBJECT'); return ob


# ---------------------------------------------------------------- weights
def weights(P, F, reg, R):
    """Painted by rule: each joint gets a blend across its own loops; trunk and roots blend by distance."""
    n = len(P); W = {k: np.zeros(n) for k in DEFORM}; M = {k: q['M'] for k, q in R.items()}; names = list(cm.REGIONS); G = {k: reg[:, i] for i, k in enumerate(names)}
    loc = lambda k: (P - M[k][:3, 3]) @ M[k][:3, :3]
    z = P[:, 2]; pc = ss(1.005, 1.135, z); ac = ss(1.135, 1.285, z); ne = ss(1.445, 1.515, z + .10 * (P[:, 1] - .02)); hd = ss(1.545, 1.600, z - .42 * (P[:, 1] + .01) * (P[:, 1] < -.01) - .12 * P[:, 1])
    trunk = {'hips': 1 - pc, 'spine': pc * (1 - ac), 'chest': ac * (1 - ne), 'neck': ne * (1 - hd), 'head': hd}
    left = P[:, 0] > 0; side = {'L': ss(-.012, .012, P[:, 0]), 'R': ss(-.012, .012, -P[:, 0])}; rest = np.ones(n)
    for nn, sg in (('L', 1), ('R', -1)):
        e = '.' + nn; me = P[:, 0] * sg > 0
        # arm root: along the arm axis, later on top than in the armpit
        u = loc('upperarm' + e); S = M['upperarm' + e][:3, 3]; d = P - S; x = d[:, 0] * sg; up = d[:, 2]
        t = x * .96 - up * .10 + .02 * np.clip(-up - .05, 0, .05) / .05 * -1; arm = ss(-.060, .062, t) * me * (z > 1.1); arm = np.where(G['arm'] + G['hand'] + sum(G['f%d' % i] for i in range(5)) > .99, np.maximum(arm, ss(-.060, .062, t)), arm); arm = np.where((np.linalg.norm(d, axis=1) > .2) & (G['torso'] > .5), 0, arm)
        s = u[:, 1]; f = loc('forearm' + e); s2 = np.where(s > .25, wb.UP + f[:, 1], s); s = s * (1 - ss(.20, .288, s)) + s2 * ss(.20, .288, s)
        el = ss(wb.UP - .046, wb.UP + .046, s); wr = ss(-.026, .022, loc('hand' + e)[:, 1]); wr = np.where(G['arm'] > .99, np.minimum(wr, ss(-.03, .03, loc('hand' + e)[:, 1])), wr); wr = np.where(G['hand'] + sum(G['f%d' % i] for i in range(5)) > .9, np.maximum(wr, ss(-.03, .012, loc('hand' + e)[:, 1])), wr) * (el > .5)
        a12, a23 = ss(.06, .14, s), ss(.15, .23, s); f12, f23 = ss(wb.UP + .05, wb.UP + .13, s), ss(wb.UP + .14, wb.UP + .22, s); a = arm
        hf = 2 * a * (1 - a); a2 = a * a; W['D_shoulder' + e] += hf; e0, e1, e2 = (1 - el) ** 2, 2 * el * (1 - el), el * el; W['D_elbow' + e] += a2 * e1
        W['D_arm1' + e] += a2 * e0 * (1 - a12); W['D_arm2' + e] += a2 * e0 * (a12 - a23); W['D_arm3' + e] += a2 * e0 * a23
        fo = a2 * e2 * (1 - wr); W['D_fore1' + e] += fo * (1 - f12); W['D_fore2' + e] += fo * (f12 - f23); W['D_fore3' + e] += fo * f23; hw = a2 * e2 * wr
        # fingers: only vertices of that finger, web shared with the palm
        for i in range(5):
            g = G['f%d' % i] * me; b = [loc('%s%d%s' % (FN[i], j, e))[:, 1] for j in (1, 2, 3)]; r0 = ss(-.004, .022, b[0]) if i < 4 else ss(-.012, .022, b[0]); r0 = np.where(g > .99, r0, r0 * ss(0, 1, g)); w = .0062 if i < 4 else .0075; j1, j2 = ss(-w, w, b[1]), ss(-w, w, b[2]); t_ = hw * r0
            W['%s1%s' % (FN[i], e)] += t_ * (1 - j1); W['%s2%s' % (FN[i], e)] += t_ * j1 * (1 - j2); W['%s3%s' % (FN[i], e)] += t_ * j1 * j2; hw = hw - t_
        W['hand' + e] += hw
        # leg root: crease in front, below the gluteus behind
        H = M['thigh' + e][:3, 3]; d = P - H; k = -d[:, 2] + .40 * d[:, 0] * sg * -1 + .10 * d[:, 1] * -1; lg = ss(-.075, .085, k) * (z < 1.06) * side[nn]; q = loc('thigh' + e)[:, 1]; sh = loc('shin' + e)[:, 1]; s = np.where(q > .40, np.maximum(q * 0 + wb.TH + sh, 0), q); s = q * (1 - ss(.35, .432, q)) + (wb.TH + sh) * ss(.35, .432, q)
        kn = ss(wb.TH - .062, wb.TH + .062, s); an = loc('foot' + e); t12, t23 = ss(.09, .20, s), ss(.23, .35, s); ank = ss(.035, -.030, P[:, 2] - .072 + .45 * (P[:, 1] + .01)) * (z < .2); toe = ss(-.024, .020, loc('toe' + e)[:, 1]) * (z < .12)
        W['D_hip' + e] += 2 * lg * (1 - lg); l2 = lg * lg; k0, k1, k2 = (1 - kn) ** 2, 2 * kn * (1 - kn), kn * kn; W['D_knee' + e] += l2 * k1
        W['D_thigh1' + e] += l2 * k0 * (1 - t12); W['D_thigh2' + e] += l2 * k0 * (t12 - t23); W['D_thigh3' + e] += l2 * k0 * t23
        W['shin' + e] += l2 * k2 * (1 - ank); W['foot' + e] += l2 * k2 * ank * (1 - toe); W['toe' + e] += l2 * k2 * ank * toe
        rest = rest * (1 - arm) ** 2 * (1 - lg) ** 2;
    cs = np.zeros(n)
    for nn, sg in (('L', 1), ('R', -1)):
        S = M['upperarm.' + nn][:3, 3]; C = M['clavicle.' + nn][:3, 3]; me = P[:, 0] * sg > 0; mid = S * .62 + C * .38 + V(0, .012, .006); c = np.exp(-(((P - mid) / np.array([.070, .100, .075])) ** 2).sum(1)) * .9 * me * ss(1.22, 1.32, z) * (1 - ne); W['clavicle.' + nn] += rest * c; cs = cs + c
    for k, v in trunk.items(): W[k] += rest * v * (1 - cs)
    N = np.stack([W[k] for k in DEFORM], 1); N = np.maximum(N, 0)
    # even out along the surface, then at most four bones per vertex
    T = cm.Topo(F, n); hold = np.clip(sum(G['f%d' % i] for i in range(5)) + G['hand'] * .5, 0, 1)[:, None]
    for _ in range(5): A = np.zeros_like(N); np.add.at(A, T.E[:, 0], N[T.E[:, 1]]); np.add.at(A, T.E[:, 1], N[T.E[:, 0]]); N = N + (A / T.val[:, None] - N) * .5 * (1 - hold * .9)
    N[N < .004] = 0; np.put_along_axis(N, np.argsort(-N, 1, kind='stable')[:, 4:], 0, 1); return N / N.sum(1, keepdims=True)


def correctives(ob, rig, P, F, R):
    """Shapes that come in with the bend: bone under stretched skin, and muscle that shortens."""
    N = cm.normals(P, F); ob.shape_key_add(name='Basis'); loc = lambda k: (P - R[k]['M'][:3, 3]) @ R[k]['M'][:3, :3]
    def blob(k, c, r): q = (loc(k) - np.array(c)) / np.array(r); return np.exp(-(q ** 2).sum(1))
    def key(name, D, a, b, lo, hi):
        k = ob.shape_key_add(name=name); k.data.foreach_set('co', (P + D).astype(np.float32).ravel()); d = k.driver_add('value').driver; v = d.variables.new(); v.name = 'a'; v.type = 'ROTATION_DIFF'
        for t, bn in zip(v.targets, (a, b)): t.id = rig; t.bone_target = bn
        d.expression = 'max(0, min(1, (a - %.3f) / %.3f))' % (math.radians(lo), math.radians(hi - lo))
    for n, sg in (('L', 1), ('R', -1)):
        e = '.' + n; side = (P[:, 0] * sg > 0)[:, None]; y = lambda k, v: R[k]['M'][:3, :3].T @ np.array(v, float)
        f = y('upperarm' + e, (0, -1, 0)); b = y('upperarm' + e, (0, 1, 0)); pt = lambda v, s, d: tuple(np.array(v) * d + np.array([0, s, 0]))
        D = N * (blob('upperarm' + e, pt(b, .290, .036), (.020,) * 3) * .0065 + blob('upperarm' + e, pt(f, .150, .050), (.036, .060, .036)) * .0075 - blob('upperarm' + e, pt(f, .272, .036), (.030, .022, .026)) * .0035)[:, None]; key('elbow' + e, D * side, 'upperarm' + e, 'forearm' + e, 25, 130)
        f = y('thigh' + e, (0, -1, 0)); b = y('thigh' + e, (0, 1, 0))
        D = N * (blob('thigh' + e, pt(f, .425, .054), (.040, .040, .032)) * .0100 + blob('thigh' + e, pt(b, .260, .070), (.050, .080, .040)) * .0050 - blob('thigh' + e, pt(b, .440, .050), (.045, .040, .030)) * .0060)[:, None]; key('knee' + e, D * side, 'thigh' + e, 'shin' + e, 25, 125)
        D = N * (blob('thigh' + e, pt(b, .035, .105), (.070, .050, .040)) * -.0120 + blob('thigh' + e, pt(b, -.045, .100), (.070, .050, .045)) * .0050)[:, None]; key('hip' + e, D * side, 'hips', 'thigh' + e, 150, 75)          # the thigh hangs opposite to the hips: the angle closes as the leg lifts


def bind(ob, rig, W):
    ob.parent = rig
    for i, k in enumerate(DEFORM):
        g = ob.vertex_groups.new(name=k); w = W[:, i]; j = np.nonzero(w)[0]
        for a in j: g.add([int(a)], float(w[a]), 'REPLACE')
    m = ob.modifiers.new('Armature', 'ARMATURE'); m.object = rig; return m


# ---------------------------------------------------------------- motion in, as keys on controls
class Driver:
    """Turns a pose of the motion engine into bone matrices and channel values."""
    def __init__(self, R, F):
        self.R, self.off = R, {k: np.linalg.inv(F[q['src']]) @ q['M'] for k, q in R.items() if q['src']}; self.rel = {k: (np.linalg.inv(R[q['parent']]['M']) @ q['M'] if q['parent'] else q['M']) for k, q in R.items()}

    def matrices(self, p, sword, sheath, hold=(0, 0, 0)):
        F = frames(p); M = {'root': self.R['root']['M']}
        for k, q in self.R.items():
            if q['src']: M[k] = F[q['src']] @ self.off[k]
        # FK chain hangs off the real clavicle tip, a hair away from the engine's shoulder
        for s, n in ((-1, 'R'), (1, 'L')):
            e = '.' + n; S, H = F['up' + n][:3, 3], F['th' + n][:3, 3]; M['elbow' + e] = m4(np.eye(3), S + norm(np.array(p.get('elbow' + n, (s * .4, 1, -.3)), float)) * .8); Fr = F['ft' + n][:3, :3]; M['knee' + e] = m4(np.eye(3), H + norm(np.array(p.get('knee' + n, Fr @ V(0, -1, 0)), float)) * .9)
            for k in ('elbow', 'knee'): M[k + e][:3, :3] = self.R[k + e]['M'][:3, :3]
            pitch = math.degrees(math.asin(np.clip(-(Fr @ V(0, -1, 0))[2], -1, 1))); M['toe' + e] = M['foot' + e] @ self.rel['toe' + e] @ m4(rot('x', max(0, pitch) * .95), (0, 0, 0))
            # the collarbone slides as well as turns: carry the slide at its root so that its tip is the shoulder
            C = M['clavicle' + e]; C[:3, 3] = M['upperarm' + e][:3, 3] - C[:3, 1] * self.R['clavicle' + e]['l']
        conv = m4(np.stack([V(1, 0, 0), V(0, 0, 1), V(0, -1, 0)], 1), (0, 0, 0))                    # blade space z is the bone's y
        M['sword'], M['sheath'] = sword @ conv, sheath @ conv
        for n in 'RL': M['grip.' + n] = M['hand_ik.' + n]
        M['grip_sheath.L'] = M['hand_ik.L']; return M

    def basis(self, M, keys):
        o = {}
        for k in keys:
            q = self.R[k]; P = M[q['parent']] if q['parent'] else np.eye(4); o[k] = np.linalg.inv(P @ self.rel[k]) @ M[k]
        return o


KEYED = ['hips', 'spine', 'chest', 'neck', 'head', 'sword', 'sheath', 'grip.R', 'grip.L', 'grip_sheath.L'] + [k + '.' + n for n in 'LR' for k in ['clavicle', 'upperarm', 'forearm', 'hand', 'thigh', 'shin', 'foot', 'toe', 'hand_ik', 'foot_ik', 'elbow', 'knee'] + ['%s%d' % (f, j) for f in FN for j in (1, 2, 3)]]


def apply(rig, B):
    for k, m in B.items(): rig.pose.bones[k].matrix_basis = Matrix(m.tolist())


def attach(rig, sw, sc):
    """Sword and scabbard ride on their prop bones."""
    back = np.linalg.inv(m4(np.stack([V(1, 0, 0), V(0, 0, 1), V(0, -1, 0)], 1), (0, 0, 0)))
    for o, b in ((sw, 'sword'), (sc, 'sheath')):
        o.parent, o.parent_type, o.parent_bone = rig, 'BONE', b; o.matrix_parent_inverse = Matrix((m4(np.eye(3), (0, -rig.data.bones[b].length, 0)) @ back).tolist())


def create(npz, mat=None, sub=1):
    from ws_scene import mesh
    d = np.load(npz); R, F, p = rest_bones(); rig = armature(R); ob = mesh('Mannequin', d['P'], d['F'], mat); W = weights(d['P'], d['F'], d['reg'], R); correctives(ob, rig, d['P'], d['F'], R); bind(ob, rig, W)
    if sub: m = ob.modifiers.new('Subdivision', 'SUBSURF'); m.levels = m.render_levels = sub
    return rig, ob, R, Driver(R, F), W, d
