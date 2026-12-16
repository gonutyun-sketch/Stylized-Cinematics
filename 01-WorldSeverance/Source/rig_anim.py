"""The approved cut, keyed on the rig's controls. blender -b -P rig_anim.py -- <char.npz> <out.blend> <check.npz>
Curves are sparse Bezier keys (editable), thinned until they stay inside a tenth of a degree / a fraction of a millimetre."""
import bpy, sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from mathutils import Matrix
from ws_scene import reset, clay
import char_rig as cr, ws_anim as wa, ws_sword as ws, film_time as ft

F0 = 164; CLOCK = [(0, 0.)] + [(F0 + f, t) for f, t in ft.KEYS]; CLOCK.append((CLOCK[-1][0] + 240, CLOCK[-1][1] + 240 / 60)); N = CLOCK[-1][0] + 1
clock = lambda f: float(np.interp(f, *zip(*CLOCK)))                # frame of the action -> time of the motion engine
STRIKE = F0 + ft.STRIKE


def quat(M):
    q = np.array([tuple(Matrix(m[:3, :3].tolist()).to_quaternion()) for m in M])
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0: q[i] *= -1
    return q


def slopes(v):
    """One-sided, second order: a blow may change speed from one frame to the next."""
    n = len(v)
    if n < 3: d = np.gradient(v, axis=0) if n > 1 else v * 0; return d, d
    R = np.zeros_like(v); R[:-2] = (-3 * v[:-2] + 4 * v[1:-1] - v[2:]) / 2; R[-2:] = v[-1] - v[-2]; L = np.zeros_like(v); L[2:] = (3 * v[2:] - 4 * v[1:-1] + v[:-2]) / 2; L[:2] = v[1] - v[0]; return L, R


def thin(v, weight):
    """Frames to keep so that the Hermite curve through them never strays by more than 1 in weighted units."""
    n = len(v); L, R = slopes(v); keep = [0, n - 1]
    def span(a, b):
        h = b - a; u = (np.arange(a, b + 1) - a)[:, None] / h; return (2 * u ** 3 - 3 * u ** 2 + 1) * v[a] + (u ** 3 - 2 * u ** 2 + u) * h * R[a] + (3 * u ** 2 - 2 * u ** 3) * v[b] + (u ** 3 - u ** 2) * h * L[b]
    work = [(0, n - 1)]
    while work:
        a, b = work.pop()
        if b - a < 2: continue
        e = (np.abs(span(a, b) - v[a:b + 1]) * weight).max(1); i = int(e[1:-1].argmax()) + 1
        if e[i] > 1: keep.append(a + i); work += [(a, a + i), (a + i, b)]
    return sorted(set(keep)), L, R


def curve(act, ob, path, i, f, v, L, R, group):
    c = act.fcurve_ensure_for_datablock(ob, path, index=i, group_name=group); k = c.keyframe_points; f = np.asarray(f, float); h = np.diff(f, prepend=f[0] - 3, append=f[-1] + 3) / 3; m = len(k)
    new = [np.column_stack([f, v]), np.column_stack([f - h[:-1], v - L * h[:-1]]), np.column_stack([f + h[1:], v + R * h[1:]])]; out = []
    for p, a in zip(('co', 'handle_left', 'handle_right'), new): old = np.empty(m * 2); m and k.foreach_get(p, old); out.append((p, np.r_[old, a.ravel()]))
    k.add(len(f))
    for q in k: q.interpolation = 'BEZIER'; q.handle_left_type = q.handle_right_type = 'FREE'
    for p, a in out: k.foreach_set(p, a)
    c.update(); return len(f)


def steps(act, ob, path, f, v):
    c = act.fcurve_ensure_for_datablock(ob, path, index=0, group_name='root'); c.keyframe_points.add(len(f)); c.keyframe_points.foreach_set('co', np.column_stack([f, v]).astype(float).ravel())
    for q in c.keyframe_points: q.interpolation = 'CONSTANT'
    c.update()


def sample(D):
    S = []; X = []
    for f in range(N): p, M, Sh = wa.pose(clock(f)); S.append((p, M, Sh)); X.append(D.matrices(p, M, Sh))
    y = np.array([m['hips'][1, 3] for m in X]); g = np.exp(-.5 * (np.arange(-30, 31) / 11.) ** 2); y = np.convolve(np.pad(y, 30, 'edge'), g / g.sum(), 'valid')
    for f, m in enumerate(X): m['root'] = m['root'].copy(); m['root'][1, 3] += y[f]                      # root motion: the travel, without the sway
    return S, X


def animate(rig, D):
    S, X = sample(D); keys = ['root'] + cr.KEYED; Bs = [D.basis(m, keys) for m in X]; act = bpy.data.actions.new('WorldSeverance_Cut'); rig.animation_data_create().action = act; tot = 0
    hR, hL = (np.array([p['hold' + n] for p, _, _ in S]) for n in 'RL'); on = dict(R=hR > 1 - 1e-6, L=hL > 1 - 1e-6, S=hL < 1e-6)
    runs = lambda m: [(a, b) for a, b in zip(np.nonzero(np.diff(np.r_[0, m, 0]) == 1)[0], np.nonzero(np.diff(np.r_[0, m, 0]) == -1)[0] - 1)]
    for pr, m in (('hold_sword.R', on['R']), ('hold_sword.L', on['L']), ('hold_sheath.L', on['S'])):
        f = [0] + [i for i in range(1, N) if m[i] != m[i - 1]]; steps(act, rig, 'pose.bones["root"]["%s"]' % pr, f, [float(m[i]) for i in f])
    part = {'grip.R': on['R'], 'grip.L': on['L'], 'grip_sheath.L': on['S']}; FKONLY = ('upperarm', 'forearm', 'thigh', 'shin', 'foot', 'hand')
    for k in keys:
        M = np.array([b[k] for b in Bs]); q, l = quat(M), M[:, :3, 3]; fk = k.split('.')[0] in FKONLY; wr = 1 / math.radians(.35 if fk or k[:-3] in cr.FN else .10) * 2; wl = 1 / (.0002 if 'foot' in k or 'grip' in k or 'hand' in k else .0003)
        move = np.abs(l - l[0]).max() > 1e-6 if not fk else False; v = np.c_[q, l]; w = np.array([wr] * 4 + [wl if move else 0] * 3)
        for a, b in (runs(part[k]) if k in part else [(0, N - 1)]):
            if b <= a: continue
            f, L, R = thin(v[a:b + 1], w)
            if k in part: f = sorted(set(f))
            for i in range(4): tot += curve(act, rig, 'pose.bones["%s"].rotation_quaternion' % k, i, np.array(f) + a, v[a:b + 1][f, i], L[f, i], R[f, i], k)
            if move or k in part:
                for i in range(3): tot += curve(act, rig, 'pose.bones["%s"].location' % k, i, np.array(f) + a, v[a:b + 1][f, 4 + i], L[f, 4 + i], R[f, 4 + i], k)
    print('> keys %d over %d curves, %d frames' % (tot, len(act.layers[0].strips[0].channelbags[0].fcurves), N)); s = bpy.context.scene; s.frame_start, s.frame_end, s.render.fps = 0, N - 1, 60
    for n, f in (('grip', 1.25), ('draw', 1.62), ('raise', 2.14), ('cut', 2.98), ('lower', wa.T['lower'])): s.timeline_markers.new(n, frame=int(np.interp(f, [clock(i) for i in range(N)], range(N))))
    s.timeline_markers.new('STRIKE', frame=STRIKE); return S, X, on


def mesh_now(ob, sub=False):
    m = [q for q in ob.modifiers if q.type == 'SUBSURF']; [setattr(q, 'show_viewport', sub) for q in m]; dg = bpy.context.evaluated_depsgraph_get(); dg.update(); e = ob.evaluated_get(dg); o = np.empty(len(e.data.vertices) * 3, np.float32); e.data.vertices.foreach_get('co', o); return o.reshape(-1, 3).astype(float)


if __name__ == '__main__':
    A = sys.argv[sys.argv.index('--') + 1:]; s = reset(540, 960, 16, world=(.16, .17, .18), look='AgX - Medium High Contrast')
    rig, ob, R, D, W, d = cr.create(A[0], clay(cel=.25)); sw, sc = ws.build(); cr.attach(rig, sw, sc); rig.show_in_front = True; S, X, on = animate(rig, D)
    reg = d['reg']; import char_mesh as cm; NM = list(cm.REGIONS); me = {n: d['P'][:, 0] * g > 0 for n, g in (('L', 1), ('R', -1))}; rec = dict(err=[], rot=[], low=[], sole={n: [] for n in 'LR'}, hand={n: [] for n in 'LR'}, t=[])
    J = {'hand': 'ha', 'forearm': 'fo', 'upperarm': 'up', 'foot': 'ft', 'shin': 'sh', 'thigh': 'th'}; ad = rig.animation_data; keep = ad.action; ad.action = None; [b.matrix_basis.identity() for b in rig.pose.bones]; [rig.pose.bones['root'].__setitem__(k, 0.) for k in ('hold_sword.L', 'hold_sword.R', 'hold_sheath.L')]; rig.update_tag(); bpy.context.view_layer.update(); P0 = mesh_now(ob, True); ad.action = keep; ad.action_slot = keep.slots[0]; print('> rest: lowest skin %.2f mm' % (P0[:, 2].min() * 1e3)); me = {n: P0[:, 0] * g > 0 for n, g in (('L', 1), ('R', -1))}; sole = {n: np.nonzero(me[n] & (P0[:, 2] < .003))[0] for n in 'LR'}; print('> sole vertices', {n: len(v) for n, v in sole.items()})
    for f in range(N):
        s.frame_set(f); F = cr.frames(S[f][0]); e = {}
        for b, q in J.items():
            for n in 'LR': e[b + n] = np.linalg.norm(np.array(rig.pose.bones[b + '.' + n].matrix)[:3, 3] - F[q + n][:3, 3]) * 1e3
        for b, q in (('hips', 'pelvis'), ('chest', 'chest'), ('head', 'head')): e[b] = np.linalg.norm(np.array(rig.pose.bones[b].matrix)[:3, 3] - F[q][:3, 3]) * 1e3
        K = np.array(sw.matrix_world); e['sword'] = np.linalg.norm(K[:3, 3] - S[f][1][:3, 3]) * 1e3; e['swordtip'] = np.linalg.norm((K - S[f][1]) @ np.array([0, ws.spine_y(.8), .8, 1])) * 1e3; e['sheath'] = np.linalg.norm((np.array(sc.matrix_world) - S[f][2]) @ np.array([0, 0, .4, 1])) * 1e3
        rec['err'].append(list(e.values())); P = mesh_now(ob, True); rec['low'].append([P[me[n], 2].min() for n in 'LR']); rec['t'].append(clock(f))
        for n in 'LR':
            rec['sole'][n].append(P[sole[n]]); h = np.array(rig.pose.bones['hand.' + n].matrix); base = K if on[n][f] else np.array(sc.matrix_world); rec['hand'][n].append((np.linalg.inv(base) @ h)[:3, 3])
    E = np.array(rec['err']); print('> worst joint error mm:', {k: round(float(v), 2) for k, v in zip(e, E.max(0))})
    low = np.array(rec['low']) * 1e3; print('> lowest skin point mm (L,R): min', low.min(0).round(1), 'at frame', low.argmin(0))
    for n in 'LR':
        Q = np.array(rec['sole'][n]); z = Q[:, :, 2]; down = z < .004; v = np.linalg.norm(np.diff(Q[:, :, :2], axis=0), axis=2) * 1e3; c = down[1:] & down[:-1]; still = v[c]; print('> foot %s: contact points move per frame: median %.3f, 99%% %.2f, max %.2f mm' % (n, np.median(still), np.percentile(still, 99), still.max()), 'frames with >1 mm:', np.nonzero((v * c).max(1) > 1)[0].tolist()[:60])
        H = np.array(rec['hand'][n]); m = on[n]; i = np.nonzero(m)[0]; g = H[i]; print('> hand %s on handle frames %d..%d: along handle %.1f mm, across %.1f mm, most per frame %.2f mm' % (n, i[0], i[-1], np.ptp(g[:, 2]) * 1e3, np.ptp(g[:, :2], axis=0).max() * 1e3, np.linalg.norm(np.diff(g, axis=0), axis=1)[np.diff(i) == 1].max() * 1e3))
    np.savez(A[2], err=E, low=low, t=rec['t'])
    [setattr(q, 'show_viewport', True) for q in ob.modifiers]; s.frame_set(0); bpy.context.preferences.filepaths.save_version = 0; bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(A[1]), compress=True, relative_remap=True); print('> saved')
