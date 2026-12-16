"""Does anything pass through anything while the cut plays? blender -b rig.blend -P rig_clash.py -- <char.npz> [step]"""
import bpy, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from mathutils.bvhtree import BVHTree
from rig_anim import mesh_now
import char_mesh as cm
A = sys.argv[sys.argv.index('--') + 1:]; d = np.load(A[0]); F = d['F']; step = int(A[1]) if len(A) > 1 else 4; s = bpy.context.scene; ob = bpy.data.objects['Mannequin']; NM = list(cm.REGIONS); reg = d['reg']
hand = reg[:, [NM.index(k) for k in ('hand', 'f0', 'f1', 'f2', 'f3', 'f4')]].sum(1)[F].mean(1) > .3; part = np.array([('torso', 'arm', 'hand', 'leg')[k] for k in np.stack([reg[:, NM.index('torso')], reg[:, NM.index('arm')], 0 * hand[:1].astype(float) + reg[:, [NM.index(k) for k in ('hand', 'f0', 'f1', 'f2', 'f3', 'f4')]].sum(1), reg[:, NM.index('leg')] + reg[:, NM.index('foot')]], 1)[F].mean(1).argmax(1)]); side = np.where(d['P'][F].mean(1)[:, 0] > 0, 'L', 'R'); lab = np.char.add(part, side); body = np.nonzero(~hand)[0]; log = {}
def prop(names):
    V, Q = [], []
    for o in bpy.data.objects:
        if o.type == 'MESH' and o.name.split('.')[0] in names: n = len(V); M = np.array(o.matrix_world); v = np.array([tuple(p.co) for p in o.data.vertices]); V += (v @ M[:3, :3].T + M[:3, 3]).tolist(); Q += [[i + n for i in p.vertices] for p in o.data.polygons]
    return BVHTree.FromPolygons(V, Q)
for f in range(int(A[2]) if len(A) > 2 else 0, (int(A[3]) if len(A) > 3 else s.frame_end) + 1, step):
    s.frame_set(f); P = mesh_now(ob); t = BVHTree.FromPolygons(P.tolist(), F.tolist())
    for a, b in t.overlap(t):
        if a < b and not set(F[a]) & set(F[b]) and lab[a] != lab[b]: k = '-'.join(sorted((lab[a], lab[b]))); log.setdefault(k, {}).setdefault(f, 0); log[k][f] += 1
    tb = BVHTree.FromPolygons(P.tolist(), F[body].tolist())
    for nm, q in (('sword~body', ('Blade', 'Guard', 'Grip', 'Pommel')), ('sheath~body', ('Scabbard', 'Chape', 'Band'))):
        n = len(tb.overlap(prop(q)))
        if n: log.setdefault(nm, {})[f] = n
for k, v in sorted(log.items()): print('>', k, 'frames', len(v), 'range', min(v), max(v), 'worst', max(v.values()), 'at', max(v, key=v.get))
print('> checked every', step, 'frames')
