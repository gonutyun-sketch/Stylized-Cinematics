"""Switches of the rig, tested on the saved file. blender -b rig.blend -P rig_check.py"""
import bpy, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from rig_anim import mesh_now
s = bpy.context.scene; rig, ob = bpy.data.objects['Rig'], bpy.data.objects['Mannequin']; pb = rig.pose.bones; pr = ('arm_ik.L', 'arm_ik.R', 'leg_ik.L', 'leg_ik.R')
w = [len([g for g in v.groups if g.weight > 0]) for v in ob.data.vertices]; t = [sum(g.weight for g in v.groups) for v in ob.data.vertices]
print('> bones', len(rig.data.bones), 'deform', sum(b.use_deform for b in rig.data.bones), '| weights per vertex max', max(w), 'min', min(w), '| weight sum', round(min(t), 4), round(max(t), 4), '| shape keys', [k.name for k in ob.data.shape_keys.key_blocks][1:])
import bmesh
bm = bmesh.new(); bm.from_mesh(ob.data); seen = set(); st = [bm.verts[:][0]]
while st:
    v = st.pop()
    if v.index in seen: continue
    seen.add(v.index); st += [e.other_vert(v) for e in v.link_edges if e.other_vert(v).index not in seen]
print('> verts', len(bm.verts), 'connected', len(seen), '| open or non-manifold edges', sum(not e.is_manifold for e in bm.edges), '| non-quads', sum(len(f.verts) != 4 for f in bm.faces)); bm.free()
d = []
for f in range(0, s.frame_end + 1, 12):                                      # the same pose through IK and through FK keys
    for p in pr: pb['root'][p] = 1.
    s.frame_set(f); rig.update_tag(); a = mesh_now(ob)
    for p in pr: pb['root'][p] = 0.
    rig.update_tag(); s.frame_set(f); b = mesh_now(ob); d.append(np.linalg.norm(a - b, axis=1).max() * 1e3)
print('> IK against FK, same frame: worst skin difference mm', np.round(d, 1).tolist())
for p in pr: pb['root'][p] = 1.
s.frame_set(240); a = mesh_now(ob); h = np.array(pb['hand.R'].matrix)[:3, 3]; act = rig.animation_data.action; rig.animation_data.action = None      # grab the sword alone: both hands must follow
pb['sword'].location.x += .04; pb['sword'].location.z += .03; bpy.context.view_layer.update(); K = np.array(pb['sword'].matrix)
print('> sword moved by hand %.0f mm: right hand follows %.1f mm, left hand offset from handle unchanged: %s' % (50, np.linalg.norm(np.array(pb['hand.R'].matrix)[:3, 3] - h) * 1e3, np.allclose(np.array(pb['hand.L'].matrix), np.array(pb['grip.L'].matrix), atol=2e-3)))
