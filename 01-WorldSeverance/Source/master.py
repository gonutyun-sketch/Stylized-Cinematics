"""One editable scene for the whole cut. blender -b -P master.py -- <rig.blend> <sound.wav> <out.blend>

film.py computes the world in Python, frame by frame. Here the same formulas live in Geometry Nodes,
the character plays its one Action through an animated NLA strip, and every shot has its own camera.
Everything that depends on the moment of the cut reads one empty, FAULT_CLOCK: its X is seconds after the hit.
"""
import sys, os, math
os.environ.setdefault('WS_LOOK', 'A')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ws_scene import *
import ws_env as we, ws_anim as wa
from ws_look import L as LOOK
from edit import EDIT, CUTS, N

RIG, WAV, OUT = [os.path.abspath(q) for q in sys.argv[sys.argv.index('--') + 1:][:3]]
HERE = os.path.dirname(os.path.abspath(__file__))
# shot table, ROOT and G_ come from film.py itself, so cameras and timing cannot drift from the rendered film
_argv = sys.argv; sys.argv = ['film', '--', RIG, '', '1', '16', 'S1']
F = {'__file__': os.path.join(HERE, 'film.py'), '__name__': 'film'}
exec(compile(open(F['__file__'], encoding='utf-8').read().split('C = SHOTS[NAME]')[0], 'film.py', 'exec'), F)
sys.argv = _argv; SHOTS, ROOT, HIT, G_ = F['SHOTS'], F['ROOT'], F['HIT'], F['G_']

s = reset(1080, 960, 64, look='AgX - Medium High Contrast'); we.sky(); s.eevee.ray_tracing_options.resolution_scale = '2'; s.eevee.light_threshold = .0005
s.name = 'WorldSeverance'; s.frame_start, s.frame_end, s.render.fps = 0, N - 1, 60; s.render.filepath = '//render/frame_'; s.render.use_sequencer = False


def coll(name, hide=False):
    c = bpy.data.collections.new(name); s.collection.children.link(c); c.hide_render = c.hide_viewport = hide; return c


def move_to(c, obs):
    for o in obs:
        for q in list(o.users_collection): q.objects.unlink(o)
        c.objects.link(o)


# ---------------------------------------------------------------- clocks
def moment(i):
    n, f = EDIT[i]; C = SHOTS[n]; f = 0 if n == 'IM' else f                       # the impact frames hold one 3D moment
    t = C['tf'](f) if 'tf' in C else C['t0'] + f / 60; return t, (C['s0'] + f / 60 if 's0' in C else t - HIT)


T, SEC = np.array([moment(i) for i in range(N)]).T
OPEN = np.array([SHOTS[n]['env'] == 2 for n, f in EDIT]); WHITE = np.where(OPEN, np.clip(1 - (SEC - 1.45) / .75, 0, 1), 0)


def key(ob, path, frames, vals, index=0, mode='LINEAR', group='Cut'):
    """Keys with stretches of equal values thinned out."""
    v = np.asarray(vals, float); f = np.asarray(frames); k = np.ones(len(v), bool)
    if len(v) > 2: k[1:-1] = (v[1:-1] != v[:-2]) | (v[1:-1] != v[2:])
    ad = ob.id_data.animation_data_create(); ad.action = ad.action or bpy.data.actions.new('Cut_' + ob.id_data.name)
    c = ad.action.fcurve_ensure_for_datablock(ob.id_data, path, index=index); c.keyframe_points.add(int(k.sum()))
    c.keyframe_points.foreach_set('co', np.column_stack([f[k], v[k]]).astype(np.float32).ravel())
    for q in c.keyframe_points: q.interpolation = mode
    c.update()


def visible(ob, mask):
    key(ob, 'hide_render', range(N), ~mask, mode='CONSTANT'); key(ob, 'hide_viewport', range(N), ~mask, mode='CONSTANT')


CL = coll('CONTROL'); clock = bpy.data.objects.new('FAULT_CLOCK', None); CL.objects.link(clock); clock.empty_display_type = 'SINGLE_ARROW'
key(clock, 'location', range(N), SEC)


# ---------------------------------------------------------------- geometry node expressions
class G:
    def __init__(self, name):
        self.t = t = bpy.data.node_groups.new(name, 'GeometryNodeTree'); t.is_modifier = True
        t.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
        t.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
        self.i, self.o = t.nodes.new('NodeGroupInput'), t.nodes.new('NodeGroupOutput')
        k = self.n('GeometryNodeObjectInfo'); k.inputs['Object'].default_value = clock; self.sec = self.xyz(k.outputs['Location'])[0]

    def n(self, kind, inp=None, **kw):
        x = self.t.nodes.new(kind)
        for a, b in kw.items(): setattr(x, a, b)
        for a, b in (inp or {}).items(): self.put(x.inputs[a], b)
        return x

    def put(self, sock, v):
        v = getattr(v, 's', v)
        if hasattr(v, 'is_output'): self.t.links.new(v, sock)
        else: sock.default_value = v

    def m(self, op, *a): return E(self, self.n('ShaderNodeMath', dict(enumerate(a)), operation=op).outputs[0])
    def xyz(self, v): x = self.n('ShaderNodeSeparateXYZ', {0: v}); return [E(self, q) for q in x.outputs]
    def vec(self, x, y, z): return self.n('ShaderNodeCombineXYZ', {0: x, 1: y, 2: z}).outputs[0]
    def attr(self, name, kind='FLOAT'):
        x = self.n('GeometryNodeInputNamedAttribute', {'Name': name}, data_type=kind); r = [q for q in x.outputs if q.enabled][0]; return r if kind != 'FLOAT' else E(self, r)

    def fault(self, P, side):
        """film.part(): the front races along the fault as a hairline, then the plane parts and shears."""
        x, y, z = self.xyz(P); c = self.sec; mx = lambda a, b: self.m('MAXIMUM', a, b); mn = lambda a, b: self.m('MINIMUM', a, b); cl = lambda a: mn(mx(a, 0.), 1.)
        wide = (1. - self.m('EXPONENT', mx(y - we.Y_START, 0.) * (-1 / 95.))) * 27.
        head = cl(c / .150) ** 2.6 * 560. + we.Y_START; pas = cl((head - y) / (mx(y, 0.) * .04 + 2.))
        e = 1. - (1. - cl((c - .17) / 1.15)) ** 3.4; w = wide * (pas * .035 * (1. - e) + e)
        k = self.m('MULTIPLY_ADD', side, .12, .50)                                  # .62 on the east side, .38 on the west
        return x + w * .5 * side, y, z - w * we.SLIP * side * k, pas


class E:
    def __init__(self, g, s): self.g, self.s = g, s
    def _(self, op, a, b): return self.g.m(op, a, b)
    def __add__(self, b): return self._('ADD', self, b)
    def __radd__(self, b): return self._('ADD', b, self)
    def __sub__(self, b): return self._('SUBTRACT', self, b)
    def __rsub__(self, b): return self._('SUBTRACT', b, self)
    def __mul__(self, b): return self._('MULTIPLY', self, b)
    def __rmul__(self, b): return self._('MULTIPLY', b, self)
    def __truediv__(self, b): return self._('DIVIDE', self, b)
    def __pow__(self, b): return self._('POWER', self, b)


def put(me, name, v, kind='FLOAT'):
    a = me.attributes.get(name) or me.attributes.new(name, kind, 'POINT'); a.data.foreach_set('vector' if kind == 'FLOAT_VECTOR' else 'value', np.asarray(v, np.int32 if kind == 'INT' else np.float32).ravel())


def rest_of(o):
    r = np.empty(len(o.data.vertices) * 3, np.float32); o.data.attributes['rest'].data.foreach_get('vector', r); return r.reshape(-1, 3)


# ---------------------------------------------------------------- world: closed sheet + procedural parting
g = G('FaultOpening')
P = g.n('GeometryNodeInputPosition').outputs[0]
st = g.n('GeometryNodeStoreNamedAttribute', {'Geometry': g.i.outputs[0], 'Name': 'rest', 'Value': P}, data_type='FLOAT_VECTOR', domain='POINT')
x, y, z, pas = g.fault(P, g.attr('side')); z = z + g.attr('heal') * (1. - pas)          # the broken lip only sinks once the front has passed
sp = g.n('GeometryNodeSetPosition', {'Geometry': st.outputs[0], 'Position': g.vec(x, y, z)}); g.t.links.new(sp.outputs[0], g.o.inputs[0])

top, wall = we.m_ground(), we.m_wall(1., rock=.22); whole = {o.name: rest_of(o) for o in we.halves(0., top, wall)}
for o in [q for q in s.objects if q.name in whole]: me = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
EN = coll('ENVIRONMENT'); REST = {}
for o in we.halves(1., top, wall):
    r = rest_of(o); side = -1 if o.name.startswith('West') else 1; o.name = o.name.split('.')[0]; o.data.name = o.name
    o.data.vertices.foreach_set('co', r.ravel()); o.data.attributes.remove(o.data.attributes['rest']); put(o.data, 'heal', whole[o.name][:, 2] - r[:, 2]); put(o.data, 'side', np.full(len(r), side)); o.data.update()
    if o.name.endswith('Top'): ny = len(we.EDGE[side][0]); REST[side] = r.reshape(ny, -1, 3)[:, 0]
    m = o.modifiers.new('FaultOpening', 'NODES'); m.node_group = g.t; move_to(EN, [o])
ab = we.abyss(); move_to(EN, [ab]); visible(ab, OPEN)

# the missing slice of world, white for a moment, then draining down into the fault
g = G('WhiteVoid'); q = g.attr('across'); c = g.sec; A, B = g.attr('west', 'FLOAT_VECTOR'), g.attr('east', 'FLOAT_VECTOR')
ax, ay, az, _ = g.fault(A, -1.); bx, by, bz, _ = g.fault(B, 1.); lerp_ = lambda a, b: a * (1. - q) + b * q
white = g.m('MINIMUM', g.m('MAXIMUM', 1. - (c - 1.45) / .75, 0.), 1.); rec = (1. - white) ** 2. * 46. + 1.2
z = g.m('MINIMUM', lerp_(az, bz), g.m('MINIMUM', az, bz)) - g.m('MINIMUM', rec, (bx - ax) * .5 + .10)
sp = g.n('GeometryNodeSetPosition', {'Geometry': g.i.outputs[0], 'Position': g.vec(lerp_(ax, bx), lerp_(ay, by), z)}); g.t.links.new(sp.outputs[0], g.o.inputs[0])
we.EDGE[-1], we.EDGE[1] = (we.EDGE[-1][0], REST[-1]), (we.EDGE[1][0], REST[1]); vo = we.void_strip(we.m_void(7.)); k = we.EDGE[-1][0] > we.Y_START
put(vo.data, 'west', np.repeat(REST[-1][k], 9, 0), 'FLOAT_VECTOR'); put(vo.data, 'east', np.repeat(REST[1][k], 9, 0), 'FLOAT_VECTOR'); put(vo.data, 'across', np.tile(np.linspace(0, 1, 9), k.sum()))
vo.modifiers.new('WhiteVoid', 'NODES').node_group = g.t; move_to(EN, [vo]); visible(vo, WHITE > 0)
for q in [q for q in wall.node_tree.nodes if q.label == 'energy']: key(q, 'nodes["%s"].inputs[1].default_value' % q.name, range(N), WHITE)

# ---------------------------------------------------------------- stones: one point each, the motion is in the node group
eyes = [np.array(SHOTS[n]['cam'](u)[0]) for n in ('S2', 'S3', 'B1', 'S4') for u in (0, .5, 1)]
st = we.debris(we.m_wall(0, rock=.16), 210, 1., lift=1., keep=lambda p, z: all(np.linalg.norm(np.array(p) - e) > 7 + 6 * z for e in eyes))
lib = coll('STONE_LIBRARY', True); kinds = sorted({o.data.name for o in st}); V = dict(target=[], spin=[], turn=[], k=[], size=[], kind=[])
for n in kinds: lib.objects.link(bpy.data.objects.new(n, bpy.data.meshes[n]))
for i, o in enumerate(st):
    r = np.random.default_rng(i + 5); V['target'].append(tuple(o.location)); V['spin'].append(r.normal(size=3) * .9); V['turn'].append(tuple(o.rotation_euler)); V['k'].append(r.uniform(.75, 1.25)); V['size'].append(o.scale[0]); V['kind'].append(kinds.index(o.data.name))
for o in st: bpy.data.objects.remove(o)
me = bpy.data.meshes.new('Stones'); me.from_pydata(V['target'], [], []); so = bpy.data.objects.new('Stones', me); EN.objects.link(so)
for n in ('spin', 'turn'): put(me, n, V[n], 'FLOAT_VECTOR')
for n in ('k', 'size'): put(me, n, V[n])
put(me, 'kind', V['kind'], 'INT')
g = G('StoneMotion'); c = g.sec; x, y, z = g.xyz(g.n('GeometryNodeInputPosition').outputs[0]); k = g.attr('k'); mx = lambda a, b: g.m('MAXIMUM', a, b)
e = 1. - (1. - g.m('MINIMUM', mx((c - .17) / 1.15, 0.), 1.)) ** 3.; wide = (1. - g.m('EXPONENT', mx(y - we.Y_START, 0.) * (-1 / 95.))) * 27.
bx = y * we.YAW + .35; X = x * e + (bx + (x - bx) * .2) * (1. - e)
Z = -.6 * (1. - e) + z * e + wide * .10 * k * (1. - g.m('EXPONENT', mx(c - .9, 0.) * -1.1)) - (g.m('SQRT', y / 60.) * .9 + .5) * .5 * mx(c - k * 1.5, 0.) ** 2.
w = e * .35 + c * .22; a, b = g.xyz(g.attr('turn', 'FLOAT_VECTOR')), g.xyz(g.attr('spin', 'FLOAT_VECTOR')); siz = g.attr('size') * g.m('MINIMUM', e + .15, 1.)
pt = g.n('GeometryNodeMeshToPoints', {'Mesh': g.i.outputs[0], 'Selection': g.m('MULTIPLY', g.m('GREATER_THAN', e, .01), g.m('GREATER_THAN', Z, -60.)), 'Position': g.vec(X, y, Z)})
ci = g.n('GeometryNodeCollectionInfo', {'Collection': lib, 'Separate Children': True, 'Reset Children': True})
rot = g.n('FunctionNodeEulerToRotation', {0: g.vec(*(p + q * w for p, q in zip(a, b)))})
io = g.n('GeometryNodeInstanceOnPoints', {'Points': pt.outputs[0], 'Instance': ci.outputs[0], 'Pick Instance': True, 'Instance Index': g.attr('kind', 'INT'), 'Rotation': rot.outputs[0], 'Scale': g.vec(siz, siz, siz)})
g.t.links.new(io.outputs[0], g.o.inputs[0]); so.modifiers.new('StoneMotion', 'NODES').node_group = g.t; visible(so, OPEN)

# ---------------------------------------------------------------- character: one Action, retimed by an NLA strip
CH, SW = coll('CHARACTER'), coll('SWORD')
root = bpy.data.objects.new('Root', None); CH.objects.link(root); root.matrix_world = ROOT
with bpy.data.libraries.load(RIG, link=False) as (src, dst): dst.objects = [q for q in src.objects]
for o in dst.objects:
    if o.type in ('LIGHT', 'CAMERA'): bpy.data.objects.remove(o); continue
    (CH if o.name in ('Rig', 'Mannequin') else SW).objects.link(o)
rig, body = bpy.data.objects['Rig'], bpy.data.objects['Mannequin']; rig.parent = root
old = body.data.materials[0]; mat = clay('Mannequin_Clay'); body.data.materials.clear(); body.data.materials.append(mat); bpy.data.materials.remove(old)
CLOSE = np.array([n == 'CU' for n, f in EDIT])
for q in mat.node_tree.nodes:
    if q.bl_idname == 'ShaderNodeMix': q.label = 'cel strength'; key(q, 'nodes["%s"].inputs[0].default_value' % q.name, range(N), np.where(CLOSE, .16, .42), mode='CONSTANT')
import rig_anim as ra
ad = rig.animation_data; act, slot = ad.action, ad.action_slot; ad.action = None; tr = ad.nla_tracks.new(); tr.name = 'Cut'
sr = tr.strips.new('WorldSeverance_Cut', 0, act); sr.action_slot = slot; sr.action_frame_start, sr.action_frame_end = act.frame_range; sr.frame_end = N; sr.extrapolation = 'HOLD'
sr.use_animated_time = True; RT, RF = [q[1] for q in ra.CLOCK], [q[0] for q in ra.CLOCK]
fc = sr.fcurves.find('strip_time'); X = np.interp(T, RT, RF)
while len(fc.keyframe_points): fc.keyframe_points.remove(fc.keyframe_points[0])
fc.keyframe_points.add(N); fc.keyframe_points.foreach_set('co', np.column_stack([np.arange(N), X]).astype(np.float32).ravel())
for q in fc.keyframe_points: q.interpolation = 'LINEAR'
fc.update()

# ---------------------------------------------------------------- cameras, one per shot, switched by markers
CA = coll('CAMERAS'); start = 0
for n, a, b in CUTS:
    C = SHOTS[n]; m = b - a + 1; o = camera((0, 0, 1), (0, 5, 1), C['lens']); o.name = o.data.name = 'CAM_' + n; move_to(CA, [o]); L_, R_ = [], []
    ks = sorted(set(list(range(0, m, 6)) + [m - 1]))
    for i in ks:
        p, q = C['cam']((0 if n == 'IM' else a + i) / max(1, C['n'] - 1)); L_.append(p); R_.append(tuple((Vector(q) - Vector(p)).to_track_quat('-Z', 'Y').to_euler()))
    for j in range(3): key(o, 'location', np.array(ks) + start, np.array(L_)[:, j], j, 'BEZIER'); key(o, 'rotation_euler', np.array(ks) + start, np.array(R_)[:, j], j, 'BEZIER')
    if n == 'CU': o.data.dof.use_dof, o.data.dof.focus_distance, o.data.dof.aperture_fstop = True, 1.02, 4.
    k = s.timeline_markers.new(n, frame=start); k.camera = o; start += m
s.camera = bpy.data.objects['CAM_' + CUTS[0][0]]

# ---------------------------------------------------------------- lights
LI = coll('LIGHTS')
for nm_, d, p, an, cl, on in (('SUN_KEY', (.86, -.05, -.50), 5., 2, (1, .99, .975), ~CLOSE), ('SUN_KEY_CLOSEUP', (.62, -.42, -.62), 2.6, 2, (1, .99, .975), CLOSE), ('SUN_FILL', (-.8, .25, -.35), LOOK['fillp'], 20, LOOK['fill'], None)):
    o = sun(d, p, an, cl); o.name = o.data.name = nm_; move_to(LI, [o])
    if on is not None: visible(o, on)
for i, (q, tg, sz, p) in enumerate((((-1.3, -1.3, 1.3), (0, 0, 0), .7, 4), ((1.6, 1.2, .5), (0, 0, 0), 1.2, 5))):
    o = area(tuple(G_ + np.array(q)), tuple(G_ + np.array(tg)), sz, p, (.86, .93, 1)); o.name = o.data.name = 'ACCENT_%d' % (i + 1); move_to(LI, [o]); visible(o, CLOSE)
fs = np.array([i for i in range(N) if i % 3 == 0 or i == N - 1 or OPEN[i] != OPEN[i - 1] or OPEN[min(i + 1, N - 1)] != OPEN[i] or (i and EDIT[i][0] != EDIT[i - 1][0]) or (i < N - 1 and EDIT[i][0] != EDIT[i + 1][0])])
for y, p in ((5.2, 900), (11, 4200), (26, 26000), (60, 1.5e5)):
    l = bpy.data.lights.new('VOID_%g' % y, 'POINT'); o = bpy.data.objects.new(l.name, l); LI.objects.link(o)
    u = np.clip((SEC - .17) / 1.15, 0, 1); e3, g4 = 1 - (1 - u) ** 3., 1 - (1 - u) ** 3.4; w = float(we.opening(y)) * g4
    key(l, 'energy', fs, (p * .30 * WHITE * np.minimum(1, e3 * 1.4 + .02))[fs]); key(l, 'shadow_soft_size', fs, np.maximum(.05, w * .5)[fs])
    o.location = (float(we.cut_x(y, 0)), y, 0); key(o, 'location', fs, (.5 + w * .55)[fs], 2); visible(o, OPEN)

# ---------------------------------------------------------------- dust cards of the two wide shots
probe = camera((0, -5, 1), (0, 0, 1), 35)
for n, lo, al in (('S4', 14, .34), ('B1', 75, .26)):
    had = set(s.objects); we.dust(5, 34, .15, lo, 330, alpha=al); D = [o for o in s.objects if o not in had]; c = coll('DUST_' + n); move_to(c, D); on = np.array([q == n for q, f in EDIT])
    for o in D: o.name = o.data.name = 'Dust_' + n; visible(o, on)
c = probe.data; bpy.data.objects.remove(probe); bpy.data.cameras.remove(c); s.camera = bpy.data.objects['CAM_' + CUTS[0][0]]

# ---------------------------------------------------------------- sound, notes, packing
ed = s.sequence_editor_create(); so = ed.strips.new_sound('Master', WAV, 1, 0); so.sound.pack(); so.sound.filepath = '//Audio/Master/Master.wav'; s.sync_mode = 'AUDIO_SYNC'
tx = bpy.data.texts.new('README'); tx.write('''WORLD SEVERANCE - DOTMOSS Stylized Cinematics 001

Frames 0-620 at 60 fps follow the edited film. Markers carry the shot names and switch the cameras.
Character: the Action WorldSeverance_Cut (454 frames) plays through the NLA track "Cut" on the object Rig.
  Its strip time is animated, so the edit retimes the motion without touching the keys.
World: FAULT_CLOCK (X = seconds after the hit) drives the node groups FaultOpening, WhiteVoid and StoneMotion.
Not in this file: the black and white ink, the impact frames, the speed lines and the grade. They are drawn in 2D by Source/film_comp.py.
''')
for i in bpy.data.images:
    if i.source == 'FILE':
        i.pack(); i.filepath = i.filepath_raw = '//Textures/' + os.path.basename(i.filepath.replace('\\', '/'))
        for p in i.packed_files: p.filepath = i.filepath
for w in bpy.data.worlds: w.name = 'StudioSky'
bpy.data.objects[kinds[0]].data.materials[0].name = 'StoneRock'
bpy.ops.outliner.orphans_purge(do_recursive=True); bpy.context.preferences.filepaths.save_version = 0; s.frame_set(0)
bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=False, relative_remap=False); print('> saved', os.path.getsize(OUT) // 2 ** 20, 'MiB', len(s.objects), 'objects', len(st), 'stones')
