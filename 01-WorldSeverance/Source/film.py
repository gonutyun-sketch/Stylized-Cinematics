"""Preview film renderer: plays the baked motion in the world and opens the fault from the blade.

blender -b -P film.py -- <rig.blend> <outdir> <scale> <samples> <shot> [first last step]

Shots share one clock: motion time t (ws_anim). The world event is a function of the
time since the hit, so the opening always starts where and when the blade lands.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ws_scene import *
import film_time as ft
import ws_env as we, ws_anim as wa, ws_sword as ws, ws_body as wb
from ws_look import L as LOOK
from bpy_extras.object_utils import world_to_camera_view

A = sys.argv[sys.argv.index('--') + 1:]
BAKE, OUT, SCALE, SAMP, NAME = A[0], A[1], float(A[2]), int(A[3]), A[4]
W, H = int(round(1080 * SCALE / 2)) * 2, int(round(960 * SCALE / 2)) * 2
FPS, HIT = 60, wa.T['hit']
PROC = bool(os.environ.get('WS_PROCESS'))                        # same shots through Blender's viewport engine, rig visible

# ---------------------------------------------------------------- body -> world
PHI = -math.atan(we.YAW); OY = -.25
OX = .35 + we.YAW * (OY - math.sin(PHI) * wa.PLANE_X) + math.cos(PHI) * wa.PLANE_X
ROOT = Matrix.Translation((OX, OY, 0)) @ Matrix.Rotation(math.pi + PHI, 4, 'Z')


def front(s):
    """How far the cut has run along the fault, s seconds after the hit."""
    if s <= 0: return we.Y_START
    u = min(s / .150, 1); return we.Y_START + 560 * u ** 2.6


def gape(y, s):
    """Opening per point: a hairline as the front passes, then the whole plane parts at once."""
    hair = np.clip((front(s) - y) / (2 + .04 * np.maximum(y, 0)), 0, 1) * .035
    u = np.clip((s - .17) / 1.15, 0, 1); e = 1 - (1 - u) ** 3.4
    return hair * (1 - e) + e * 1.0


def lerp(a, b, u):
    u = u * u * (3 - 2 * u); return tuple(np.array(a, float) * (1 - u) + np.array(b, float) * u)


# name: frames, motion time at start, seconds after hit at start (None = follows t), camera(u), lens, passes
SHOTS = {
    'S1': dict(n=142, t0=.43, cam=lambda u: (lerp((-3.75, -1.75, 1.16), (-3.30, -1.45, 1.02), u), lerp((.30, .72, 1.08), (.30, .95, 1.22), u)), lens=34, env=0, data=False),
    'S2': dict(n=ft.N, t0=0, tf=ft.cut_time, cam=lambda u: ((-2.55, -1.30, 1.00), (1.15, 3.85, 2.15)), lens=19, env=1, data=True),
    'IM': dict(n=1, t0=HIT + .05, s0=.42, cam=lambda u: ((-2.55, -1.30, 1.00), (1.15, 3.85, 2.15)), lens=19, env=2, data=True),
    'S3': dict(n=114, t0=HIT + .28, s0=.30, cam=lambda u: (lerp((-4.2, -13, 5.6), (-3.9, -11.6, 5.3), max(0, u * 1.35 - .35)), (8, 70, 16)), lens=24, env=2, data=True),
    'S4': dict(n=132, t0=5.30, s0=3.0, cam=lambda u: (lerp((-2.35, -4.15, 1.50), (-2.15, -3.75, 1.45), u), (2.6, 18, 4.1)), lens=27, env=2, data=True),
}
G_ = (np.array(ROOT) @ wa.sword(1.30))[:3, 3]                      # where the hand meets the guard
SHOTS.update({
    'A1': dict(n=84, t0=0, tf=lambda f: .43 * f / 84, cam=lambda u: (lerp((-2.95, -10.9, 1.22), (-2.75, -9.7, 1.12), u), (3.2, 60, 15.2)), lens=25, env=0, data=False),
    'CU': dict(n=40, t0=0, tf=lambda f: 1.04 + .38 * f / 39, cam=lambda u: (tuple(G_ + lerp((-.80, .64, .34), (-.72, .60, .31), u)), tuple(G_ + np.array((.035, -.05, .045)))), lens=66, env=0, data=True),
    'SD': dict(SHOTS['S1'], data=True),
    'B1': dict(n=72, t0=3.9, s0=2.2, cam=lambda u: (lerp((.55, 10.6, 5.4), (-.6, 13, 10.2), u), lerp((5.6, 55, -5.), (7.6, 62, -1.2), u)), lens=22, env=2, data=False),
})
C = SHOTS[NAME]
if PROC: C = dict(C, data=False)
F0, F1, ST = (int(A[5]), int(A[6]), int(A[7])) if len(A) > 7 else (0, C['n'] - 1, 1)
os.makedirs(OUT, exist_ok=True)

s = reset(W, H, SAMP, look='AgX - Medium High Contrast'); we.sky()
s.render.image_settings.color_depth = '16'; s.render.image_settings.color_mode = 'RGB'; s.render.image_settings.compression = 15
s.eevee.ray_tracing_options.resolution_scale = '2'
cam = camera((0, -5, 1), (0, 0, 1), C['lens'])
CU = NAME == 'CU'                                                # close up the key comes from the side and lower, so the fingers keep their form
sun((.62, -.42, -.62) if CU else (.86, -.05, -.50), 2.6 if CU else 5.0, 2, (1, .99, .975)); sun((-.8, .25, -.35), LOOK['fillp'], 20, LOOK['fill'])
s.eevee.light_threshold = .0005

# ---------------------------------------------------------------- world
env = {}
if C['env'] == 2:
    we.halves(1., we.m_ground(), we.m_wall(1., rock=.30 if NAME == 'B1' else .22), .17 if PROC else 1.0); PROC or we.abyss()
else:
    we.halves(0., we.m_ground(), we.m_wall(0., rock=.22), .17 if PROC else 1.0)
for o in list(s.objects):
    if o.name.endswith(('Top', 'Wall')):
        n = len(o.data.vertices); r = np.empty(n * 3, np.float32)
        o.data.attributes['rest'].data.foreach_get('vector', r); env[o] = r.reshape(-1, 3).astype(np.float64)
E0 = {k: (y.copy(), p.copy()) for k, (y, p) in we.EDGE.items()}
EDGE_REST = {}
for o, r in env.items():
    if o.name.endswith('Top'):
        side = -1 if o.name.startswith('West') else 1; y = E0[side][0]; EDGE_REST[side] = (y, r.reshape(len(y), -1, 3)[:, 0])


def part(P, side, g):
    Q = P.copy(); w = we.opening(P[..., 1], 1.) * g
    Q[..., 0] += side * w * .5; Q[..., 2] += -side * w * we.SLIP * (.62 if side > 0 else .38); return Q


void = None; vm = we.m_void(7.); frag = []
if C['env'] == 2:
    eye = np.array(C['cam'](0)[0])
    for o in we.debris(we.m_wall(0, rock=.16), 210, 1., lift=1., keep=lambda p, z: np.linalg.norm(np.array(p) - eye) > 7 + 6 * z):
        p = np.array(o.location); rr = np.random.default_rng(len(frag) + 5)
        frag.append((o, p, rr.normal(size=3) * .9, np.array(o.rotation_euler), rr.uniform(.75, 1.25), tuple(o.scale)))
    if NAME in ('S4', 'B1') and not PROC:
        we.dust(5, 34, .15, 14 if NAME == 'S4' else 75, 330, alpha=.34 if NAME == 'S4' else .26)
lights = []; GLOW = [q for m in bpy.data.materials if m.name.startswith('StrataWall') for q in m.node_tree.nodes if q.label == 'energy']
if C['env'] == 2:
    for y, p in ((5.2, 900), (11, 4200), (26, 26000), (60, 1.5e5)):
        l = bpy.data.lights.new('Void', 'POINT'); o = bpy.data.objects.new('Void', l); bpy.context.collection.objects.link(o); lights.append((o, y, p))


def world(sec):
    """Deform the two halves, the white gap, the stones and the light for this moment."""
    global void
    if C['env'] == 0: return
    for o, r in env.items():
        side = -1 if o.name.startswith('West') else 1
        Q = part(r, side, gape(r[:, 1], sec)); o.data.vertices.foreach_set('co', Q.astype(np.float32).ravel()); o.data.update()
    for side, (y, p) in EDGE_REST.items():
        we.EDGE[side] = (y, part(p, side, gape(p[:, 1], sec)))
    if C['env'] != 2: return
    white = float(np.clip(1 - (sec - 1.45) / .75, 0, 1))
    for q in GLOW: q.inputs[1].default_value = white
    if void: me = void.data; bpy.data.objects.remove(void); bpy.data.meshes.remove(me); void = None
    if white > 0 and not PROC: void = we.void_strip(vm, 1.2 + (1 - white) ** 2 * 46)
    u = np.clip((sec - .17) / 1.15, 0, 1); e = 1 - (1 - u) ** 3.0; late = max(0, sec - .9)
    for o, p, spin, rot, k, sc in frag:
        base = np.array([float(we.cut_x(p[1], 0)), p[1], -.6]); g = float(we.opening(p[1]))
        q = base * (1 - e) + p * e; q[0] = p[0] * e + (base[0] + (p[0] - base[0]) * .2) * (1 - e)
        q[2] += g * .10 * k * (1 - math.exp(-late * 1.1)) - .5 * (.5 + .9 * math.sqrt(p[1] / 60)) * max(0, sec - 1.5 * k) ** 2
        o.location = q; o.rotation_euler = rot + spin * (.35 * e + .22 * sec); o.scale = [c * min(1, .15 + e) for c in sc]
        o.hide_render = bool(e < .01 or q[2] < -60)
    for o, y, p in lights:
        g = float(we.opening(y)) * float(gape(np.array(y), sec)); o.data.energy = p * .30 * white * min(1, e * 1.4 + .02); o.data.shadow_soft_size = max(.05, g * .5)
        o.location = (float(we.cut_x(y, 0)), y, .5 + g * .55)


# ---------------------------------------------------------------- figure
root = bpy.data.objects.new('Root', None); bpy.context.collection.objects.link(root); root.matrix_world = ROOT
import rig_anim as ra                                            # the rigged character: same clock, keyed curves
with bpy.data.libraries.load(os.path.abspath(BAKE), link=False) as (src, dst): dst.objects = list(src.objects)
for o in dst.objects:
    if o.type in ('LIGHT', 'CAMERA'): bpy.data.objects.remove(o)
    else: bpy.context.collection.objects.link(o)
rig_ob, body, sw, sc = (bpy.data.objects[n] for n in ('Rig', 'Mannequin', 'Sword', 'SwordSheath')); rig_ob.parent = root
mat = (clay(cel=.16) if NAME == 'CU' else clay()); RT, RF = [q[1] for q in ra.CLOCK], [q[0] for q in ra.CLOCK]; dressed = False


def figure(t, f=0):
    global dressed
    if not dressed: body.data.materials.clear(); body.data.materials.append(mat); dressed = True
    x = float(np.interp(t, RT, RF)); s.frame_set(int(x), subframe=x - int(x)); e = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    P = np.empty(len(e.data.vertices) * 3, np.float32); e.data.vertices.foreach_get('co', P); iR = np.linalg.inv(np.array(ROOT)); M = iR @ np.array(e.matrix_world)
    return dict(P=P.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3], K=iR @ np.array(sw.matrix_world), S=iR @ np.array(sc.matrix_world))


def px(p):
    v = world_to_camera_view(s, cam, Vector([float(q) for q in p])); return [v.x * W, (1 - v.y) * H, v.z]


def blade_world(t):
    """Edge line of the sword at any sub-frame time, from the same solver that moves the hands."""
    p, K, S = wa.pose(t); M = np.array(ROOT) @ K
    return [(M @ np.array([0, ws.spine_y(q) - .012, q, 1]))[:3] for q in np.linspace(.12, ws.L_BLADE, 6)]


def points(t, sec, d):
    o = dict(t=t, sec=sec)
    if C['env']:
        y, L = we.EDGE[-1]; _, R = we.EDGE[1]
        k = np.where((y > we.Y_START) & (y < 420))[0][::4]
        o['left'], o['right'] = [px(L[i]) for i in k], [px(R[i]) for i in k]
        o['worldz'] = [float(L[i][2]) for i in k]; o['worldy'] = [float(y[i]) for i in k]
        o['plane'] = [px((float(we.cut_x(258, q)), 258, q)) for q in np.linspace(0, 420, 60)]
        # arc of the flying cut: stands in the fault plane at the running front
        tip = blade_world(HIT)[-1]; yf = front(sec) - (we.Y_START - tip[1]) * math.exp(-max(sec, 0) / .03)
        low = tip[2] * max(0, 1 - sec / .035) if sec > 0 else 0               # leaves from the tip, then bites into the ground
        hgt = 1.6 + .62 * max(yf - we.Y_START, 0) ** .93 if sec > 0 else 0
        o['front'] = front(sec); o['tip'] = px(tip); o['tipw'] = [float(q) for q in tip]
        if sec > 0:
            arc = []
            for q in np.linspace(0, 1, 15):
                yy = yf - hgt * .16 * (2 * q - 1) ** 2 * (1 if q > .5 else .25); zz = low + hgt * q ** 1.05
                P = (float(we.cut_x(yy, zz)), yy, zz); arc.append(px(P) if yy > -1 else px((P[0], -1, zz)))
            o['arc'] = arc
    # swept edge over the last 70 ms
    if wa.T['cut'] < t < HIT + .30:
        o['trail'] = [[px(q) for q in blade_world(x)] for x in np.linspace(max(wa.T['cut'], t - .11), min(t, wa.T['stop']), 26)]
    M = np.array(ROOT) @ d['K']; o['K'] = [px((M @ np.array([0, ws.spine_y(q), q, 1]))[:3]) for q in np.linspace(-.25, .8, 12)]
    Z = np.array(ROOT) @ d['S']; o['S'] = [px((Z @ np.array([0, ws.spine_y(q), q, 1]))[:3]) for q in (0., .2, .4, .8)]
    P = d['P']; o['body'] = [px((np.array(ROOT) @ np.append(q, 1))[:3]) for q in (P.min(0), P.max(0), P.mean(0))]
    return o


def ident(o):
    n = o.name
    if n.startswith('Mannequin'): return 'body'
    if n.startswith('Fragment'): return 'rock'
    if n == 'Void' or n.startswith('Void'): return 'void'
    if 'Wall' in n or n == 'Abyss': return 'wall'
    if 'Top' in n and n.startswith(('West', 'East')): return 'top'
    return 'sheath' if o.parent == sc else 'sword'


if NAME == 'CU':                                                  # studio accents for the close shot
    for q, tg, sz, p in (((-1.3, -1.3, 1.3), (0, 0, 0), .7, 4), ((1.6, 1.2, .5), (0, 0, 0), 1.2, 5)):
        l = area(tuple(G_ + np.array(q)), tuple(G_ + np.array(tg)), sz, p, (.86, .93, 1))
    cam.data.dof.use_dof, cam.data.dof.focus_distance, cam.data.dof.aperture_fstop = True, 1.02, 4.

# ---------------------------------------------------------------- viewport version
JO = [('pelvis', 'abdomen'), ('abdomen', 'chest'), ('chest', 'neck'), ('neck', 'head')] + [q for n in 'RL' for q in
     (('chest', 'up' + n), ('up' + n, 'fo' + n), ('fo' + n, 'ha' + n), ('pelvis', 'th' + n), ('th' + n, 'sh' + n), ('sh' + n, 'ft' + n))]
rig = None


def bones(t):
    """The joints the solver really uses, drawn as octahedra in front of the skin."""
    global rig
    p, K, S = wa.pose(t); B = wb.solve(p); V_, F_ = [], []
    J = [(B[a].o, B[b].o) for a, b in JO] + [(B['head'].o, B['head'].to((0, 0, .17)))]
    J += [(B['ha' + n].o, B['ha' + n].to((0, 0, -.09))) for n in 'RL'] + [(B['ft' + n].o, p['toe' + n]) for n in 'RL' if 'toe' + n in p]
    for a, b in J:
        a, b = np.array(a, float), np.array(b, float); d = b - a; L = np.linalg.norm(d)
        if L < .02: continue
        d /= L; x = np.cross(d, (0, 1, 0) if abs(d[1]) < .9 else (1, 0, 0)); x /= np.linalg.norm(x); y = np.cross(d, x); w = min(.10 * L, .022); m = a + d * L * .16; k = len(V_)
        V_ += [a, m + x * w, m + y * w, m - x * w, m - y * w, b]
        F_ += [(k, k + 1 + (i + 1) % 4, k + 1 + i) for i in range(4)] + [(k + 5, k + 1 + i, k + 1 + (i + 1) % 4) for i in range(4)]
    if rig: me = rig.data; bpy.data.objects.remove(rig); bpy.data.meshes.remove(me)
    rig = mesh('Rig', V_, F_, M_RIG, smooth=False); rig.parent = root; rig.show_in_front = True


if PROC:
    def solid(n, c): m = bpy.data.materials.new(n); m.diffuse_color = (*c, 1); return m
    M_SOL, M_WIRE, M_BODY, M_RIG = solid('solid', (.50,) * 3), solid('wire', (.035, .035, .038)), solid('body', (.36, .37, .39)), solid('rig', (.93, .93, .95))
    mat = M_BODY; M_SW = solid('sword', (.16, .165, .18))
    for o in [q for q in s.objects if q.type in ('MESH', 'CURVE')]:
        for i in range(len(o.data.materials)): o.data.materials[i] = M_SW if ident(o) in ('sword', 'sheath') else M_SOL
    for o in env:                                                # constant line weight on screen: thickness grows with distance
        co = env[o]; d = np.linalg.norm(co - np.array(C['cam'](0)[0]), axis=1); g = o.vertex_groups.new(name='d'); b = np.round(np.clip(d / 420, .01, 1) * 60).astype(int)
        for v in np.unique(b): g.add(np.nonzero(b == v)[0].tolist(), float(max(v, 1) / 60), 'REPLACE')
        w = o.copy(); w.name = 'Wire'; bpy.context.collection.objects.link(w)
        w.material_slots[0].link = 'OBJECT'; w.material_slots[0].material = M_WIRE
        m = w.modifiers.new('w', 'WIREFRAME'); m.thickness = .30; m.offset = 0; m.use_relative_offset = False; m.vertex_group = 'd'; m.thickness_vertex_group = .004
    for c, a, b in (((.50, .13, .16), (-400, 0, .02), (400, 0, .02)), ((.30, .46, .12), (0, -60, .02), (0, 90, .02))):
        if C['env'] == 2 and a[1] < 0: b = (0, 2, .02)
        cu = bpy.data.curves.new('axis', 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = .010; sp = cu.splines.new('POLY'); sp.points.add(1)
        sp.points[0].co = (*a, 1); sp.points[1].co = (*b, 1); ob = bpy.data.objects.new('axis', cu); bpy.context.collection.objects.link(ob); cu.materials.append(solid('axis', c))
    if NAME in ('S2', 'IM'):                                     # the path the tip really takes
        P_ = [blade_world(x)[-1] for x in np.linspace(3.03, wa.T['stop'], 60)]; cu = bpy.data.curves.new('path', 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = .0035
        sp = cu.splines.new('POLY'); sp.points.add(59)
        for q, v in zip(sp.points, P_): q.co = (*v, 1)
        ob = bpy.data.objects.new('path', cu); bpy.context.collection.objects.link(ob); cu.materials.append(M_RIG)
    s.render.engine = 'BLENDER_WORKBENCH'; h = s.display.shading
    h.light, h.color_type, h.show_cavity, h.show_shadows = 'STUDIO', 'MATERIAL', True, False
    h.background_type = 'VIEWPORT'; h.background_color = (.050,) * 3; s.display.render_aa = '8'
    s.view_settings.view_transform = 'Standard'; s.view_settings.look = 'None'; s.world.color = (.047,) * 3
    cam.data.dof.use_dof = False; s.render.image_settings.color_depth = '8'
    for n_ in s.world.node_tree.nodes:
        if n_.bl_idname == 'ShaderNodeBackground':
            for k_ in list(n_.inputs[0].links): s.world.node_tree.links.remove(k_)
            n_.inputs[0].default_value = (.047, .047, .047, 1)

# ---------------------------------------------------------------- data passes
def flat(name, f):
    n = Nodes(name); return n.surface(f(n))


def litb(n):
    at = n.n('Attribute', attribute_name='rest').outputs[1]
    sv = n.n('VectorMath', {0: at, 1: (.11, .11, .020)}, operation='MULTIPLY')
    b = n.n('Bump', {'Strength': .8, 'Distance': 1.6, 'Height': n.n('TexNoise', {'Vector': sv, 'Scale': 2.2, 'Detail': 6.}).outputs[0]})
    return n.n('BsdfDiffuse', {0: (1, 1, 1, 1), 2: b})


if C['data']:
    D = dict(white=flat('lit', lambda n: n.n('BsdfDiffuse', {0: (1, 1, 1, 1)})), bump=flat('litb', litb), black=flat('black', lambda n: n.n('Emission', {0: (0, 0, 0, 1)})),
             depth=flat('depth', lambda n: n.n('Emission', {0: n.math('DIVIDE', n.math('LOGARITHM', n.math('ADD', n.n('CameraData').outputs[2], 1.), 10.), 3.)})))
    IDC = {k: flat('id_' + k, lambda n, c=c: n.n('Emission', {0: (*c, 1)})) for k, c in
           dict(body=(1, 0, 0), sword=(0, 1, 0), sheath=(0, .5, 0), void=(0, 0, 1), rock=(.5, 0, 0), wall=(0, 0, .5), top=(0, 0, .25)).items()}


def passes(path):
    obs = [o for o in s.objects if o.type in ('MESH', 'CURVE')]; keep = {}
    vs, e = s.view_settings, s.eevee; old = (vs.view_transform, vs.look, e.use_raytracing, e.use_fast_gi, e.taa_render_samples)
    vs.look = 'None'; vs.view_transform = 'Raw'; e.use_raytracing = e.use_fast_gi = False; e.taa_render_samples = 12
    L = [(o, o.hide_render, o.data.energy) for o in s.objects if o.type == 'LIGHT']
    for o, h, p in L: o.hide_render = o.data.type != 'SUN' or p < 2
    bg = [q for q in s.world.node_tree.nodes if q.bl_idname == 'ShaderNodeBackground'][0]; bs = bg.inputs[1].default_value; bg.inputs[1].default_value = 0
    for o in obs:
        if o.name.startswith('Dust'): o.hide_render = True
        if o.data not in keep: keep[o.data] = ([m for m in o.data.materials], np.array([p.material_index for p in o.data.polygons], np.int32) if o.type == 'MESH' and len(o.data.materials) > 1 else None)

    def put(f):
        for o in obs:
            m = f(o)
            for i in range(max(1, len(o.data.materials))):
                if len(o.data.materials) <= i: o.data.materials.append(m)
                else: o.data.materials[i] = m
    put(lambda o: D['black'] if ident(o) == 'void' or o.name == 'Abyss' else D['bump'] if ident(o) in ('top', 'wall') else D['white'])
    for o, h, p in L:
        if not o.hide_render: o.data.energy = 3.14
    render(path + '_lit.png'); put(lambda o: D['depth']); render(path + '_depth.png'); put(lambda o: IDC[ident(o)]); render(path + '_id.png')
    for d, (ms, ix) in keep.items():
        for i, m in enumerate(ms): d.materials[i] = m
    for o in obs:
        if o.name.startswith('Dust'): o.hide_render = False
    for o, h, p in L: o.hide_render, o.data.energy = h, p
    bg.inputs[1].default_value = bs; vs.view_transform, vs.look, e.use_raytracing, e.use_fast_gi, e.taa_render_samples = old


t00 = time.time()
for f in range(F0, F1 + 1, ST):
    path = os.path.join(OUT, '%s_%04d' % (NAME, f))
    if os.path.exists(path + '.json'): continue
    t = C['tf'](f) if 'tf' in C else C['t0'] + f / FPS; sec = C['s0'] + f / FPS if 's0' in C else t - HIT
    c, a = C['cam'](f / max(1, C['n'] - 1)); cam.location = c
    cam.rotation_euler = (Vector(a) - Vector(c)).to_track_quat('-Z', 'Y').to_euler()
    if PROC: bones(t)
    q0 = time.time(); world(sec); q1 = time.time(); d = figure(t, f); bpy.context.view_layer.update(); q2 = time.time()
    render(path + '.png'); q3 = time.time()
    if C['data']: passes(path)
    print('T', *['%.1f' % q for q in (q1 - q0, q2 - q1, q3 - q2, time.time() - q3)])
    json.dump(points(t, sec, d), open(path + '.json', 'w'))
    print('FR', NAME, f, round(time.time() - t00, 1), flush=True)
print('SHOTDONE', NAME)
