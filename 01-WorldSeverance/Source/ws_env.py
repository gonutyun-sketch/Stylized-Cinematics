"""Environment: one continuous ground + mountain sheet, severed by one plane.

The cut plane passes x = LEAN * z + x0(y).  Everything on either side - grid,
strata, cliffs - is the same mesh on both sides of the same plane, so ground and
mountain can only ever part together.
"""
import bpy, math, os
import numpy as np
from ws_scene import Nodes, mesh
from ws_look import L as LOOK

HERE = os.path.dirname(os.path.abspath(__file__))
LEAN = math.tan(math.radians(9.0))     # tilt of the cut plane
YAW = math.tan(math.radians(3.2))      # heading: from the feet to the summit
Y_START = 2.2


def cut_x(y, z):
    return .35 + YAW * np.asarray(y) + LEAN * np.asarray(z)


class Height:
    def __init__(self):
        d = np.load(os.path.join(HERE, 'Textures', 'terrain.npz'))
        self.h, self.e, self.cav = d['h'], d['ext'], d['cav']

    def __call__(self, x, y, src=None):
        n, m = self.h.shape
        u = (x - self.e[0]) / (self.e[1] - self.e[0]) * (m - 1)
        v = (y - self.e[2]) / (self.e[3] - self.e[2]) * (n - 1)
        ok = (u > 0) & (u < m - 1.01) & (v > 0) & (v < n - 1.01)
        u, v = np.clip(u, 0, m - 1.01), np.clip(v, 0, n - 1.01)
        i, j = v.astype(int), u.astype(int)
        a, b = v - i, u - j
        a, b = a * a * (3 - 2 * a), b * b * (3 - 2 * b)
        H = self.h if src is None else src
        r = (H[i, j] * (1 - a) + H[i + 1, j] * a) * (1 - b) + (H[i, j + 1] * (1 - a) + H[i + 1, j + 1] * a) * b
        return np.where(ok, r, 0)


def hash_noise(p, f, seed=0):
    """Value noise on an (n, d) array, d = 2 or 3."""
    p = np.asarray(p) * f
    i = np.floor(p).astype(np.int64); w = p - i
    w = w * w * (3 - 2 * w)
    out = 0
    for c in np.ndindex(*(2,) * p.shape[-1]):
        k = seed * 83492791
        g = 1.
        for a, o in enumerate(c):
            k = k ^ ((i[..., a] + o) * (73856093, 19349663, 50331653)[a])
            g = g * (w[..., a] if o else 1 - w[..., a])
        k = (k ^ (k >> 13)) * 1274126177 & 0x7fffffff
        out = out + g * ((k ^ (k >> 16)) & 0xffff) / 65535.
    return out


def fbm(p, f, oct=4, seed=0):
    return sum(.5 ** o * (hash_noise(p, f * 2 ** o, seed + o) - .5) for o in range(oct))


def jag(y, z):
    """Irregular fracture outline, identical for both halves so they re-close."""
    p = np.stack([np.asarray(y, float), np.asarray(z, float)], -1)
    sc = np.clip((np.asarray(y) - Y_START) / 60, .05, 1)
    return (fbm(p, .55, 4, 3) * 1.3 + fbm(p, .09, 3, 9) * 3.2 * sc) * np.clip(sc * 2.2, .12, 1)


def opening(y, amount=1.):
    """Gap width along the fault; zero at the strike point."""
    d = np.maximum(np.asarray(y, float) - Y_START, 0)
    return amount * 27 * (1 - np.exp(-d / 95.))


SLIP = .50


def move(P, side, y, amount):
    """Rigid-looking parting: slide apart and shear vertically along the plane."""
    g = opening(y, amount)
    Q = P.copy()
    Q[..., 0] += side * g * .5
    Q[..., 2] += -side * g * SLIP * (.62 if side > 0 else .38)
    return Q


EDGE = {}


def halves(amount, mat_top, mat_wall, hi=1.0, depth=70):
    H = Height()
    nx, ny = int(430 * hi), int(1050 * hi)
    t = np.linspace(0, 1, nx)
    ax = 1.2 * t + 418 * t ** 3.0                             # dense at the fault
    s = np.linspace(0, 1, ny)
    near = -60 + 62 * np.linspace(0, 1, 60) ** .6
    y = np.concatenate([near[:-1], 2 + 118 * s[:ny // 3] / s[ny // 3] * (.35 + .65 * s[:ny // 3] / s[ny // 3]),
                        np.linspace(120, 560, ny - ny // 3)])
    out = []
    for side in (-1, 1):
        X, Y = np.meshgrid(side * ax, y)
        # shear so the sheet border follows the tilted plane: two fixed-point steps
        Z = np.zeros_like(X)
        for _ in range(7):
            Z = .5 * Z + .5 * H(X + cut_x(Y, Z), Y)
        xw = X + cut_x(Y, Z)
        p2 = np.stack([xw, Y], -1)
        rough = fbm(np.concatenate([p2, Z[..., None]], -1), .33, 4, 21)
        Z = Z + rough * np.clip(Z / 14, 0, 1) * 2.6
        edge = np.exp(-np.abs(X) / (.5 + .03 * np.maximum(Y, 0)))
        xw = xw + jag(Y, Z) * edge
        # fracture lip sinks a little
        lip = np.exp(-np.abs(X) / .22) * np.clip((Y - Y_START) / 6, 0, 1) * amount
        Z = Z - lip * (.05 + .22 * hash_noise(p2, 1.9, 5))
        P = np.stack([xw, Y, Z], -1)
        rest = P.copy()
        P = move(P, side, Y, amount)
        n, m = X.shape
        idx = np.arange(n * m).reshape(n, m)
        F = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
        if side < 0:
            F = F[:, ::-1]
        ob = mesh(('West' if side < 0 else 'East') + 'Top', P.reshape(-1, 3), F, mat_top)
        a = ob.data.attributes.new('rest', 'FLOAT_VECTOR', 'POINT')
        a.data.foreach_set('vector', rest.reshape(-1, 3).astype(np.float32).ravel())
        a = ob.data.attributes.new('cav', 'FLOAT', 'POINT')
        a.data.foreach_set('value', H(rest[..., 0], Y, H.cav).astype(np.float32).ravel())
        EDGE[side] = (y, P[:, 0])
        out.append(ob)
        # wall ------------------------------------------------------------
        k = y > Y_START - .4
        yw, top = y[k], rest[k, 0]
        nd = int(230 * hi)
        q = np.linspace(0, 1, nd)
        d = (q * .25 + .75 * q ** 2.2) * 1.0
        Yw = np.repeat(yw[:, None], nd, 1)
        Zt = top[:, 2][:, None]
        Zw = Zt - d[None] * (Zt + depth)
        # ledges: strata of varied thickness pushed in and out
        pw = np.stack([Yw, Zw], -1)
        zz = Zw + fbm(pw, .05, 3, 31) * 5 + .04 * Yw
        lay = 0
        for th, am, sd in ((5.2, 1.0, 1), (1.7, .45, 2), (.52, .16, 3)):
            b = np.floor(zz / th + fbm(pw, .22 / th, 2, sd) * .5)
            lay = lay + am * (hash_noise(np.stack([b * 7.31, Yw / th * .33], -1), 1., 40 + sd) - .5)
        chip = fbm(pw, .8, 4, 61) * .55
        grow = np.clip(d * (Zt + depth) / 1.6, 0, 1) * np.clip((Yw - Y_START) / 22, .06, 1)
        Xw = cut_x(Yw, Zw) + jag(Yw, Zw) + side * np.abs(lay + chip) * grow * 1.15
        Xw[:, 0] = top[:, 0]
        Pw = np.stack([Xw, Yw, Zw], -1)
        rw = Pw.copy()
        dp = (Zt - Zw)
        Pw = move(Pw, side, Yw, amount)
        n, m = Yw.shape
        idx = np.arange(n * m).reshape(n, m)
        F = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
        if side > 0:
            F = F[:, ::-1]
        ob = mesh(('West' if side < 0 else 'East') + 'Wall', Pw.reshape(-1, 3), F, mat_wall, smooth=False)
        a = ob.data.attributes.new('rest', 'FLOAT_VECTOR', 'POINT')
        a.data.foreach_set('vector', rw.reshape(-1, 3).astype(np.float32).ravel())
        a = ob.data.attributes.new('below', 'FLOAT', 'POINT')
        a.data.foreach_set('value', dp.astype(np.float32).ravel())
        out.append(ob)
    return out


def abyss():
    """Closes the fault from below so it reads as depth, not as a see-through slot."""
    n = Nodes('Abyss')
    m = n.surface(n.n('Emission', {0: (.0012, .0012, .0014, 1), 1: 1.}))
    return mesh('Abyss', [(-900, 0, -67), (900, 0, -67), (900, 4000, -67), (-900, 4000, -67)], [(0, 1, 2, 3)], m)


def void_strip(mat, recess=1.2, y0=None):
    """The slice of world that went missing, left as bare white paper.

    Spans lip to lip and follows the terrain, sunk by `recess` metres."""
    y, A = EDGE[-1]; _, B = EDGE[1]
    k = y > (y0 or Y_START)
    y, A, B = y[k], A[k], B[k]
    q = np.linspace(0, 1, 9)[None, :, None]
    low = np.minimum(A[:, 2], B[:, 2])
    w = B[:, 0] - A[:, 0]
    P = A[:, None] * (1 - q) + B[:, None] * q
    P[..., 2] = np.minimum(P[..., 2], low[:, None]) - np.minimum(recess, .10 + .5 * w)[:, None]
    n, m = P.shape[:2]
    idx = np.arange(n * m).reshape(n, m)
    F = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    return mesh('Void', P.reshape(-1, 3), F, mat)


# ------------------------------------------------------------------- materials
FOG = dict(near=90., far=900., col=LOOK['fog'], top=230.)


def fogged(n, colour, fog=1.0):
    """Aerial perspective evaluated per pixel: distance in, height out."""
    cam = n.n('CameraData')
    d = n.math('DIVIDE', n.math('MAXIMUM', n.math('SUBTRACT', cam.outputs[2], FOG['near']), 0.), FOG['far'])
    pos = n.n('SeparateXYZ', {0: n.n('NewGeometry').outputs[0]}).outputs[2]
    low = n.math('SUBTRACT', 1., n.math('DIVIDE', pos, FOG['top']), clamp=True)
    dens = n.math('MULTIPLY', d, n.math('MULTIPLY_ADD', n.math('POWER', low, 2.6), 3.4, .55))
    dens = n.math('MULTIPLY', dens, n.math('EXPONENT', n.math('DIVIDE', n.math('MINIMUM', pos, 0.), 9.)))   # no haze inside the fault
    f = n.math('MULTIPLY', n.math('SUBTRACT', 1., n.math('EXPONENT', n.math('MULTIPLY', dens, -1.))), fog)
    em = n.n('Emission', {0: (*FOG['col'], 1), 1: 1.})
    return n.n('MixShader', {0: f, 1: colour, 2: em})


def m_ground(energy=0., fog=1.0, base=.052, rock=.17, process=False):
    n = Nodes('GridGround')
    at = n.n('Attribute', attribute_name='rest').outputs[1]
    sp = n.n('SeparateXYZ', {0: at})
    x, y, z = sp.outputs[0], sp.outputs[1], sp.outputs[2]
    cam = n.n('CameraData').outputs[2]

    def lines(step, w0, k, lo, hi):
        w = n.math('MAXIMUM', n.math('MULTIPLY', cam, k), w0)
        fs = []
        for c in (x, y):
            f = n.math('ABSOLUTE', n.math('SUBTRACT', n.math('FRACT', n.math('ADD', n.math('DIVIDE', c, step), .5)), .5))
            f = n.math('MULTIPLY', f, step)
            fs.append(n.math('SUBTRACT', 1., n.math('SMOOTH_MIN', n.math('DIVIDE', f, w), 1., .25), clamp=True))
        fade = n.n('MapRange', {0: cam, 1: lo, 2: hi, 3: 1., 4: 0.}).outputs[0]
        return n.math('MULTIPLY', n.math('MAXIMUM', *fs), fade)
    g = n.math('MAXIMUM', n.math('MULTIPLY', lines(1., .011, .00085, 12., 62.), .42), lines(10., .016, .00125, 90., 330.))
    flat = n.n('MapRange', {0: z, 1: 1., 2: 46., 3: 1., 4: 0.}).outputs[0]
    g = n.math('MULTIPLY', g, flat)
    # ink-wash rock: steepness decides the tone, strata and vertical streaks break it
    nrm = n.n('SeparateXYZ', {0: n.n('NewGeometry').outputs[1]}).outputs[2]
    sv = n.n('VectorMath', {0: at, 1: (.11, .11, .020)}, operation='MULTIPLY')
    streak = n.n('TexNoise', {'Vector': sv, 'Scale': 1.6, 'Detail': 7., 'Roughness': .62}).outputs[0]
    warp = n.n('TexNoise', {'Vector': at, 'Scale': .018, 'Detail': 4.}).outputs[0]
    st = n.math('MULTIPLY_ADD', warp, 26., n.math('MULTIPLY_ADD', x, .10, z))
    wave = n.n('TexNoise', {'W': n.math('MULTIPLY', st, .13), 'Detail': 4., 'Roughness': .6}, noise_dimensions='1D').outputs[0]
    steep = n.n('MapRange', {0: n.math('MULTIPLY_ADD', n.math('SUBTRACT', streak, .5), .55, nrm), 1: .46, 2: .74, 3: 0., 4: 1.},
                interpolation_type='SMOOTHSTEP').outputs[0]
    cliff = n.ramp(n.math('MULTIPLY_ADD', n.math('SUBTRACT', wave, .5), .9, streak), [(.34, rock * .12), (.50, rock * .42), (.68, rock * .95)])
    stone = n.mixc(steep, cliff, (rock * 2.3, rock * 2.33, rock * 2.42, 1))
    cav = n.n('Attribute', attribute_name='cav').outputs[2]
    stone = n.mixc(1., stone, n.ramp(n.math('MULTIPLY_ADD', cav, .5, .5), [(.10, .10), (.42, .62), (.56, 1.), (.85, 1.9)]), 'MULTIPLY')
    stone = n.mixc(1., stone, (*LOOK['stone'], 1), 'MULTIPLY')
    hgt = n.n('MapRange', {0: z, 1: .25, 2: 9., 3: 0., 4: 1.}, interpolation_type='SMOOTHSTEP').outputs[0]
    col = n.mixc(hgt, (*(base * q for q in LOOK['floor']), 1), stone)
    col = n.mixc(n.math('MULTIPLY', g, .85), col, (.235, .238, .245, 1))
    if process:
        for c, rgb in ((x, (.25, .035, .04, 1)), (y, (.06, .16, .025, 1))):
            pass
    bh = n.math('ADD', n.math('MULTIPLY', streak, n.math('MULTIPLY', hgt, 2.2)), n.math('MULTIPLY', wave, n.math('MULTIPLY', hgt, 1.1)))
    bp = n.n('Bump', {'Strength': .75, 'Distance': 1.0, 'Height': bh})
    bs = n.n('BsdfPrincipled', {'Base Color': col, 'Roughness': n.math('MULTIPLY_ADD', hgt, .35, .52), 'Specular IOR Level': .32, 'Normal': bp})
    return n.surface(fogged(n, bs, fog))


def m_wall(energy=0., fog=1.0, rock=.13):
    n = Nodes('StrataWall')
    at = n.n('Attribute', attribute_name='rest').outputs[1]
    sp = n.n('SeparateXYZ', {0: at})
    d = n.n('Attribute', attribute_name='below').outputs[2]
    warp = n.n('TexNoise', {'Vector': at, 'Scale': .05, 'Detail': 4.}).outputs[0]
    st = n.math('MULTIPLY_ADD', warp, 9., n.math('MULTIPLY_ADD', sp.outputs[1], .04, sp.outputs[2]))
    a = n.n('TexNoise', {'W': n.math('MULTIPLY', st, .55), 'Detail': 6., 'Roughness': .75}, noise_dimensions='1D').outputs[0]
    grit = n.n('TexNoise', {'Vector': at, 'Scale': 1.1, 'Detail': 8., 'Roughness': .65}).outputs[0]
    tone = n.ramp(n.math('MULTIPLY_ADD', n.math('SUBTRACT', grit, .5), .5, a), [(.30, rock * .10), (.47, rock * .55), (.56, rock * 1.3), (.72, rock * 2.0)])
    bp = n.n('Bump', {'Strength': .8, 'Distance': .25, 'Height': n.math('ADD', grit, a)})
    bs = n.n('BsdfPrincipled', {'Base Color': tone, 'Roughness': .82, 'Normal': bp})
    deep = n.math('EXPONENT', n.math('DIVIDE', d, -26.))                   # light dies with depth
    n.put(bs.inputs['Base Color'], n.mixc(1., tone, n.n('CombineColor', {i: n.math('MULTIPLY', deep, q) for i, q in enumerate(LOOK['stone'])}), 'MULTIPLY'))
    sh = bs
    if energy:
        near = n.math('EXPONENT', n.math('MULTIPLY', d, -.55))
        crack = n.math('GREATER_THAN', n.math('MULTIPLY_ADD', grit, .5, near), .86)
        e = n.math('MULTIPLY', crack, energy); e.node.label = 'energy'
        sh = n.n('AddShader', {0: bs, 1: n.n('Emission', {0: (1, 1, 1, 1), 1: e})})
    return n.surface(fogged(n, sh, fog))


def m_void(strength):
    n = Nodes('WhiteVoid')
    return n.surface(n.n('Emission', {0: (1, 1, 1, 1), 1: strength}))


def sky(lo=LOOK['lo'], hi=LOOK['hi'], strength=1.):
    """Grey studio backdrop: pale at the horizon, closing in overhead."""
    w = bpy.context.scene.world
    t = w.node_tree
    bg = [q for q in t.nodes if q.bl_idname == 'ShaderNodeBackground'][0]
    g = t.nodes.new('ShaderNodeTexCoord'); s = t.nodes.new('ShaderNodeSeparateXYZ'); r = t.nodes.new('ShaderNodeValToRGB')
    t.links.new(g.outputs['Generated'], s.inputs[0]); t.links.new(s.outputs[2], r.inputs[0]); t.links.new(r.outputs[0], bg.inputs[0])
    e = r.color_ramp.elements
    e[0].position, e[0].color = .0, (*lo, 1)
    e[1].position, e[1].color = .62, (*hi, 1)
    r.color_ramp.interpolation = 'EASE'
    bg.inputs[1].default_value = strength


# ------------------------------------------------------------------- fragments
def rock_mesh(seed, mat, wall=None):
    """A distinct chiselled stone: hull of a warped cloud, sliced, then chipped."""
    import bmesh
    from mathutils import Vector, noise
    r = np.random.default_rng(seed)
    form = r.choice(3, p=[.45, .35, .20])
    sc = [(1, .72, .55), (1, .55, .24), (1, .34, .30)][form] * r.uniform(.85, 1.2, 3)
    pts = r.normal(size=(r.integers(16, 30), 3)); pts /= np.linalg.norm(pts, axis=1)[:, None]
    pts = pts * r.uniform(.72, 1, (len(pts), 1)) * sc
    bm = bmesh.new()
    for p in pts:
        bm.verts.new(p)
    bmesh.ops.convex_hull(bm, input=bm.verts)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    for _ in range(r.integers(1, 4)):                           # flat fracture planes
        no = Vector(r.normal(size=3)).normalized()
        g = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=no * r.uniform(.22, .5) * min(sc) * 1.5,
                                   plane_no=no, clear_outer=True)
        bmesh.ops.holes_fill(bm, edges=[e for e in g['geom_cut'] if isinstance(e, bmesh.types.BMEdge)])
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=5, use_grid_fill=True)
    bm.normal_update()
    off = Vector(r.uniform(-50, 50, 3))
    lay = Vector(r.normal(size=3)).normalized()
    for v in bm.verts:                                          # bedding steps + chips
        s = v.co.dot(lay) * 6.5
        st = (math.floor(s + .5 * noise.noise(v.co * 2 + off)) % 3 - 1) * .022
        v.co += v.normal * (st + .075 * noise.noise(v.co * 2.6 + off) + .035 * noise.noise(v.co * 7 + off))
    me = bpy.data.meshes.new('Rock%03d' % seed)
    bm.to_mesh(me); bm.free()
    me.materials.append(mat)
    for p in me.polygons:
        p.use_smooth = False
    a = me.attributes.new('rest', 'FLOAT_VECTOR', 'POINT')
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co)
    a.data.foreach_set('vector', co * 1.5 + np.tile(np.float32(off), len(me.vertices)))
    a = me.attributes.new('below', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.full(len(me.vertices), 4., np.float32))
    return me


def debris(mat, count=170, amount=1., seed=4, kinds=26, ymax=330, lift=1.0, keep=None):
    r = np.random.default_rng(seed)
    H = Height()
    lib = [rock_mesh(100 + i, mat) for i in range(kinds)]
    out = []
    for i in range(count):
        y = Y_START + 3 + (ymax - Y_START) * r.random() ** 2.1
        g = float(opening(y, amount))
        z0 = float(H(np.array([cut_x(y, 0)]), np.array([y]))[0])
        for _ in range(8):
            z0 = .5 * z0 + .5 * float(H(np.array([float(cut_x(y, z0))]), np.array([y]))[0])
        size = (.05 + .42 * r.pareto(2.1)) * (.35 + y / 55)
        size = min(size, .20 * g + .08, 5.5)
        u = r.normal() * .42
        z = z0 + g * lift * (r.random() ** 1.6 * 1.5 - .28) - (size > 1) * .1 * g
        p = (float(cut_x(y, z0)) + u * g * .9, y, z)
        if keep and not keep(p, size):
            continue
        o = bpy.data.objects.new('Fragment', lib[r.integers(kinds)])
        bpy.context.collection.objects.link(o)
        o.location = p; o.scale = [size] * 3
        o.rotation_euler = r.uniform(0, 6.28, 3)
        out.append(o)
    return out


def dust(seed, n, tone=.20, ymin=8, ymax=300, amount=1., alpha=.5, spread=1.0):
    """Soft cards in depth layers; each one samples a different cloud."""
    r = np.random.default_rng(seed)
    cam = bpy.context.scene.camera
    for i in range(n):
        k = Nodes('Dust')
        t = k.n('TexImage', {0: k.n('TexCoord').outputs['UV']}, extension='CLIP',
                image=bpy.data.images.load(os.path.join(HERE, 'Textures', 'ink', 'dust_%d.png' % r.integers(4)), check_existing=True))
        t.image.colorspace_settings.name = 'Non-Color'
        v = tone * r.uniform(.75, 1.25)
        a = k.math('MULTIPLY', t.outputs[0], alpha * r.uniform(.5, 1))
        m = k.surface(k.n('MixShader', {0: a, 1: k.n('BsdfTransparent'), 2: k.n('Emission', {0: (*(v * q for q in LOOK['dust']), 1), 1: 1.})}))
        m.surface_render_method = 'BLENDED'
        y = ymin + (ymax - ymin) * r.random() ** 1.8
        g = float(opening(y, 1.)); w = (g * r.uniform(.8, 2.2) + 1.0) * spread
        o = mesh('Dust', [(-w, -w * .6, 0), (w, -w * .6, 0), (w, w * .6, 0), (-w, w * .6, 0)], [(0, 1, 2, 3)], m)
        l = o.data.uv_layers.new(name='UVMap')
        for q, uv in zip(l.data, ((0, 0), (1, 0), (1, 1), (0, 1))):
            q.uv = uv
        z = r.uniform(-.25, .5) * g + w * .12
        o.location = (float(cut_x(y, z)) + r.normal() * g * .45, y, z)
        o.rotation_euler = cam.rotation_euler
        o.visible_shadow = False
