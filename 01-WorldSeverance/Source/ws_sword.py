"""Dancheung ("fault line") - original fantasy blade for World Severance.

Origin sits at the guard, +Z to the tip, the edge faces -Y.
Motif: everything round has been cut once and has slipped along the cut.
"""
import bpy, math, os
import numpy as np
from ws_scene import Nodes, mesh

TEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Textures')
L_BLADE, L_GRIP, SORI = .800, .250, .046


def spine_y(z):
    return SORI * np.asarray(z) ** 2


def image(name):
    i = bpy.data.images.load(os.path.join(TEX, name), check_existing=True)
    i.colorspace_settings.name = 'Non-Color'
    return i


def loft_mesh(name, rings, mat, smooth=True, close=True, uvs=None, caps=True, sharp=None):
    """rings: (n, m, 3)."""
    n, m, _ = rings.shape
    V = rings.reshape(-1, 3)
    F = []
    mm = m if close else m - 1
    for i in range(n - 1):
        for j in range(mm):
            a, b = i * m + j, i * m + (j + 1) % m
            F.append((a, b, b + m, a + m))
    if caps and close:
        F.append(tuple(range(m))[::-1])
        F.append(tuple((n - 1) * m + j for j in range(m)))
    ob = mesh(name, V, F, mat, smooth)
    if sharp:
        ob.modifiers.new('e', 'EDGE_SPLIT').split_angle = math.radians(sharp)
    return ob


# ------------------------------------------------------------------- materials
def m_silver(rough=.20, name='Silver', col=.78):
    n = Nodes(name)
    nz = n.n('TexNoise', {'Scale': 260., 'Detail': 4.})
    r = n.math('MULTIPLY_ADD', nz.outputs[0], .16, rough - .08)
    return n.surface(n.n('BsdfPrincipled', {'Base Color': (col, col * 1.005, col * 1.02, 1), 'Metallic': 1., 'Roughness': r}))


def m_black(name='Lacquer', rough=.16, base=.006, coat=.6, scratch=True):
    n = Nodes(name)
    b = n.n('BsdfPrincipled', {'Base Color': (base, base, base * 1.1, 1), 'Roughness': rough,
                               'Coat Weight': coat, 'Coat Roughness': .05, 'Specular IOR Level': .55})
    if scratch:
        nz = n.n('TexNoise', {'Scale': 900., 'Detail': 3.})
        bp = n.n('Bump', {'Strength': .05, 'Distance': .0004, 'Height': nz.outputs[0]})
        n.put(b.inputs['Normal'], bp)
    return n.surface(b)


def m_scabbard():
    """Two finishes met along the fault: deep gloss on one side, stone-grained lacquer on the other."""
    n = Nodes('Scabbard'); a = n.n('Attribute', attribute_name='side'); k = n.math('GREATER_THAN', a.outputs[2], 0.)
    ob = n.n('TexCoord').outputs[3]; v = n.n('TexVoronoi', {0: ob, 'Scale': 640.}); nz = n.n('TexNoise', {0: ob, 'Scale': 420., 'Detail': 4.}); fine = n.n('TexNoise', {'Scale': 900., 'Detail': 3.})
    h = n.mixc(k, fine.outputs[0], n.math('ADD', v.outputs[0], nz.outputs[0]))
    bp = n.n('Bump', {'Strength': n.math('MULTIPLY_ADD', k, .40, .04), 'Distance': .0005, 'Height': h})
    return n.surface(n.n('BsdfPrincipled', {'Base Color': n.mixc(k, (.0055, .0055, .0062, 1), (.016, .0163, .0175, 1)), 'Roughness': n.math('MULTIPLY_ADD', k, .36, .13), 'Normal': bp,
                                            'Coat Weight': n.math('MULTIPLY_ADD', k, -.6, .65), 'Coat Roughness': .04, 'Specular IOR Level': .55}))


def m_blade(glow=0., reach=1.):
    """Obsidian with a silver edge. The script is cut into the black and stays black until it is lit:
    value node 'Glow' is its strength, 'Reach' how far it has climbed from the guard (0..1)."""
    n = Nodes('Obsidian')
    uv = n.n('UVMap', uv_map='UVMap')
    t = n.n('TexImage', {0: uv.outputs[0]}, image=image('blade.png'), interpolation='Cubic', extension='EXTEND')
    sg = n.n('TexImage', {0: uv.outputs[0]}, image=image('sigil.png'), interpolation='Linear', extension='EXTEND')
    c = n.n('SeparateColor', {0: t.outputs[0]}); q = n.n('SeparateColor', {0: sg.outputs[0]}); tip = n.n('Attribute', attribute_name='tip').outputs[2]
    body = n.math('SUBTRACT', 1., tip)
    R, G, B = c.outputs[0], n.math('MULTIPLY', c.outputs[1], body), c.outputs[2]; S = n.math('MULTIPLY', q.outputs[0], body)
    metal = n.math('MAXIMUM', R, G)
    col = n.mixc(metal, (.0045, .0048, .0058, 1), (.80, .81, .83, 1))
    rough = n.math('ADD', n.math('MULTIPLY', R, n.math('MULTIPLY_ADD', tip, .10, .10)), n.math('MULTIPLY_ADD', n.math('MULTIPLY', B, body), .13, .06)); rough = n.math('ADD', rough, n.math('MULTIPLY', S, .10))
    # volcanic glass is never flat: long shell-shaped ripples under the polish
    co = n.n('TexCoord').outputs[3]; mp = n.n('Mapping', {0: co, 3: (1., 1., .34)}); sh = n.n('TexNoise', {0: mp.outputs[0], 'Scale': 62., 'Detail': 1.5, 'Distortion': .6})
    h = n.math('ADD', n.math('ADD', n.math('MULTIPLY', G, -1.), n.math('MULTIPLY', R, -.35)), n.math('MULTIPLY', S, -.45))
    b0 = n.n('Bump', {'Strength': .10, 'Distance': .0035, 'Height': n.math('MULTIPLY', sh.outputs[0], n.math('SUBTRACT', 1., R))})
    bp = n.n('Bump', {'Strength': .35, 'Distance': .0005, 'Height': h, 'Normal': b0})
    b = n.n('BsdfPrincipled', {'Base Color': col, 'Metallic': metal, 'Roughness': rough, 'Normal': bp,
                               'Coat Weight': .5, 'Coat Roughness': .03})
    g = n.n('Value'); g.name = g.label = 'Glow'; g.outputs[0].default_value = glow; r = n.n('Value'); r.name = r.label = 'Reach'; r.outputs[0].default_value = reach
    on = n.math('MULTIPLY', n.math('SUBTRACT', n.math('MULTIPLY', r.outputs[0], 1.06), q.outputs[1]), 28., clamp=True); lit = n.math('MAXIMUM', S, n.math('MULTIPLY', G, .35))
    n.put(b.inputs['Emission Color'], (1, 1, 1, 1)); n.put(b.inputs['Emission Strength'], n.math('MULTIPLY', n.math('MULTIPLY', lit, on), g.outputs[0]))
    return n.surface(b)


def m_grip():
    """Flat braid: eight cords a band with a twill running over them, on pearled silver skin."""
    n = Nodes('Wrap'); at = lambda k: n.n('Attribute', attribute_name=k).outputs[2]
    w = n.math('MULTIPLY', n.math('SUBTRACT', at('wrap'), .42), 14., clamp=True); ac, al = at('across'), at('along')
    cord = n.math('ABSOLUTE', n.math('SINE', n.math('MULTIPLY', ac, 8 * math.pi))); tw = n.math('SINE', n.math('ADD', n.math('MULTIPLY', al, 5200.), n.math('MULTIPLY', ac, 16 * math.pi)))
    fz = n.n('TexNoise', {'Scale': 1500., 'Detail': 3.}); hb = n.math('ADD', n.math('ADD', n.math('MULTIPLY', cord, .9), n.math('MULTIPLY', tw, .16)), n.math('MULTIPLY', fz.outputs[0], .35))
    v = n.n('TexVoronoi', {0: n.n('TexCoord').outputs[3], 'Scale': 780.}, feature='SMOOTH_F1'); hs = n.math('MULTIPLY', n.math('SUBTRACT', 1., v.outputs[0]), 2.0); bp = n.n('Bump', {'Strength': .75, 'Distance': .00035, 'Height': n.mixc(w, hs, hb)})
    dark = n.mixc(n.math('MULTIPLY_ADD', cord, .8, n.math('MULTIPLY', tw, .1)), (.0035, .0036, .004, 1), (.024, .0245, .027, 1)); col = n.mixc(w, (.46, .465, .48, 1), dark)
    return n.surface(n.n('BsdfPrincipled', {'Base Color': col, 'Roughness': n.math('MULTIPLY_ADD', w, .22, .34), 'Metallic': n.math('SUBTRACT', 1., w), 'Normal': bp, 'Sheen Weight': n.math('MULTIPLY', w, .25), 'Sheen Roughness': .35}))


# -------------------------------------------------------------------- geometry
TIP = .742                                         # where the point begins
PROF = [(0, -.030), (.46, .020), (.5, .36), (.40, .66), (.17, .90), (0, 1)]


def section(z):
    """Width, thickness and cut-back of the blade at height z."""
    w = .0335 - .0075 * (np.maximum(z, 0) / L_BLADE) ** 1.3; t = .0074 - .0020 * (z / L_BLADE); tip = np.clip((z - TIP) / (L_BLADE - TIP), 0, 1); return w, t, tip, w * (.12 * tip + .88 * tip ** 2.5)


def blade(mat):
    z = np.concatenate([np.linspace(-.002, TIP - .00012, 250), [TIP - .00004, TIP, TIP + .00022, TIP + .0003], np.linspace(TIP + .0008, L_BLADE, 170)]); n = len(z)
    w, t, tip, cut = section(z); fac = np.where(z >= TIP, 1, 0.); groove = 1 - .05 * ((z > TIP - .00002) & (z < TIP + .00025))
    prof = PROF + [(-a, b) for a, b in PROF[-2:0:-1]]
    R = np.zeros((n, len(prof), 3)); UV = np.zeros((n, len(prof), 2))
    yc = spine_y(z)
    for j, (a, b) in enumerate(prof):
        b = np.where(fac > 0, {0: b, 1: b, 2: b + .03, 3: .71}.get(min(j, len(prof) - j), b), b)             # the point has its own, flatter grind
        R[:, j, 0] = a * t * groove * (1 - tip ** 1.6) ** .9
        R[:, j, 1] = yc + w / 2 - b * (w - cut)
        R[:, j, 2] = z
        UV[:, j] = np.stack([z / L_BLADE, 1 - np.clip(b, 0, 1) * np.ones(n)], 1)
    ob = loft_mesh('Blade', R, mat, sharp=11)
    l = ob.data.uv_layers.new(name='UVMap')
    idx = np.empty(len(ob.data.loops), np.int32)
    ob.data.loops.foreach_get('vertex_index', idx)
    l.data.foreach_set('uv', UV.reshape(-1, 2)[idx].ravel())
    ob.data.attributes.new('tip', 'FLOAT', 'POINT').data.foreach_set('value', np.repeat(fac, len(prof)).astype(np.float32))
    return ob


def collar(mat, dark):
    """Sleeve at the root: the blade's own section grown by a millimetre, its mouth cut on the bias."""
    w, t, _, _ = [float(v[0]) for v in section(np.array([.012]))]; q = PROF + [(-a, b) for a, b in PROF[-2:0:-1]]; P = np.array([(a * t, w / 2 - b * w) for a, b in q]); D = np.linspace(0, 2 * np.pi, 96, endpoint=False)

    def ring(g, z0, rise, k=1.):
        # support-function growth keeps the corners round
        N = np.stack([np.cos(D), np.sin(D)], 1); c = np.array([(P @ v).max() for v in N]) + g; dc = (np.roll(c, -1) - np.roll(c, 1)) / (2 * D[1]); Q = N * c[:, None] + np.stack([-np.sin(D), np.cos(D)], 1) * dc[:, None]; Q = Q * k
        z = z0 + rise * (Q[:, 1] / w + .5); return np.column_stack([Q[:, 0], Q[:, 1] + spine_y(z), z])
    B = [(.0006, .0034, 0), (.0011, .0039, 0), (.0011, .0078, 0), (.0007, .0081, 0), (.0007, .0092, 0), (.0011, .0095, 0), (.0010, .0215, .0075), (.0007, .0222, .0075), (.0001, .0224, .0075)]
    ob = loft_mesh('Collar', np.stack([ring(*b) for b in B]), mat, sharp=30); out = [ob]
    for g0, dz in ((.00104, .0185), (.00106, .0165), (.00107, .0137)): r = ring(g0, dz, .0075); out.append(tube('CollarLine', np.concatenate([r, r[:1]]), .00013, dark))
    return out


def ellipse_rings(zs, rx, ry, m=96, yc=None, p=2.0):
    th = np.linspace(0, 2 * np.pi, m, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    f = (np.abs(c) ** p + np.abs(s) ** p) ** (-1 / p)
    zs = np.asarray(zs, float)
    yc = spine_y(zs) if yc is None else yc
    rx, ry = np.broadcast_to(rx, zs.shape), np.broadcast_to(ry, zs.shape)
    return np.stack([rx[:, None] * c * f, yc[:, None] + ry[:, None] * s * f, np.repeat(zs[:, None], m, 1)], -1)


def grip(mat):
    """Crossed wrap modelled as relief over pearled skin; the shader draws the cords from where each point lies in its band."""
    n, m = 1500, 288
    z = np.linspace(-.012, -L_GRIP + .010, n)
    th = np.linspace(0, 2 * np.pi, m, endpoint=False)
    Z, T = np.meshgrid(z, th, indexing='ij')
    u = T / (2 * np.pi) * 4
    v = -Z / .0205
    p, q = u * .5 + v * .5, u * .5 - v * .5
    band = lambda x: np.clip(1 - (np.abs((x % 1) - .5) / .365) ** 8, -.6, 1)
    a, b = band(p), band(q); over = (np.floor(p) + np.floor(q)) % 2
    ha, hb = np.clip(a, 0, 1) ** .5 * (.70 + .30 * over), np.clip(b, 0, 1) ** .5 * (1 - .30 * over); top = ha >= hb
    h = np.maximum(ha, hb)
    waist = 1 - .07 * np.sin(np.pi * np.clip((-Z - .02) / .21, 0, 1))
    rx, ry = (.0106 * waist + .0021 * h), (.0150 * waist + .0021 * h)
    P = np.stack([rx * np.cos(T), spine_y(Z) + ry * np.sin(T), Z], -1)
    ob = loft_mesh('Grip', P[::-1], mat)
    for k, f in (('wrap', np.maximum(a, b) * .5 + .4), ('across', np.where(top, p % 1, q % 1)), ('along', np.where(top, q, -p) * .0205)): ob.data.attributes.new(k, 'FLOAT', 'POINT').data.foreach_set('value', f[::-1].astype(np.float32).ravel())
    return ob


def half_ring(mat_body, mat_rim):
    """Guard: an engraved disc cut once on the bias, the halves slipped apart."""
    obs = []
    ang = math.radians(24)                         # direction of the fault in the XY plane
    d = np.array([math.cos(ang), math.sin(ang)]); nrm = np.array([-d[1], d[0]])
    rx, ry = .0335, .0385
    for s in (-1, 1):
        off = d * .0036 * s + nrm * .0009 * s
        th = np.linspace(0, np.pi, 90) + ang + (0 if s > 0 else np.pi)
        o = np.stack([rx * np.cos(th), ry * np.sin(th)], 1)
        # radial stations from the opening to the rim, rim thicker
        hole = np.stack([.0052 * np.cos(th), .0172 * np.sin(th)], 1)
        st = [(0, .0016), (.16, .0016), (.20, .0022), (.80, .0022), (.83, .0033), (.97, .0035), (1.0, .0026)]
        ring = []
        for r, h in st:
            q = hole * (1 - r) + o * r + off
            ring.append(np.column_stack([q, np.full(len(q), h)]))
        for r, h in st[::-1]:
            q = hole * (1 - r) + o * r + off
            ring.append(np.column_stack([q, np.full(len(q), -h)]))
        R = np.stack(ring, 1)                       # (arc, section, 3)
        ob = loft_mesh('Guard', R, mat_body, sharp=32)
        ob.data.materials.append(mat_rim)
        k = R.shape[1]
        for i, p in enumerate(ob.data.polygons):
            if p.index < (len(th) - 1) * k and (p.index % k) in (4, 5, 6, 7, 8, 9 - 0) and (p.index % k) not in (3, 9):
                p.material_index = 1
            if p.index >= (len(th) - 1) * k:
                p.material_index = 1
        # engraved ridgeline, three contour inlays per half
        rng = np.random.default_rng(3 + s)
        for c in range(5):
            q = np.linspace(.06, .94, 70)
            rr = .33 + .088 * c + .030 * np.interp(q, np.linspace(0, 1, 12), rng.random(12) * 2 - 1) + .02 * np.sin(q * 17 + c)
            t2 = ang + (0 if s > 0 else np.pi) + q * np.pi
            for side in (-1, 1):
                pts = np.stack([(.0052 * (1 - rr) + rx * rr) * np.cos(t2) + off[0],
                                (.0172 * (1 - rr) + ry * rr) * np.sin(t2) + off[1],
                                np.full(70, .00218 * side)], 1)
                obs.append(tube('Inlay', pts, (.00036, .00016, .00026, .00014, .00022)[c], mat_rim))
        obs.append(ob)
    return obs


def tube(name, pts, r, mat, res=2):
    c = bpy.data.curves.new(name, 'CURVE')
    c.dimensions, c.bevel_depth, c.bevel_resolution = '3D', r, res
    s = c.splines.new('POLY')
    s.points.add(len(pts) - 1)
    s.points.foreach_set('co', np.column_stack([pts, np.ones(len(pts))]).ravel())
    o = bpy.data.objects.new(name, c)
    bpy.context.collection.objects.link(o)
    c.materials.append(mat)
    return o


def cut_cap(zs, rx, ry, mat, mat2, name, slip=.0016, tilt=.55):
    """A fitting (pommel / chape) split by the same slanted fault."""
    out = []
    R = ellipse_rings(zs, rx, ry, 96)
    for s in (-1, 1):
        ob = loft_mesh(name, R.copy(), mat, sharp=50)
        zc = (zs[0] + zs[-1]) / 2
        import bmesh
        bm = bmesh.new(); bm.from_mesh(ob.data)
        no = np.array([0, tilt, 1.0]); no /= np.linalg.norm(no)
        co = (0, float(spine_y(zc)), zc + s * .0004)
        g = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=co, plane_no=no,
                                   clear_outer=s < 0, clear_inner=s > 0)
        bmesh.ops.holes_fill(bm, edges=[e for e in g['geom_cut'] if isinstance(e, bmesh.types.BMEdge)])
        bm.to_mesh(ob.data); bm.free()
        ob.location = (0, slip * s * .5, -slip * tilt * s * .5)
        out.append(ob)
    return out


def scabbard(lac, sil):
    out = []
    n = 1100
    z = np.linspace(.004, L_BLADE + .008, n)
    k = z / (L_BLADE + .022)
    rx, ry = .0118 - .0022 * k, .0222 - .0042 * k
    body = loft_mesh('Scabbard', ellipse_rings(z, rx, ry, 192, p=2.35), m_scabbard(), sharp=40); out.append(body)
    at = lambda q: (float(np.interp(q, z, rx)), float(np.interp(q, z, ry)))

    def band(a, b, g, mat=sil):
        q = np.array([a, a + .0006, a + .0012, b - .0012, b - .0006, b])
        gg = np.array([0, g * .7, g, g, g * .7, 0])
        r = np.array([at(v) for v in q])
        out.append(loft_mesh('Band', ellipse_rings(q, r[:, 0] + gg, r[:, 1] + gg, 120, p=2.35), mat, sharp=35))
    band(.002, .020, .0013)
    band(.0235, .0255, .0009)
    band(.128, .1305, .0009)
    band(.1335, .146, .0013)
    band(.1490, .1515, .0009)
    # end cap, cut once
    e = np.linspace(0, 1, 12); dome = np.sqrt(np.clip(1 - e ** 2.6, 0, 1)); q = np.concatenate([[L_BLADE - .040, L_BLADE - .0394, L_BLADE - .0370, L_BLADE - .0366, L_BLADE - .0355, L_BLADE - .0351], L_BLADE + .010 + .0165 * e]); r = np.array([at(v) for v in q]); g = np.concatenate([[.0004, .0013, .0013, .0008, .0008, .0013], np.full(12, .0013)]); sc_ = np.concatenate([np.ones(6), np.maximum(dome, .02)])
    out += cut_cap(q, (r[:, 0] + g) * sc_, (r[:, 1] + g) * sc_, sil, sil, 'Chape')
    # one fault line travelling the whole lacquer, like a horizon seen edge-on
    rng = np.random.default_rng(21)
    for j, (amp, rad, a0) in enumerate(((.13, .00046, .0), (.09, .00026, .15), (.08, .00020, -.13))):
        s = np.linspace(.158, L_BLADE - .046, 420)
        w = np.zeros_like(s)
        for o in range(5):
            kn = rng.random(14 * 2 ** o) * 2 - 1
            w += .5 ** o * np.interp(s, np.linspace(s[0], s[-1], len(kn)), kn)
        w = np.convolve(np.pad(w, 4, 'edge'), np.hanning(11)[1:-1] / np.hanning(11).sum(), 'valid')
        if j == 0:                                                    # which side of the main fault each point lies on
            T = np.linspace(0, 2 * np.pi, 192, endpoint=False)[None]; f0 = np.interp(z, s, a0 + amp * w)[:, None]; q = (T + np.pi) % (2 * np.pi) - np.pi; far = np.abs(q) > np.pi / 2; q = np.where(far, (T % (2 * np.pi)) - np.pi, q)
            d = np.where(far, -(q + f0), q - f0); d = np.where((z[:, None] < .1515) | (z[:, None] > L_BLADE - .040), -1., d); body.data.attributes.new('side', 'FLOAT', 'POINT').data.foreach_set('value', d.astype(np.float32).ravel())
        for side in (0, np.pi):
            th = side + (a0 + amp * w) * (1 if side == 0 else -1)
            rr = np.array([at(v) for v in s])
            c_, s_ = np.cos(th), np.sin(th)
            f = (np.abs(c_) ** 2.35 + np.abs(s_) ** 2.35) ** (-1 / 2.35)
            out.append(tube('Fault', np.stack([rr[:, 0] * c_ * f, spine_y(s) + rr[:, 1] * s_ * f, s], 1), rad, sil))
    return out


def build(glow=0., with_scabbard=True, name='Sword'):
    """Returns (sword empty, scabbard empty)."""
    sil, rim, lac = m_silver(.17), m_silver(.26, 'SilverRim', .70), m_black()
    sw = bpy.data.objects.new(name, None); sc = bpy.data.objects.new(name + 'Sheath', None)
    for e in (sw, sc):
        bpy.context.collection.objects.link(e)
    parts = [blade(m_blade(glow)), grip(m_grip())]
    parts += half_ring(m_black('GuardBlack', .30, .010, .2), rim)
    parts += collar(sil, lac)
    for z0 in (.0030, -.0045):
        zs = np.array([z0, z0 + .0003, z0 + .0012, z0 + .0015])
        parts.append(loft_mesh('Spacer', ellipse_rings(zs, np.array([.0098, .0104, .0104, .0098]) + .002, np.array([.0185, .0192, .0192, .0185]), 96), sil, sharp=35))
    zs = np.array([-.0135, -.0130, -.0060, -.0055])
    parts.append(loft_mesh('Ferrule', ellipse_rings(zs, [.0122, .0130, .0132, .0126], [.0166, .0174, .0178, .0172], 96), rim, sharp=35))
    e = np.linspace(1, 0, 12); dome = np.sqrt(np.clip(1 - e ** 2.8, 0, 1)).clip(.02); zs = np.concatenate([-L_GRIP + .0015 - .0095 * e, -L_GRIP + np.array([.0068, .0071, .0080, .0083, .0110, .0125])]); k = np.concatenate([dome, [1, .955, .955, 1, 1, .94]])
    parts += cut_cap(zs, .0130 * k, .0174 * k, rim, rim, 'Pommel')
    for o in parts:
        o.parent = sw
    if with_scabbard:
        for o in scabbard(lac, sil):
            o.parent = sc
    return sw, sc
