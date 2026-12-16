"""Shared Blender scene helpers for the Phase 01 look development renders."""
import bpy, math, os, sys
import numpy as np
from mathutils import Matrix, Vector


def reset(w, h, samples=64, world=(.05, .053, .058), strength=1.0, view='AgX', look='None', exposure=0):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = 'BLENDER_EEVEE'
    s.render.resolution_x, s.render.resolution_y = w, h
    e = s.eevee
    e.taa_render_samples = samples
    e.use_raytracing = True
    e.ray_tracing_method = 'SCREEN'
    e.ray_tracing_options.resolution_scale = '1'
    e.use_shadows = True
    e.shadow_ray_count, e.shadow_step_count = 3, 8
    e.use_fast_gi = True
    e.fast_gi_method = 'GLOBAL_ILLUMINATION'
    s.view_settings.view_transform = view
    s.view_settings.look = look
    s.view_settings.exposure = exposure
    s.render.image_settings.file_format = 'PNG'
    s.render.use_stamp = False
    wd = bpy.data.worlds.new('World')
    s.world = wd
    wd.use_nodes = True
    bg = wd.node_tree.nodes.get('Background') or wd.node_tree.nodes.new('ShaderNodeBackground')
    bg.inputs[0].default_value = (*world, 1)
    bg.inputs[1].default_value = strength
    return s


def mesh(name, verts, faces, mat=None, smooth=True, loc=None, uv=None):
    me = bpy.data.meshes.new(name)
    if isinstance(faces, np.ndarray):
        n, k = faces.shape
        me.vertices.add(len(verts))
        me.vertices.foreach_set('co', np.asarray(verts, np.float32).ravel())
        me.loops.add(n * k)
        me.loops.foreach_set('vertex_index', faces.astype(np.int32).ravel())
        me.polygons.add(n)
        me.polygons.foreach_set('loop_start', np.arange(n, dtype=np.int32) * k)
        me.update(calc_edges=True)
        me.validate()
    else:
        me.from_pydata([tuple(v) for v in verts], [], faces)
    if uv is not None:
        l = me.uv_layers.new(name='UVMap')
        idx = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get('vertex_index', idx)
        l.data.foreach_set('uv', np.asarray(uv, np.float32)[idx].ravel())
    me.polygons.foreach_set('use_smooth', [smooth] * len(me.polygons))
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    if mat:
        me.materials.append(mat)
    if loc is not None:
        ob.location = loc
    return ob


def relax(ob, it=6, f=.5):
    m = ob.modifiers.new('relax', 'SMOOTH')
    m.iterations, m.factor = it, f
    return ob


def camera(loc, target, lens=50, roll=0, dof=None, fstop=2.8, shift=(0, 0)):
    c = bpy.data.cameras.new('Cam')
    o = bpy.data.objects.new('Cam', c)
    bpy.context.collection.objects.link(o)
    o.location = loc
    q = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y')
    o.rotation_euler = (q.to_matrix() @ Matrix.Rotation(math.radians(roll), 3, 'Z')).to_euler()
    c.lens, c.clip_end, c.clip_start = lens, 8000, .02
    c.shift_x, c.shift_y = shift
    if dof:
        c.dof.use_dof, c.dof.focus_distance, c.dof.aperture_fstop = True, dof, fstop
    bpy.context.scene.camera = o
    return o


def area(loc, target, size, power, color=(1, 1, 1), sy=None, spec=1.0):
    l = bpy.data.lights.new('Area', 'AREA')
    l.energy, l.size, l.color = power, size, color
    l.specular_factor = spec
    if sy:
        l.shape, l.size_y = 'RECTANGLE', sy
    o = bpy.data.objects.new('Area', l)
    bpy.context.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return o


def sun(direction, power, angle=2, color=(1, 1, 1)):
    l = bpy.data.lights.new('Sun', 'SUN')
    l.energy, l.angle, l.color = power, math.radians(angle), color
    o = bpy.data.objects.new('Sun', l)
    bpy.context.collection.objects.link(o)
    o.rotation_euler = Vector(direction).to_track_quat('-Z', 'Y').to_euler()
    return o


class Nodes:
    """Tiny expression helper around a material node tree."""

    def __init__(self, name):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.t = self.m.node_tree
        self.t.nodes.clear()
        self.out = self.t.nodes.new('ShaderNodeOutputMaterial')

    def n(self, kind, inp=None, **kw):
        x = self.t.nodes.new('ShaderNode' + kind)
        for k, v in kw.items():
            setattr(x, k, v)
        for k, v in (inp or {}).items():
            self.put(x.inputs[k], v)
        return x

    def put(self, sock, v):
        if hasattr(v, 'bl_idname') and hasattr(v, 'is_output'):
            self.t.links.new(v, sock)
        elif hasattr(v, 'outputs'):
            self.t.links.new(v.outputs[0], sock)
        else:
            if sock.type == 'RGBA' and not hasattr(v, '__len__'):
                v = (v, v, v, 1)
            sock.default_value = v

    def math(self, op, a, b=0.0, c=None, clamp=False):
        i = {0: a, 1: b}
        if c is not None:
            i[2] = c
        return self.n('Math', i, operation=op, use_clamp=clamp).outputs[0]

    def mixc(self, f, a, b, blend='MIX'):
        x = self.n('Mix', data_type='RGBA', blend_type=blend)
        self.put(x.inputs[0], f)
        self.put(x.inputs[6], a)
        self.put(x.inputs[7], b)
        return x.outputs[2]

    def ramp(self, f, stops, interp='LINEAR'):
        r = self.n('ValToRGB', {0: f})
        e = r.color_ramp.elements
        r.color_ramp.interpolation = interp
        while len(e) < len(stops):
            e.new(.5)
        for x, (p, c) in zip(e, stops):
            x.position = p
            x.color = (c, c, c, 1) if not hasattr(c, '__len__') else (*c, 1)
        return r.outputs[0]

    def surface(self, s):
        self.put(self.out.inputs[0], s)
        return self.m


def clay(name='Mannequin', base=.30, cel=.42):
    """Matte grey with a restrained cel step laid over physically lit diffuse."""
    n = Nodes(name)
    bs = n.n('BsdfPrincipled', {'Base Color': (base, base * 1.005, base * 1.02, 1), 'Roughness': .78,
                                'Specular IOR Level': .28})
    rgb = n.n('ShaderToRGB', {0: bs})
    bw = n.n('RGBToBW', {0: rgb})
    step = n.ramp(bw.outputs[0], [(0, .012), (.055, .035), (.075, .115), (.20, .145), (.235, .30), (.62, .36), (.70, .62)],
                  'EASE')
    col = n.mixc(cel, rgb.outputs[0], step)
    return n.surface(n.n('Emission', {0: col, 1: 1.0}))


def render(path):
    s = bpy.context.scene
    s.render.filepath = os.path.abspath(path)
    bpy.ops.render.render(write_still=True)
