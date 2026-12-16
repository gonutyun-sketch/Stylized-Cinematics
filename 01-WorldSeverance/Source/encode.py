"""PNG sequence to H.264 with Blender's own encoder. blender -b -P encode.py -- <dir> <out.mp4> [fps] [sound.wav]"""
import bpy, sys, os, glob
A = sys.argv[sys.argv.index('--') + 1:]; F = sorted(glob.glob(os.path.join(A[0], '*.png')))
bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene
im = bpy.data.images.load(F[0]); w, h = im.size
s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = w, h, 100
s.render.fps = int(A[2]) if len(A) > 2 else 60; s.frame_start, s.frame_end = 1, len(F)
s.view_settings.view_transform = 'Standard'; s.render.use_stamp = False
e = s.sequence_editor_create(); c = e.strips
st = c.new_image('f', F[0], 1, 1)
for f in F[1:]: st.elements.append(os.path.basename(f))
st.frame_final_duration = len(F)
i = s.render.image_settings
if hasattr(i, 'media_type'): i.media_type = 'VIDEO'
i.file_format = 'FFMPEG'; g = s.render.ffmpeg
g.format, g.codec, g.audio_codec = 'MPEG4', 'H264', 'NONE'; g.constant_rate_factor = 'HIGH'; g.ffmpeg_preset = 'GOOD'; g.gopsize = 30
s.render.filepath = os.path.abspath(A[1]); s.render.use_file_extension = False
if len(A) > 3:
    c.new_sound('a', os.path.abspath(A[3]), 2, 1); g.audio_codec, g.audio_bitrate, g.audio_mixrate, g.audio_channels = 'AAC', 256, 48000, 'STEREO'
bpy.ops.render.render(animation=True); print('ENC', len(F), w, h)
