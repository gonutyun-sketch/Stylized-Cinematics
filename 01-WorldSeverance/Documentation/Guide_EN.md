# Guide

## Explore the scene

Open `WorldSeverance.blend` in Blender 5.2. The timeline runs from frame 0 to 620 at 60 fps and follows the edited film.

| Shot | Frames | Camera | Content |
| --- | --- | --- | --- |
| A1 | 0–83 | CAM_A1 | Stillness |
| S1 | 84–118 | CAM_S1 | First movement |
| CU | 119–158 | CAM_CU | Hands on the grip |
| SD | 159–241 | CAM_SD | Draw and raise |
| S2 | 242–291 | CAM_S2 | The cut, with the strike on frame 274 |
| IM | 292–302 | CAM_IM | Impact frames. The 3D scene holds still here. |
| S3 | 303–416 | CAM_S3 | Ground and mountain part |
| B1 | 417–488 | CAM_B1 | Looking into the fault |
| S4 | 489–620 | CAM_S4 | Aftermath |

### Change the character

The motion is one Action, `WorldSeverance_Cut`, on the object `Rig`. It plays through the NLA track `Cut`, whose animated strip time fits it to the edit. Select `Rig`, open the NLA editor and press Tab on the strip to edit the keys.

Frames inside the Action differ from frames on the timeline, because the edit repeats and slows some moments. To study the motion by itself, mute the track and assign the Action directly: it runs from 0 to 453, with the strike on frame 196.

### Change the world

The empty `FAULT_CLOCK` drives everything the cut does. Its X position is the number of seconds since the blade landed. Move its keys to make the world open earlier or slower.

- `FaultOpening` parts and shears the ground, the mountain and the walls of the fault.
- `WhiteVoid` is the white slice between them, which drains downward.
- `StoneMotion` lifts and drops the stones. Their shapes are in the hidden collection `STONE_LIBRARY`.

### Render

Choose an output folder and render the animation. This gives the 3D layer at 1080 × 960 without the ink. The render settings ask for 64 samples; 16 were used for the preview film.

## Rebuild the film

You need Python 3 with the packages below, and `blender` on your path. The files were built and tested on Windows 10.

```
pip install numpy scipy pillow soundfile
```

Run everything from `Source/`. Set the colour look first: `export WS_LOOK=A`, or in PowerShell `$env:WS_LOOK='A'`.

1. Mesh and rig:

   ```
   python char_mesh.py work/char.npz
   blender -b --factory-startup -P rig_anim.py -- work/char.npz work/rig.blend work/check.npz
   ```

   Create the folder `work` beforehand.

2. FINAL layer with its data passes. Repeat for each shot with its frame range: `A1 0 83`, `S1 0 34`, `CU 0 39`, `SD 59 141`, `S2 0 49`, `IM 0 0`, `S3 0 113`, `B1 0 71`, `S4 0 131`.

   ```
   blender -b --factory-startup -P film.py -- work/rig.blend work/final .6667 16 S2 0 49 1
   ```

3. PROCESS layer. Set `WS_PROCESS=1` and write to `work/process` with the same shots, but replace `SD` by a second run of `S1 59 141`. Unset the variable afterwards.

4. Ink, camera shake and layout. The last two numbers split the job: part and number of parts.

   ```
   python animatic.py work/final work/process work/out 0 1
   ```

5. Sound and video:

   ```
   python sound.py work/sound
   blender -b --factory-startup -P encode.py -- work/out work/film.mp4 60 work/sound/Master.wav
   ```

6. The editable scene:

   ```
   blender -b --factory-startup -P master.py -- work/rig.blend work/sound/Master.wav work/WorldSeverance.blend
   ```

`animatic.py` lays out 720 × 1280 and expects the scale `.6667` used above. Other sizes need changes in that script and have not been tested.
