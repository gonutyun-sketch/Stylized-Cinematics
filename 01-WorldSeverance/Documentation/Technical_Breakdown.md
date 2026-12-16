# Technical breakdown

## Pipeline

```mermaid
flowchart LR
  A[char_mesh.py<br>mannequin] --> B[rig_anim.py<br>rig and Action]
  M[ws_anim.py<br>motion] --> B
  B --> C[film.py<br>beauty and data passes]
  W[ws_env.py<br>world] --> C
  C --> D[animatic.py<br>ink and layout]
  K[ws_ink.py<br>brush strokes] --> D
  D --> E[encode.py<br>film]
  S[sound.py<br>nine layers] --> E
  B --> F[master.py<br>WorldSeverance.blend]
  W --> F
```

`edit.py` holds the cut list. Picture, sound and the Blender scene all read their timing from it.

## Character

`char_mesh.py` describes the body as a signed distance field in an A-pose, then fits a hand-planned cage of quads to it. The result is one closed mesh of 9,378 vertices and 9,376 quads. After subdivision the surface lies within 0.21 mm of the sculpted form.

`char_rig.py` builds 91 bones, 71 of which deform the mesh. Limbs switch between IK and FK. Forearms and upper arms share twist across extra bones. Weights are computed from the joints, with at most four bones per vertex, and six shape keys correct the elbows, knees and hips as they bend. Grip bones let either hand hold the sword or the scabbard. `grip_fit.py` closed each finger until its skin touched the handle and stored the angles in `grip.json`.

## Animation

Every pose was authored in code. `ws_anim.py` keys the position and angle of the blade first and solves wrists, arms and torso from it. Weight moves to the front foot before the cut, and hips, waist, chest and head follow one another with small delays.

`rig_anim.py` transfers the motion to the rig's controls and thins the keys until each curve stays within its tolerance. That leaves 314 curves and about 10,200 keys. `film_time.py` maps screen time to motion time for the cut, which runs at real speed and holds for two frames on the strike.

## World

`ws_terrain.py` erodes a range placed by hand into a height map. `ws_env.py` turns it into one sheet that already contains the fault: both halves share the same irregular edge on a plane tilted by 9°. Ground and mountain are one surface, so they can only part together.

In the film script the opening is computed per frame. In the Blender scene the same formulas run as Geometry Nodes:

| Node group | Nodes | What it does |
| --- | ---: | --- |
| `FaultOpening` | 53 | A hairline runs to the mountain in 0.15 s, then the plane parts by up to 27 m and shears |
| `WhiteVoid` | 117 | Spans the two moving edges, then sinks |
| `StoneMotion` | 81 | Instances 171 stones, lifts them with the opening and lets them fall |

Dust consists of 68 textured cards, 34 each in shots B1 and S4. There is no physics simulation and no particle system.

## Shading

The mannequin material converts lit diffuse shading to colour and mixes in a stepped ramp, stronger in the wide shots than in the close-up. Rock combines slope, strata and vertical streaks. Haze is computed per pixel from distance and height. The blade, scabbard and wrap have their own node materials.

## Cameras and light

There are nine cameras, one per shot. The film adds a short camera shake at the strike and as the world opens. It belongs to the 2D stage and is not in the Blender scene.

A narrow key sun and a wide blue fill light the figure. Four point lights inside the fault follow its opening. The close-up has its own lower sun, two area lights and depth of field.

## Ink

No picture is inverted to get the black and white frames. `film.py` writes passes for light, depth and object identity. `comp.py` uses them to redraw each frame: contours with changing weight, solid black, dry brush and bare paper. The strokes come from `ws_ink.py`, which simulates bristles running out of ink.

1. **Charge:** strokes spiral from the air into the scabbard.
2. **Swing:** the area swept by the edge becomes one textured stroke, then the cut leaves the blade and runs along the ground.
3. **Impact, eleven frames:** white paper, then a frame split along the fault into ink on paper and chalk on black, then night.
4. **Opening:** the drawing dries back toward the fault while colour returns.

All of this is NumPy and SciPy code. The Blender scene has no compositor nodes.

## How close the scene is to the film

Eleven frames rendered from `WorldSeverance.blend` were compared with the film's 3D layer. The mean difference was between 0.00 and 0.64 out of 255. The remainder comes from the stones, which use one shared layout instead of one per shot, and from slightly darker fault walls in shot B1.
