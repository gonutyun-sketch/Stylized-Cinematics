# World Severance

**DOTMOSS — Stylized Cinematics 001**

[![Four moments of the film: the Blender viewport above, the finished frame below](Preview.jpg)](Preview.mp4)

A faceless figure stands before a mountain range, draws a sword and cuts once. For eleven frames the picture turns into ink on paper. Then the ground and the mountain part along the same plane.

[**Watch the preview**](Preview.mp4) (10.35 s, 720 × 1280, 60 fps, with sound). The upper half shows the scene in Blender's viewport engine, the lower half the finished frame.

> **Flash warning:** the picture jumps to white once, at the impact.

## Open it

1. Install [Blender 5.2](https://www.blender.org/download/).
2. Download [WorldSeverance.blend](WorldSeverance.blend?raw=true) (49 MiB). Textures and sound are packed inside.
3. Open it and press play. Markers switch between the nine shot cameras.

Geometry and lighting are live in this file. The black and white ink is drawn afterwards in 2D by the scripts in `Source/`, so a render from Blender alone shows the 3D layer without it. [Guide_EN](Documentation/Guide_EN.md) and [Guide_KO](Documentation/Guide_KO.md) explain how to render both.

## What is inside

| Field | Approach |
| --- | --- |
| **Art direction** | A grey mannequin, a black blade and a blue-grey range. Colour stays in sky, haze and stone, so the ink has room. |
| **Character** | One all-quad mesh of 9,378 vertices on a rig of 91 bones, with IK and FK limbs, full finger controls and six corrective shapes. |
| **Animation** | One 454-frame Action with about 10,200 editable keys. The sword leads and the body follows. An NLA strip retimes it to the edit. |
| **Black and white VFX** | Ink is redrawn from light, depth and object passes. Impact frames are separate drawings, not an inverted picture. |
| **Environment** | One continuous sheet of ground and mountain. Geometry Nodes part it, drop the stones and drain the white out of the gap. |
| **Sound** | Nine layers synthesised in Python. No samples, recordings or music. |

| | | |
| --- | --- | --- |
| ![Hands on the grip](Screenshots/02_Grip.jpg) | ![The swing](Screenshots/04_Swing.jpg) | ![The severed impact frame](Screenshots/06_Impact_Severed.jpg) |
| ![Ground and mountain part](Screenshots/07_World_Parts.jpg) | ![Looking into the fault](Screenshots/08_Depth.jpg) | ![Aftermath](Screenshots/09_Aftermath.jpg) |

![Topology of the mannequin](Screenshots/10_Character_Topology.jpg)

## Files

| Path | Contents |
| --- | --- |
| `WorldSeverance.blend` | The whole 3D scene: character, sword, world, cameras, lights, sound |
| `Preview.mp4`, `Preview.jpg` | Preview film and still |
| `Audio/` | Nine layers and the master mix, WAV 48 kHz, 24 bit, stereo |
| `Source/` | Python for the mesh, rig, motion, world, ink, sound and encoding |
| `Storyboard/` | The first storyboard. Framing and timing changed during production. |
| `Documentation/` | Guides, technical breakdown, sound design and audit reports |

## Known limitations

- This is a preview release. The film has been rendered at 720 × 1280 only.
- For about three frames, the fingers of the left hand pass through the handle by up to 15 mm as they close on it.
- The hands overlap briefly at two moments, and the right armpit has a small overlap.
- The bent right elbow looks swollen in the close-up, and the shoulder stretches when the arm is fully raised.
- The sound was checked by measurement during production, not by a critical listening session. Low frequencies dominate the mix.
- The scene file is heavy: about 1.4 million vertices in the terrain. Hide the `ENVIRONMENT` collection for smoother playback while you work on the character.

## License

Assets are released under [CC0 1.0](LICENSES/CC0-1.0.txt), source code under the [MIT License](LICENSES/MIT.txt). See [LICENSE.md](LICENSE.md) for what each one covers and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for tools and references.
