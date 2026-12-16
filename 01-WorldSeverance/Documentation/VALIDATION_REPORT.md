# Validation report

December 17, 2026. Windows 10, Blender 5.2.2 LTS, Python 3.15. One computer; other systems and Blender versions are untested.

| Check | Result |
| --- | --- |
| Scene opens from another folder under another name | Passed |
| Missing images, sounds or linked libraries | None. All are packed. |
| Invalid drivers, empty material slots, undefined nodes | None |
| All 621 frames evaluated one by one | No errors. All nine cameras used. |
| Geometry Nodes | The east half stays closed up to frame 274, has moved 7.8 m at frame 302 and 13.5 m at frame 416 |
| Renders against the film | Eleven frames from eight shots and the impact still, mean difference 0.00–0.64 of 255 |
| Rig against the authored motion | Hands and feet within 0.4 mm, largest joint error 1.4 mm |
| Planted feet | Median drift 0.005 mm per frame, largest 2.1 mm |
| Rebuild from `Source/` | Mesh, rig, one FINAL frame, one PROCESS frame and their composite. Mean difference at most 0.002 of 255. |
| Sound rebuilt from `Source/` | All ten WAV files identical, byte for byte |
| Audio format | Ten files, 48 kHz, 24-bit PCM, stereo, 496,800 samples each |
| Preview film | 621 frames, 60 fps, H.264 and AAC. Twelve frames decoded and viewed. |
| Sound against picture | Strike 0.2 ms, opening 10.1 ms after the frame |
| Links in the documents | All local targets exist |
| Largest file | `WorldSeverance.blend`, 49.2 MiB, below GitHub's 50 MiB warning and 100 MiB limit. Git LFS is not needed. |

## Not checked

- The film was not watched or listened to in real time from start to finish by the AI assistant that ran these checks.
- The full film was not rebuilt from the published copy of the scripts, only the samples above.
- Sizes other than 720 × 1280, GPU rendering on other hardware, macOS and Linux.
- Photosensitivity with a certified tool. The picture jumps to white once, and the second around the impact contains several strong changes in brightness.

Open defects are listed under [Known limitations](../README.md#known-limitations).
