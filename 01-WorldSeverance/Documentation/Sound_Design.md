# Sound design

`Source/sound.py` synthesises every sound from oscillators, filtered noise and resonators. It uses no samples, recordings, plug-ins or music. Random parts are seeded, so running the script again gives the same files.

Format: WAV, 48 kHz, 24-bit PCM, stereo, 10.35 s. Every file starts at frame 0, so all of them line up with the film.

## Layers

| File | Sound | Method | Gain |
| --- | --- | --- | ---: |
| `01_Ambient` | Cold wind over a wide valley | Noise through slowly moving band filters | 2.60 |
| `02_EnergyCharge` | A resonance that sinks while it tightens | Six frequency-modulated partials | 1.20 |
| `03_Metal` | Guard click, draw, shiver overhead, ring at the strike | Eight inharmonic modes and scraped noise | 0.62 |
| `04_Ink` | Wet bristles on paper, then tearing | Noise broken up by a random grit signal | 1.35 |
| `05_WhiteEnergy` | A glassy cluster without low end | Six frequency-modulated tones | 1.00 |
| `06_Impact` | The strike, then the larger arrival | Falling sine with soft saturation, plus noise bursts | 0.80 |
| `07_Fracture` | Cracks running toward the mountain | 80 separate cracks and a low rumble | 1.25 |
| `08_Debris` | Single stones, near and far | 150 stones with bounces, scaled by size | 1.15 |
| `09_Aftermath` | The valley answering, then silence | Five low tones and two distant booms | 1.20 |

Two reverbs are built from decaying noise: a 3.4 s "cave" and a 1.5 s "plate".

## Mix

All layers pass a 26 Hz high-pass filter. The whole mix drops just before the swing, so the strike lands in near silence. The master goes through a look-ahead limiter and is then kept below −1 dBTP. The individual files share one common scale and are not limited, so their sum is not identical to the master.

## Synchronisation

Cue times come from `edit.py`, the list that also cuts the picture.

| Moment | Frame | Time |
| --- | ---: | ---: |
| Hands close on the grip | 133 | 2.217 s |
| Draw begins | 174 | 2.900 s |
| Strike | 274 | 4.567 s |
| White frame | 292 | 4.867 s |
| World opens | 303 | 5.050 s |

## Measurements

| | |
| --- | --- |
| Integrated loudness | about −15 LUFS (our own implementation, not a certified meter) |
| True peak | −1.66 dBTP |
| Samples at full scale | 0 |
| Mono fold-down | −0.6 dB |
| Onset at the strike | 0.2 ms after the picture |
| Onset as the world opens | 10.1 ms after the picture |

These numbers describe the signal, not how it sounds. Low frequencies dominate this mix, and small speakers will lose part of the impact.
