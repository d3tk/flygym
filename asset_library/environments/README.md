# Scene environment bank

The outdoor bank uses the eight linked Poly Haven CC0 Pure Sky panoramas.
The original 1K Radiance HDR downloads are in [hdr](hdr/). MuJoCo uses the
derived sRGB cubemaps for the visible background. Separate tinted ambient
cubes provide fill, so changing the sky exposure does not alter the configured
ambient or directional intensity.

| Preset | Ambient multiplier | Direct sun multiplier | Ambient RGB | Source |
| --- | ---: | ---: | --- | --- |
| `daylight` | 1.00 | 1.00 | 1.00, 1.00, 1.00 | [Qwantani Noon](https://polyhaven.com/a/qwantani_noon_puresky) |
| `partly-cloudy` | 0.90 | 0.55 | 0.95, 0.98, 1.00 | [Kloppenheim 05](https://polyhaven.com/a/kloppenheim_05_puresky) |
| `overcast` | 0.75 | 0.10 | 0.90, 0.95, 1.00 | [Overcast Soil](https://polyhaven.com/a/overcast_soil_puresky) |
| `sunrise` | 0.35 | 0.25 | 1.00, 0.90, 0.80 | [Qwantani Dawn](https://polyhaven.com/a/qwantani_dawn_puresky) |
| `sunset` | 0.40 | 0.30 | 1.00, 0.85, 0.75 | [Qwantani Sunset](https://polyhaven.com/a/qwantani_sunset_puresky) |
| `dusk` | 0.12 | 0 | 0.70, 0.80, 1.00 | [Qwantani Dusk 1](https://polyhaven.com/a/qwantani_dusk_1_puresky) |
| `moonlit-night` | 0.02 | 0 | 0.85, 0.92, 1.00 | [Qwantani Moon Noon](https://polyhaven.com/a/qwantani_moon_noon_puresky) |
| `dark-night` | 0.005 | 0 | 0.90, 0.95, 1.00 | [Qwantani Night](https://polyhaven.com/a/qwantani_night_puresky) |

Clear midday uses an ambient intensity of 20,000 and directional intensity of
36,500. The forest multiplies ambient by 0.7 and directional light by 0.55.
The overcast key casts no shadows. The moonlit preset adds a separate neutral
directional light at 0.4% of the midday key before forest attenuation.
These are visual profiles. Biological night-vision comparisons require
photometric calibration.

Apply a preset to a copy of an existing procedural scene package.

```sh
python -m scripts.assets.apply_scene_environment apply SOURCE_SCENE OUTPUT_SCENE --preset daylight
```

Use any of the eight presets for the forest floor and outdoor waste scene,
or pass `--seed INT` instead of `--preset` to sample one reproducibly. Use
`--preset kitchen` for the countertop. The kitchen texture wraps all four
walls, with a neutral floor and ceiling. The room shell replaces the visual
backsplash and window panels and adds no colliders.

Use the resulting scene as input to `compare_scene_vision`. The selected
environment stays fixed across all surface-texture variants, including both
untextured baselines. Run each lighting preset as its own comparison.

To rebuild an outdoor cubemap from the source HDR panorama, run
`python -m scripts.assets.apply_scene_environment cube PANORAMA.hdr OUTPUT.png --exposure 0.60`.

## Kitchen image prompt

The kitchen plate was made with the built-in image generation tool.

> Photorealistic kitchen backdrop texture for a simulation environment, wide landscape 3:2. Straight-on view of the far wall of a modest real kitchen, muted warm off-white cabinets, pale tile backsplash, a small daylight window left of center, subtle shadows. Shot from countertop height, camera level, straight verticals, no foreground counter, no people, no text, no logos. The whole image is a background plate behind a simulated countertop and its own props. Gentle neutral daylight, realistic materials, uncluttered.
