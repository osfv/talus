# [![Talus 4 — Terrain generation for games. Watch the launch film.](docs/figures/talus4-readme-hero.jpg)](https://talus.tersalabs.com/#film)

**[Generate terrain](https://talus.tersalabs.com/#generate)** · [Watch the trailer](https://talus.tersalabs.com/#film) · [Download Talus 4](https://huggingface.co/osfv/talus/resolve/main/talus-4.0.0.zip) · [Results](#results) · [Engine guide](docs/ENGINE_EXPORT.md)

**Talus 4 generates heightmaps for games.** Choose a seed, set the height of a mountain range
or the water coverage of a coast, then export one tile or stitch a whole region together.

The model learned from 42,143 elevation maps drawn from Copernicus GLO-30. Each **4.096 × 4.096 km**
tile has 64 × 64 samples, spaced 64 m apart. Block out valleys, passes and shorelines with
Talus, then add ground detail in your engine.

[![Three Talus 4 coastlines rendered for the trailer, with water covering 30%, 50% and 70% of the grid.](docs/figures/talus4-readme-water.jpg)](https://talus.tersalabs.com/#generate)

## Quick start

**Try a coast in your browser.** Keep seed 42 and choose
[30% water](https://talus.tersalabs.com/?model=4&type=coastal&seed=42&steps=25&water=0.3#generate),
[50% water](https://talus.tersalabs.com/?model=4&type=coastal&seed=42&steps=25&water=0.5#generate) or
[70% water](https://talus.tersalabs.com/?model=4&type=coastal&seed=42&steps=25&water=0.7#generate).
Press **Generate terrain**, then download a 16-bit PNG, Unity RAW file or OBJ mesh. Your browser
runs the model locally with WebGPU or on the CPU.

For Python, download **[talus-4.0.0.zip](https://huggingface.co/osfv/talus/resolve/main/talus-4.0.0.zip)**
from [Hugging Face](https://huggingface.co/osfv/talus).
Use the bundled sampler and December checkpoint together. The sampler restores short mountain
ridges and helps low coastal land stay connected. GitHub's source archives omit the weights.

Open the extracted `talus-4/` folder containing `pyproject.toml`. Use a fresh Python 3.12+
environment with a [compatible PyTorch build](https://pytorch.org/get-started/locally/) (2.7+).

```sh
python -m pip install .
python -m nullscape.cli sample --checkpoint checkpoints/talus-4.pt --archetype coastal --prop water_fraction=0.5 --seeds 42
```

The coast has **2,048 water cells out of 4,096**. In `outputs/samples/<timestamp>/`, open
`grid.png` for a preview, `sample_42_000.png` for the heightmap or `sample_42_000.npy` for the
float32 grid. Compare requested and measured properties in `samples.json`.

<details>
<summary>Check the weights, use an existing Python environment or force CPU inference</summary>

The October and December checkpoints share the filename `talus-4.pt`. The December file has SHA-256
`53d3f0540c6ca384a9d2b0d64518115c7c8b034488f3b437f37e705ee5568ec6`.
The ZIP includes `SHA256SUMS.txt` for the rest of the package. Verify the archive itself against
the [published checksums](https://huggingface.co/osfv/talus/blob/main/SHA256SUMS.txt).

If you already have the dependencies, point Python at the bundled source before sampling.
Use `$env:PYTHONPATH = (Resolve-Path ./src).Path` in PowerShell or `export PYTHONPATH="$PWD/src"`
in a POSIX shell. Older samplers and the ONNX denoiser alone give different results.

Add `--device cpu` to force CPU inference. On an RTX 5060 we used PyTorch 2.11 with CUDA 12.8.
Run `python -m nullscape.cli checkpoint-info --checkpoint checkpoints/talus-4.pt` to inspect
the world scale, property statistics and sampler settings without generating a map.

</details>

## What you can control

Set `--archetype` to `coastal`, `mountains`, `hills`, `plateau` or `plains`. Repeat `--prop`
to combine controls. Talus fills in whatever you leave open.

| Talus 4 control | Example | What it asks for |
|---|---|---|
| Water coverage | `--prop water_fraction=0.5` | Half the cells below the waterline |
| Relief | `--prop relief=0.1` | 950 m between the 2nd and 98th elevation percentiles |
| Mean elevation | `--prop mean_elevation=0.1` | An average elevation of 450 m |
| Mean slope | `--prop mean_slope_deg=12` | An average incline of 12° |
| Roughness | `--prop spectral_beta=4` | Smoother terrain as the value increases |

Water coverage rounds to the nearest feasible cell count on the native grid. To place the
shore or protect a path, [lock specific cells](#spatial-editing). The other controls are targets.

Use `--seeds 42,99` for two specific maps or `--seed 42 --n 16` for a batch. For exact replay,
keep the sampler, weights, settings, spatial inputs, batch size, device and precision together.
The browser and Python use different random number generators, so the same seed gives different maps.

## Import a heightmap

For **Unity**, request a mountain tile with 950 m of relief.

```sh
python -m nullscape.cli sample --checkpoint checkpoints/talus-4.pt --archetype mountains --prop relief=0.1 --seeds 4 --formats r16 --unity
```

Import `sample_4_000.r16` as **65 × 65, 16-bit, little-endian**. Set width and length to
**4,032 m** and height to **9,500 m**. Use `footprint_m` from the matching JSON
file because the first and last sample centers sit 63 intervals apart.

For **Unreal** or **Godot**, start with the 16-bit grayscale PNG from the quick start.
The [engine guide](docs/ENGINE_EXPORT.md) covers scale and import settings. To preview
the terrain as a mesh, add `--formats png16,npy,obj` to the sampling command.

> **Place the water plane 500.5 m above the terrain base.** The Python export measures
> heights from that base. The browser's Info file uses Earth elevations, where the same
> waterline sits at 0.5 m. Convert a normalized sample `h` to metres with `9500 * h - 500`.
> Resampling can change the water count.

## Build a larger world

[![One 4.096 km tile in wireframe beside the planet made from 1,984 overlapping tiles.](docs/figures/talus4-readme-planet.jpg)](https://talus.tersalabs.com/#film)

The [trailer](https://talus.tersalabs.com/#film) wraps a 2,048 × 1,024 heightmap around a globe.
Talus generated the terrain. The renderer added materials, lighting and clouds.

Start with a four-by-two mountain range. `stitch` denoises overlapping tiles together so
ridges can cross tile boundaries.

```sh
python -m nullscape.cli stitch --checkpoint checkpoints/talus-4.pt --archetype mountains --tiles-y 2 --tiles-x 4 --no-wrap-x --seed 42
```

The result spans **10.24 × 6.144 km** at 160 × 96 cells. Find `heightmap_16bit.png`,
`heightmap.npy`, `stitch.json` and a SpaceEngine add-on under `outputs/stitched/`.
Omit `--no-wrap-x` to join the east and west edges for a globe.

<details>
<summary>Generate Atlas, the 1,984-tile world from the trailer</summary>

We generated Atlas on an NVIDIA GPU with seed 4 and 31 rows of 64 overlapping tiles.
Leave `--archetype` out to let the sampler lay out continents.

```sh
python -m nullscape.cli stitch --checkpoint checkpoints/talus-4.pt \
    --tiles-y 31 --tiles-x 64 --seed 4 --device cuda --gpu-memory-fraction 0.53 \
    --batch-size 64 --planet-name Atlas --out atlas
```

This larger run uses a fresh `atlas/` folder. The output includes `heightmap.npy` and
a SpaceEngine add-on. The film uses its own renderer.

</details>

### Spatial editing

<details>
<summary>Keep a spawn point flat, preserve a hand-built route or join an existing tile</summary>

To carve a route and a flat starting area, save this as `layout.json` and append
`--layout layout.json` to a `sample` command. Coordinates are `[row, column]` and heights
use the normalized range from 0 to 1. Routes must sit above the waterline.

```json
{
  "routes": [{"points": [[32, 4], [32, 59]], "height": 0.3, "width_cells": 5}],
  "flat_areas": [{"center": [32, 8], "height": 0.3, "radius_cells": 4}]
}
```

- **Keep an existing area** with `--reference terrain.npy --preserve-mask keep.npy`.
  Both grids must match the checkpoint resolution. True cells in a boolean or 0/1 mask
  retain their original float32 heights.
- **Extend a tile eastward** with `--neighbor-west tile.npy --overlap 4`. Use the matching
  flags for north, east or south. Move the tile origin by `(resolution - overlap) * cell_size_m`,
  or 3,840 m here. The strips share heights. Check the slope across the join.

Fixed heights take priority over global targets. Conflicting constraints stop generation.
Inspect the result in your engine before placing gameplay objects.

</details>

## Results

We tested two versions of the Python sampler on **1,419 Earth64 requests** with identical
weights, seeds and controls. The December sampler sharpens ridges and adjusts the shoreline
after denoising. All 1,419 outputs kept the requested water count through 16-bit export.

| Earth64 test | Earlier sampler | December sampler |
|---|---:|---:|
| Mean absolute slope error on 56 mountain maps | 0.600° | **0.081°** |
| Coasts passing the walking check | 84 of 107 | **98 of 107** |
| Average across nine scores | 79.74 / 100 | **80.83 / 100** |

The walking check measures connected ground, slopes and steps. On a separate geographic
test, 155 of 179 coasts passed, up from 144. Playtest routes near narrow inlets and small
islands, which can disappear at this resolution.

On Windows with an **RTX 5060**, one map took **1.90 s**. Batches of 128 reached **6.09 maps/s**.
Both timings exclude checkpoint loading and file writes. Open `docs/talus-4.html` in the ZIP
for an interactive 3D comparison. The ZIP also includes the full model card
(`docs/TALUS4.md`), test requests and measurements.

## How Talus works

A 23-million-parameter U-Net learns to remove noise from heightmaps. It draws the shape
of the land relative to its own relief. The sampler then positions that shape at the
requested elevation. Leave elevation or relief open and the sampler draws the missing
values from training statistics stored with the checkpoint.

The Python preset uses 50 DDIM steps, quadratic spacing and guidance 2. The browser
starts at 25 steps. Both use the same mountain and shoreline corrections. The ONNX
files contain the denoiser alone.

Talus works at the scale of a landscape. At 64 m between samples, a footpath, a narrow
stream or a cliff edge can disappear. The training data measures the surface of Earth,
so it can include trees and buildings.

## Development

- [Build the website](site/README.md) and test the browser sampler against PyTorch.
- [Explore the training pipeline](docs/DEVELOPMENT.md), including checkpoints, recovery and evaluation.
- [Read about Earth64](docs/EARTH_DATA.md) and how geographic splits separate training and test terrain.

## License

The code and model weights use the [Apache License 2.0](LICENSE). The procedural generator
lives in this repository. Copernicus GLO-30 has [separate attribution terms](docs/EARTH_DATA.md).

Earth data and derived examples produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
