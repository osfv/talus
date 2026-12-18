# Developing Talus

Use a repository checkout for training, evaluation and site development. For the December
Talus 4 sampler and weights, follow the [quick start](../README.md#quick-start).

<details>
<summary>Set up the repository, train a model and manage checkpoints</summary>

### Setup on Windows

Keep the virtual environment outside synced folders such as OneDrive. Run these commands from the repository root.

```powershell
py -3.13 -m venv "$env:USERPROFILE\.venvs\nullscape"
& "$env:USERPROFILE\.venvs\nullscape\Scripts\Activate.ps1"
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e .[dev]
```

Data lands in `data/` and runs in `runs/`. Override the paths with `NULLSCAPE_DATA_ROOT` and
`NULLSCAPE_RUNS_ROOT`.

### Workflow

Replace `<run>` and `...` with your run folder name and checkpoint path before running these examples.

```bash
# 1. Procedural datasets (deterministic, parallel)
nullscape gen-dataset --config configs/dataset/smoke.yaml              # 512 maps, sanity
nullscape gen-dataset --config configs/dataset/base64.yaml --workers 8 # 50k, 64x64
nullscape gen-dataset --config configs/dataset/base128.yaml            # 50k, 128x128

# 2. Inspect a dataset
nullscape viz --dataset base64 --split val --n 36 --out reports/base64

# 3. Train
nullscape train --config configs/train/smoke.yaml                      # tiny sanity run
nullscape train --config configs/train/diffusion64.yaml                # the Talus-1 recipe
nullscape train --config configs/train/diffusion64.yaml --set train.lr=1e-4
nullscape train --config configs/train/diffusion64.yaml \
    --resume runs/<run>/checkpoints/last.pt
tensorboard --logdir runs

# 4. Sample from a checkpoint (self-contained: weights + world + normalization)
nullscape sample --checkpoint talus-3 --n 16
nullscape sample --checkpoint ... --archetype islands \
    --prop relief=0.3 --prop water_fraction=0.4   # any subset of properties

# 5. Evaluate against held-out procedural data (noise-floor protocol)
nullscape evaluate --checkpoint ... --n 1000 \
    --modes conditional,label_only,unconditional \
    --guidance-sweep 1,1.5,2,3 --out reports/eval

# 6. Per-checkpoint visual artifacts (grids, 3D, spectra, histograms, adherence,
#    memorization, fixed-seed progression) -> artifacts/<run>/index.md
nullscape artifacts --run runs/<run>                 # render all step_*.pt snapshots
nullscape artifacts --run runs/<run> --watch         # follow a live run
nullscape sampler-sweep --checkpoint ... --out reports/sweep   # choose steps/spacing/eta/guidance

# 7. Side-by-side figures and engine exports
nullscape compare --checkpoint ... --n 6 --seeds 3 --out reports/compare
nullscape export --dataset base64 --index 123 --unity --out exports/
```

To fine-tune from the released weights, set `train.init_from: checkpoints/talus-3.pt` in a training
config. Release checkpoints contain the EMA weights only, which then seed both the raw and EMA copies.

### Checkpoints

```bash
nullscape checkpoints --limit 5
nullscape checkpoint-info --checkpoint talus-3
nullscape release-checkpoint --checkpoint runs/<run>/checkpoints/step_0012000.pt \
    --out checkpoints/my-model.pt --name My-Model --version 1.0.0
```

Checkpoint arguments accept an alias (`talus-3`, `talus-3.1`, plus `talus-1`, `talus-1.1` and `talus-2` on the
machine that trained them), a `.pt` file, or a run folder. Sampling a run folder prefers `best.pt`,
then `last.pt`, then its last numbered snapshot. `train --resume` prefers `last.pt`.

Load checkpoints only from sources you trust. The loader uses `torch.load(weights_only=True)`
and allows NumPy arrays for the training RNG state. `release-checkpoint` saves EMA weights,
configs and dataset statistics. It omits the optimizer, raw weights, training state and local paths.

### Sampling details

`--seed` sets a batch's root seed. Use `--seeds` for per-map seeds. Sample metadata includes
`sample_seed` for replay with the same checkpoint, properties, sampling settings, and spatial inputs.
The number of explicit seeds determines `--n` unless you supply a matching count. `--no-previews` skips
the grid and inspection plots but keeps exports and metadata.

Without `--out`, sampling creates a timestamped folder under `outputs/samples`. Sample, evaluate,
compare, sampler-sweep, and benchmark-sampling commands reject non-empty output folders. A
`.nullscape-output` marker reserves each folder. Choose a fresh folder for a new attempt.

Sampling, evaluation, comparison, sweeps, and timing support `--device cpu|cuda` and
`--gpu-memory-fraction` (default 0.6). Input errors include suggested corrections where available. Add
`--debug` for a traceback. Training rejects unknown option names and invalid step counts before
loading the dataset or allocating GPU memory.

Checkpoints carry a `sampling` preset. Older ones default to 50 quadratic DDIM steps, guidance 2,
eta 0. Explicit CLI options override the preset. A guidance interval uses normalized noise timesteps.
Zero is clean and one is noisy. Outside the interval, guidance is 1. The default `[0,1]` keeps full guidance.

</details>

<details>
<summary>Queue experiments, resume training and compare models</summary>

### Experiment queue

`nullscape queue` runs matched experiments one stage at a time, each in its own process, so GPU
memory is released between stages.

```powershell
nullscape queue --plan configs/queue/talus31.yaml --check    # list stages without running them
nullscape queue --plan configs/queue/talus31.yaml            # rerun the same command to continue
nullscape queue --plan configs/queue/talus31.yaml --status   # progress, from any terminal
```

The queue preflights each recipe, evaluates the baseline once on VAL, then trains, evaluates, and
builds a comparison page for each experiment in order. Output goes to `reports/queues/<name>/`.
It includes `summary.md` (VAL table with mountains/ridges/plains ratios and links),
`comparisons/<experiment>/index.html`, `evaluations/`, `logs/`, and a snapshot of each training config
taken when the queue started. It does not select a winner, promote a checkpoint, or touch TEST.

- **Ctrl+C** pauses the run. Training saves a recovery checkpoint first. Rerun the same command and
  training resumes exactly where it stopped. A crash or power cut resumes from the last periodic
  checkpoint.
- **A failed stage** stops the queue (log path in the error). Fix the cause, then add
  `--retry-failed`. Training retries resume from their latest checkpoint.
- Editing the plan after the queue starts is rejected. Use a new `--out`.
- Don't run another GPU job alongside the queue.

`train --dry-run` checks three forward/backward/optimizer/EMA steps, including optimizer-state memory,
without creating a run or writing a checkpoint.

### Training recovery

Checkpoints are written atomically (a crash mid-save leaves the previous file intact) and carry the
full training state, including the scheduler, RNG, batch sampler and best score. Resume with
`train --config <same config> --resume <run folder or last.pt>`. Resuming continues in a new run
folder. The source run stays intact. Resume refuses a changed dataset, model, seed, or training
recipe. Use `train.init_from` for intentional changes. Older checkpoints without this state need
`--allow-inexact-resume`. Ctrl+C during training finishes the current step, saves `last.pt`, and
prints the resume command. A second Ctrl+C stops immediately. Each run writes `status.json` (running,
completed, interrupted or failed).

`last.pt` is refreshed every `train.recovery_every` steps (default 1000), and always before that
step's previews and evaluation. Numbered `step_*.pt` snapshots still follow `checkpoint_every`. If a
failure happens outside the weight update (for example running out of GPU memory while previewing),
the trainer saves the completed step before exiting.

### Comparing two models

```powershell
nullscape comparison-report --baseline <evaluation A> --candidate <evaluation B> `
    --baseline-name Talus-2 --candidate-name Talus-3 --out reports/compare_talus3
```

Use `evaluate` output folders (fully conditioned mode) or official artifact step folders such
as `benchmarks/v2/talus2/artifacts_official/step_0010000`. Both must use the same dataset, split,
reference halves, requests, seeds and sampler settings.

The self-contained `index.html` shows both terrains in synchronized 3D views, whole-set metric changes,
spectra, slope distributions, and a gallery of representative cases, the candidate's worst control
adherence, and its largest regressions. It samples nothing and works offline.

```powershell
nullscape sampler-sweep --checkpoint <checkpoint> --n 500 --steps-list 50,25 --spacings quadratic --etas 0 --guidances 2 --guidance-intervals 0:1,0.05:0.8 --out reports/new_sweep
nullscape evaluate --checkpoint <checkpoint> --n 500 --repeat-seeds 0,1,2 --out reports/new_eval
nullscape compare --checkpoint <checkpoint> --blind --out reports/new_blind
nullscape benchmark-sampling --checkpoint <checkpoint> --batches 1,32,64,128 --out reports/new_perf
```

Evaluation includes fully conditioned, label-only, unconditional, and each property-only request by
default. Gameplay results measure fixed-endpoint reachability, route width, bottlenecks, and flat
combat space, separately from the frozen scorecard. Keep the blind comparison's `blind_key.json` away
from reviewers. Speed measurements belong to the measured checkpoint. Pass
`--perf-json .../performance.json` to `benchmarks/v2/score_test.py` or leave speed unmeasured. The
first sampler-sweep configuration is the regression-gate baseline.

</details>

<details>
<summary>Build datasets, run the website and test the project</summary>

### Real terrain (Talus-4 data)

`nullscape.data.earth` builds datasets from the Copernicus GLO-30 elevation model in the standard
dataset format. It needs `tifffile` (`pip install -e .[earth]`).

```powershell
python -m nullscape.data.earth tiles --config configs/dataset/earth64_sample.yaml
python -m nullscape.data.earth build --config configs/dataset/earth64_sample.yaml --workers 2
```

Train, validation and test are split by geographic region. Downloads go to
`%LOCALAPPDATA%\nullscape\dem_cache` and are refused above `--max-gb`. Anything shared from this data
must carry the Copernicus attribution. See the data and sampler notes in
[docs/EARTH_DATA.md](EARTH_DATA.md).

The Modal pilot measures 100 fine-tuning steps on an RTX PRO 6000 with a staged copy
of Earth64. The separate `configs/dataset/game64.yaml` experiment covers
512 m at 8 m per cell. Existing checkpoints retain their original scale.

### Website (talus.tersa.tech)

See the [website guide](../site/README.md) to build the browser generator and compare
its output with PyTorch. The two samplers use different random number generators.
The parity tests supply the same noise and controls to both.

### Playable demo

`demo/nullscape-demo.html` is a self-contained first-person "daily run" through 30 maps generated by
Talus-1. Open it in a browser (WebGL2). The date picks the daily map, cyan beacons mark the walkable
route, and a pillar of light marks the goal. Rebuild it with `python demo/build_demo.py`.

### Layout

```
configs/dataset/    dataset build configs (smoke, base64, base128, earth, game64)
configs/train/      training recipes (smoke, diffusion64, Talus-2/3/3.1 fine-tunes)
configs/queue/      experiment queue plans
benchmarks/         TEST scoring scripts, results and scorecards
docs/               model reports, dataset/evaluation/export docs, blog posts
src/nullscape/
  world.py          WorldSpec: physical meaning of normalized heightmaps
  terrain/          noise, erosion, archetypes, generate()
  metrics/          per-map quality metrics, traversability, distribution distances
  data/             dataset build (multiprocessing), storage, splits, real-terrain builder
  models/           UNet, GaussianDiffusion, EMA, height parameterization
  train/            training loop, recovery, experiment queue
  inference/        TerrainSampler (checkpoint -> heightmaps), spatial constraints
  eval/             evaluation protocol, artifacts, comparison pages, timing
  viz/              hillshade/color/traversability/3D rendering
  export/           png16 / r16 / npy / OBJ engine exports
  utils/            config, seeds, run tracking, paths, checkpoint loading
tests/              pytest suite (CPU)
```

### Reproducibility

- Every procedural map is a pure function of `(seed, index, world, generator config)` via
  `np.random.SeedSequence([seed, index])`, identical regardless of worker count or order.
- Each dataset manifest records the resolved config and its sha256, the generator version, git commit
  and dirty flag, and library versions.
- Each training run gets `runs/<timestamp>_<name>/` with `config.yaml`, `env.json`, `model.json`,
  `metrics.jsonl`, TensorBoard events, samples, eval reports, and checkpoints.
- Checkpoints contain U-Net and diffusion configs, EMA weights, the dataset's world spec,
  condition keys, train-split normalization stats and archetypes, so sampling needs no data on disk.

### Testing

```bash
python -m pytest                 # full suite (CPU)
python -m pytest -m "not slow"   # skip the end-to-end train/eval tests
```

</details>
