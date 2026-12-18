# Talus in the browser

The site runs Talus-4 locally with WebGPU or WebAssembly. The production files
in `public/model/talus-4/` include the FP16 weights, metadata and placement
bank. The browser also applies the [mountain and shoreline corrections](src/js/earth.js).
Serving the site requires only the static files in `dist/`.

## Run locally

Start in `site/` with Node.js 22, as used in [CI](../.github/workflows/site.yml).
The build also needs three [Talus-3 release assets](https://github.com/osfv/talus/releases/tag/v3.0.0)
in `public/model/` so older shared seeds still work. Download them manually or
use the GitHub CLI.

```sh
npm ci --omit=dev
gh release download v3.0.0 --repo osfv/talus --dir public/model --skip-existing --pattern talus-3.fp16.onnx --pattern talus-3.json --pattern talus-3.prior.bin
npm run dev
```

Open [localhost](http://127.0.0.1:4173/). `npm run dev` builds once and starts
the server. After editing `src/`, run `npm run build` in another terminal, then
refresh. Each build replaces `dist/`. Use `npm run serve` to serve an existing build.

## Test

The Pages workflow runs these tests without downloading either FP32 model.

```sh
node --test test/exports.test.mjs test/runtime.test.mjs test/premiere.test.mjs test/requests.test.mjs test/earth.test.mjs
```

The [parity workflow](../.github/workflows/tests.yml) runs
`node --test test/sampler.test.mjs` after exporting Talus-3 and installing
development dependencies. It checks both Talus-3 precisions against that export
and the shipped Talus-4 FP16 model against [December fixtures](test/fixtures/talus-4/).

**Full parity tests** add Talus-4 FP32 from a fresh Python export.
Browser and Python seeds use different random number generators, so each fixture
supplies identical starting noise and terrain controls.

Use a scratch checkout because the exporter rewrites the browser assets.
Extract `talus-4.0.0.zip` from [Hugging Face](https://huggingface.co/osfv/talus/tree/main)
alongside the checkout. Use the December package's weights **and** its `src/`
directory. The October checkpoint has the same filename. The December SHA-256
is `53d3f0540c6ca384a9d2b0d64518115c7c8b034488f3b437f37e705ee5568ec6`.

From `site/`, in PowerShell with a Python 3.12+ virtual environment active,
set `$bundle` to the extracted folder containing `pyproject.toml`.

```powershell
$bundle = (Resolve-Path ../../talus-4).Path
$env:PYTHONPATH = Join-Path $bundle "src"
python -m pip install "$bundle[web]"
npm ci
gh release download v3.0.0 --repo osfv/talus --dir ../checkpoints --skip-existing --pattern talus-3.pt
python ../scripts/export_web.py --checkpoint ../checkpoints/talus-3.pt --out public/model
python ../scripts/export_web.py --checkpoint "$bundle/checkpoints/talus-4.pt" --out public/model/talus-4
npm test
```

Each export writes its FP32 model and `fixtures/` beside its production files.
The tests and `tools/make-hero.mjs` use `onnxruntime-node`, which `npm ci --omit=dev` skips.
