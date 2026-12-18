// Parity of the JavaScript sampler with PyTorch: same denoiser (ONNX), same injected noise and conditioning,
// compared against reference samples written by scripts/export_web.py. Run `npm test` after the export.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-node";

import { TalusSampler, parsePrior } from "../src/js/sampler.js";

export function loadModel(name, path, fixturesPath) {
  const dir = new URL(path, import.meta.url);
  const meta = JSON.parse(readFileSync(new URL(`${name}.json`, dir)));
  const bank = readFileSync(new URL(meta.prior.file, dir));
  const prior = parsePrior(bank.buffer.slice(bank.byteOffset, bank.byteOffset + bank.byteLength), meta);
  const refs = fixturesPath ? new URL(fixturesPath, import.meta.url) : new URL("fixtures/", dir);
  const fixtures = JSON.parse(readFileSync(new URL("fixtures.json", refs)));
  assert.equal(fixtures.length, 3);
  const floats = (name) => {
    const b = readFileSync(new URL(name, refs));
    return new Float32Array(b.buffer, b.byteOffset, b.length / 4);
  };
  return { dir, meta, prior, fixtures, floats };
}

export function checkParity({ dir, meta, prior, fixtures, floats }, kind, limit) {
  test(`${meta.name} ${kind} reproduces the PyTorch reference samples`, async (t) => {
    const session = await ort.InferenceSession.create(fileURLToPath(new URL(meta.models[kind].file, dir)),
      { executionProviders: ["cpu"], intraOpNumThreads: 2 });
    t.after(() => session.release());
    const s = new TalusSampler(ort, session, meta, prior);
    for (const f of fixtures) {
      const conditions = { ...f, z: Float32Array.from(f.z), known: Uint8Array.from(f.known) };
      let last;
      const { heights } = await s.sample({
        conditions, noise: floats(`${f.stem}.noise.bin`), steps: f.steps, guidance: f.guidance,
        onStep(i, n, preview) { if (i === n) last = preview.slice(); },
      });
      assert.deepEqual(heights, last);
      const ref = floats(`${f.stem}.heights.bin`);
      assert.equal(heights.length, ref.length);
      let max = 0;
      for (let i = 0; i < ref.length; i++) max = Math.max(max, Math.abs(heights[i] - ref[i]));
      assert.ok(max < limit, `${f.stem}: max |JS - PyTorch| = ${max}`);
      if (s.earth && f.known[s.waterIndex]) {
        const wet = (a) => a.filter((v) => v < meta.world.sea_level).length;
        assert.equal(wet(heights), wet(ref));
      }
    }
  });
}
