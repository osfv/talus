// CI exports Talus-3 from source and tests the shipped Talus-4 model against
// frozen December outputs. The local suite also runs earth-fp32.test.mjs.
import assert from "node:assert/strict";
import test from "node:test";
import * as ort from "onnxruntime-node";

import { TalusSampler, normals, rng, schedule } from "../src/js/sampler.js";
import { checkParity, loadModel } from "./parity.mjs";

const legacy = loadModel("talus-3", "../public/model/");
const earth = loadModel("talus-4", "../public/model/talus-4/", "./fixtures/talus-4/");
const { meta, prior } = legacy;

checkParity(legacy, "fp32", 5e-4);
checkParity(legacy, "fp16", 5e-3);
checkParity(earth, "fp16", 1e-4);

test("a late abort cannot publish a completed sample", async () => {
  const controller = new AbortController();
  const s = new TalusSampler(ort, { run: async ({ x }) => ({ v: x }) }, meta, prior);
  await assert.rejects(s.sample({
    steps: 2, signal: controller.signal,
    onStep(i, n) { if (i === n) controller.abort(); },
  }), { name: "AbortError" });
});

test("invalid device output fails before rendering or exporting a corrupt map", async () => {
  const s = new TalusSampler(ort, { run: async () => ({ v: { data: [NaN] } }) }, meta, prior);
  await assert.rejects(s.sample({ steps: 2 }), /invalid/i);
});

test("schedules match the exported Python schedules", () => {
  for (const steps of [12, 25, 50]) assert.deepEqual(schedule({ ...meta, schedules: null }, steps), meta.schedules[steps]);
});

test("placement fills open elevation and relief from maps of the requested type", async () => {
  const s = new TalusSampler(ort, null, meta, prior);
  // The original island demo must keep the same prior selection after adding Earth placement.
  const demo = s.conditions({ archetype: "islands", properties: { water_fraction: 0.62 }, seed: 209 });
  assert.deepEqual([demo.mean, demo.relief], [0.1986290067434311, 0.2808240056037903]);
  assert.deepEqual([...demo.known], [1, 1, 0, 1, 0]);
  const jm = meta.condition_keys.indexOf("mean_elevation"), jr = meta.condition_keys.indexOf("relief");
  const islands = meta.archetypes.indexOf("islands");
  for (let seed = 0; seed < 20; seed++) {
    const c = s.conditions({ archetype: "islands", properties: { water_fraction: 0.6 }, seed });
    assert.equal(c.label, islands);
    assert.ok(c.known[jm] && c.known[jr]);
    const matches = [...prior.labels.keys()].some((i) => prior.labels[i] === islands
      && prior.conditions[i * meta.prior.keys + jm] === Math.fround(c.mean) && prior.conditions[i * meta.prior.keys + jr] === Math.fround(c.relief));
    assert.ok(matches, "placement must come from one island map in the bank");
  }
  const fixed = s.conditions({ properties: { mean_elevation: 0.3, relief: 0.1 } });
  assert.equal(fixed.mean, 0.3);
  assert.equal(fixed.label, meta.archetypes.length);
});

test("the Talus-4 export includes the Earth datum, placement controls and corrected fixtures", () => {
  const { meta, prior, fixtures } = earth;
  assert.match(meta.generator_version, /^earth-/);
  assert.equal(meta.world.datum_offset_m, 500);
  const s = new TalusSampler(ort, null, meta, prior);
  for (const f of fixtures) {
    const properties = Object.fromEntries(meta.condition_keys.flatMap((k, j) => f.known[j] ? [[k, f.raw[j]]] : []));
    const c = s.conditions({ archetype: meta.archetypes[f.label], properties });
    assert.deepEqual([...c.known], f.known);
    assert.deepEqual([...c.z], f.z);
  }
});

test("seeded noise is deterministic and standard normal", () => {
  assert.deepEqual(normals(42, 64), normals(42, 64));
  assert.notDeepEqual(normals(42, 64), normals(43, 64));
  const n = normals(1, 40000), mean = n.reduce((a, b) => a + b) / n.length;
  const sd = Math.sqrt(n.reduce((a, b) => a + (b - mean) ** 2, 0) / n.length);
  assert.ok(Math.abs(mean) < 0.03 && Math.abs(sd - 1) < 0.03, `mean ${mean}, sd ${sd}`);
  const u = rng(5);
  assert.ok(Array.from({ length: 1000 }, u).every((v) => v >= 0 && v < 1));
});
