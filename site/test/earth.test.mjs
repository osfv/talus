// These regression cases run in CI without ONNX or a model download.
import assert from "node:assert/strict";
import test from "node:test";

import { alignWater, restoreMountains } from "../src/js/earth.js";
import { toUint16 } from "../src/js/exports.js";
import { TalusSampler } from "../src/js/sampler.js";

const world = { resolution: 64, cell_size_m: 64, max_height_m: 9500, sea_level: 500.5 / 9500 };
const meta = {
  world, generator_version: "earth-1.0.0", archetypes: ["coastal", "mountains", "plains"],
  height_param: { kind: "relative", mean_key: "mean_elevation", relief_key: "relief" },
  condition_keys: ["mean_elevation", "relief", "mean_slope_deg", "water_fraction", "spectral_beta"],
  cond_mean: [0, 0, 0, 0, 0], cond_std: [1, 1, 1, 1, 1],
};
const coast = [525 / 9500, 100 / 9500, 3.0, 0.5, 3.5];
const mountain = [2100 / 9500, 0.1, 23, 0, 5.75];
const plain = [600 / 9500, 10 / 9500, 1, 0, 4];
const prior = {
  conditions: Float32Array.from([coast, mountain, ...Array(24).fill(plain)].flat()),
  labels: Uint8Array.from([0, 1, ...Array(24).fill(2)]),
};
const sampler = new TalusSampler(null, null, meta, prior);
const grid = (fn) => Float32Array.from({ length: 4096 }, (_, i) => fn(i % 64, Math.floor(i / 64)));
const wet = (h) => h.filter((v) => v < world.sea_level).length;
function coverage(h, n) {
  assert.ok(h instanceof Float32Array && h.every((v) => v >= 0 && v <= 1));
  assert.equal(wet(h), n);
  assert.equal(toUint16(h).filter((v) => v / 65535 < world.sea_level).length, n);
}

test("coasts and mountains keep the entire selected prior row, respecting explicit controls", () => {
  const c = sampler.conditions({ archetype: "coastal", properties: { mean_elevation: 0.08, relief: 0.02 } });
  assert.deepEqual(c.raw, [0.08, 0.02, ...coast.slice(2)].map(Math.fround));
  const m = sampler.conditions({ archetype: "mountains", properties: { mean_slope_deg: 17 } });
  assert.deepEqual(m.raw, [mountain[0], mountain[1], 17, 0, mountain[4]].map(Math.fround));
  for (const row of [c, m]) assert.ok(row.known.every(Boolean));

  // More than 16 dry rows are nearer to a tiny pond than any wet row.
  const properties = { water_fraction: 1 / 4096 };
  assert.equal(sampler.conditions({ properties }).mean, Math.fround(coast[0]));
  const p = sampler.conditions({ properties, archetype: "plains" });
  assert.equal(p.mean, Math.fround(plain[0]));
  assert.deepEqual([...p.known], [1, 1, 0, 1, 0]);
});

test("water requests validate early and round to the nearest even cell at ties", () => {
  for (const water_fraction of [-0.01, 1.01, Infinity, NaN]) {
    assert.throws(() => sampler.conditions({ properties: { water_fraction } }), /water_fraction/);
  }
  const flat = grid(() => 0.06);
  for (const [requested, n] of [[0, 0], [1, 1], [2.5, 2], [3.5, 4], [83, 83], [2048, 2048], [4095, 4095], [4096, 4096]]) {
    const c = sampler.conditions({ archetype: "coastal", properties: { water_fraction: requested / 4096 } });
    const result = sampler.finish(flat, c);
    coverage(result, n);
    assert.deepEqual(result, sampler.finish(flat, c));
  }
});

test("a one-cell pond leaves distant land unchanged", () => {
  const ramp = grid((x, y) => (530 + (64 * y + x) * 30 / 4095) / 9500);
  const result = alignWater(ramp, world, 1, 545 / 9500, 28.8 / 9500);
  coverage(result, 1);
  assert.ok(result[0] < world.sea_level);
  assert.deepEqual(result.slice(128), ramp.slice(128));
});

// Probe values from the December sampler on these analytic float32 inputs.
// Include edge samples to catch incorrect reflection or filter padding.
const probes = [0, 25, 48, 63, 498, 1787, 2016, 4095];
function compare(h, expected) {
  for (const [i, index] of probes.entries()) {
    assert.ok(Math.abs(h[index] - expected[i]) < 1e-7, `cell ${index}: ${h[index]} vs ${expected[i]}`);
  }
}

test("the Earth64 slope and spectral corrections reproduce the Python mountain filter", () => {
  const h = grid((x, y) => (2100 + 420 * Math.cos(y * Math.PI / 32) + 60 * Math.sin(x * Math.PI / 16)
    + 7.92 * Math.cos(18 * Math.PI * x / 32) + 1.98 * Math.cos(28 * Math.PI * x / 32)) / 9500);
  const out = restoreMountains(h, world, 0.10, 23, 5.75);
  compare(out, [0.267678589, 0.261262774, 0.265604973, 0.264429897, 0.254883677, 0.175040647, 0.177167580, 0.264072806]);
  const properties = { mean_elevation: mountain[0], relief: 0.1, mean_slope_deg: 23, spectral_beta: 5.75 };
  const inferred = sampler.finish(h, sampler.conditions({ properties }));
  assert.deepEqual(inferred, sampler.finish(h, sampler.conditions({ archetype: "mountains", properties })));
  assert.deepEqual(h, sampler.finish(h, sampler.conditions({ archetype: "plains", properties })));
  const old = new TalusSampler(null, null, { ...meta, generator_version: "procedural-1" }, prior);
  assert.deepEqual(h, old.finish(h, old.conditions({ archetype: "mountains", properties })));
  properties.water_fraction = 0.05;
  assert.deepEqual(sampler.finish(h, sampler.conditions({ properties })),
    sampler.finish(h, sampler.conditions({ archetype: "coastal", properties })));
});

test("the regional tilt removes a shallow barrier and preserves the Python coast and inland slopes", () => {
  const h = grid((x, y) => (501.5 + Math.max(x - 31, 0) * 2 + Math.exp(-(((x - 5) / 8) ** 2))
    + Math.min(Math.max((x - 31) / 16, 0), 1) * 8 * Math.sin(x / 1.5) * Math.cos(y / 2.5)) / 9500);
  const result = alignWater(h, world, 1536, 0.0546, 0.0065, 1.5);
  coverage(result, 1536);
  assert.ok(result.every((z, i) => (z < world.sea_level) === (i % 64 < 24)));
  compare(result, [0.052631579, 0.052810680, 0.057332844, 0.058461849, 0.056297645, 0.058368430, 0.053221967, 0.058464568]);
});
