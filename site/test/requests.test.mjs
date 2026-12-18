import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { mapURL, modelFromQuery, sliderRange } from "../src/js/requests.js";

test("new visits default to Earth while unversioned Talus 3 seeds stay on their original model", () => {
  for (const [query, expected] of [
    ["", "4"], ["align", "4"], ["model=3", "3"], ["type=coastal&seed=42", "4"],
    ["type=islands&seed=209", "3"], ["type=hills&seed=742", "3"], ["seed=0", "3"],
    ["model=4&type=hills&seed=742", "4"], ["model=../../danger", "4"],
  ]) assert.equal(modelFromQuery(new URLSearchParams(query)), expected);
});

test("sharing an Earth terrain request preserves its model, explicit zeroes and settings", () => {
  const link = new URL(mapURL("https://talus.tersa.tech/?align", "4",
    { type: "plateau", seed: 0, steps: 50, props: { water_fraction: 0 } },
    [{ key: "water_fraction", q: "water" }, { key: "relief", q: "relief" }]));
  assert.equal(modelFromQuery(link.searchParams), "4");
  assert.equal(link.hash, "#generate");
  assert.equal(link.search, "?model=4&type=plateau&seed=0&steps=50&water=0");
});

test("Earth coverage uses the entire water slider, with a precise halfway tick", () => {
  const meta = JSON.parse(readFileSync(new URL("../public/model/talus-4/talus-4.json", import.meta.url)));
  for (const type of [...meta.archetypes, "any"]) {
    const [lo, mid, hi] = sliderRange(meta, type, "water_fraction");
    assert.equal(lo, 0);
    assert.ok(mid >= 0 && mid <= 1);
    assert.equal(hi, 1);
    assert.equal(Math.round((lo + (hi - lo) * 100 / 200) * 4096), 2048);
  }
});
