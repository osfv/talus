// Generate the six examples with the browser sampler. --legacy targets the procedural gallery.
// Use --try 3 for a separate file with three adjacent seeds per terrain type.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-node";

import { TalusSampler, parsePrior } from "../src/js/sampler.js";

const earth = !process.argv.includes("--legacy");
const HERO = earth ? [
  { archetype: "mountains", seed: 4 },
  { archetype: "coastal", seed: 42, properties: { water_fraction: 0.5 }, frames: true },
  { archetype: "hills", seed: 301 }, { archetype: "plateau", seed: 118 },
  { archetype: "plains", seed: 603 }, { archetype: "coastal", seed: 731, properties: { water_fraction: 0.8 }, title: "High tide" },
] : [
  { archetype: "ridges", seed: 106 }, { archetype: "islands", seed: 209, properties: { water_fraction: 0.62 }, frames: true },
  { archetype: "mountains", seed: 313 }, { archetype: "hills", seed: 504 }, { archetype: "mesas", seed: 407 },
  { archetype: "plains", seed: 603 },
];
const STEPS = 25, FRAMES = [1, 3, 6, 10, 16, 25];

const model = new URL(earth ? "../public/model/talus-4/" : "../public/model/", import.meta.url);
const data = new URL(earth ? "../src/data/talus-4/" : "../src/data/", import.meta.url);
const meta = JSON.parse(readFileSync(new URL(earth ? "talus-4.json" : "talus-3.json", model)));
const buffer = readFileSync(new URL(meta.prior.file, model));
const prior = parsePrior(buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength), meta);
const session = await ort.InferenceSession.create(fileURLToPath(new URL(meta.models[earth ? "fp16" : "fp32"].file, model)), { intraOpNumThreads: 4 });
const sampler = new TalusSampler(ort, session, meta, prior);
const u16 = (h) => Uint16Array.from(h, (v) => Math.round(Math.min(1, Math.max(0, v)) * 65535));
const tries = process.argv.includes("--try") ? +process.argv[process.argv.indexOf("--try") + 1] : 0;

mkdirSync(data, { recursive: true });
const maps = [], info = [];
for (const entry of HERO) {
  const seeds = tries ? Array.from({ length: tries }, (_, i) => entry.seed + i) : [entry.seed];
  for (const seed of seeds) {
    const frames = [];
    const t0 = performance.now();
    const { heights, conditions } = await sampler.sample({
      archetype: entry.archetype, properties: entry.properties || {}, seed, steps: STEPS, guidance: 2,
      onStep: entry.frames && !tries ? (i, n, preview) => { if (FRAMES.includes(i)) frames.push(u16(preview)); } : null,
    });
    maps.push(u16(heights));
    info.push({ archetype: entry.archetype, title: entry.title, seed, properties: entry.properties || {}, steps: STEPS, guidance: 2,
                mean_elevation: conditions.mean, relief: conditions.relief });
    console.log(`${entry.archetype} seed ${seed}: relief ${(conditions.relief * meta.world.max_height_m).toFixed(0)} m, ${((performance.now() - t0) / 1000).toFixed(1)} s`);
    if (frames.length) {
      frames[frames.length - 1] = maps.at(-1);
      writeFileSync(new URL("frames.bin", data), Buffer.concat(frames.map((f) => Buffer.from(f.buffer))));
      writeFileSync(new URL("frames.json", data), JSON.stringify({ archetype: entry.archetype, seed, steps: STEPS, frames: FRAMES }));
    }
  }
}
const out = tries ? "hero-try" : "hero";
writeFileSync(new URL(`${out}.bin`, data), Buffer.concat(maps.map((m) => Buffer.from(m.buffer))));
writeFileSync(new URL(`${out}.json`, data), JSON.stringify(info, null, 1));
console.log(`wrote ${new URL(`${out}.bin`, data).pathname} (${maps.length} maps)`);
