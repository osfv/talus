// Talus in JavaScript: DDIM sampling (eta 0) with classifier-free guidance, v-prediction and relative heights.
// Mirrors nullscape.inference.sampler.TerrainSampler.sample for one map at a time. The denoiser is the ONNX
// export from scripts/export_web.py; `ort` is any ONNX Runtime JavaScript build (web or node).
// Seeds drive a JavaScript PRNG, so a seed here gives a different map than the same seed in the Python CLI.

import { alignWater, restoreMountains } from "./earth.js";

export function rng(seed) {
  // splitmix32 seeding into xoshiro128**, uniform floats in [0, 1)
  let s = seed >>> 0;
  const next32 = () => {
    s = (s + 0x9e3779b9) >>> 0;
    let z = s;
    z = Math.imul(z ^ (z >>> 16), 0x85ebca6b);
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
    return (z ^ (z >>> 16)) >>> 0;
  };
  let a = next32(), b = next32(), c = next32(), d = next32();
  return () => {
    const r = Math.imul(((Math.imul(b, 5) << 7) | (Math.imul(b, 5) >>> 25)), 9) >>> 0;
    const t = b << 9;
    c ^= a; d ^= b; b ^= c; a ^= d; c ^= t;
    d = (d << 11) | (d >>> 21);
    return r / 4294967296;
  };
}

export function normals(seed, n) {
  const u = rng(seed), out = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const r = Math.sqrt(-2 * Math.log(1 - u())), a = 2 * Math.PI * u();
    out[i] = r * Math.cos(a);
    if (i + 1 < n) out[i + 1] = r * Math.sin(a);
  }
  return out;
}

const roundHalfEven = (v) => {
  const f = Math.floor(v), d = v - f;
  return d > 0.5 || (d === 0.5 && f % 2 !== 0) ? f + 1 : f;
};

export function schedule(meta, steps) {
  if (meta.schedules && meta.schedules[steps]) return meta.schedules[steps];
  const T = meta.alphas_cumprod.length, top = Math.sqrt(T - 1), out = [];
  for (let i = 0; i < steps; i++) {
    const t = roundHalfEven((top * (1 - i / (steps - 1))) ** 2);
    if (out[out.length - 1] !== t) out.push(t);
  }
  return out;
}

export function parsePrior(buffer, meta) {
  const { count, keys } = meta.prior;
  return { conditions: new Float32Array(buffer, 0, count * keys), labels: new Uint8Array(buffer, count * keys * 4, count) };
}

export class TalusSampler {
  constructor(ort, session, meta, prior) {
    this.ort = ort;
    this.session = session;
    this.meta = meta;
    this.prior = prior;
    this.keys = meta.condition_keys;
    this.K = this.keys.length;
    this.R = meta.world.resolution;
    this.unknownLabel = meta.archetypes.length;
    this.earth = meta.height_param.kind === "relative" && meta.generator_version?.startsWith("earth-");
    this.waterIndex = this.earth ? this.keys.indexOf("water_fraction") : -1;
    this.coastalLabel = this.waterIndex >= 0 ? meta.archetypes.indexOf("coastal") : -1;
    this.mountainLabel = this.earth && this.R === 64 && meta.world.cell_size_m === 64
      ? meta.archetypes.indexOf("mountains") : -1;
  }

  // Raw request -> model conditioning, including the relative-height placement that Python's
  // TerrainSampler._fill_placement does: unspecified mean elevation / relief come from one of the
  // 16 nearest training maps (ties included), same terrain type if one was requested.
  conditions({ archetype = null, properties = {}, seed = 0 } = {}) {
    const { K, keys, meta } = this, mean = meta.cond_mean, std = meta.cond_std;
    const label = archetype == null ? this.unknownLabel : meta.archetypes.indexOf(archetype);
    if (label < 0) throw new Error(`unknown terrain type ${archetype}`);
    // Match NumPy's float32 conditioning for Earth while preserving legacy browser seeds.
    const raw = this.earth ? Float32Array.from(mean) : Float64Array.from(mean), known = new Uint8Array(K);
    const jw = this.waterIndex;
    for (const [key, value] of Object.entries(properties)) {
      const j = keys.indexOf(key);
      if (j < 0) throw new Error(`unknown property ${key}`);
      if (this.earth && value != null && !Number.isFinite(value)) throw new Error(`${key} must be finite`);
      if (value == null || !Number.isFinite(value)) continue;
      if (j === jw && (value < 0 || value > 1)) throw new Error("water_fraction must be between 0 and 1");
      raw[j] = value;
      known[j] = 1;
    }
    const normalize = (value, j) => this.earth
      ? Math.fround(Math.fround(value - mean[j]) / std[j]) : (value - mean[j]) / std[j];
    const jm = keys.indexOf(meta.height_param.mean_key), jr = keys.indexOf(meta.height_param.relief_key);
    if (!(known[jm] && known[jr]) || (label === this.coastalLabel && !known[jw])) {
      const { conditions: bc, labels: bl } = this.prior, n = bl.length;
      let cand = [];
      for (let i = 0; i < n; i++) if (label === this.unknownLabel || bl[i] === label) cand.push(i);
      if (!cand.length) throw new Error("the placement bank has no maps of this terrain type");
      if (jw >= 0 && known[jw] && raw[jw] > 0) {
        const wet = cand.filter((i) => bc[i * K + jw] > 0);
        if (wet.length) cand = wet;
      }
      if (known.some(Boolean)) {
        const d = cand.map((i) => {
          let s = 0;
          for (let j = 0; j < K; j++) if (known[j]) {
            const diff = normalize(bc[i * K + j], j) - normalize(raw[j], j);
            s = this.earth ? Math.fround(s + Math.fround(Math.fround(diff) ** 2)) : s + diff * diff;
          }
          return s;
        });
        const cutoff = [...d].sort((a, b) => a - b)[Math.min(15, d.length - 1)];
        cand = cand.filter((_, k) => d[k] <= cutoff);
      }
      const pick = cand[Math.floor(rng(seed ^ 0x51ed270b)() * cand.length)];
      // Earth coasts and mountains keep the chosen row's shape controls together.
      const paired = bl[pick] === this.coastalLabel || bl[pick] === this.mountainLabel;
      for (let j = 0; j < K; j++) if (!known[j] && (paired || j === jm || j === jr)) {
        raw[j] = bc[pick * K + j];
        known[j] = 1;
      }
    }
    const z = new Float32Array(K);
    for (let j = 0; j < K; j++) z[j] = known[j] ? normalize(raw[j], j) : 0;
    return { z, known, label, mean: raw[jm], relief: raw[jr], raw: Array.from(raw) };
  }

  decode(x, mean, relief, out) {
    const hp = this.meta.height_param, r = Math.max(relief, hp.relief_floor) / hp.scale;
    for (let i = 0; i < x.length; i++) out[i] = Math.min(1, Math.max(0, mean + x[i] * r));
    return out;
  }

  finish(heights, c) {
    if (!this.earth) return heights;
    const { world, cond_mean, cond_std } = this.meta;
    const value = (j) => c.known[j] ? c.raw?.[j] ?? Math.fround(c.z[j] * cond_std[j] + cond_mean[j]) : null;
    const slope = value(this.keys.indexOf("mean_slope_deg")), water = value(this.waterIndex);
    // For unlabelled terrain, Earth64 classifies coasts before mountains.
    const implicit = c.label === this.unknownLabel && (water == null || water < Math.fround(0.05))
      && c.relief >= Math.fround(600 / world.max_height_m);
    if (this.mountainLabel >= 0 && (c.label === this.mountainLabel || implicit)) {
      heights = restoreMountains(heights, world, c.relief, slope, value(this.keys.indexOf("spectral_beta")));
    }
    if (water != null) heights = alignWater(heights, world, roundHalfEven(water * heights.length), c.mean, c.relief, slope);
    return heights;
  }

  // Returns heights [R*R] in [0, 1]. onStep(i, n, previewHeights, noisyHeights) sees the predicted clean map
  // and the current noisy sample (both decoded to heights) after every step; return false from it (or abort
  // `signal`) to stop early.
  async sample({ archetype = null, properties = {}, seed = 0, steps = null, guidance = null, noise = null,
                 conditions = null, onStep = null, signal = null } = {}) {
    const { ort, meta, K, R } = this, P = R * R;
    steps = steps ?? meta.sampling.steps;
    guidance = guidance ?? meta.sampling.guidance;
    const c = conditions ?? this.conditions({ archetype, properties, seed });
    const ts = schedule(meta, steps), ab = meta.alphas_cumprod, clip = meta.x0_clip;
    const guided = guidance !== 1, B = guided ? 2 : 1;
    const x = noise ? Float32Array.from(noise) : normals(seed, P);
    const xIn = new Float32Array(B * P), tIn = new Float32Array(B), cond = new Float32Array(B * K);
    const knownIn = new Float32Array(B * K), label = new Int32Array(B);
    cond.set(c.z);
    for (let j = 0; j < K; j++) knownIn[j] = c.known[j];
    label[0] = c.label;
    if (guided) { cond.set(c.z, K); label[1] = this.unknownLabel; }
    const x0 = new Float32Array(P), preview = new Float32Array(P), noisy = new Float32Array(P);
    let heights;
    const checkStopped = () => {
      if (signal?.aborted) throw new DOMException("Generation stopped", "AbortError");
    };
    for (let i = 0; i < ts.length; i++) {
      checkStopped();
      const a = ab[ts[i]], aPrev = i + 1 < ts.length ? ab[ts[i + 1]] : 1;
      xIn.set(x);
      if (guided) xIn.set(x, P);
      tIn.fill(ts[i]);
      const out = await this.session.run({
        x: new ort.Tensor("float32", xIn, [B, 1, R, R]), t: new ort.Tensor("float32", tIn, [B]),
        cond: new ort.Tensor("float32", cond, [B, K]), known: new ort.Tensor("float32", knownIn, [B, K]),
        label: new ort.Tensor("int32", label, [B]),
      });
      const v = out.v.data, sa = Math.sqrt(a), sb = Math.sqrt(1 - a), sap = Math.sqrt(aPrev), sbp = Math.sqrt(1 - aPrev);
      for (let p = 0; p < P; p++) {
        const vp = guided ? v[P + p] + guidance * (v[p] - v[P + p]) : v[p];
        if (!Number.isFinite(vp)) {
          out.v.dispose?.();
          throw new Error("The model returned invalid heights.");
        }
        const x0p = Math.min(clip, Math.max(-clip, sa * x[p] - sb * vp));
        const eps = (x[p] - sa * x0p) / sb;
        x0[p] = x0p;
        x[p] = sap * x0p + sbp * eps;
      }
      out.v.dispose?.();
      checkStopped();
      if (i + 1 === ts.length) {
        heights = this.finish(this.decode(x, c.mean, c.relief, new Float32Array(P)), c);
        if (onStep) await onStep(i + 1, ts.length, heights.slice(), heights.slice());
      } else if (onStep && (await onStep(i + 1, ts.length, this.decode(x0, c.mean, c.relief, preview),
                                         this.decode(x, c.mean, c.relief, noisy))) === false) break;
    }
    checkStopped();
    return { heights: heights ?? this.decode(x, c.mean, c.relief, new Float32Array(P)), conditions: c, steps: ts.length };
  }
}
