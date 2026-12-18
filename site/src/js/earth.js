// Single-map versions of the December Earth sampler's detail.py and water.py.
// Filters work in float64. Like Python, round back to float32 between the passes.
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const percentile = (sorted, p) => {
  const i = p * (sorted.length - 1), j = Math.floor(i);
  return sorted[j] + (i - j) * (sorted[Math.ceil(i)] - sorted[j]);
};

// scipy.ndimage.gaussian_filter defaults to reflection about the outer half-cell.
function gaussian(h, r, sigma) {
  const radius = Math.round(4 * sigma);
  const weights = Float64Array.from({ length: radius + 1 }, (_, i) => Math.exp(-0.5 * (i / sigma) ** 2));
  const sum = 2 * weights.reduce((s, v) => s + v, 0) - 1;
  for (let i = 0; i <= radius; i++) weights[i] /= sum;
  const reflect = (j) => j < 0 ? -j - 1 : j >= r ? 2 * r - j - 1 : j;
  for (const step of [r, 1]) {
    const out = new Float64Array(h.length);
    for (let i = 0; i < h.length; i++) {
      const j = step === 1 ? i % r : Math.floor(i / r), base = i - step * j;
      let total = weights[0] * h[i];
      for (let k = radius; k > 0; k--) {
        total += weights[k] * (h[base + step * reflect(j - k)] + h[base + step * reflect(j + k)]);
      }
      out[i] = total;
    }
    h = out;
  }
  return h;
}

function midBand(h, r) {
  const fine = gaussian(h, r, 0.8), broad = gaussian(h, r, 3);
  return fine.map((x, i) => x - broad[i]);
}

function gradient(h, i, r) {
  const x = i % r;
  const dx = x === 0 ? h[i + 1] - h[i] : x === r - 1 ? h[i] - h[i - 1] : (h[i + 1] - h[i - 1]) / 2;
  const dy = i < r ? h[i + r] - h[i] : i >= h.length - r ? h[i] - h[i - r] : (h[i + r] - h[i - r]) / 2;
  return Math.hypot(dx, dy);
}

function meanSlope(h, world) {
  const scale = world.max_height_m / world.cell_size_m;
  let total = 0;
  for (let i = 0; i < h.length; i++) total += Math.atan(scale * gradient(h, i, world.resolution));
  return total / h.length * 180 / Math.PI;
}

// The centred row and column coordinates are orthogonal. Their individual
// regressions give the least-squares tilt used by both Earth filters.
function tilt(h, r) {
  const mid = (r - 1) / 2, norm = r * r * (r * r - 1) / 12;
  const centre = mean(h);
  let dx = 0, dy = 0;
  for (let i = 0; i < h.length; i++) {
    dx += (i % r - mid) * (h[i] - centre);
    dy += (Math.floor(i / r) - mid) * (h[i] - centre);
  }
  return h.map((_, i) => (dx * (i % r - mid) + dy * (Math.floor(i / r) - mid)) / norm);
}

// Fit the same radial power slope as metrics/quality.py. A separable discrete
// Fourier transform is small at 64x64 and needs no FFT library.
function spectralBeta(h, r) {
  const plane = tilt(h, r), centre = mean(h);
  const window = Float64Array.from({ length: r }, (_, i) => (1 - Math.cos(2 * Math.PI * i / (r - 1))) / 2);
  const cos = window.map((_, i) => Math.cos(2 * Math.PI * i / r));
  const sin = window.map((_, i) => Math.sin(2 * Math.PI * i / r));
  let real = h.map((z, i) => (z - centre - plane[i]) * window[i % r] * window[Math.floor(i / r)]);
  let imag = new Float64Array(h.length);
  for (let pass = 0; pass < 2; pass++) {
    const re = new Float64Array(h.length), im = new Float64Array(h.length);
    for (let y = 0; y < r; y++) for (let k = 0; k < r; k++) {
      let a = 0, b = 0;
      for (let x = 0; x < r; x++) {
        const i = y * r + x, j = x * k % r;
        a += real[i] * cos[j] + imag[i] * sin[j];
        b += imag[i] * cos[j] - real[i] * sin[j];
      }
      // Transpose for the next pass.
      re[k * r + y] = a;
      im[k * r + y] = b;
    }
    real = re;
    imag = im;
  }
  const kmax = Math.floor(0.75 * r / 2);
  const power = new Float64Array(kmax + 1), counts = new Uint32Array(kmax + 1);
  for (let i = 0; i < h.length; i++) {
    const x = i % r, y = Math.floor(i / r);
    const k = Math.round(Math.hypot(Math.min(x, r - x), Math.min(y, r - y)));
    if (k < 2 || k > kmax) continue;
    power[k] += real[i] ** 2 + imag[i] ** 2;
    counts[k]++;
  }
  let sx = 0, sy = 0, sxx = 0, sxy = 0, peak = 0;
  for (let k = 2; k <= kmax; k++) {
    const p = power[k] / counts[k], x = Math.log(k), y = Math.log(p + 1e-12);
    peak = Math.max(peak, p);
    sx += x; sy += y; sxx += x * x; sxy += x * y;
  }
  const n = kmax - 1;
  return peak <= 1e-12 ? 0 : (sx * sy - n * sxy) / (n * sxx - sx * sx);
}

function nearby(mask, r, radius) {
  const out = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) if (mask[i]) {
    const x = i % r, y = Math.floor(i / r);
    for (let j = Math.max(0, y - radius); j <= Math.min(r - 1, y + radius); j++) {
      out.fill(1, j * r + Math.max(0, x - radius), j * r + Math.min(r, x + radius + 1));
    }
  }
  return out;
}

// Extend slopes through an edge by odd reflection, unlike Gaussian smoothing.
function padSlopes(field, r) {
  const w = r + 4, h = new Float64Array(w * w);
  for (let y = 0; y < r; y++) h.set(field.subarray(y * r, (y + 1) * r), (y + 2) * w + 2);
  for (const step of [w, 1]) {
    for (let i = 0; i < w; i++) {
      const left = i * (step === 1 ? w : 1) + 2 * step, right = left + (r - 1) * step;
      for (const d of [step, 2 * step]) {
        h[left - d] = 2 * h[left] - h[left + d];
        h[right + d] = 2 * h[right] - h[right - d];
      }
    }
  }
  return h;
}

const DETAIL = [
  -3,  12, -12,  12,  -3,
  12, -36,  -8, -36,  12,
 -12,  -8, 140,  -8, -12,
  12, -36,  -8, -36,  12,
  -3,  12, -12,  12,  -3,
];

export function restoreMountains(heights, world, relief, slope, beta) {
  const h = Float64Array.from(heights), r = world.resolution, w = r + 4;
  const gain = beta == null ? 0.15 : clamp(0.075 + 0.15 * (spectralBeta(h, r) - beta), 0, 0.19);
  const padded = padSlopes(h, r);
  const lows = Uint8Array.from(h, (z, i) => {
    const x = i % r, y = Math.floor(i / r);
    for (let j = Math.max(0, y - 1); j <= Math.min(r - 1, y + 1); j++) {
      for (let k = Math.max(0, x - 1); k <= Math.min(r - 1, x + 1); k++) if (h[j * r + k] < z) return 0;
    }
    return 1;
  });
  const depressions = nearby(lows, r, 2);
  const delta = h.map((_, i) => {
    const start = Math.floor(i / r) * w + i % r;
    let detail = 0;
    for (let y = 0; y < 5; y++) for (let x = 0; x < 5; x++) {
      detail += DETAIL[y * 5 + x] * padded[start + y * w + x];
    }
    const limit = 0.6 * gradient(h, i, r);
    return clamp(gain * detail / 32, -limit, limit) * (depressions[i] ? 0.25 : 1);
  });
  const offset = mean(delta);
  let result = h.map((z, i) => z + (delta[i] - offset));
  if (relief > 0) {
    const sorted = result.slice().sort(), span = percentile(sorted, 0.98) - percentile(sorted, 0.02);
    if (span > 0) {
      const centre = mean(result), scale = clamp(relief / span, 0.9, 1.1);
      result = result.map((z) => centre + (z - centre) * scale);
    }
  }
  if (slope != null) {
    const band = midBand(result, r), current = meanSlope(result, world);
    const response = (meanSlope(result.map((z, i) => z + 0.1 * band[i]), world) - current) / 0.1;
    if (response > 0) {
      const amount = clamp((slope - current) / response, -0.2, 0.2);
      const adjusted = result.map((z, i) => z + amount * band[i]);
      if (Math.abs(meanSlope(adjusted, world) - slope) < Math.abs(current - slope)) result = adjusted;
    }
  }
  return Float32Array.from(result, (z) => clamp(z, 0, 1));
}

// Keep a clearly separated shelf intact. When residual waves make the boundary
// ambiguous, use the regional slope to rank the lowest cells.
function shoreStrength(h, sea, n) {
  const mismatch = Math.abs(n - h.reduce((s, z) => s + (z < sea), 0));
  if (!mismatch) return 0;
  const sorted = h.slice().sort(), gap = sorted[n] - sorted[n - 1];
  const spread = sorted[Math.floor(3 * n / 4)] - sorted[Math.floor(n / 4)];
  return Math.min(1, mismatch / Math.sqrt(h.length)) * clamp(1 - (gap - spread) * 131070, 0, 1);
}

function coastRank(h, local, world, relief, strength) {
  if (!strength) return h;
  const r = world.resolution, plane = tilt(h, r), regional = gaussian(h, r, r / 8);
  const limit = 12 / world.max_height_m; // Physical relief floor in heightparam.py.
  const span = Math.max(...plane) - Math.min(...plane);
  const scale = Math.min(2, clamp(relief / 2, 0, limit) / (span + 1e-12));
  return h.map((z, i) => {
    const bias = 0.25 * (regional[i] - local[i]) + scale * plane[i];
    return z + strength * (local[i] + limit * Math.tanh(bias / limit) - z);
  });
}

const landDelta = (rise, delta) => delta * rise / (rise + Math.abs(delta) + 1e-12);

function adjustSlope(land, shelf, world, slope) {
  const current = meanSlope(land, world), residual = slope - current, band = midBand(land, world.resolution);
  const probe = land.map((z, i) => (residual < 0 ? -0.5 : 0.5) * landDelta(Math.max(z - shelf, 0), band[i]));
  const change = meanSlope(land.map((z, i) => z + probe[i]), world) - current;
  if (residual * change <= 0) return land;
  const weight = Math.min(1, residual / change);
  return land.map((z, i) => z + weight * probe[i]);
}

// Fit the requested mean with a monotone curve that keeps the shore and p98
// in place. Never amplify a few remaining peaks on nearly submerged maps.
function shapeLand(rise, wet, shelf, target, relief, fit) {
  const p98 = percentile(rise.slice().sort(), 0.98);
  if (!fit || p98 <= 0) return rise.map((z, i) => wet[i] ? 0 : shelf + z);
  const span = relief - shelf, excessScale = Math.min(1, span / p98);
  const base = rise.map((z, i) => wet[i] ? 0 : shelf + Math.max(z - p98, 0) * excessScale);
  const t = rise.map((z) => Math.min(z / p98, 1)), land = new Float64Array(rise.length);
  let low = 1 / 32, high = 32;
  for (let pass = 0; pass < 14; pass++) {
    const scale = Math.sqrt(low * high);
    for (let i = 0; i < land.length; i++) land[i] = base[i] + span * t[i] / (t[i] + scale * (1 - t[i]));
    if (mean(land) > target) low = scale;
    else high = scale;
  }
  return land;
}

export function alignWater(heights, world, n, elevation, relief, slope) {
  const r = world.resolution, sea = world.sea_level, count = heights.length;
  // Keep the requested cell count through a round trip to a 16-bit heightmap.
  const surface = Math.max(0, sea - Math.max(0.5 / world.max_height_m, 1 / 65535));
  const shore = Math.min(1, sea + 1 / 65535);
  if (n <= 0) return heights.map((z) => Math.max(z, shore));
  if (n >= count) return new Float32Array(count).fill(surface);

  const h = Float64Array.from(heights), tail = Math.ceil(0.02 * (count - 1)), pond = n <= tail;
  const local = gaussian(h, r, pond ? 0.75 : 0.6);
  const strength = pond ? 0 : shoreStrength(h, sea, n);
  const rank = pond ? local : coastRank(h, local, world, relief, strength);
  const order = Array.from(rank.keys()).sort((i, j) => rank[i] - rank[j]);
  const wet = new Uint8Array(count);
  for (let i = 0; i < n; i++) wet[order[i]] = 1;
  if (pond) {
    // This local edit operates on the original float32 field in Python.
    const bank = nearby(wet, r, 1), edge = Math.fround(shore);
    return heights.map((z, i) => {
      if (wet[i]) return surface;
      const land = Math.max(z, edge);
      return bank[i] ? (land + edge) / 2 : land;
    });
  }

  const level = (rank[order[n - 1]] + rank[order[n]]) / 2;
  const rise = rank.map((z, i) => {
    let up = Math.max(z - level, 0);
    up += landDelta(up, h[i] - surface - up);
    return up + landDelta(up, 0.75 * strength * (h[i] - local[i]));
  });
  const shelf = shore - surface, target = elevation - surface, fit = count - n > tail && relief > shelf;
  let land = shapeLand(rise, wet, shelf, target, relief, fit);
  if (fit) {
    // Ease the first bank towards a 1:8 grade before refitting inland slopes.
    const edge = gaussian(wet, r, 1), bank = world.cell_size_m / (8 * world.max_height_m);
    land = land.map((z, i) => {
      const up = Math.max(z - shelf, 0);
      return z + Math.min(3 * edge[i], 1) * (bank * Math.tanh(up / bank) - up);
    });
    if (slope != null) land = adjustSlope(land, shelf, world, slope);
    land = shapeLand(land.map((z) => Math.max(z - shelf, 0)), wet, shelf, target, relief, fit);
  }
  return Float32Array.from(land, (z) => Math.min(surface + z, 1));
}
