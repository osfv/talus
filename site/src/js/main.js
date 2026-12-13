import * as X from "./exports.js";
import { TerrainView, drawHeightmap, drawProfile } from "./view.js";

const base = new URL("../", import.meta.url);
const $ = (s) => document.querySelector(s);
const html = document.documentElement;
const REDUCE = matchMedia("(prefers-reduced-motion: reduce)").matches;
const desktop = matchMedia("(min-width: 700px)");

// Fonts first, then the hero; everything else fades in when it scrolls into view.
const ready = () => html.classList.add("is-ready");
setTimeout(ready, 1400);
(document.fonts?.ready ?? Promise.resolve()).then(ready, ready);
const io = new IntersectionObserver((entries) => entries.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: 0.12 });
document.querySelectorAll("section:not(.hero) .reveal").forEach((el) => io.observe(el));

const get = async (path, kind = "json") => { const r = await fetch(new URL(path, base)); if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`); return r[kind](); };
// A stalled texture request must not delay the controls or the generator.
let noise = Uint8Array.from({ length: 64 * 64 }, () => Math.random() * 256);
get("data/bluenoise.bin", "arrayBuffer").then((buf) => {
  if (buf.byteLength !== noise.length) return;
  noise = new Uint8Array(buf);
}).catch(() => {});

// The desktop heading uses the same dithering texture as the terrain.
function ditherHeading() {
  const tile = document.createElement("canvas"), ctx = tile.getContext("2d", { willReadFrequently: true });
  if (!ctx) return;
  tile.width = tile.height = 64;
  const pixels = ctx.createImageData(64, 64);
  for (let i = 0; i < noise.length; i++) pixels.data[i * 4 + 3] = noise[i] < 170 ? 255 : 0;
  ctx.putImageData(pixels, 0, 0);
  $(".noise").style.setProperty("--dither", `url("${tile.toDataURL()}")`);
}

const [meta, build] = await Promise.all([get("model/talus-3.json"), get("build.json")]);
const world = meta.world, N = world.resolution, P = N * N;
const unpack = (buf, i) => Float32Array.from(new Uint16Array(buf, i * P * 2, P), (v) => v / 65535);
const title = (s) => s[0].toUpperCase() + s.slice(1);
const mb = (b) => (b / 1e6).toFixed(b < 1e7 ? 1 : 0);
const firstRun = build.files.model.bytes + build.files.prior.bytes + (navigator.gpu ? build.files.wasm : build.cpu ?? build.files.wasm).bytes;
const firstRunText = `First download ≈${Math.round(firstRun / 1e6)}\u00a0MB.`;

// ---------- 1-bit top-down render (frames strip, and the fallback when WebGL2 is missing)

function topDown(canvas, h, scale = 2) {
  const M = N * scale, ctx = canvas.getContext("2d"), sea = world.sea_level;
  if (!ctx) return;
  const img = ctx.createImageData(M, M);
  if (canvas.width !== M || canvas.height !== M) canvas.width = canvas.height = M;
  const at = (x, y) => h[Math.min(N - 1, Math.max(0, y)) * N + Math.min(N - 1, Math.max(0, x))];
  const L = [-0.55, 0.62, -0.56], length = Math.hypot(...L), k = (world.max_height_m / (world.extent_m / N)) * 1.6;
  for (let y = 0; y < M; y++) for (let x = 0; x < M; x++) {
    const gx = (x + 0.5) / scale - 0.5, gy = (y + 0.5) / scale - 0.5, ix = Math.floor(gx), iy = Math.floor(gy), fx = gx - ix, fy = gy - iy;
    const v = (a, b) => at(ix + a, iy + b);
    const hv = (v(0, 0) * (1 - fx) + v(1, 0) * fx) * (1 - fy) + (v(0, 1) * (1 - fx) + v(1, 1) * fx) * fy;
    let lum;
    if (hv < sea) lum = 0.3 - Math.min(1, (sea - hv) * 12) * 0.26;
    else if ((hv - sea) * world.max_height_m < 6) lum = 1;
    else {
      const dx = (Math.max(sea, v(1, 0)) - Math.max(sea, v(-1, 0))) * k / 2, dy = (Math.max(sea, v(0, 1)) - Math.max(sea, v(0, -1))) * k / 2;
      const l = Math.hypot(dx, 1, dy), d = Math.max(0, (-dx * L[0] + L[1] - dy * L[2]) / l / length);
      lum = 0.05 + 0.95 * Math.pow(d, 1.4);
    }
    const on = lum * 255 > noise[(y & 63) * 64 + (x & 63)], i = (y * M + x) * 4;
    img.data[i] = img.data[i + 1] = img.data[i + 2] = on ? 242 : 4;
    img.data[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function whenVisible(el, start, rootMargin = "0px") {
  const observer = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) return;
    observer.disconnect();
    start();
  }, { rootMargin });
  observer.observe(el);
}

function makeView(canvas, opts) {
  let view, heights;
  const fallback = () => {
    view?.disconnect?.();
    // A canvas that already acquired WebGL cannot switch to a 2D context.
    const flat = canvas.cloneNode(false);
    flat.classList.add("flat");
    flat.removeAttribute("tabindex");
    flat.setAttribute("role", "img");
    flat.setAttribute("aria-label", "Top-down terrain preview");
    canvas.replaceWith(flat);
    canvas = flat;
    view = { set: (h) => topDown(flat, h, 3) };
    if (heights) view.set(heights);
  };
  whenVisible(canvas, () => {
    try {
      view = new TerrainView(canvas, { noise, world, ...opts });
      canvas.addEventListener("webglcontextlost", fallback, { once: true });
      if (heights) view.set(heights);
    } catch (err) {
      console.warn("3D preview unavailable, showing a flat map", err);
      fallback();
    }
  });
  return {
    rotate(enabled) {
      opts.autoRotate = enabled;
      if (view instanceof TerrainView) {
        view.autoRotate = enabled;
        if (enabled) view.kick();
        else if (view.morph) view.set(heights);
      }
    },
    set(h, ms) {
      heights = h;
      canvas.style.visibility = h ? "" : "hidden";
      if (h) view?.set(h, ms);
    },
  };
}

// Stored samples and the step illustrations are optional. A failed image request
// must not prevent generation, sharing or downloads.
async function gallery() {
  const [info, samples] = await Promise.all([get("data/hero.json"), get("data/hero.bin", "arrayBuffer")]);
  const maps = info.map((m, i) => ({ info: m, heights: unpack(samples, i) }));
  const canvas = $("#hero-canvas"), hero = makeView(canvas, { texels: 420, panorama: desktop });
  const samplesEl = $("#samples"), motion = $("#motion");
  let playing = !REDUCE, index = 0;
  const play = (enabled) => {
    playing = enabled;
    hero.rotate(playing);
    motion.textContent = playing ? "Pause" : "Play";
    motion.setAttribute("aria-label", playing ? "Pause terrain gallery" : "Play terrain gallery");
  };
  const showHero = (i, ms) => {
    const m = maps[i];
    index = i;
    hero.set(m.heights, ms);
    $("#hero-caption").textContent = `Talus-3 output: ${m.info.archetype}, seed ${m.info.seed}`;
    for (const [j, button] of buttons.entries()) button.setAttribute("aria-pressed", String(j === i));
  };
  const buttons = maps.map((m, i) => {
    const b = document.createElement("button"), profile = document.createElement("canvas");
    b.type = "button";
    b.setAttribute("aria-controls", "hero-canvas");
    profile.setAttribute("aria-hidden", "true");
    b.append(profile, title(m.info.archetype));
    b.addEventListener("click", () => { play(false); showHero(i, 0); });
    samplesEl.append(b);
    return b;
  });
  whenVisible(samplesEl, () => {
    ditherHeading();
    for (const [i, b] of buttons.entries()) drawProfile(b.querySelector("canvas"), maps[i].heights, N, world.sea_level);
  });
  showHero(0, 0);
  if (!REDUCE) {
    motion.hidden = false;
    play(true);
    motion.addEventListener("click", () => play(!playing));
    canvas.addEventListener("pointerdown", (e) => { if (desktop.matches && e.isPrimary && !e.button) play(false); });
    canvas.addEventListener("keydown", (e) => { if (desktop.matches && e.key.startsWith("Arrow")) play(false); });
    setInterval(() => {
      if (playing && !document.hidden && $("#hero-caption").getBoundingClientRect().bottom > 0) {
        showHero((index + 1) % maps.length, 1100);
      }
    }, 7000);
  }

  const stored = maps[1];
  if (!current && stored) {
    show(stored.heights, { type: stored.info.archetype, props: stored.info.properties, seed: stored.info.seed, steps: stored.info.steps },
      { ...stored.info, stored: true });
    if (!started) {
      const label = query.has("seed") ? "Settings loaded. Generate to see your map." : "Stored sample.";
      status(`${label} ${firstRunText}`);
    }
  }
}

const framesEl = $("#frames");
async function frames() {
  const [info, samples] = await Promise.all([get("data/frames.json"), get("data/frames.bin", "arrayBuffer")]);
  for (const [i, step] of info.frames.entries()) {
    const li = document.createElement("li"), c = document.createElement("canvas"), s = document.createElement("span");
    c.setAttribute("role", "img");
    c.setAttribute("aria-label", `The island after step ${step} of ${info.steps}`);
    s.className = "mono";
    s.textContent = `Step ${step}`;
    li.append(c, s);
    framesEl.append(li);
    await new Promise(requestAnimationFrame);
    topDown(c, unpack(samples, i));
  }
}
whenVisible(framesEl, () => frames().catch(() => { framesEl.hidden = true; }), "160px");

// ---------- generator controls

const TYPES = [["any", "Any"], ...meta.archetypes.map((a) => [a, title(a)])];
const PROPS = [
  { key: "relief", q: "relief", label: "Relief", fmt: (v) => `${Math.round(v * world.max_height_m)} m` },
  { key: "water_fraction", q: "water", label: "Water", fmt: (v) => `${Math.round(v * 100)}%` },
  { key: "mean_slope_deg", q: "slope", label: "Mean slope", fmt: (v) => `${v.toFixed(1)}\u00b0` },
  { key: "mean_elevation", q: "elev", label: "Mean elevation", fmt: (v) => `${Math.round(v * world.max_height_m)} m` },
  { key: "spectral_beta", q: "smooth", label: "Smoothness", fmt: (v) => `\u03b2 ${v.toFixed(2)}` },
];
const STEPS = [[12, "Draft, 12 steps"], [25, "25 steps"], [50, "Best, 50 steps"]];

const segment = (root, name, items, value) => {
  root.innerHTML = "";
  for (const [v, label] of items) {
    const l = document.createElement("label"), input = document.createElement("input"), span = document.createElement("span");
    Object.assign(input, { type: "radio", name, value: String(v), checked: String(v) === String(value) });
    span.textContent = label;
    l.append(input, span);
    root.append(l);
  }
};

// Firefox can reject even the default value of a slider when its min and step
// have long fractional parts. Keep all 200 steps integral in the DOM and
// convert to the model's units for labels, sampling and shared URLs.
const TICKS = 200;
const propsEl = $("#props");
for (const p of PROPS) {
  const row = document.createElement("div");
  row.className = "prop auto";
  row.innerHTML = `<label for="p-${p.q}">${p.label}</label><output id="o-${p.q}" for="p-${p.q}"></output>
    <label class="check"><input type="checkbox" id="a-${p.q}" checked aria-label="Auto ${p.label.toLowerCase()}" /> Auto</label>
    <input type="range" min="0" max="${TICKS}" step="1" id="p-${p.q}" aria-describedby="o-${p.q}" />`;
  propsEl.append(row);
  p.row = row; p.range = row.querySelector('input[type="range"]'); p.auto = row.querySelector('input[type="checkbox"]'); p.out = row.querySelector("output");
  p.range.addEventListener("input", () => { p.auto.checked = false; syncProp(p); });
  p.auto.addEventListener("change", () => syncProp(p, p.auto.checked ? p.mid : undefined));
}

const typeValue = () => $('#types input:checked')?.value ?? "any";
const propValue = (p) => p.lo + (p.hi - p.lo) * p.range.valueAsNumber / TICKS;
function syncProp(p, target) {
  if (target !== undefined) {
    const fraction = (target - p.lo) / (p.hi - p.lo);
    p.range.value = Math.round(Math.max(0, Math.min(1, fraction)) * TICKS);
  }
  p.row.classList.toggle("auto", p.auto.checked);
  p.out.textContent = p.auto.checked ? "" : p.fmt(propValue(p));
  p.range.setAttribute("aria-valuetext", p.auto.checked ? "Auto" : p.out.textContent);
}
function setRanges() {
  const ranges = meta.ranges[typeValue()];
  for (const p of PROPS) {
    const [lo, mid, hi] = ranges[p.key];
    const keep = p.auto.checked || p.lo === undefined ? mid : propValue(p);
    Object.assign(p, { lo, mid, hi: hi - lo > 1e-4 ? hi : lo + 0.01 });
    syncProp(p, keep);
  }
}

function readForm() {
  const type = typeValue(), props = {};
  for (const p of PROPS) if (!p.auto.checked) props[p.key] = propValue(p);
  const seed = $("#seed").valueAsNumber;
  return { type, archetype: type === "any" ? null : type, props, seed, steps: +($('#steps input:checked')?.value ?? 25) };
}

function mapLink(req) {
  const q = new URLSearchParams({ type: req.type, seed: req.seed, steps: req.steps });
  for (const p of PROPS) if (p.key in req.props) q.set(p.q, req.props[p.key]);
  return `${location.origin}${location.pathname}?${q}#generate`;
}

function applyQuery(q) {
  const type = TYPES.some(([t]) => t === q.get("type")) ? q.get("type") : "islands";
  segment($("#types"), "type", TYPES, type);
  segment($("#steps"), "steps", STEPS, [12, 25, 50].includes(+q.get("steps")) ? +q.get("steps") : 25);
  const seed = Number(q.get("seed"));
  $("#seed").value = q.get("seed")?.trim() && Number.isInteger(seed) && seed >= 0 && seed <= 4294967295 ? seed : 209;
  setRanges();
  // Only the landing-page example has a water target. A shared all-Auto island
  // intentionally has no property parameters.
  const example = !["type", "seed", "steps", ...PROPS.map((p) => p.q)].some((key) => q.has(key));
  for (const p of PROPS) {
    const raw = q.get(p.q)?.trim();
    const v = example && p.key === "water_fraction" ? 0.62 : raw ? Number(raw) : NaN;
    p.auto.checked = !Number.isFinite(v);
    syncProp(p, p.auto.checked ? p.mid : v);
  }
}

const query = new URLSearchParams(location.search);
applyQuery(query);
$("#types").addEventListener("change", setRanges);
$("#reroll").addEventListener("click", () => { $("#seed").value = crypto.getRandomValues(new Uint32Array(1))[0] % 1000000; });

// ---------- the current map, its stats and exports

const genView = makeView($("#gen-canvas"), { texels: 520, detail: desktop });
let current = null;

function stats(h) {
  const sorted = Float32Array.from(h).sort(), q = (f) => sorted[Math.min(P - 1, Math.round(f * (P - 1)))];
  let water = 0;
  for (const v of h) if (v < world.sea_level) water++;
  return { relief: (q(0.98) - q(0.02)) * world.max_height_m, water: water / P };
}

function show(heights, req, source) {
  current = { heights, req, source };
  $("#out").hidden = false;
  // A slow sample download may finish during inference. Keep it for Stop without
  // covering the denoising preview that is already on screen.
  if (!busy || !source.stored) genView.set(heights, 0);
  drawHeightmap($("#heightmap"), heights, N);
  const s = stats(heights);
  $("#out-title").textContent = `${req.type === "any" ? "Any terrain" : title(req.type)}, seed ${req.seed}${source.stored ? " (example)" : ""}`;
  $("#out-meta").textContent = `${N} x ${N} cells, ${Math.round(s.relief)} m relief, ${Math.round(s.water * 100)}% water`;
}

const status = (text) => { $("#status").textContent = text; };
const progress = (f) => { $("#progress span").style.width = `${Math.round(f * 1000) / 10}%`; };
status(firstRunText);

// Asks for a star and a like once someone has a map of their own; a dismissal is remembered.
const support = $("#support"), SUPPORT_KEY = "talus.support.dismissed";
const supportDismissed = () => { try { return localStorage.getItem(SUPPORT_KEY) === "1"; } catch { return false; } };
const offerSupport = () => { if (!supportDismissed()) support.hidden = false; };
$("#support-close").addEventListener("click", () => {
  support.hidden = true;
  try { localStorage.setItem(SUPPORT_KEY, "1"); } catch {}
});

async function exportMap(kind, { heights: h, req, source: details }) {
  const stem = `talus-3_${req.type}_${req.seed}`;
  if (kind === "png") X.download(await X.png16(h, N), `${stem}.png`);
  else if (kind === "r16") X.download(X.r16(h, N).blob, `${stem}_${X.unitySize(N)}.r16`);
  else if (kind === "obj") X.download(X.obj(h, N, world), `${stem}.obj`);
  else {
    const files = { png16: { name: `${stem}.png`, resolution: N }, r16: { name: `${stem}_${X.unitySize(N)}.r16`, resolution: X.unitySize(N) },
                    obj: { name: `${stem}.obj`, resolution: N } };
    const source = { model: `${meta.name} ${meta.version}`, generator: "talus.tersa.tech", terrain: req.type,
                     seed: req.seed, steps: req.steps, guidance: meta.sampling.guidance, requested: req.props, ...details };
    X.download(X.sidecar(N, world, files, source), `${stem}.json`);
  }
}

document.querySelectorAll("[data-export]").forEach((btn) => btn.addEventListener("click", async () => {
  if (!current || busy) return;
  try {
    await exportMap(btn.dataset.export, current);
    offerSupport();
  } catch (err) {
    console.error(err);
    status("Export failed. Try another format or browser.");
  }
}));

$("#share").addEventListener("click", async () => {
  if (!current || busy) return;
  const url = mapLink(current.req);
  try { await navigator.clipboard.writeText(url); $("#share").textContent = "Copied"; } catch { prompt("Copy this link", url); }
  setTimeout(() => { $("#share").textContent = "Copy link"; }, 1600);
});

// ---------- generation

const go = $("#go"), stop = $("#stop");
let worker = null, busy = false, started = false, releaseTimer;

function setBusy(value) {
  busy = value;
  go.textContent = busy ? "Stop" : "Generate terrain";
  stop.hidden = !busy;
  for (const button of document.querySelectorAll(".downloads button")) button.disabled = busy;
  progress(0);
}

function release() {
  clearTimeout(releaseTimer);
  worker?.terminate();
  worker = null;
}

function cancel(message = "Stopped") {
  release();
  if (!busy) return;
  setBusy(false);
  $("#backend").textContent = "";
  status(message);
  genView.set(current?.heights);
}

function run(req, allowGPU) {
  const failed = (err, backend) => {
    console.error(err);
    cancel(backend ? "Generation failed. Try Draft quality or another browser."
      : "Couldn’t load the model. Check your connection or try another browser.");
  };
  try {
    worker ??= new Worker(new URL("./generate.worker.js", import.meta.url), { type: "module" });
    const running = worker;
    running.onerror = running.onmessageerror = (event) => {
      if (running === worker) failed(event.message);
    };
    running.onmessage = ({ data }) => {
      if (running !== worker || !busy) return;
      if (data.kind === "loading") {
        progress(data.loaded / data.total);
        status(data.label === "Downloading" ? `Downloading ${mb(data.loaded)} of ${mb(data.total)} MB` : data.label);
      } else if (data.kind === "ready") {
        $("#backend").textContent = data.backend;
        progress(0);
        status(data.backend === "CPU" ? "Running on the CPU. Draft quality is quickest." : "Generating terrain…");
      } else if (data.kind === "step") {
        genView.set(data.preview);
        progress(data.i / data.n);
        status(`Step ${data.i} of ${data.n}`);
      } else if (data.kind === "result") {
        show(data.heights, req, { mean_elevation: data.mean, relief: data.relief });
        setBusy(false);
        status(`Done in ${data.seconds.toFixed(1)} s`);
        offerSupport();
        // Mobile browsers can freeze timers in background tabs. Only keep a
        // warm session while the page is visible and the user is still active.
        if (document.hidden) release();
        else releaseTimer = setTimeout(release, 120000);
        try { history.replaceState(null, "", mapLink(req)); } catch {}
      } else if (data.kind === "error") {
        if (allowGPU && data.backend === "WebGPU") {
          console.warn("WebGPU failed, retrying on the CPU", data.message);
          release();
          $("#backend").textContent = "CPU";
          status("WebGPU stopped. Retrying on the CPU…");
          run(req, false);
        } else failed(data.message, data.backend);
      }
    };
    running.postMessage({ req, meta, build, allowGPU });
  } catch (err) { failed(err); }
}

function generate(event) {
  if (busy || !$("#controls").reportValidity()) return;
  clearTimeout(releaseTimer);
  started = true;
  setBusy(true);
  status("Preparing the model…");
  $("#backend").textContent = "";
  // Stop lives by the preview in the stacked layout and in the control panel on desktop.
  const stacked = matchMedia("(max-width: 1023px)").matches;
  const target = $(stacked ? ".stage" : ".gen-grid");
  const { top, bottom } = target.getBoundingClientRect(), nav = $("header").offsetHeight;
  if (top < nav || bottom > innerHeight) {
    const section = $("#generate");
    const fits = bottom - section.getBoundingClientRect().top + nav <= innerHeight;
    if (stacked || !fits) event?.preventDefault();
    if (fits) section.scrollIntoView();
    else target.scrollIntoView({ block: "end" });
  }
  run(readForm(), !!navigator.gpu);
}

$("#controls").addEventListener("submit", (e) => { e.preventDefault(); if (busy) cancel(); else generate(); });
stop.addEventListener("click", () => cancel());
$("[data-generate]").addEventListener("click", generate);
document.addEventListener("visibilitychange", () => { if (document.hidden && !busy) release(); });
window.addEventListener("pagehide", () => cancel());
go.disabled = false;
window.talusReady = true;
gallery().catch((err) => {
  console.warn("Stored samples unavailable", err);
  $(".hero-view").hidden = true;
});
