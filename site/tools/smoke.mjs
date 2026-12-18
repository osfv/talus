// Headless browser check over the Chrome DevTools Protocol (no extra packages): loads the page, reports
// console errors, optionally runs one generation, and saves screenshots.
// usage: node tools/smoke.mjs --url http://127.0.0.1:4173/ [--browser path] [--generate] [--width 1440] [--out dir]
// Add --check to exercise responsive layouts, the gallery, shared requests, cancellation and graphics failures without inference.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i < 0 ? d : process.argv[i + 1]; };
const has = (k) => process.argv.includes(`--${k}`);
const url = arg("url", "http://127.0.0.1:4173/"), width = +arg("width", 1440), height = +arg("height", 900);
const browser = arg("browser", "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"), out = arg("out", join(tmpdir(), "talus-smoke"));
mkdirSync(out, { recursive: true });
const profile = mkdtempSync(join(tmpdir(), "talus-cdp-"));
const proc = spawn(browser, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
  "--enable-unsafe-webgpu", "--no-first-run", "--disable-extensions", "--disable-background-networking",
  "--disable-sync", "--no-default-browser-check", `--window-size=${width},${height}`,
  ...(arg("hostmap") ? [`--host-resolver-rules=MAP ${arg("hostmap")}`] : []), "about:blank"], { stdio: "ignore", windowsHide: true });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let ws, id = 0;
const pending = new Map(), logs = [];
const exited = new Promise((resolve) => proc.once("close", resolve));
let launchError;
proc.once("error", (err) => { launchError = err; });

async function connect() {
  let target;
  for (let i = 0; i < 50 && !target; i++) {
    await sleep(200);
    if (launchError) throw launchError;
    try {
      const port = parseInt(readFileSync(join(profile, "DevToolsActivePort"), "utf8"), 10);
      const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      target = pages.find((t) => t.type === "page");
    } catch {}
  }
  assert.ok(target, "browser did not start");
  ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve);
    ws.addEventListener("error", reject);
  });
  ws.addEventListener("message", (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
    if (m.method === "Runtime.consoleAPICalled") logs.push(`${m.params.type}: ${m.params.args.map((a) => a.value ?? a.description).join(" ")}`);
    if (m.method === "Runtime.exceptionThrown") logs.push(`exception: ${m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text}`);
    if (m.method === "Log.entryAdded") logs.push(`${m.params.entry.level}: ${m.params.entry.text} ${m.params.entry.url ?? ""}`);
  });
}
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const evaluate = async (expression) => {
  const { result, error } = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  if (error || result.exceptionDetails) throw new Error(error?.message ?? result.exceptionDetails.exception?.description);
  return result.result.value;
};
const shot = async (name, full = false) => {
  const metrics = full ? await send("Page.getLayoutMetrics") : null;
  const clip = full ? { x: 0, y: 0, width, height: Math.ceil(metrics.result.cssContentSize.height), scale: 1 } : undefined;
  const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: full, ...(clip ? { clip } : {}) });
  writeFileSync(join(out, name), Buffer.from(r.result.data, "base64"));
};

async function checkControls() {
  const resources = await evaluate('performance.getEntriesByType("resource").map((entry) => entry.name)');
  const assets = resources.map((name) => new URL(name));
  const revision = assets.find((asset) => asset.pathname.endsWith("/css/site.css"))?.searchParams.get("v");
  assert.ok(revision, "the stylesheet needs a cache revision");
  for (const path of ["js/main.js", "js/exports.js", "js/view.js", "build.json"]) {
    const asset = assets.find((item) => item.pathname.endsWith("/" + path));
    assert.equal(asset?.searchParams.get("v"), revision, `${path} should load with the stylesheet's revision`);
  }

  // A phone in landscape gets the wider gallery, but its high device pixel
  // ratio shouldn't turn the preview into a desktop-sized drawing buffer.
  await send("Emulation.setTouchEmulationEnabled", { enabled: true });
  await send("Emulation.setDeviceMetricsOverride", { width: 844, height: 390, deviceScaleFactor: 3, mobile: true });
  const small = await evaluate(`(async () => {
    document.querySelector("#gallery").scrollIntoView({ behavior: "instant" });
    for (let i = 0; i < 4; i++) await new Promise(requestAnimationFrame);
    const hero = document.querySelector("#hero-canvas");
    const motion = document.querySelector("#motion");
    if (!motion.hidden) motion.click();
    return hero.width * hero.height <= 601000 && (motion.hidden || motion.textContent === "Play");
  })()`);
  assert.ok(small, "a landscape phone should have a bounded, pausable preview");
  await send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 2, mobile: true });
  const portrait = await evaluate(`(async () => {
    const $ = (s) => document.querySelector(s);
    for (let i = 0; i < 4; i++) await new Promise(requestAnimationFrame);
    const samples = [...document.querySelectorAll("#samples button")];
    const hero = $("#hero-canvas"), box = hero.getBoundingClientRect();
    const seed = $("#seed").value;
    for (const button of samples) {
      const rect = button.getBoundingClientRect();
      if (rect.width < 44 || rect.height < 44 || rect.x < 0 || rect.right > innerWidth || rect.top < box.bottom - 1) return false;
      button.click();
      if (button.getAttribute("aria-pressed") !== "true" || $("#sample-title").textContent !== button.textContent || !/^Seed [0-9]+$/.test($("#hero-caption").textContent)) return false;
    }
    return samples.length === 6 && box.width >= innerWidth - 1 && hero.width * hero.height <= 601000 &&
      $(".generator-link").offsetHeight > 0 && ($("#motion").hidden || $("#motion").offsetHeight >= 44) &&
      $("#seed").value === seed && document.documentElement.scrollWidth <= document.documentElement.clientWidth;
  })()`);
  assert.ok(portrait, "portrait phones need the panorama and six tappable terrain previews");
  await send("Network.enable");
  await send("Network.setBlockedURLs", { urls: ["*frames.bin"] });
  await send("Page.addScriptToEvaluateOnNewDocument", { source: `
    if (window.WebGL2RenderingContext) WebGL2RenderingContext.prototype.getShaderParameter = () => false;
    window.jobs = [];
    window.Worker = class {
      postMessage(data) { this.data = structuredClone(data); jobs.push(this); }
      terminate() { this.stopped = true; }
    };` });
  await send("Page.navigate", { url: new URL("?type=islands&steps=12&seed=123#generate", url).href });
  for (let i = 0; i < 80; i++) {
    if (await evaluate(`!!document.querySelector("#gen-canvas.flat") && !document.querySelector("#out").hidden`)) break;
    await sleep(100);
  }
  const checks = await evaluate(`(() => {
    const $ = (s) => document.querySelector(s);
    const start = $("#out-title").textContent;
    const overflow = document.documentElement.scrollWidth > document.documentElement.clientWidth;
    const flat = !!$("#gen-canvas.flat")?.getContext("2d");
    const auto = $("#a-water").checked;
    $("[data-generate]").click();
    $("[data-generate]").click();
    const busy = $("#go").textContent === "Stop" && $("#share").disabled;
    $("#stop").click();
    const stopped = jobs.length === 1 && jobs[0].stopped && $("#status").textContent === "Stopped";
    $("#go").click();
    jobs[0].onmessage({ data: { kind: "result", heights: new Float32Array(4096), seconds: 1 } });
    const ignored = start === $("#out-title").textContent && $("#go").textContent === "Stop";
    $("#go").click();
    return { overflow, flat, auto, busy, stopped, ignored, ready: !$("#share").disabled, props: jobs[1].data.req.props };
  })()`);
  assert.deepEqual(checks, { overflow: false, flat: true, auto: true, busy: true, stopped: true, ignored: true, ready: true, props: {} });
  const sliders = await evaluate(`(async () => {
    const $ = (s) => document.querySelector(s);
    const meta = await (await fetch("./model/talus-3.json")).json();
    for (const type of document.querySelectorAll("#types input")) {
      type.click();
      if (!$("#controls").checkValidity()) return { invalid: type.value };
      for (const slider of document.querySelectorAll("#props input[type=range]")) {
        // Long decimal steps can fail native step validation in Firefox.
        if (![slider.min, slider.max, slider.step].every(v => Number.isInteger(+v))) return { invalid: slider.id };
      }
    }
    $('#types input[value="islands"]').click();
    const water = $("#p-water");
    water.value = water.max * 0.4;
    water.dispatchEvent(new Event("input"));
    $("#go").click();
    const job = jobs.at(-1), actual = job.data.req.props.water_fraction;
    job.onmessage({ data: { kind: "result", heights: new Float32Array(4096), seconds: 1 } });
    Object.defineProperty(document, "hidden", { value: true, configurable: true });
    document.dispatchEvent(new Event("visibilitychange"));
    delete document.hidden;
    const [lo, , hi] = meta.ranges.islands.water_fraction;
    const expected = lo + 0.4 * (hi - lo);
    return {
      valid: Math.abs(actual - expected) < 1e-10,
      labeled: $("#o-water").textContent === Math.round(expected * 100) + "%",
      released: job.stopped && !$("#share").disabled && $("#out-title").textContent === "Islands, seed 123",
    };
  })()`);
  assert.deepEqual(sliders, { valid: true, labeled: true, released: true });
  const retry = await evaluate(`(() => {
    Object.defineProperty(navigator, "gpu", { value: {} });
    const go = document.querySelector("#go");
    const start = jobs.length;
    go.click();
    const gpu = jobs.at(-1);
    gpu.onmessage({ data: { kind: "error", backend: "WebGPU", message: "simulated device loss" } });
    const cpu = jobs.at(-1);
    const retried = gpu.stopped && gpu.data.allowGPU && !cpu.data.allowGPU
      && JSON.stringify(gpu.data.req) === JSON.stringify(cpu.data.req);
    cpu.onmessage({ data: { kind: "error", backend: "CPU", message: "simulated CPU failure" } });
    return { retried, attempts: jobs.length - start, stopped: cpu.stopped && go.textContent === "Generate terrain" };
  })()`);
  assert.deepEqual(retry, { retried: true, attempts: 2, stopped: true });
  await evaluate('document.querySelector("#how").scrollIntoView({ behavior: "instant" })');
  for (let i = 0; i < 50 && !await evaluate('document.querySelector("#frames").hidden'); i++) await sleep(100);
  assert.ok(await evaluate('document.querySelector("#frames").hidden && !document.querySelector("#go").disabled'),
    "missing step illustrations should not disable the generator");
  console.log("Mobile control checks passed");

  // Keep the simulated worker and flat preview for a small laptop. Previewing a
  // sample must not start a download or change the generator's shared settings.
  await send("Emulation.setTouchEmulationEnabled", { enabled: false });
  await send("Emulation.setDeviceMetricsOverride", { width: 1024, height: 768, deviceScaleFactor: 1, mobile: false });
  await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: "reduce" }] });
  // The gallery is below the generator. Navigate into view to exercise its lazy fallback.
  await send("Page.navigate", { url: new URL("?type=hills&steps=12&seed=742#gallery", url).href });
  for (let i = 0; i < 80; i++) {
    if (await evaluate('!!document.querySelector("#hero-canvas.flat") && !!document.querySelector("#out-meta")?.textContent.includes("water")')) break;
    await sleep(100);
  }
  const laptop = await evaluate(`(async () => {
    const $ = (s) => document.querySelector(s), box = (s) => $(s).getBoundingClientRect();
    const frame = () => new Promise(requestAnimationFrame);
    await document.fonts.ready;
    $("#generate").scrollIntoView({ behavior: "instant" });
    await frame();
    const canvas = box("#gen-canvas");
    const fits = canvas.top >= box("header").bottom && canvas.height > 0 && canvas.bottom <= box("#progress").top &&
      box("#go").bottom <= innerHeight && box("#share").bottom <= innerHeight;
    const quality = new Set([...document.querySelectorAll("#steps label")].map(el => el.getBoundingClientRect().top)).size;
    const buttons = [...document.querySelectorAll("#samples button")];
    for (const b of buttons) {
      b.click();
      if (b.getAttribute("aria-pressed") !== "true" || $("#sample-title").textContent !== b.textContent || !/^Seed [0-9]+$/.test($("#hero-caption").textContent)) return false;
    }
    const gallery = buttons.length === 6 && $("#motion").hidden && jobs.length === 0 && box(".hero-copy").right < box("#hero-canvas").left;
    $("#go").scrollIntoView({ block: "center", behavior: "instant" });
    $("#go").click();
    await frame();
    const visible = box("#gen-canvas").top >= box("header").bottom && box("#go").bottom <= innerHeight;
    const req = jobs[0].data.req;
    $("#go").click();
    return { fits, quality, gallery, visible, type: req.type, seed: req.seed };
  })()`);
  assert.deepEqual(laptop, { fits: true, quality: 1, gallery: true, visible: true, type: "hills", seed: 742 });
  // In a stacked, two-column tablet layout the bar can be on screen while the
  // terrain above it is clipped. Submit from midway down the control panel.
  await send("Emulation.setDeviceMetricsOverride", { width: 768, height: 1024, deviceScaleFactor: 1, mobile: true });
  const tablet = await evaluate(`(async () => {
    const $ = (s) => document.querySelector(s), box = (s) => $(s).getBoundingClientRect();
    $("#go").scrollIntoView({ block: "center", behavior: "instant" });
    $("#go").click();
    await new Promise(requestAnimationFrame);
    const visible = box("#gen-canvas").top >= box("header").bottom && box("#stop").height > 0 && box("#stop").bottom <= innerHeight;
    $("#stop").click();
    return visible && jobs.at(-1).stopped;
  })()`);
  assert.ok(tablet, "the running preview and Stop should fit together on a tablet");
  console.log("Desktop gallery and generator checks passed");
}

async function smoke() {
  await send("Runtime.enable"); await send("Log.enable"); await send("Page.enable");
  await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: +arg("dpr", 1), mobile: width < 600 });
  if (has("reduce")) await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: "reduce" }] });
  if (has("nogpu")) await send("Page.addScriptToEvaluateOnNewDocument", { source: "Object.defineProperty(Navigator.prototype, 'gpu', { get: () => undefined });" });
  await send("Page.navigate", { url });
  await sleep(+arg("wait", 3000));
  const info = await evaluate(`({ webgpu: !!navigator.gpu, status: document.querySelector("#status")?.textContent, overflow: document.documentElement.scrollWidth > document.documentElement.clientWidth, title: document.title })`);
  console.log("loaded", JSON.stringify(info));
  assert.ok(await evaluate("!!window.talusReady && !document.querySelector('#go').disabled"), "generator did not load");
  assert.equal(info.overflow, false, "page overflows viewport");
  await shot("top.png");
  await evaluate(`document.querySelectorAll(".reveal").forEach((e) => e.classList.add("in"))`);
  await sleep(700);
  await shot("full.png", true);
  if (has("generate")) {
    await evaluate(`document.querySelector("#go").click()`);
    const t0 = Date.now();
    let s = "";
    while (Date.now() - t0 < +arg("timeout", 240000)) {
      await sleep(1000);
      s = await evaluate(`document.querySelector("#status").textContent + " | " + document.querySelector("#backend").textContent`);
      if (/Done|wrong|Stopped|failed|couldn.t/i.test(s)) break;
    }
    console.log("generate:", s, `${((Date.now() - t0) / 1000).toFixed(0)} s`);
    await evaluate(`document.querySelector("#generate").scrollIntoView()`);
    await sleep(600);
    await shot("generated.png");
    assert.match(s, /^Done/);
    if (has("nogpu")) assert.match(s, /CPU/);
  }
  if (has("check")) await checkControls();
  assert.ok(!logs.some((line) => line.startsWith("exception:")), "unexpected page exception");
}

try {
  await connect();
  await smoke();
} finally {
  console.log(logs.length ? logs.join("\n") : "no console output");
  if (ws?.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ id: ++id, method: "Browser.close" }));
    ws.close();
  }
  await Promise.race([exited, sleep(1500)]);
  if (proc.pid && proc.exitCode === null) { proc.kill(); await exited; }
  if (dirname(profile) === resolve(tmpdir()) && basename(profile).startsWith("talus-cdp-")) {
    // Edge can still be flushing its profile after the parent process exits.
    await rm(profile, { recursive: true, force: true, maxRetries: 6, retryDelay: 200 });
  }
}
