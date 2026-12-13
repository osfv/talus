// Builds dist/: the static site, the browser model files, and the ONNX Runtime files it loads on demand.
// The model comes from public/model (scripts/export_web.py, or the v3.0.0 release assets in CI).
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";

const root = new URL("./", import.meta.url), dist = new URL("dist/", root);
const MODEL = ["talus-3.fp16.onnx", "talus-3.json", "talus-3.prior.bin"];

rmSync(dist, { recursive: true, force: true });
cpSync(new URL("src/", root), dist, { recursive: true });
mkdirSync(new URL("model/", dist), { recursive: true });
for (const f of MODEL) {
  const src = new URL(`public/model/${f}`, root);
  if (!existsSync(src)) throw new Error(`missing ${src.pathname}: run scripts/export_web.py or download the release assets`);
  cpSync(src, new URL(`model/${f}`, dist));
}
const vendor = new URL("vendor/ort/", dist), ortDist = new URL("node_modules/onnxruntime-web/dist/", root);
mkdirSync(vendor, { recursive: true });
// Keep each ORT entry point paired with the glue and WASM from the same package.
// The CPU build avoids loading the larger WebGPU runtime on phones without WebGPU.
function runtime(backend, suffix) {
  const stem = `ort-wasm-simd-threaded${suffix}`, entry = `ort.${backend}.min.mjs`;
  for (const f of [entry, `${stem}.mjs`]) cpSync(new URL(f, ortDist), new URL(f, vendor));
  const wasm = readFileSync(new URL(`${stem}.wasm`, ortDist)), gz = gzipSync(wasm, { level: 9 });
  writeFileSync(new URL(`${stem}.wasm.gz`, vendor), gz);
  return { url: `vendor/ort/${stem}.wasm.gz`, bytes: gz.length, raw: wasm.length, gzip: true, entry: `vendor/ort/${entry}` };
}
const meta = JSON.parse(readFileSync(new URL("model/talus-3.json", dist)));
const files = {
  model: { url: "model/talus-3.fp16.onnx", bytes: statSync(new URL("model/talus-3.fp16.onnx", dist)).size },
  prior: { url: "model/talus-3.prior.bin", bytes: statSync(new URL("model/talus-3.prior.bin", dist)).size },
  wasm: runtime("webgpu", ".asyncify"),
};
const cpu = runtime("wasm", "");
writeFileSync(new URL("build.json", dist), JSON.stringify({ model: meta.name, version: meta.version, files, cpu }, null, 1));
writeFileSync(new URL("CNAME", dist), "talus.tersa.tech\n");
if (process.argv.includes("--video")) cpSync(new URL("tools/video/", root), new URL("video/", dist), { recursive: true });  // local only
const total = Object.values(files).reduce((a, f) => a + f.bytes, 0);
console.log(`dist/ built; first-run download ${(total / 1e6).toFixed(1)} MB WebGPU, ${((total - files.wasm.bytes + cpu.bytes) / 1e6).toFixed(1)} MB CPU`);
