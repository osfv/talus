// Build the static site with one runtime and a separate, on-demand download per model.
import { createHash } from "node:crypto";
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";

const root = new URL("./", import.meta.url), dist = new URL("dist/", root);
const models = [
  ["talus-4", "public/model/talus-4/", "53d3f0540c6ca384a9d2b0d64518115c7c8b034488f3b437f37e705ee5568ec6"],
  ["talus-3", "public/model/", "13b4297bd57b2305cfc30cdf934d22fb21bb241703b0565eacd7a76062b6a6d9"],
];

function checkModel([id, folder, checkpoint]) {
  const src = new URL(folder, root);
  const names = [`${id}.json`, `${id}.fp16.onnx`, `${id}.prior.bin`];
  for (const name of names) {
    if (!existsSync(new URL(name, src))) throw new Error(`Missing ${folder}${name}. See site/README.md for the model files.`);
  }
  const meta = JSON.parse(readFileSync(new URL(names[0], src)));
  if (meta.name.toLowerCase() !== id || meta.checkpoint_sha256 !== checkpoint ||
      meta.models.fp16.file !== names[1] || meta.prior.file !== names[2] ||
      (id === "talus-4" && (meta.world.datum_offset_m !== 500 || !meta.generator_version?.startsWith("earth-")))) {
    throw new Error(`Incorrect metadata for ${id}`);
  }
  const model = readFileSync(new URL(names[1], src));
  const prior = statSync(new URL(names[2], src)).size;
  if (createHash("sha256").update(model).digest("hex") !== meta.models.fp16.sha256 ||
      prior !== (4 * meta.prior.keys + 1) * meta.prior.count) throw new Error(`Corrupt browser files for ${id}`);
  return { src, names, meta, files: {
    model: { url: "model/" + names[1], bytes: model.length },
    prior: { url: "model/" + names[2], bytes: prior },
  } };
}

const validated = models.map(checkModel);
rmSync(dist, { recursive: true, force: true });
cpSync(new URL("src/", root), dist, { recursive: true });
mkdirSync(new URL("model/", dist), { recursive: true });
for (const { src, names } of validated) {
  for (const name of names) cpSync(new URL(name, src), new URL("model/" + name, dist));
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
const wasm = runtime("webgpu", ".asyncify"), cpu = runtime("wasm", "");
const manifest = Object.fromEntries(validated.map(({ meta, files }) => [
  meta.name, { model: meta.name, version: meta.version, files: { ...files, wasm }, cpu },
]));
writeFileSync(new URL("build.json", dist), JSON.stringify(manifest, null, 1));

// Pages caches files independently. Give the stylesheet and every module in
// the page and worker the same revision. Relative imports don't inherit a
// parent URL's query string. Leave the model and its large runtime files alone.
const scripts = readdirSync(new URL("js/", dist)).filter((name) => name.endsWith(".js")).sort();
const pagesAndModules = ["index.html", "404.html", ...scripts.map((name) => "js/" + name)];
const hash = createHash("sha256");
for (const path of ["css/site.css", "build.json", ...pagesAndModules]) {
  hash.update(path).update(readFileSync(new URL(path, dist), "utf8").replaceAll("\r\n", "\n"));
}
const revision = hash.digest("hex").slice(0, 12);
for (const path of pagesAndModules) {
  const file = new URL(path, dist);
  const source = readFileSync(file, "utf8");
  const versioned = source.replace(/(["'])(\.\/[\w./-]+\.js|\/?css\/site\.css|build\.json)\1/g, `$1$2?v=${revision}$1`);
  if (versioned !== source) writeFileSync(file, versioned);
}

writeFileSync(new URL("CNAME", dist), "talus.tersa.tech\n");
if (process.argv.includes("--video")) cpSync(new URL("tools/video/", root), new URL("video/", dist), { recursive: true });  // local only
for (const { model, files } of Object.values(manifest)) {
  const bytes = files.model.bytes + files.prior.bytes;
  console.log(`${model} first download: ${((bytes + wasm.bytes) / 1e6).toFixed(1)} MB WebGPU, ${((bytes + cpu.bytes) / 1e6).toFixed(1)} MB CPU`);
}
