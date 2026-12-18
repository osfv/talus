// Load only the runtime for the selected device. Cache Storage is optional in private
// browsing and embedded browsers, even when the API is present.
import { TalusSampler, parsePrior } from "./sampler.js";

export class WebGPUError extends Error {}

async function readSized(stream, size, onBytes) {
  // Avoid retaining every network chunk, a Blob copy and a final model buffer at once.
  const bytes = new Uint8Array(size), reader = stream.getReader();
  let offset = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value.length > size - offset) {
      await reader.cancel();
      throw new Error("Unexpected download size.");
    }
    bytes.set(value, offset);
    offset += value.length;
    onBytes?.(offset);
  }
  if (offset !== size) throw new Error("Incomplete download. Check the file size and retry.");
  return bytes;
}

export async function fetchBytes(url, file, cache, onBytes) {
  let cached;
  try { cached = await cache?.match(url); } catch {}
  const read = async (res) => {
    if (!res.ok || !res.body) throw new Error(`Could not download ${url.split("/").pop()} (HTTP ${res.status}).`);
    const bytes = await readSized(res.body, file.bytes, onBytes);
    const decoded = file.gzip
      ? await readSized(new Response(bytes).body.pipeThrough(new DecompressionStream("gzip")), file.raw)
      : bytes;
    if (!cached && cache) {
      try { await cache.put(url, new Response(bytes)); } catch {}
    }
    return decoded.buffer;
  };
  if (cached) {
    try { return await read(cached); } catch {
      try { await cache.delete(url); } catch {}
      cached = null;
    }
  }
  return read(await fetch(url));
}

export async function preferWebGPU(gpu) {
  try {
    const adapter = await gpu?.requestAdapter();
    // Software WebGPU can take longer for one step than WASM takes for a map.
    // Older implementations expose the flag directly on the adapter.
    return !!adapter && !(adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter);
  } catch { return false; }
}

// The video recorder can still load a sampler directly. The interactive page passes
// its existing manifest to a worker so compilation and inference never block taps.
export async function loadTalus(base, meta, onProgress = () => {}, { build, allowGPU = true } = {}) {
  build ??= (await (await fetch(new URL("build.json", base))).json())[meta.name];
  if (!build || build.model !== meta.name || build.version !== meta.version) {
    throw new Error("The model files have changed. Refresh the page to try again.");
  }
  const gpu = allowGPU && await preferWebGPU(navigator.gpu);
  const files = { ...build.files, wasm: gpu ? build.files.wasm : build.cpu ?? build.files.wasm };
  const total = Object.values(files).reduce((a, f) => a + f.bytes, 0), seen = {};
  let cache, last = 0;
  try { cache = await self.caches.open(`talus-${build.version}`); } catch {}
  const load = (key) => fetchBytes(new URL(files[key].url, base).href, files[key], cache, (n) => {
    seen[key] = n;
    const loaded = Object.values(seen).reduce((a, b) => a + b, 0);
    if (loaded - last >= total / 100 || loaded === total) {
      last = loaded;
      onProgress(loaded, total, "Downloading");
    }
  });
  const ortUrl = new URL(files.wasm.entry ?? "vendor/ort/ort.webgpu.min.mjs", base).href;
  // Only runtime-specific failures can be fixed by retrying with the CPU build.
  // A missing model or prior would fail again and should not start another download.
  const runtime = Promise.all([import(ortUrl), load("wasm")]).catch((err) => {
    if (gpu) throw new WebGPUError("WebGPU runtime unavailable", { cause: err });
    throw err;
  });
  const [[ort, wasm], model, prior] = await Promise.all([runtime, load("model"), load("prior")]);
  ort.env.logLevel = "error";
  ort.env.wasm.wasmPaths = new URL("vendor/ort/", base).href;
  ort.env.wasm.wasmBinary = wasm;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  onProgress(total, total, "Starting the model");
  const create = (provider) => ort.InferenceSession.create(model, {
    executionProviders: [provider], graphOptimizationLevel: "all", logSeverityLevel: 3,
  });
  let session, backend = "CPU";
  try {
    if (gpu) {
      try {
        session = await create("webgpu");
        backend = "WebGPU";
      } catch (err) {
        console.warn("WebGPU session failed, using the CPU", err);
      }
    }
    session ??= await create("wasm");
  } catch (err) {
    if (gpu) throw new WebGPUError("WebGPU session failed", { cause: err });
    throw err;
  } finally {
    ort.env.wasm.wasmBinary = undefined;
  }
  return { sampler: new TalusSampler(ort, session, meta, parsePrior(prior, meta)), backend };
}
