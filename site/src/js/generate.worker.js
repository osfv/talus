// A worker owns one session. Terminating it cancels even a synchronous WASM call
// or an in-flight download, and releases the session before a retry.
import { loadTalus, WebGPUError } from "./runtime.js";

const base = new URL("../", import.meta.url);
let model;

self.onmessage = async ({ data: { req, meta, build, allowGPU } }) => {
  try {
    model ??= await loadTalus(base, meta, (loaded, total, label) => {
      postMessage({ kind: "loading", loaded, total, label });
    }, { build, allowGPU });
    const { sampler, backend } = model;
    postMessage({ kind: "ready", backend });
    const t0 = performance.now();
    const { heights, conditions } = await sampler.sample({
      archetype: req.archetype, properties: req.props, seed: req.seed, steps: req.steps,
      // The sampler reuses its preview buffer, so let postMessage copy the 16 KiB view.
      onStep: (i, n, preview) => postMessage({ kind: "step", i, n, preview }),
    });
    postMessage({
      kind: "result", heights, mean: conditions.mean, relief: conditions.relief,
      seconds: (performance.now() - t0) / 1000, backend,
    }, [heights.buffer]);
  } catch (err) {
    const backend = err instanceof WebGPUError ? "WebGPU" : model?.backend;
    postMessage({ kind: "error", message: err?.cause?.message || err?.message || String(err), backend });
  }
};
