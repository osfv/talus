import assert from "node:assert/strict";
import test from "node:test";
import { gzipSync } from "node:zlib";

import { fetchBytes, preferWebGPU } from "../src/js/runtime.js";

const url = "https://example.test/talus.bin";
const data = Uint8Array.of(9, 6, 3, 0);
const file = { bytes: data.length };

test("software or unavailable WebGPU adapters use the CPU runtime", async () => {
  const probe = (adapter) => preferWebGPU({ requestAdapter: async () => adapter });
  assert.equal(await preferWebGPU(undefined), false);
  assert.equal(await preferWebGPU({ requestAdapter: async () => { throw new Error("blocked"); } }), false);
  assert.equal(await probe(null), false);
  assert.equal(await probe({ info: { isFallbackAdapter: true } }), false);
  assert.equal(await probe({ isFallbackAdapter: true }), false);
  assert.equal(await probe({ info: { isFallbackAdapter: false } }), true);
  assert.equal(await probe({}), true);
});

test("a cache hit needs no network and reports bytes", async (t) => {
  const fetch = t.mock.method(globalThis, "fetch", async () => { throw new Error("offline"); });
  const progress = [];
  const cache = { match: async () => new Response(data) };
  const bytes = await fetchBytes(url, file, cache, (n) => progress.push(n));
  assert.deepEqual(new Uint8Array(bytes), data);
  assert.equal(fetch.mock.callCount(), 0);
  assert.equal(progress.at(-1), data.length);
});

test("blocked cache access does not prevent a download", async (t) => {
  const denied = async () => { throw new Error("denied"); };
  t.mock.method(globalThis, "fetch", async () => new Response(data));
  assert.deepEqual(new Uint8Array(await fetchBytes(url, file, { match: denied, put: denied })), data);
});

test("truncated or oversized downloads are never cached", async (t) => {
  const put = t.mock.fn(async () => {});
  t.mock.method(globalThis, "fetch", async () => new Response(data));
  for (const bytes of [3, 5]) {
    await assert.rejects(fetchBytes(url, { bytes }, { match: async () => undefined, put }), /size/i);
  }
  assert.equal(put.mock.callCount(), 0);
});

test("corrupt cached gzip is replaced with the compressed download, then decoded", async (t) => {
  const compressed = gzipSync(data);
  const stored = new Map([[url, new Uint8Array(compressed.length)]]);
  const cache = {
    match: async (key) => new Response(stored.get(key)),
    delete: async (key) => stored.delete(key),
    put: async (key, response) => stored.set(key, new Uint8Array(await response.arrayBuffer())),
  };
  const fetch = t.mock.method(globalThis, "fetch", async () => new Response(compressed));
  const gzip = { bytes: compressed.length, gzip: true, raw: data.length };
  for (let i = 0; i < 2; i++) assert.deepEqual(new Uint8Array(await fetchBytes(url, gzip, cache)), data);
  assert.equal(fetch.mock.callCount(), 1);
  assert.deepEqual(stored.get(url), new Uint8Array(compressed));
  await assert.rejects(fetchBytes(url, { ...gzip, raw: 3 }, null), /size/i);
});
