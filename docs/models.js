// Downloads the two models and runs them on this device, in a background thread.
import * as ort from './vendor/ort.wasm.min.mjs';
ort.env.wasm.numThreads = 1; // GitHub Pages does not allow shared memory, which more threads would need
ort.env.wasm.proxy = true;
ort.env.wasm.wasmPaths = new URL('vendor/', import.meta.url).href;

const files = { tb: 'models/tb.onnx', findings: 'models/findings.onnx' }, ready = {}, got = {};
let onProgress = () => {};
export const watch = (fn) => { onProgress = fn; };

async function load(kind) {
  const res = await fetch(new URL(files[kind], import.meta.url)); if (!res.ok) throw new Error(`${files[kind]}: ${res.status}`);
  const size = +res.headers.get('content-length') || 14.3e6, parts = [], reader = res.body.getReader();
  for (let n = 0; ;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); n += value.length; got[kind] = Math.min(1, n / size); onProgress(kind, got[kind]); }
  return ort.InferenceSession.create(new Uint8Array(await new Blob(parts).arrayBuffer()), { executionProviders: ['wasm'] });
}
/** A failed download is forgotten, so the next call tries again. */
export const get = (kind) => ready[kind] ??= load(kind).catch((e) => { delete ready[kind]; throw e; });

let last = Promise.resolve(); // one reading at a time: the runtime cannot do two at once
export const run = (kind, small) => last = last.catch(() => {}).then(() => once(kind, small));
async function once(kind, small) {
  const session = await get(kind), out = await session.run({ image: new ort.Tensor('float32', small.slice(), [1, 1, 224, 224]) });
  return Object.fromEntries(Object.entries(out).map(([k, t]) => [k, t.data]));
}
