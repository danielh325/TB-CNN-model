// Downloads the two models and runs them on this device, in a background thread.
import * as ort from './vendor/ort.wasm.min.mjs';
ort.env.wasm.numThreads = globalThis.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1; // several cores need the headers that cores.js arranges
ort.env.wasm.proxy = true;
ort.env.wasm.wasmPaths = new URL('vendor/', import.meta.url).href;

const files = { tb: ['models/tb.onnx', 336, 57.4e6], findings: ['models/findings.onnx', 224, 16e6] }, ready = {}, got = {};
let onProgress = () => {};
export const watch = (fn) => { onProgress = fn; };
/** How much of what was asked for has arrived, from 0 to 1. */
const share = () => { const k = Object.keys(got), size = (n) => files[n][2]; return k.reduce((s, n) => s + got[n] * size(n), 0) / k.reduce((s, n) => s + size(n), 0); };

async function load(kind) {
  const [file, , usual] = files[kind]; got[kind] = 0; const res = await fetch(new URL(file, import.meta.url)); if (!res.ok) throw new Error(`${file}: ${res.status}`);
  const size = +res.headers.get('content-length') || usual, parts = [], reader = res.body.getReader();
  for (let n = 0; ;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); n += value.length; got[kind] = Math.min(1, n / size); onProgress(share()); }
  return ort.InferenceSession.create(new Uint8Array(await new Blob(parts).arrayBuffer()), { executionProviders: ['wasm'] });
}
/** A failed download is forgotten, so the next call tries again. */
export const get = (kind) => ready[kind] ??= load(kind).catch((e) => { delete ready[kind]; throw e; });

let last = Promise.resolve(); // one reading at a time: the runtime cannot do two at once
export const run = (kind, picture) => last = last.catch(() => {}).then(() => once(kind, picture));
async function once(kind, picture) {
  const session = await get(kind), side = files[kind][1], out = await session.run({ image: new ort.Tensor('float32', picture.slice(), [1, 1, side, side]) });
  return Object.fromEntries(Object.entries(out).map(([k, t]) => [k, t.data]));
}
