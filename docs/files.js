// Opens a picture or a DICOM file in the browser. Nothing is uploaded.
import { negative } from './reading.js';
const MAX = 2400; // shortcut: bigger pictures are shown at 2,400 px, raise this if full detail matters

export async function open(file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  const dicom = String.fromCharCode(...bytes.subarray(128, 132)) === 'DICM' || /\.(dcm|dicom)$/i.test(file.name);
  const canvas = dicom ? await fromDicom(bytes) : await fromPicture(file);
  if (Math.min(canvas.width, canvas.height) < 100) throw new Error('This picture is too small to read. Use one at least 100 pixels wide.');
  const { data } = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height), grey = new Float32Array(data.length / 4);
  let colour = 0;
  for (let i = 0; i < grey.length; i++) { const r = data[4 * i], g = data[4 * i + 1], b = data[4 * i + 2]; grey[i] = .299 * r + .587 * g + .114 * b; colour += Math.max(r, g, b) - Math.min(r, g, b); }
  const turned = negative(grey, canvas.width, canvas.height);
  if (turned) { lightToDark(canvas); for (let i = 0; i < grey.length; i++) grey[i] = 255 - grey[i]; }
  return { canvas, grey, colour: colour / grey.length, turned };
}

async function fromPicture(blob) {
  const bmp = await createImageBitmap(blob).catch(() => { throw new Error('This file could not be opened. Use a PNG, JPG or DICOM file.'); });
  const k = Math.min(1, MAX / Math.max(bmp.width, bmp.height)), c = blank(Math.round(bmp.width * k), Math.round(bmp.height * k)), g = c.getContext('2d', { willReadFrequently: true });
  g.fillRect(0, 0, c.width, c.height); g.imageSmoothingQuality = 'high'; g.drawImage(bmp, 0, 0, c.width, c.height); return c;
}
const lightToDark = (c) => { const g = c.getContext('2d'); g.globalCompositeOperation = 'difference'; g.fillStyle = '#fff'; g.fillRect(0, 0, c.width, c.height); g.globalCompositeOperation = 'source-over'; };
const blank = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });

/** Picture data of a DICOM file as 0..255 grey, using the file's own brightness settings. Exported for the test. */
export function greyFromDicom(set) {
  const w = set.uint16('x00280011'), h = set.uint16('x00280010'), bits = set.uint16('x00280100'), el = set.elements.x7fe00010;
  if (!w || !h || !el || (bits !== 8 && bits !== 16) || (set.uint16('x00280002') || 1) !== 1) throw new Error('This DICOM file does not hold a plain grey X-ray.');
  if (el.length < w * h * bits / 8) throw new Error('This DICOM file is cut short.');
  const big = set.string('x00020010') === '1.2.840.10008.1.2.2', signed = set.uint16('x00280103') === 1, view = new DataView(set.byteArray.buffer, set.byteArray.byteOffset + el.dataOffset, w * h * bits / 8);
  const slope = set.floatString('x00281053') ?? 1, shift = set.floatString('x00281052') ?? 0, v = new Float32Array(w * h);
  for (let i = 0; i < v.length; i++) v[i] = slope * (bits === 8 ? view.getUint8(i) : signed ? view.getInt16(2 * i, !big) : view.getUint16(2 * i, !big)) + shift;
  let mid = set.floatString('x00281050'), wide = set.floatString('x00281051');
  if (!wide) { const s = v.filter((_, i) => i % 37 === 0).sort(), lo = s[Math.floor(s.length * .005)], hi = s[Math.floor(s.length * .995)]; mid = (lo + hi) / 2; wide = hi - lo || 1; }
  const flip = (set.string('x00280004') || '').trim() === 'MONOCHROME1', out = new Uint8ClampedArray(w * h);
  for (let i = 0; i < v.length; i++) { const t = (v[i] - mid) / wide + .5; out[i] = 255 * (flip ? 1 - t : t); }
  return { w, h, grey: out };
}

async function fromDicom(bytes) {
  const parser = globalThis.dicomParser; let set;
  try { set = parser.parseDicom(bytes); } catch { throw new Error('This DICOM file could not be read.'); }
  const el = set.elements.x7fe00010;
  if (el?.encapsulatedPixelData) {
    if (set.string('x00020010') !== '1.2.840.10008.1.2.4.50') throw new Error('This DICOM file uses a compression browsers cannot open. Export it uncompressed, or as PNG.');
    const jpg = el.basicOffsetTable?.length ? parser.readEncapsulatedImageFrame(set, el, 0) : parser.readEncapsulatedPixelDataFromFragments(set, el, 0, el.fragments.length);
    const c = await fromPicture(new Blob([jpg], { type: 'image/jpeg' }));
    if ((set.string('x00280004') || '').trim() === 'MONOCHROME1') lightToDark(c);
    return c;
  }
  const { w, h, grey } = greyFromDicom(set), full = blank(w, h), g = full.getContext('2d'), px = g.createImageData(w, h);
  for (let i = 0; i < grey.length; i++) { px.data[4 * i] = px.data[4 * i + 1] = px.data[4 * i + 2] = grey[i]; px.data[4 * i + 3] = 255; }
  g.putImageData(px, 0, 0);
  return Math.max(w, h) > MAX ? fromPicture(await new Promise((r) => full.toBlob(r))) : full;
}
