// Everything that turns pixels and model outputs into a reading. No page code here, so it can be tested on its own.
export const SIDE = 224;
const LEVEL = .55, WHOLE = [0, 0, 1, 1], USUAL = [.1, .1, .85, .9]; // how strong a spot must be to be outlined; a box is top, left, bottom, right, as shares of the picture; where lungs usually are

/** Shrink a grey picture to 224 x 224 the way the training images were (Pillow's bilinear filter). */
export function shrink(grey, w, h) {
  const plan = (size) => Array.from({ length: SIDE }, (_, i) => {
    const step = size / SIDE, reach = Math.max(step, 1), mid = (i + .5) * step;
    const from = Math.max(0, Math.round(mid - reach)), to = Math.min(size, Math.round(mid + reach));
    const k = Array.from({ length: to - from }, (_, j) => Math.max(0, 1 - Math.abs(from + j + .5 - mid) / reach)), sum = k.reduce((a, b) => a + b, 0);
    return { from, k: k.map((v) => v / sum) };
  });
  const cols = plan(w), rows = plan(h), half = new Float32Array(SIDE * h), out = new Float32Array(SIDE * SIDE);
  for (let y = 0; y < h; y++) for (let x = 0; x < SIDE; x++) { let s = 0; const { from, k } = cols[x]; for (let j = 0; j < k.length; j++) s += k[j] * grey[y * w + from + j]; half[y * SIDE + x] = s; }
  for (let y = 0; y < SIDE; y++) for (let x = 0; x < SIDE; x++) { let s = 0; const { from, k } = rows[y]; for (let j = 0; j < k.length; j++) s += k[j] * half[(from + j) * SIDE + x]; out[y * SIDE + x] = s; }
  return out;
}

/** Smooth a model's square map to n x n over the whole picture, from 0 to 1. The map covers `box`; only parts above zero count. */
export function smooth(map, n = 72, [top0, left, bottom, right] = WHOLE) {
  const g = Math.sqrt(map.length), out = new Float32Array(n * n), plan = (from, to) => Array.from({ length: n }, (_, i) => {
    const u = ((i + .5) / n - from) / (to - from) * g; if (u < 0 || u > g) return new Array(g).fill(0);
    const k = Array.from({ length: g }, (_, c) => Math.exp(-((u - c - .5) ** 2) / (2 * .55 ** 2))), s = k.reduce((a, b) => a + b, 0); return k.map((v) => v / s);
  }), rows = plan(top0, bottom), cols = plan(left, right);
  let top = 1e-9;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { let s = 0; for (let r = 0; r < g; r++) for (let c = 0; c < g; c++) s += rows[y][r] * cols[x][c] * Math.max(0, map[r * g + c]); top = Math.max(top, out[y * n + x] = s); }
  return out.map((v) => v / top);
}

/** Outline of where the field is above `level`, as short lines [x0, y0, x1, y1] from 0 to 1. */
export function outline(field, n, level = LEVEL) {
  const at = (x, y) => (x < 0 || y < 0 || x >= n || y >= n ? 0 : field[y * n + x]) - level, lines = [];
  for (let y = -1; y < n; y++) for (let x = -1; x < n; x++) {
    const c = [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]], v = c.map(([a, b]) => at(a, b)), cut = [];
    for (let i = 0; i < 4; i++) { const j = (i + 1) % 4; if ((v[i] > 0) !== (v[j] > 0)) { const t = v[i] / (v[i] - v[j]); cut.push([(c[i][0] + t * (c[j][0] - c[i][0]) + .5) / n, (c[i][1] + t * (c[j][1] - c[i][1]) + .5) / n]); } }
    for (let i = 0; i + 1 < cut.length; i += 2) lines.push([...cut[i], ...cut[i + 1]]);
  }
  return lines;
}

/** The outlined area as a patch, one number per pixel of the small picture. dx and dy move it, as shares of the picture. */
export function patch(field, n, { dx = 0, dy = 0, flip = false } = {}) {
  return Uint8Array.from({ length: SIDE * SIDE }, (_, i) => {
    const u = (i % SIDE + .5) / SIDE - dx, x = Math.floor((flip ? 1 - u : u) * n), y = Math.floor(((Math.floor(i / SIDE) + .5) / SIDE - dy) * n);
    return x >= 0 && y >= 0 && x < n && y < n && field[y * n + x] > LEVEL ? 1 : 0;
  });
}
/** A patch on spot i of a g x g grid over the lungs, half as big again as the spot. */
export function square(i, g, [top, left, bottom, right]) {
  const at = (v, c, from, to) => Math.abs(((v + .5) / SIDE - from) / (to - from) * g - c - .5) < .75;
  return Uint8Array.from({ length: SIDE * SIDE }, (_, p) => +(at(p % SIDE, i % g, left, right) && at(Math.floor(p / SIDE), Math.floor(i / g), top, bottom)));
}
export const average = (small) => small.reduce((a, b) => a + b, 0) / small.length;
const LIGHT = [...'0126621055456455663563565536735535478553366887522789986227999862'].map((v, _, all) => v - all.reduce((s, t) => s + +t, 0) / 64); // light and dark in the average TBX11K X-ray, 8 x 8
/** Saved as a negative, with bright lungs and dark bones? */
export function negative(grey, w, h) {
  const v = new Float64Array(64), n = new Float64Array(64);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = Math.floor(y * 8 / h) * 8 + Math.floor(x * 8 / w); v[i] += grey[y * w + x]; n[i]++; }
  const mean = v.reduce((s, t, i) => s + t / n[i], 0) / 64; let both = 0, a = 0, b = 0;
  v.forEach((t, i) => { const d = t / n[i] - mean; both += d * LIGHT[i]; a += d * d; b += LIGHT[i] ** 2; });
  return both < -.25 * Math.sqrt(a * b);
}

/** Paint the patch flat, in average grey, on the lung crop the model reads. The patch is in whole-picture pixels, the crop covers `box`. */
export function paint(crop, mask, [top, left, bottom, right]) {
  const grey = average(crop), n = Math.sqrt(crop.length), at = (i, from, to) => Math.min(SIDE - 1, Math.floor((from + (i + .5) / n * (to - from)) * SIDE)), xs = Array.from({ length: n }, (_, i) => at(i, left, right));
  return crop.map((v, i) => (mask[at(Math.floor(i / n), top, bottom) * SIDE + xs[i % n]] ? grey : v));
}
/** The TB model's patch scores, as a share from 0 to 1. Shifted by one, which matched doctors' boxes best on TBX11K validation. */
export const suspicion = (map) => map.map((v) => 1 / (1 + Math.exp(1 - v)));
/** Share of patch a that lies on patch b. */
export const shared = (a, b) => a.reduce((s, v, i) => s + (v & b[i]), 0) / Math.max(1, a.reduce((s, v) => s + v, 0));

export function patchText({ base, score, other, moved }) {
  if (score == null) return 'Scoring again…';
  if (moved) return `With the patch here the score is ${score}. Without it, ${base}.`;
  const fell = base - score, change = fell >= 5 ? `With this area hidden, the score falls from ${base} to ${score}.`
    : fell <= -5 ? `With this area hidden, the score rises from ${base} to ${score}, so do not trust this mark.`
    : `Hiding this area barely changes the score, ${base} to ${score}. The reasons lie elsewhere too.`;
  return `${change}${other == null ? '' : ` The same patch on the other side gives ${other}.`} Drag the patch to try another spot.`;
}

/** Where the map peaks, in the words of a report. Names both lungs when both are marked. Assumes the usual view: the patient's right is on the left. */
export function zone(field, n, [top, left, bottom, right] = USUAL) {
  const across = (i) => ((i % n + .5) / n - left) / (right - left), sides = { right: (x) => x <= .42, central: (x) => x > .42 && x < .58, left: (x) => x >= .58 };
  const [at, other] = Object.entries(sides).map(([side, is]) => { let i = -1; field.forEach((v, p) => { if (is(across(p)) && (i < 0 || v > field[i])) i = p; }); return { side, i, v: field[i] }; }).sort((a, b) => b.v - a.v).filter((s, k, [first]) => !k || (first.side !== 'central' && s.side !== 'central'));
  const height = ({ i }) => { const y = ((Math.floor(i / n) + .5) / n - top) / (bottom - top); return y < 1 / 3 ? 'upper' : y < 2 / 3 ? 'mid' : 'lower'; };
  if (!(other?.v > LEVEL)) return `${at.side} ${height(at)} zone`;
  return height(at) === height(other) ? `both ${height(at)} zones` : `${at.side} ${height(at)} and ${other.side} ${height(other)} zones`;
}

/** Share of normal X-rays, in percent, that score below `score`. */
export function rank(score, scores, at) {
  if (score <= scores[0]) return 0;
  for (let i = 1; i < at.length; i++) if (score < scores[i]) return at[i - 1] + (at[i] - at[i - 1]) * (score - scores[i - 1]) / (scores[i] - scores[i - 1]);
  return 100;
}

export function likeness(summary, typical) {
  let dot = 0, len = 0; for (let i = 0; i < typical.length; i++) { dot += summary[i] * typical[i]; len += summary[i] ** 2; }
  return dot / Math.sqrt(len || 1);
}

/** Of 100 people with TB, how many are found; of 100 without, how many are flagged. */
export const atCutoff = (test, cut) => ({ found: test.found[cut], flagged: test.flagged[cut] });

export function draftNote({ name, tb, cut, stand, quiet }) {
  const above = tb >= cut, list = (a) => a.length > 1 ? `${a.slice(0, -1).join(', ')} and ${a.at(-1)}` : a[0];
  return [
    'CHEST X-RAY, COMPUTER DRAFT', `Image: ${name}`, '',
    `TB score: ${tb} of 100, ${above ? 'above' : 'below'} the cut-off of ${cut}.`,
    stand.length ? `Stands out: ${list(stand.map((f) => `${f.name.toLowerCase()} (${f.where})`))}.` : 'No other finding stands out.',
    quiet.length ? `In the normal range: ${list(quiet.map((f) => f.name.toLowerCase()))}.` : '', '',
    above ? 'Suggest a sputum test for TB, and a radiologist to read the image.' : 'A low score does not rule out TB. If symptoms fit, test anyway.',
    'Drafted by ChestRead, a research demo. Not a diagnosis.',
  ].filter((l, i, a) => l || a[i - 1]).join('\n');
}
