// Everything that turns pixels and model outputs into a reading. No page code here, so it can be tested on its own.
export const SIDE = 224;
const LEVEL = .55, PATCH = 48; // how strong a spot must be to be outlined; the side of the cover map's patch, in pixels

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

/** Smooth the model's 7 x 7 map to n x n, from 0 to 1. Only parts that raise the score count. */
export function smooth(map, n = 72) {
  const g = 7, out = new Float32Array(n * n), w = Array.from({ length: n }, (_, i) => {
    const k = Array.from({ length: g }, (_, c) => Math.exp(-(((i + .5) / n * g - c - .5) ** 2) / (2 * .55 ** 2))), s = k.reduce((a, b) => a + b, 0); return k.map((v) => v / s);
  });
  let top = 1e-9;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { let s = 0; for (let r = 0; r < g; r++) for (let c = 0; c < g; c++) s += w[y][r] * w[x][c] * Math.max(0, map[r * g + c]); top = Math.max(top, out[y * n + x] = s); }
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
/** A square patch on spot i of the model's 7 x 7 grid. */
export function square(i) {
  const at = (v, c) => Math.abs(v + .5 - (c * 32 + 16)) < PATCH / 2;
  return Uint8Array.from({ length: SIDE * SIDE }, (_, p) => +(at(p % SIDE, i % 7) && at(Math.floor(p / SIDE), Math.floor(i / 7))));
}
export const average = (small) => small.reduce((a, b) => a + b, 0) / small.length;
/** Paint the patch flat, in the picture's average grey. */
export function paint(small, mask) { const grey = average(small); return small.map((v, i) => (mask[i] ? grey : v)); }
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

/** Where the map peaks, in the words of a report. Assumes the usual view: the patient's right is on the left. */
export function zone(field, n) {
  const i = field.indexOf(Math.max(...field)), x = (i % n) / n, y = Math.floor(i / n) / n;
  return `${x > .43 && x < .57 ? 'central' : x < .5 ? 'right' : 'left'} ${y < .38 ? 'upper' : y < .6 ? 'mid' : 'lower'} zone`;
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
