import { test } from 'node:test';
import assert from 'node:assert/strict';
import { negative, shrink, smooth, outline, zone, rank, likeness, atCutoff, draftNote, patch, square, paint, shared, suspicion, patchText, SIDE } from './reading.js';
import { lungs, resize, even, CROP } from './lungs.js';

test('shrinking keeps a flat picture flat and the average brightness', () => {
  assert.ok(shrink(new Float32Array(500 * 300).fill(90), 500, 300).every((v) => Math.abs(v - 90) < .01));
  const ramp = Float32Array.from({ length: 448 * 448 }, (_, i) => (i % 448) / 448 * 255), out = shrink(ramp, 448, 448);
  assert.ok(Math.abs(out.reduce((a, b) => a + b, 0) / out.length - 127.2) < .5); assert.ok(out[5] < out[100] && out[100] < out[SIDE - 5]);
});
const spot = (row, col) => { const m = new Float32Array(49).fill(-1); m[row * 7 + col] = 4; return smooth(m, 72); };
test('a mark sits where the model looked', () => {
  const field = spot(1, 1), lines = outline(field, 72); assert.ok(lines.length > 20);
  for (const [x, y] of lines) assert.ok(x > .05 && x < .4 && y > .05 && y < .4, `${x} ${y}`);
  const ends = new Map(); for (const [a, b, c, d] of lines) for (const k of [`${a.toFixed(5)},${b.toFixed(5)}`, `${c.toFixed(5)},${d.toFixed(5)}`]) ends.set(k, (ends.get(k) || 0) + 1);
  assert.ok([...ends.values()].every((n) => n % 2 === 0), 'the outline closes');
});
test('a negative is spotted, an ordinary X-ray is left alone', () => {
  const w = 90, h = 110, lung = (x, y) => [.3, .7].some((c) => ((x / w - c) / .15) ** 2 + ((y / h - .42) / .27) ** 2 < 1), body = (x, y) => Math.abs(x / w - .5) < .42 && y / h > .08;
  const usual = Float32Array.from({ length: w * h }, (_, i) => (lung(i % w, Math.floor(i / w)) ? 60 : body(i % w, Math.floor(i / w)) ? 190 : 10));
  assert.equal(negative(usual, w, h), false); assert.equal(negative(usual.map((v) => 255 - v), w, h), true); assert.equal(negative(new Float32Array(w * h).fill(80), w, h), false);
});
test('sides are the patient’s sides', () => { assert.equal(zone(spot(1, 1), 72), 'right upper zone'); assert.equal(zone(spot(5, 5), 72), 'left lower zone'); assert.equal(zone(spot(3, 3), 72), 'central mid zone'); });
test('both lungs are named when both are marked', () => {
  const two = (a, b, v) => { const m = new Float32Array(144); m[a] = 1; m[b] = v; return zone(smooth(m, 72), 72, [0, 0, 1, 1]); };
  assert.equal(two(1 * 12 + 2, 1 * 12 + 9, .9), 'both upper zones'); assert.equal(two(1 * 12 + 2, 10 * 12 + 9, .9), 'right upper and left lower zones'); assert.equal(two(1 * 12 + 2, 1 * 12 + 9, .3), 'right upper zone');
});
test('rank reads between the measured points', () => { const at = [0, 50, 100], s = [.1, .2, .6]; assert.equal(rank(.05, s, at), 0); assert.equal(rank(.2, s, at), 50); assert.ok(Math.abs(rank(.4, s, at) - 75) < 1e-9); assert.equal(rank(.9, s, at), 100); });
test('likeness is 1 for the typical chest and 0 for something unrelated', () => { assert.ok(Math.abs(likeness([3, 4], [.6, .8]) - 1) < 1e-9); assert.ok(Math.abs(likeness([4, -3], [.6, .8])) < 1e-9); });
test('a stricter cut-off never finds more people', async () => {
  const { test: t, start, normal } = await import('./data.js'); assert.equal(t.found.length, 101); assert.equal(normal.names.length, 18);
  for (let c = 1; c <= 100; c++) { const a = atCutoff(t, c - 1), b = atCutoff(t, c); assert.ok(b.found <= a.found && b.flagged <= a.flagged); }
  assert.ok(atCutoff(t, start).found > atCutoff(t, start).flagged);
});
test('the note never calls a low score healthy', () => {
  const low = draftNote({ name: 'a.png', tb: 12, cut: 50, stand: [], quiet: [{ name: 'Mass' }] }); assert.match(low, /below the cut-off/); assert.match(low, /does not rule out TB/); assert.match(low, /Not a diagnosis/);
  const high = draftNote({ name: 'a.png', tb: 88, cut: 50, stand: [{ name: 'Nodule', where: 'left mid zone' }], quiet: [] }); assert.match(high, /sputum test/); assert.match(high, /nodule \(left mid zone\)/); assert.doesNotMatch(high, /undefined/);
});
test('the patch hides the outlined area and nothing else', () => {
  const field = spot(1, 1), p = patch(field, 72), small = Float32Array.from({ length: SIDE * SIDE }, (_, i) => i % 200), out = paint(small, p, [0, 0, 1, 1]), size = (m) => m.reduce((a, b) => a + b, 0);
  assert.ok(size(p) > 500 && p[48 * SIDE + 48] === 1 && p[150 * SIDE + 150] === 0); out.forEach((v, i) => { if (!p[i]) assert.equal(v, small[i]); }); assert.equal(new Set([...out].filter((_, i) => p[i])).size, 1);
  const flip = patch(field, 72, { flip: true }); assert.equal(size(flip), size(p)); assert.equal(flip[48 * SIDE + SIDE - 49], 1); assert.equal(shared(flip, p), 0); assert.equal(shared(p, p), 1);
  assert.equal(patch(field, 72, { dx: .5, dy: .25 })[(48 + 56) * SIDE + 48 + 112], 1);
});
const BOX = [.2, .1, .8, .9]; // where the lungs are in this made-up picture: top, left, bottom, right
test('25 squares leave no part of the lungs untested', () => {
  const seen = new Uint8Array(SIDE * SIDE), at = (v) => Math.round(v * SIDE); for (let i = 0; i < 25; i++) square(i, 5, BOX).forEach((v, p) => { seen[p] |= v; });
  for (let y = at(.21); y < at(.79); y++) for (let x = at(.11); x < at(.89); x++) assert.ok(seen[y * SIDE + x], `${x} ${y}`);
  assert.equal(seen[5 * SIDE + 5], 0);
});
test('a map of the lungs lands on the right spot of the whole picture', () => {
  const m = new Float32Array(144).fill(-8); m[2 * 12 + 9] = 6; const field = smooth(suspicion(m), 72, BOX), i = field.indexOf(Math.max(...field));
  assert.ok(Math.abs((i % 72 + .5) / 72 - (.1 + .8 * 9.5 / 12)) < .02 && Math.abs((Math.floor(i / 72) + .5) / 72 - (.2 + .6 * 2.5 / 12)) < .02); assert.equal(zone(field, 72, BOX), 'left upper zone');
  field.forEach((v, p) => { if (Math.floor(p / 72) / 72 < .18 || (p % 72) / 72 > .91) assert.equal(v, 0); });
});
test('hiding a spot greys the same spot in the crop the model reads', () => {
  const crop = Float32Array.from({ length: CROP * CROP }, (_, i) => i % 200), out = paint(crop, square(0, 5, BOX), BOX), changed = out.reduce((s, v, i) => s + (v !== crop[i]), 0) / out.length;
  assert.ok(Math.abs(changed - (1.25 / 5) ** 2) < .01, String(changed)); assert.notEqual(out[3 * CROP + 3], crop[3 * CROP + 3]); assert.equal(out[200 * CROP + 200], crop[200 * CROP + 200]);
});
test('the lung crop keeps to the box, and survives a tiny or flat picture', () => {
  const w = 400, h = 300, grey = Float32Array.from({ length: w * h }, (_, i) => { const x = (i % w) / w, y = Math.floor(i / w) / h; return x < .1 || x > .9 || y < .2 || y > .8 ? 255 : x < .5 ? 40 : 160; });
  const out = lungs(grey, w, h, BOX), row = out.subarray(168 * CROP, 169 * CROP); assert.equal(out.length, CROP * CROP); assert.ok(row[60] < row[270], 'left is darker'); assert.ok(Math.abs(row[60] - row[100]) < 3, 'flat areas stay flat');
  for (const [a, b] of [[12, 9], [336, 336]]) assert.ok(lungs(new Float32Array(a * b).fill(90), a, b, [0, 0, 1, 1]).every((v) => v >= 0 && v <= 255));
});
test('a big picture and a small copy of it give the same crop', () => {
  const draw = (n) => Float32Array.from({ length: n * n }, (_, i) => 120 + 70 * Math.sin((i % n) / n * 9) + 40 * Math.cos(Math.floor(i / n) / n * 7)), box = [.1, .1, .9, .9], small = lungs(draw(640), 640, 640, box), big = lungs(draw(1920), 1920, 1920, box);
  let gap = 0; small.forEach((v, i) => { gap += Math.abs(v - big[i]) / small.length; }); assert.ok(gap < 3, `average gap ${gap}`); assert.ok(small.reduce((s, v) => s + v, 0) / small.length > 60);
});
test('resizing keeps the average, and evening out keeps the order of light and dark', () => {
  const ramp = Float32Array.from({ length: 300 * 200 }, (_, i) => i % 300), mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  assert.ok(Math.abs(mean(resize(ramp, 300, 200, 100, 70)) - 149.5) < .1); assert.ok(Math.abs(mean(resize(ramp, 300, 200, 600, 400)) - 149.5) < .5);
  const px = Uint8Array.from({ length: 64 * 64 }, (_, i) => (i % 64) * 4), out = even(px, 64, 64); assert.ok(out[32 * 64 + 5] < out[32 * 64 + 30] && out[32 * 64 + 30] < out[32 * 64 + 60]);
});
test('the check says plainly when hiding the mark changes nothing', () => {
  assert.match(patchText({ base: 96, score: 60, other: 90 }), /falls from 96 to 60.*other side gives 90/); assert.match(patchText({ base: 96, score: 94 }), /barely changes/); assert.match(patchText({ base: 70, score: 80 }), /do not trust/); assert.doesNotMatch(patchText({ base: 96, score: 94 }), /undefined|other side/);
});
