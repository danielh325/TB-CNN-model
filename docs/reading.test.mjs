import { test } from 'node:test';
import assert from 'node:assert/strict';
import { shrink, smooth, outline, zone, rank, likeness, atCutoff, draftNote, patch, square, paint, shared, patchText, SIDE } from './reading.js';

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
test('sides are the patient’s sides', () => { assert.equal(zone(spot(1, 1), 72), 'right upper zone'); assert.equal(zone(spot(5, 5), 72), 'left lower zone'); assert.equal(zone(spot(3, 3), 72), 'central mid zone'); });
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
  const field = spot(1, 1), p = patch(field, 72), small = Float32Array.from({ length: SIDE * SIDE }, (_, i) => i % 200), out = paint(small, p), size = (m) => m.reduce((a, b) => a + b, 0);
  assert.ok(size(p) > 500 && p[48 * SIDE + 48] === 1 && p[150 * SIDE + 150] === 0); out.forEach((v, i) => { if (!p[i]) assert.equal(v, small[i]); }); assert.equal(new Set([...out].filter((_, i) => p[i])).size, 1);
  const flip = patch(field, 72, { flip: true }); assert.equal(size(flip), size(p)); assert.equal(flip[48 * SIDE + SIDE - 49], 1); assert.equal(shared(flip, p), 0); assert.equal(shared(p, p), 1);
  assert.equal(patch(field, 72, { dx: .5, dy: .25 })[(48 + 56) * SIDE + 48 + 112], 1);
});
test('49 squares leave no part of the picture untested', () => { const seen = new Uint8Array(SIDE * SIDE); for (let i = 0; i < 49; i++) square(i).forEach((v, p) => { seen[p] |= v; }); assert.ok(seen.every(Boolean)); assert.equal(square(24).reduce((a, b) => a + b, 0), 48 * 48); });
test('the check says plainly when hiding the mark changes nothing', () => {
  assert.match(patchText({ base: 96, score: 60, other: 90 }), /falls from 96 to 60.*other side gives 90/); assert.match(patchText({ base: 96, score: 94 }), /barely changes/); assert.match(patchText({ base: 70, score: 80 }), /do not trust/); assert.doesNotMatch(patchText({ base: 96, score: 94 }), /undefined|other side/);
});
