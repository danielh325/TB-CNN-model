import './cores.js';
import { shrink, smooth, suspicion, zone, rank, likeness, atCutoff, draftNote, patch, square, paint, average, shared, patchText } from './reading.js';
import { lungs } from './lungs.js';
import { open } from './files.js';
import { get, run, watch } from './models.js';
import { Viewer } from './viewer.js';
import { words } from './words.js';
import { normal, typical, scale, test, start, samples, about } from './data.js';

const $ = (id) => document.getElementById(id), N = 72, SPOTS = 5, STANDS_OUT = 99, LIKE_A_CHEST = .55, COLOURFUL = 12;
const studies = []; let current = null, cut = start, mark = null, cover = null; // cover: the grey patch, when it is on
const view = new Viewer($('film'), $('marks'), (v) => {
  const { width, height } = v.study.canvas;
  $('corner').textContent = `${width} × ${height} px\n${Math.round(v.scale / v.base * 100)}%${v.study.turned ? '\nSaved as a negative, turned back' : ''}`;
  $('bright').value = v.bright; $('contrast').value = v.contrast; $('invert').setAttribute('aria-pressed', v.inverted);
}, (dx, dy) => moveCover(dx, dy));

// ---- reading -----------------------------------------------------------
const toScore = (odds) => Math.round(100 / (1 + Math.exp(-(odds - scale.mid) / scale.spread)));

function findings(out, box) {
  return normal.names.map((key, i) => {
    const field = smooth(out.map.subarray(49 * i, 49 * i + 49), N), [name, about] = words[key];
    return { name, about, field, n: N, label: name, where: zone(field, N, box), rank: rank(out.score[i], normal.scores[i], normal.at) };
  }).sort((a, b) => b.rank - a.rank);
}

async function read(study) {
  if (study.busy || study.findings) return;
  study.busy = true; study.error = null; if (study === current) render();
  try {
    study.small ??= shrink(study.grey, study.canvas.width, study.canvas.height);
    // the findings model also tells where the lungs are, and whether this is a chest X-ray at all
    const out = await run('findings', study.small); study.box ??= lungBox(out.box);
    const like = likeness(out.summary, typical);
    study.odd = !study.sample && (like < LIKE_A_CHEST || study.colour > COLOURFUL);
    study.tb ??= toTb(study, await run('tb', cropOf(study)));
    study.findings = findings(out, study.box);
  } catch (e) { console.error(e); study.error = 'The reading did not finish. Check your connection and try again.'; }
  study.busy = false;
  if (study === current) { mark ??= pickMark(study); render(); }
}
/** A picture without clear lungs is read whole. */
const lungBox = ([top, left, bottom, right]) => (bottom - top > .2 && right - left > .2 ? [top, left, bottom, right] : [0, 0, 1, 1]);
const cropOf = (study) => study.crop ??= lungs(study.grey, study.canvas.width, study.canvas.height, study.box);
function toTb(study, { score: [odds], map }) {
  const evidence = toMark(suspicion(Float32Array.from(map)), study.box);
  return { odds, score: toScore(odds), n: N, map: 'evidence', maps: { evidence }, ...evidence };
}
function toMark(map, box) { const field = smooth(map, N, box), where = zone(field, N, box); return { field, where, label: `TB, ${where}` }; }

// ---- checking the mark -------------------------------------------------
const oddsWith = async (study, mask) => (await run('tb', paint(cropOf(study), mask, study.box))).score[0];
const calm = matchMedia('(prefers-reduced-motion: reduce)');

/** Hide one spot of the lungs at a time and map how far the score falls. */
async function mapByCovering(study) {
  const { tb, box } = study, map = new Float32Array(SPOTS ** 2);
  try {
    for (tb.spot = 0; tb.spot < map.length; tb.spot++) {
      if (study !== current) tb.map = 'evidence'; // left half way: fall back to the map that is ready
      if (tb.map !== 'cover') return;
      render(); map[tb.spot] = tb.odds - await oddsWith(study, square(tb.spot, SPOTS, box));
    }
    tb.maps.cover = toMark(map, box);
    if (tb.map === 'cover') Object.assign(tb, tb.maps.cover);
  } catch (e) { console.error(e); tb.map = 'evidence'; tb.failed = true; } finally { tb.spot = null; }
  if (study === current) render();
}
/** On a phone the X-ray is above the buttons, so bring it back into view. */
const toPicture = () => { if (matchMedia('(max-width: 860px)').matches) $('film').scrollIntoView({ block: 'start', behavior: calm.matches ? 'auto' : 'smooth' }); };
function useMap(name) {
  const { tb } = current; cover = null; mark = tb; tb.failed = false; tb.map = name;
  if (tb.maps[name]) Object.assign(tb, tb.maps[name]); else if (tb.spot == null) mapByCovering(current);
  render();
}
const coverAt = (tb, move) => patch(tb.field, tb.n, move);
async function scoreCover() {
  const study = current, c = cover, { tb } = study; if (c.busy) { c.again = true; return; }
  c.busy = true;
  try {
    do { c.again = false; const moved = !!(c.dx || c.dy), score = toScore(await oddsWith(study, coverAt(tb, c))); if (cover !== c) return; Object.assign(c, { score, moved }); render(); } while (c.again);
    const flip = coverAt(tb, { flip: true });
    if (!c.moved && shared(flip, coverAt(tb)) < .2) { const other = toScore(await oddsWith(study, flip)); if (cover !== c) return; c.other = other; render(); }
  } catch (e) { console.error(e); if (cover === c) { cover = null; tb.failed = true; render(); } }
  c.busy = false; if (c.again) scoreCover();
}
function moveCover(dx, dy) {
  if (!cover) return; const { field, n } = current.tb, i = field.indexOf(Math.max(...field)), x = (i % n) / n, y = Math.floor(i / n) / n;
  cover.dx = Math.min(1 - x, Math.max(-x, cover.dx + dx)); cover.dy = Math.min(1 - y, Math.max(-y, cover.dy + dy)); render(); scoreCover();
}
const the = (where) => (where.startsWith('both') ? where : `the ${where}`);
function renderCheck(tb) {
  for (const r of document.getElementsByName('map')) r.checked = r.value === tb.map;
  const { evidence, cover: covered } = tb.maps, mapping = tb.spot != null && tb.map === 'cover';
  $('map-text').textContent = tb.failed ? 'That did not finish. Try again.' : mapping ? `Hiding one spot at a time and scoring again, ${tb.spot + 1} of ${SPOTS ** 2}.`
    : `${tb.map === 'cover' ? 'How far the score falls when each spot is hidden.' : 'How suspicious each spot looks to the model.'}${!covered ? '' : covered.where === evidence.where ? ` Both maps point to ${the(evidence.where)}.` : ` Evidence points to ${the(evidence.where)}, the cover test to ${the(covered.where)}.`}`;
  $('patch').disabled = mapping; $('patch').setAttribute('aria-pressed', !!cover);
  $('now').hidden = !cover; $('now').replaceChildren(make('b', { textContent: cover?.score ?? '…' }), `was ${tb.score}`);
  $('patch-text').textContent = cover ? patchText({ base: tb.score, ...cover }) : '';
}
const stands = (study) => (study.findings || []).filter((f) => f.rank >= STANDS_OUT);
const pickMark = (study) => (study.odd && !study.forced ? null : study.tb && study.tb.score >= cut ? study.tb : stands(study)[0] ?? null);

// ---- page --------------------------------------------------------------
const make = (tag, props = {}, ...kids) => { const el = Object.assign(document.createElement(tag), props); el.append(...kids); return el; };
let share = 0;
watch((s) => { share = s; busy(); });
function busy() {
  const el = $('busy'), on = current && (current.busy || (cover?.busy && share < 1) || (current.tb?.spot != null && share < 1));
  el.textContent = !on ? '' : share < 1 ? `Getting the model ready, ${Math.round(share * 100)}%. This happens once.` : 'Reading the X-ray…';
  el.style.setProperty('--done', `${share * 100}%`);
}

function render() {
  const s = current, hold = s.odd && !s.forced, tb = hold ? null : s.tb, list = hold ? null : s.findings;
  if (cover && mark !== tb) cover = null;
  if (!cover) $('now').hidden = true;
  busy();
  const problem = $('problem'); problem.hidden = !(s.error || hold);
  problem.replaceChildren(s.error || (hold ? 'This does not look like a chest X-ray from the front, so a reading would mean little.' : ''));
  if (s.error) problem.append(make('br'), make('button', { type: 'button', textContent: 'Try again', onclick: () => read(s) }));
  else if (hold) problem.append(make('br'), make('button', { type: 'button', textContent: 'Read it anyway', onclick: () => { s.forced = true; mark = pickMark(s); render(); } }));

  $('tb').hidden = !tb;
  if (tb) {
    const above = tb.score >= cut, { found, flagged } = atCutoff(test, cut);
    $('tb').classList.toggle('above', above);
    $('tb-score').textContent = tb.score; $('tb-word').textContent = above ? 'Above the cut-off' : 'Below the cut-off';
    $('tb-bar').style.width = `${tb.score}%`; $('cut').value = cut; $('cut').setAttribute('aria-valuetext', `${cut} of 100`);
    $('cut-text').textContent = `Cut-off ${cut}, drag to change. In ${test.n.toLocaleString('en')} X-rays from ${test.place} it finds ${found} of 100 people with TB and wrongly flags ${flagged} of 100 without.`;
    $('tb-next').textContent = above ? 'Next step: a sputum test. An X-ray alone cannot confirm TB.' : 'This does not rule out TB. If symptoms fit, test anyway.';
    $('check').hidden = !above; if (above) renderCheck(tb);
    $('tb-show').hidden = !above; $('tb-show').textContent = mark === tb ? 'Hide mark' : 'Show where';
    $('answer').hidden = !s.sample; if (s.sample) $('answer-text').textContent = s.sample.answer;
  }
  $('found').hidden = !list; $('note').hidden = !(list && tb);
  if (list) {
    const out = stands(s), rest = list.filter((f) => f.rank < STANDS_OUT);
    $('stand').replaceChildren(...(out.length ? out.map((f) => {
      const on = mark === f;
      return make('li', {}, make('button', { type: 'button', ariaPressed: String(on), onclick: () => { mark = on ? null : f; render(); } }, make('b', {}, f.name, make('i', { textContent: f.where })), make('span', { textContent: f.about })));
    }) : [make('li', {}, make('p', { textContent: 'Nothing else stands out.' }))]));
    $('quiet-title').textContent = `${rest.length} more checked, in the normal range`;
    $('quiet').replaceChildren(...rest.map((f) => make('li', {}, f.name, make('span', { textContent: `higher than ${Math.floor(f.rank)}%` }))));
    if (tb) $('note-text').value = draftNote({ name: s.name, tb: tb.score, cut, stand: out, quiet: rest });
  }
  const mapping = tb && tb.map === 'cover' && tb.spot != null && !calm.matches, mask = cover ? coverAt(tb, cover) : mapping ? square(tb.spot, SPOTS, s.box) : null;
  view.point(cover?.dx || cover?.dy || mapping ? null : mark, mask, mask && average(s.small));
  $('marks').setAttribute('aria-label', `Chest X-ray, ${s.name}.${mark ? ` Marked: ${mark.label}.` : ''} Arrow keys move ${cover ? 'the patch' : 'it'}, plus and minus zoom.`);
}

function select(study) {
  current = study; cover = null; mark = pickMark(study); $('copied').textContent = ''; $('answer').open = false;
  for (const b of $('strip').querySelectorAll('button')) b.setAttribute('aria-current', b.study === study);
  view.show(study); render(); read(study);
}
function add(study) {
  const thumb = document.createElement('canvas'), { canvas } = study, k = 200 / Math.min(canvas.width, canvas.height);
  thumb.width = canvas.width * k; thumb.height = canvas.height * k; const g = thumb.getContext('2d'); g.imageSmoothingQuality = 'high'; g.drawImage(canvas, 0, 0, thumb.width, thumb.height);
  const b = make('button', { type: 'button', onclick: () => select(study) }, make('img', { src: thumb.toDataURL('image/jpeg', .85), alt: '' }), make('span', { textContent: study.name, title: study.name })); b.study = study;
  studies.push(study); const li = make('li', {}, b); study.sample ? $('strip').append(li) : $('strip').prepend(li);
}
async function take(files) {
  let first = null; const failed = [];
  for (const file of files) try { const s = { name: file.name || 'Pasted picture', ...await open(file) }; add(s); first ??= s; } catch (e) { failed.push(`${file.name}: ${e.message}`); }
  if (first) select(first);
  if (failed.length) { $('problem').hidden = false; $('problem').textContent = failed.join(' '); }
}

// ---- input -------------------------------------------------------------
$('file').addEventListener('change', (e) => { take([...e.target.files]); e.target.value = ''; });
let over = 0; const dragging = (on) => document.body.classList.toggle('dragging', on);
addEventListener('dragenter', (e) => { e.preventDefault(); over++; dragging(true); }); addEventListener('dragleave', () => { if (--over <= 0) { over = 0; dragging(false); } });
addEventListener('dragover', (e) => e.preventDefault()); addEventListener('drop', (e) => { e.preventDefault(); over = 0; dragging(false); if (e.dataTransfer.files.length) take([...e.dataTransfer.files]); });
addEventListener('paste', (e) => { if (e.clipboardData.files.length) take([...e.clipboardData.files]); });
$('cut').addEventListener('input', (e) => { const was = mark === current.tb || !mark; cut = +e.target.value; if (was) mark = pickMark(current); render(); });
$('tb-show').addEventListener('click', () => { mark = mark === current.tb ? null : current.tb; render(); });
for (const r of document.getElementsByName('map')) r.addEventListener('change', () => { useMap(r.value); toPicture(); });
$('patch').addEventListener('click', () => { cover = cover ? null : { dx: 0, dy: 0 }; current.tb.failed = false; if (cover) { mark = current.tb; scoreCover(); toPicture(); } render(); });
$('in').addEventListener('click', () => view.zoom(1.4)); $('out').addEventListener('click', () => view.zoom(1 / 1.4)); $('reset').addEventListener('click', () => view.reset());
$('bright').addEventListener('input', (e) => view.light({ bright: +e.target.value })); $('contrast').addEventListener('input', (e) => view.light({ contrast: +e.target.value }));
$('invert').addEventListener('click', () => view.light({ inverted: !view.inverted }));
for (const r of document.getElementsByName('style')) r.addEventListener('change', () => { view.style = r.value; view.draw(); });
addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || $('about').open || /^(INPUT|TEXTAREA)$/.test(e.target.tagName)) return;
  const act = { '+': () => view.zoom(1.4), '=': () => view.zoom(1.4), '-': () => view.zoom(1 / 1.4), 0: () => view.reset(), i: () => $('invert').click(), I: () => $('invert').click() }[e.key]
    ?? (e.target.id !== 'marks' ? null : cover ? { ArrowLeft: () => moveCover(-.03, 0), ArrowRight: () => moveCover(.03, 0), ArrowUp: () => moveCover(0, -.03), ArrowDown: () => moveCover(0, .03) }[e.key]
      : { ArrowLeft: () => view.move(40, 0), ArrowRight: () => view.move(-40, 0), ArrowUp: () => view.move(0, 40), ArrowDown: () => view.move(0, -40) }[e.key]);
  if (act) { e.preventDefault(); act(); }
});
$('copy').addEventListener('click', async () => { try { await navigator.clipboard.writeText($('note-text').value); $('copied').textContent = 'Copied'; } catch { $('note-text').select(); $('copied').textContent = 'Press Ctrl or ⌘ + C'; } });
$('print').addEventListener('click', () => print());
$('about-open').addEventListener('click', () => $('about').showModal()); $('about').addEventListener('click', (e) => { if (e.target === $('about')) $('about').close(); });
$('about-text').innerHTML = about; // our own text from data.js, never a visitor's

// ---- start -------------------------------------------------------------
for (const s of samples) {
  const res = await fetch(s.file), picture = await open(new File([await res.blob()], s.file, { type: 'image/jpeg' })), study = { name: s.name, sample: s, box: s.box, ...picture };
  study.tb = toTb(study, s); // read ahead of time by the same model, so the big download waits until it is needed
  add(study); if (!current) { select(study); get('findings').catch(() => {}); }
}
