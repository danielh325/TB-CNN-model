// The X-ray on its light box: zoom, move, brightness, contrast, invert, and the marks drawn on top.
import { outline, SIDE } from './reading.js';
const YELLOW = '#ffd21f';

export class Viewer {
  constructor(film, marks, onChange, onDrag) {
    Object.assign(this, { film, marks, onChange, study: null, mark: null, patch: null, style: 'outline', heat: document.createElement('canvas'), cover: Object.assign(document.createElement('canvas'), { width: SIDE, height: SIDE }) }); this.reset();
    new ResizeObserver(() => { if (!this.moved) this.fit(); this.draw(); }).observe(marks);
    const on = (t, f, o) => marks.addEventListener(t, f, o), hands = new Map(); let span = 0, onPatch = false;
    const share = (e) => [(e.offsetX - this.x) / (this.scale * this.study.canvas.width), (e.offsetY - this.y) / (this.scale * this.study.canvas.height)];
    on('wheel', (e) => { e.preventDefault(); this.zoom(Math.exp(-e.deltaY * (e.ctrlKey ? .01 : .0018)), e.offsetX, e.offsetY); }, { passive: false });
    on('dblclick', () => this.reset());
    on('pointerdown', (e) => { if (!this.study) return; const [u, v] = share(e); onPatch = !!this.patch?.[Math.floor(v * SIDE) * SIDE + Math.floor(u * SIDE)]; marks.setPointerCapture(e.pointerId); hands.set(e.pointerId, [e.offsetX, e.offsetY]); span = 0; });
    on('pointermove', (e) => {
      const was = hands.get(e.pointerId); if (!was) return; hands.set(e.pointerId, [e.offsetX, e.offsetY]);
      if (hands.size === 2) { const [a, b] = [...hands.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (span) this.zoom(d / span, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2); span = d; return; }
      const dx = e.offsetX - was[0], dy = e.offsetY - was[1];
      if (onPatch) onDrag(dx / (this.scale * this.study.canvas.width), dy / (this.scale * this.study.canvas.height));
      else if (e.shiftKey) this.light({ contrast: this.contrast + dx * .004, bright: this.bright - dy * .004 }); else this.move(dx, dy);
    });
    for (const t of ['pointerup', 'pointercancel']) on(t, (e) => { hands.delete(e.pointerId); span = 0; });
  }
  show(study) { this.study = study; this.reset(); }
  reset() { this.bright = 1; this.contrast = 1; this.inverted = false; this.fit(); this.draw(); }
  fit() {
    this.moved = false; if (!this.study) return;
    const { clientWidth: w, clientHeight: h } = this.marks, { width, height } = this.study.canvas;
    this.scale = this.base = Math.min(w / width, h / height); this.x = (w - width * this.scale) / 2; this.y = (h - height * this.scale) / 2;
  }
  zoom(k, cx = this.marks.clientWidth / 2, cy = this.marks.clientHeight / 2) {
    if (!this.study) return; const next = Math.min(this.base * 12, Math.max(this.base, this.scale * k)); k = next / this.scale;
    this.x = cx - (cx - this.x) * k; this.y = cy - (cy - this.y) * k; this.scale = next; this.moved = next > this.base; if (!this.moved) this.fit(); this.move(0, 0);
  }
  move(dx, dy) {
    if (!this.study) return; const { clientWidth: w, clientHeight: h } = this.marks, { width, height } = this.study.canvas;
    const hold = (v, view, size) => size <= view ? (view - size) / 2 : Math.min(0, Math.max(view - size, v)); // never lose the picture off the edge
    this.x = hold(this.x + dx, w, width * this.scale); this.y = hold(this.y + dy, h, height * this.scale); this.draw();
  }
  light({ bright = this.bright, contrast = this.contrast, inverted = this.inverted }) {
    this.bright = Math.min(2, Math.max(.4, bright)); this.contrast = Math.min(2.5, Math.max(.4, contrast)); this.inverted = inverted; this.draw();
  }
  /** Show a mark and, if given, a flat patch that hides part of the picture. */
  point(mark, patch = null, grey = 0) {
    this.mark = mark;
    if (patch && patch !== this.patch) { const q = this.cover.getContext('2d'), px = q.createImageData(SIDE, SIDE); patch.forEach((v, i) => { if (v) px.data.set([grey, grey, grey, 255], 4 * i); }); q.putImageData(px, 0, 0); }
    this.patch = patch; this.draw();
  }

  draw() {
    const { film, marks, study } = this, w = marks.clientWidth, h = marks.clientHeight, dpr = Math.min(devicePixelRatio || 1, 2);
    for (const c of [film, marks]) { if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); } c.getContext('2d').setTransform(dpr, 0, 0, dpr, 0, 0); c.getContext('2d').clearRect(0, 0, w, h); }
    marks.style.touchAction = this.moved || this.patch ? 'none' : ''; // on phones a finger scrolls the page until you zoom in
    film.style.filter = `brightness(${this.bright}) contrast(${this.contrast})${this.inverted ? ' invert(1)' : ''}`;
    if (!study) return;
    const g = film.getContext('2d'), sw = study.canvas.width * this.scale, sh = study.canvas.height * this.scale;
    g.imageSmoothingQuality = 'high'; g.drawImage(study.canvas, this.x, this.y, sw, sh); if (this.patch) g.drawImage(this.cover, this.x, this.y, sw, sh);
    if (this.mark && this.style !== 'off') this.drawMark(marks.getContext('2d'), sw, sh, w, h);
    this.onChange?.(this);
  }
  drawMark(g, sw, sh, w, h) {
    const { field, n, label } = this.mark;
    if (this.style === 'heat') {
      const c = this.heat, q = c.getContext('2d'); c.width = c.height = n; const px = q.createImageData(n, n);
      field.forEach((v, i) => { px.data.set([255, 200 - 110 * v, 20, 210 * Math.max(0, v - .15) ** 1.2], 4 * i); });
      q.putImageData(px, 0, 0); g.imageSmoothingQuality = 'high'; g.drawImage(c, this.x, this.y, sw, sh); return;
    }
    const lines = outline(field, n).map(([a, b, c, d]) => [this.x + a * sw, this.y + b * sh, this.x + c * sw, this.y + d * sh]); if (!lines.length) return;
    // drawn twice, slightly apart, like the wax pencil radiologists marked film with
    g.lineCap = 'round'; g.strokeStyle = YELLOW;
    for (const [off, width, alpha] of [[0, 3, .95], [1.4, 1.6, .55]]) { g.globalAlpha = alpha; g.lineWidth = width; g.beginPath(); for (const [a, b, c, d] of lines) { g.moveTo(a + off, b - off); g.lineTo(c + off, d - off); } g.stroke(); }
    g.globalAlpha = 1;
    // the name sits beside the strongest part of the mark, never on it
    g.font = '600 15px Archivo, system-ui, sans-serif'; const tw = g.measureText(label).width, i = field.indexOf(Math.max(...field)), px = this.x + (i % n) / n * sw, py = this.y + Math.floor(i / n) / n * sh, near = lines.filter((l) => Math.hypot(l[0] - px, l[1] - py) < .24 * sw), part = near.length ? near : lines;
    const xs = part.flatMap((l) => [l[0], l[2]]), ys = part.flatMap((l) => [l[1], l[3]]);
    const left = Math.min(...xs), right = Math.max(...xs), low = Math.max(...ys), beside = right + 12 + tw < w - 8 ? right + 12 : left - 12 - tw > 8 ? left - 12 - tw : null;
    const tx = beside ?? Math.min(w - tw - 12, Math.max(12, left)), ty = beside === null ? Math.min(h - 12, low + 24) : Math.max(22, (Math.min(...ys) + low) / 2 + 5);
    g.lineWidth = 5; g.lineJoin = 'round'; g.strokeStyle = '#000b'; g.strokeText(label, tx, ty); g.fillStyle = YELLOW; g.fillText(label, tx, ty);
  }
}
