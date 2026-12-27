// Cuts an X-ray down to the lungs and evens out its contrast, exactly as the TB model's training pictures were (OpenCV's area resize and CLAHE).
export const CROP = 336;
const MOST = 1280, TILES = 8, MARGIN_CUT = .01;

/** Resize a grey picture. Each new pixel is the average of the area it covers; when enlarging, a straight blend. */
export function resize(grey, w, h, W, H) {
  const plan = (from, to) => { const step = from / to, areas = w >= W && h >= H; return Array.from({ length: to }, (_, i) => {
    if (!areas) { const c = Math.min(from - 1, Math.max(0, (i + .5) * step - .5)), a = Math.floor(c), t = c - a; return { at: a, k: a + 1 < from ? [1 - t, t] : [1] }; }
    const a = i * step, b = Math.min(from, a + step), at = Math.floor(a + 1e-9), k = []; for (let j = at; j < b - 1e-9; j++) k.push((Math.min(b, j + 1) - Math.max(a, j)) / (b - a)); return { at, k }; }); };
  const cols = plan(w, W), rows = plan(h, H), half = new Float32Array(W * h), out = new Float32Array(W * H);
  for (let y = 0; y < h; y++) for (let x = 0; x < W; x++) { const { at, k } = cols[x]; let s = 0; for (let j = 0; j < k.length; j++) s += k[j] * grey[y * w + at + j]; half[y * W + x] = s; }
  for (let y = 0; y < H; y++) { const { at, k } = rows[y]; for (let j = 0; j < k.length; j++) for (let x = 0; x < W; x++) out[y * W + x] += k[j] * half[(at + j) * W + x]; }
  return out;
}

/** The value below which `share` of the whole numbers 0..255 in a histogram fall, as numpy.percentile does it. */
function level(count, size, share) {
  const at = share * (size - 1), nth = (n) => { let seen = 0; for (let v = 0; v < 256; v++) { seen += count[v]; if (seen > n) return v; } return 255; }, low = Math.floor(at);
  return nth(low) + (at - low) * (nth(Math.min(size - 1, low + 1)) - nth(low));
}

/** Contrast evened out tile by tile, with a limit of 1: OpenCV's createCLAHE(1.0, (8, 8)). */
export function even(px, w, h) {
  const W = Math.ceil(w / TILES) * TILES, H = Math.ceil(h / TILES) * TILES, full = w === W && h === H, tw = full ? w / TILES : (w + TILES - w % TILES) / TILES, th = full ? h / TILES : (h + TILES - h % TILES) / TILES;
  const mirror = (i, n) => (i < n ? i : Math.max(0, 2 * n - 2 - i)), limit = Math.max(1, Math.floor(tw * th / 256)), maps = [];
  for (let r = 0; r < TILES; r++) for (let c = 0; c < TILES; c++) {
    const count = new Int32Array(256); for (let y = r * th; y < (r + 1) * th; y++) for (let x = c * tw; x < (c + 1) * tw; x++) count[px[mirror(y, h) * w + mirror(x, w)]]++;
    let over = 0; for (let v = 0; v < 256; v++) if (count[v] > limit) { over += count[v] - limit; count[v] = limit; }
    const each = Math.floor(over / 256); let left = over - each * 256; for (let v = 0; v < 256; v++) count[v] += each;
    if (left) { const step = Math.max(1, Math.floor(256 / left)); for (let v = 0; v < 256 && left > 0; v += step, left--) count[v]++; }
    const map = new Uint8Array(256); let sum = 0; for (let v = 0; v < 256; v++) { sum += count[v]; map[v] = Math.min(255, Math.round(sum * 255 / (tw * th))); } maps.push(map);
  }
  const out = new Uint8Array(w * h), near = (i, t) => { const f = i / t - .5, a = Math.floor(f); return [Math.max(0, a), Math.min(TILES - 1, a + 1), f - a]; }, xs = Array.from({ length: w }, (_, x) => near(x, tw));
  for (let y = 0; y < h; y++) { const [r0, r1, v] = near(y, th); for (let x = 0; x < w; x++) { const [c0, c1, u] = xs[x], p = px[y * w + x]; out[y * w + x] = Math.round((maps[r0 * TILES + c0][p] * (1 - u) + maps[r0 * TILES + c1][p] * u) * (1 - v) + (maps[r1 * TILES + c0][p] * (1 - u) + maps[r1 * TILES + c1][p] * u) * v); } }
  return out;
}

/** The model's 336 x 336 input. box: top, left, bottom and right of the lungs, as shares of the picture. */
export function lungs(grey, w, h, [top, left, bottom, right]) {
  const k = Math.min(1, MOST / Math.max(w, h)), W = Math.round(w * k), H = Math.round(h * k), all = k < 1 ? resize(grey, w, h, W, H) : grey;
  const y0 = Math.floor(top * H), x0 = Math.floor(left * W), ch = Math.max(TILES, Math.ceil(bottom * H) - y0), cw = Math.max(TILES, Math.ceil(right * W) - x0), size = cw * ch, count = new Int32Array(256), cut = new Uint8Array(size);
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) { cut[y * cw + x] = all[Math.min(H - 1, y0 + y) * W + Math.min(W - 1, x0 + x)]; count[cut[y * cw + x]]++; } // count the whole number that was stored: shrinking leaves decimals
  const lo = level(count, size, MARGIN_CUT), hi = level(count, size, 1 - MARGIN_CUT), wide = Math.max(1, hi - lo);
  return resize(even(cut.map((v) => Math.floor(Math.min(1, Math.max(0, (v - lo) / wide)) * 255 + 1e-6)), cw, ch), cw, ch, CROP, CROP).map(Math.round);
}
