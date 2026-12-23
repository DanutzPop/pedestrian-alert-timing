// Alert scorer (same method as bkt.hpp), non-maximum suppression, tracker and summary statistics.
// Works in the browser (window.Core) and in Node (module.exports) so that it can be tested.
(function (root) {
  'use strict';

  class Scorer {                       // one per tracked pedestrian; boxes in a 1920-px-wide frame
    constructor(trees) { this.T = trees; this.h = []; }
    push(t, x1, y1, x2, y2) {
      this.h.push([t, (x1 + x2) / 2 - 960, Math.log(Math.max(y2 - y1, 4))]);
      while (this.h.length > 64) this.h.shift();
    }
    score(win = 1) {
      const h = this.h, last = h[h.length - 1], T = last[0];
      let m = 0, s1 = 0, s2 = 0, a = 0, b = 0, c = 0, d = 0;
      for (let k = h.length - 1; k >= 0; k--) {
        const u = h[k][0] - T; if (u <= -win - 1e-9) break;
        m++; s1 += u; s2 += u * u; a += h[k][1]; b += u * h[k][1]; c += h[k][2]; d += u * h[k][2];
      }
      const D = m * s2 - s1 * s1;
      if (m < 3 || D <= 1e-9) return NaN;
      const vp = (m * b - s1 * a) / D, g = (m * d - s1 * c) / D, lh = (c - g * s1) / m, x = last[1];
      const v = Math.abs(vp) < 1e-6 ? 1e-6 : vp, s = Math.min(Math.max(-x / v, 0), 2);
      const f = [Math.abs(x), -Math.sign(x) * vp, Math.abs(x + vp * s), lh, g], q = this.T;
      let z = q.base;
      for (let k of q.roots) { while (q.l[k] >= 0) k = f[q.f[k]] <= q.thr[k] ? q.l[k] : q.r[k]; z += q.v[k]; }
      return z;
    }
  }

  function iou(a, b) {
    const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
    if (w <= 0 || h <= 0) return 0;
    const i = w * h; return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i);
  }

  // YOLOv5 output rows (cx, cy, w, h, objectness, class scores); keeps the class "person"
  function persons(out, scale, dx, dy, conf = 0.4, thr = 0.5) {
    const c = [];
    for (let i = 0; i < out.length; i += 85) {
      if (out[i + 4] < conf) continue;
      const s = out[i + 4] * out[i + 5]; if (s < conf) continue;
      const x = (out[i] - dx) / scale, y = (out[i + 1] - dy) / scale, w = out[i + 2] / scale / 2, h = out[i + 3] / scale / 2;
      c.push([x - w, y - h, x + w, y + h, s]);
    }
    c.sort((p, q) => q[4] - p[4]);
    const keep = [];
    for (const b of c) if (keep.every(k => iou(k, b) < thr)) keep.push(b);
    return keep;
  }

  class Tracker {                      // greedy overlap matching with constant-velocity prediction
    constructor(trees) { this.trees = trees; this.live = []; this.done = []; this.id = 0; this.frame = 0; }
    step(t, boxes, k1920) {
      this.frame++;
      const pairs = [], free = new Set(boxes.keys());
      for (const r of this.live) {
        const dt = t - r.t, p = r.box.map((v, i) => v + r.vel[i % 2] * dt);
        boxes.forEach((b, j) => { const o = iou(p, b); if (o > 0.2) pairs.push([o, r, j]); });
      }
      pairs.sort((a, b) => b[0] - a[0]);
      const used = new Set();
      for (const [, r, j] of pairs) {
        if (used.has(r) || !free.has(j)) continue;
        used.add(r); free.delete(j); this.update(r, t, boxes[j], k1920);
      }
      for (const j of free) {
        const r = { id: ++this.id, box: boxes[j].slice(0, 4), vel: [0, 0], t, t0: t, first: this.frame, last: this.frame, hits: 1, scorer: new Scorer(this.trees), s: NaN };
        r.scorer.push(t, ...r.box.map(v => v * k1920)); this.live.push(r);
      }
      this.live = this.live.filter(r => { if (t - r.t <= 1) return true; this.end(r); return false; });
      return this.live;
    }
    update(r, t, b, k1920) {
      const dt = Math.max(t - r.t, 1e-3), c = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], o = [(r.box[0] + r.box[2]) / 2, (r.box[1] + r.box[3]) / 2];
      r.vel = [0, 1].map(i => 0.5 * r.vel[i] + 0.5 * (c[i] - o[i]) / dt);
      r.box = b.slice(0, 4); r.t = t; r.last = this.frame; r.hits++;
      r.scorer.push(t, ...r.box.map(v => v * k1920)); r.s = r.scorer.score();
    }
    end(r) { this.done.push({ span: r.last - r.first + 1, hits: r.hits, sec: r.t - r.t0 }); }
    // frames without a box between the first and last detection of each track of at least 1 s and 5 boxes
    gaps() {
      const all = this.done.concat(this.live.map(r => ({ span: r.last - r.first + 1, hits: r.hits, sec: r.t - r.t0 }))).filter(r => r.sec >= 1 && r.hits >= 5);
      const span = all.reduce((a, r) => a + r.span, 0), hits = all.reduce((a, r) => a + r.hits, 0);
      return { tracks: all.length, trackFrames: span, missedPct: span ? 100 * (span - hits) / span : null };
    }
  }

  function quantile(v, q) {
    if (!v.length) return null;
    const s = [...v].sort((a, b) => a - b), p = (s.length - 1) * q, i = Math.floor(p);
    return s[i] + (s[Math.min(i + 1, s.length - 1)] - s[i]) * (p - i);
  }

  const Core = { Scorer, Tracker, persons, iou, quantile };
  if (typeof module !== 'undefined' && module.exports) module.exports = Core; else root.Core = Core;
})(this);
