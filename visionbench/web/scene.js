/* VisionBench 3D scene: a dependency-free WebGL2 renderer.
 *
 * The story, driven by scroll "phase" (0 → 4):
 *   0  a 3D room (point cloud) seen by a virtual pinhole camera
 *   1  the room is projected through that camera onto a 96×54 pixel grid (true perspective projection)
 *   2  a 3×3 kernel sweeps the grid; edge/feature layers (computed from the pixels above) stack up in depth
 *   3  back on the image plane, boxes are drawn around the objects
 *   4  the "model ladder": six towers whose height follows published parameter counts
 *
 * Everything here is an ILLUSTRATION built from a procedural scene. It is not a model output, and the UI says so.
 */
(function () {
  "use strict";

  // ------------------------------------------------------------------ small math helpers
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
  const trap = (p, a, b, c, d) => smooth((p - a) / Math.max(1e-6, b - a)) * (1 - smooth((p - c) / Math.max(1e-6, d - c)));

  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  const m4 = {
    perspective(fovy, aspect, near, far) {
      const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
      return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
    },
    lookAt(e, t, up) {
      let zx = e[0] - t[0], zy = e[1] - t[1], zz = e[2] - t[2];
      let l = Math.hypot(zx, zy, zz) || 1; zx /= l; zy /= l; zz /= l;
      let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
      l = Math.hypot(xx, xy, xz) || 1; xx /= l; xy /= l; xz /= l;
      const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
      return new Float32Array([xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
        -(xx * e[0] + xy * e[1] + xz * e[2]), -(yx * e[0] + yy * e[1] + yz * e[2]), -(zx * e[0] + zy * e[1] + zz * e[2]), 1]);
    },
    mul(a, b) {
      const o = new Float32Array(16);
      for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
        o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
      }
      return o;
    },
    apply(m, v) {
      const x = v[0], y = v[1], z = v[2];
      return [m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14], m[3] * x + m[7] * y + m[11] * z + m[15]];
    },
  };

  // ------------------------------------------------------------------ constants of the illustration
  const IMG_W = 96, IMG_H = 54, CELL = 0.1;           // pixel grid, world units per pixel
  const X0 = -IMG_W * CELL / 2, Y0 = -IMG_H * CELL / 2;
  const LAYER_Z = [0, -1.7, -3.4, -5.1];
  const COLS = [IMG_W, 48, 24, 12], ROWS = [IMG_H, 27, 14, 7];
  const VCAM = { eye: [0, 1.75, 7.4], target: [0, 0.95, -0.6], fovy: 36 * Math.PI / 180, aspect: IMG_W / IMG_H };

  // Published parameter counts (millions) of the model ladder, used only for tower heights.
  const LADDER = [
    { id: "nano", label: "Nano", params: 0.91 }, { id: "tiny", label: "Tiny", params: 5.06 },
    { id: "s", label: "S", params: 9.0 }, { id: "m", label: "M", params: 25.3 },
    { id: "l", label: "L", params: 54.2 }, { id: "x", label: "X", params: 99.1 },
  ];
  const towerH = (p) => 0.55 + 1.5 * Math.log10(1 + p);
  const towerX = (i) => (i - 2.5) * 1.35;

  // ------------------------------------------------------------------ procedural room (point cloud)
  function buildRoom(rand, D = 1) {
    const pts = [], objects = [];
    const L = (() => { const v = [0.4, 0.9, 0.5], n = Math.hypot(...v); return v.map((x) => x / n); })();
    const shade = (c, n) => { const k = 0.42 + 0.7 * Math.max(0, n[0] * L[0] + n[1] * L[1] + n[2] * L[2]); return [c[0] * k, c[1] * k, c[2] * k]; };
    const push = (p, c, n, obj) => pts.push({ p, c: shade(c, n), obj });
    const jitter = (c, a) => [clamp(c[0] + (rand() - 0.5) * a, 0, 1.4), clamp(c[1] + (rand() - 0.5) * a, 0, 1.4), clamp(c[2] + (rand() - 0.5) * a, 0, 1.4)];

    function box(cx, cy, cz, sx, sy, sz, rot, count, colorFn, obj) {
      count = Math.round(count * D);
      const area = [sy * sz, sy * sz, sx * sz, sx * sz, sx * sy, sx * sy], total = area.reduce((a, b) => a + b, 0);
      const cs = Math.cos(rot), sn = Math.sin(rot);
      for (let i = 0; i < count; i++) {
        let r = rand() * total, f = 0; while (f < 5 && r > area[f]) { r -= area[f]; f++; }
        const u = rand() - 0.5, v = rand() - 0.5;
        let lp, n;
        switch (f) {
          case 0: lp = [sx / 2, v * sy, u * sz]; n = [1, 0, 0]; break;
          case 1: lp = [-sx / 2, v * sy, u * sz]; n = [-1, 0, 0]; break;
          case 2: lp = [u * sx, rand() * sy - sy / 2, sz / 2]; n = [0, 0, 1]; break;
          case 3: lp = [u * sx, rand() * sy - sy / 2, -sz / 2]; n = [0, 0, -1]; break;
          case 4: lp = [u * sx, sy / 2, v * sz]; n = [0, 1, 0]; break;
          default: lp = [u * sx, -sy / 2, v * sz]; n = [0, -1, 0];
        }
        const wp = [cx + lp[0] * cs + lp[2] * sn, cy + lp[1], cz - lp[0] * sn + lp[2] * cs];
        const wn = [n[0] * cs + n[2] * sn, n[1], -n[0] * sn + n[2] * cs];
        push(wp, colorFn(f, lp), wn, obj);
      }
    }
    function cyl(cx, by, cz, r0, r1, h, count, colorFn, obj, capTop = true) {
      count = Math.round(count * D);
      const side = Math.PI * (r0 + r1) * h, cap = capTop ? Math.PI * r1 * r1 : 0, total = side + cap;
      for (let i = 0; i < count; i++) {
        if (rand() * total < side) {
          const t = rand(), a = rand() * Math.PI * 2, r = mix(r0, r1, t);
          push([cx + Math.cos(a) * r, by + t * h, cz + Math.sin(a) * r], colorFn(t, a), [Math.cos(a), 0.15, Math.sin(a)], obj);
        } else {
          const a = rand() * Math.PI * 2, r = Math.sqrt(rand()) * r1;
          push([cx + Math.cos(a) * r, by + h, cz + Math.sin(a) * r], colorFn(1, a), [0, 1, 0], obj);
        }
      }
    }
    function sphere(cx, cy, cz, r, count, colorFn, obj) {
      count = Math.round(count * D);
      for (let i = 0; i < count; i++) {
        const u = rand() * 2 - 1, a = rand() * Math.PI * 2, s = Math.sqrt(1 - u * u);
        const n = [s * Math.cos(a), u, s * Math.sin(a)];
        push([cx + n[0] * r, cy + n[1] * r, cz + n[2] * r], colorFn(n), n, obj);
      }
    }

    // floor with soft checker
    for (let i = 0; i < 5600 * D; i++) {
      const x = (rand() - 0.5) * 15, z = rand() * 12 - 7.5;
      const chk = (Math.floor(x / 1.1) + Math.floor(z / 1.1)) & 1;
      push([x, 0, z], jitter(chk ? [0.17, 0.46, 0.52] : [0.08, 0.25, 0.33], 0.04), [0, 1, 0], -1);
    }
    // back wall
    for (let i = 0; i < 5200 * D; i++) {
      const x = (rand() - 0.5) * 15, y = rand() * 8;
      const t = y / 8; push([x, y, -4.4], jitter([mix(0.12, 0.24, t), mix(0.14, 0.13, t), mix(0.32, 0.55, t)], 0.05), [0, 0, 1], -1);
    }
    // table
    const wood = (f, lp) => jitter([0.62, 0.4, 0.24], 0.06);
    box(0, 0.78, -0.8, 4.6, 0.14, 2.4, 0, 5200, wood, -1);
    for (const [lx, lz] of [[-2.1, -1.8], [2.1, -1.8], [-2.1, 0.2], [2.1, 0.2]]) box(lx, 0.36, lz, 0.14, 0.72, 0.14, 0, 300, wood, -1);

    // objects (ids are indexes into `objects`)
    const O = (label) => { objects.push({ label, min: [1e9, 1e9, 1e9], max: [-1e9, -1e9, -1e9] }); return objects.length - 1; };
    const bottle = O("bottle"), book = O("book"), ball = O("sports ball"), cup = O("cup"), plant = O("potted plant");
    const top = 0.85;
    cyl(-1.0, top, -0.7, 0.26, 0.26, 0.72, 1700, (t) => jitter(t > 0.5 ? [0.2, 0.86, 0.6] : [0.12, 0.62, 0.45], 0.08), bottle, false);
    cyl(-1.0, top + 0.72, -0.7, 0.26, 0.1, 0.3, 700, () => jitter([0.2, 0.9, 0.64], 0.08), bottle, false);
    cyl(-1.0, top + 1.02, -0.7, 0.1, 0.11, 0.1, 360, () => [1, 0.72, 0.28], bottle, true);
    box(0.7, top + 0.1, -0.5, 1.25, 0.2, 0.9, 0.35, 3000, (f) => (f === 1 || f === 3 || f === 2 ? [0.93, 0.92, 0.86] : [0.46, 0.38, 0.98]), book);
    sphere(1.85, top + 0.36, -1.0, 0.36, 2300, (n) => { const seam = Math.abs(Math.sin(n[1] * 7)) < 0.09 ? 0.35 : 1; return [1.0 * seam, 0.56 * seam, 0.16 * seam]; }, ball);
    cyl(-2.0, top, -1.3, 0.26, 0.31, 0.42, 1500, (t, a) => (t > 0.38 && t < 0.58 ? [0.95, 0.4, 0.5] : [0.92, 0.94, 0.97]), cup, true);
    // plant on the floor
    cyl(-3.7, 0, -1.9, 0.38, 0.5, 0.62, 1100, () => jitter([0.78, 0.38, 0.27], 0.06), plant, true);
    for (let k = 0; k < 7; k++) {
      const a = k * 0.9, rr = 0.1 + (k % 3) * 0.16;
      sphere(-3.7 + Math.cos(a) * rr * 1.5, 0.95 + (k % 4) * 0.2, -1.9 + Math.sin(a) * rr * 1.5, 0.34, 360, () => jitter([0.2, 0.72 + rand() * 0.2, 0.3], 0.1), plant);
    }

    for (const q of pts) if (q.obj >= 0) {
      const o = objects[q.obj];
      for (let a = 0; a < 3; a++) { o.min[a] = Math.min(o.min[a], q.p[a]); o.max[a] = Math.max(o.max[a], q.p[a]); }
    }
    return { pts, objects };
  }

  // ------------------------------------------------------------------ projection + feature maps
  function viewBasis(cam) {
    let f = cam.target.map((t, i) => t - cam.eye[i]); const fl = Math.hypot(...f); f = f.map((x) => x / fl);
    let r = [-f[2], 0, f[0]]; const rl = Math.hypot(...r); r = r.map((x) => x / rl);
    const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    return { f, r, u };
  }
  function project(cam, basis, p) {
    const d = [p[0] - cam.eye[0], p[1] - cam.eye[1], p[2] - cam.eye[2]];
    const z = d[0] * basis.f[0] + d[1] * basis.f[1] + d[2] * basis.f[2];
    if (z < 0.1) return null;
    const tf = Math.tan(cam.fovy / 2);
    const x = (d[0] * basis.r[0] + d[1] * basis.r[1] + d[2] * basis.r[2]) / (z * tf * cam.aspect);
    const y = (d[0] * basis.u[0] + d[1] * basis.u[1] + d[2] * basis.u[2]) / (z * tf);
    return { x, y, z };
  }

  function buildGeometry(lite, D = 1) {
    const rand = mulberry32(20240607);
    const { pts, objects } = buildRoom(rand, D);
    const basis = viewBasis(VCAM);
    const n = pts.length;
    // 1) project every point through the virtual camera, keep nearest per pixel cell
    const proj = new Array(n), best = new Float32Array(IMG_W * IMG_H).fill(1e9), winner = new Int32Array(IMG_W * IMG_H).fill(-1);
    for (let i = 0; i < n; i++) {
      const q = project(VCAM, basis, pts[i].p); proj[i] = q;
      if (!q || Math.abs(q.x) > 1 || Math.abs(q.y) > 1) continue;
      const ci = Math.min(IMG_W - 1, Math.floor((q.x * 0.5 + 0.5) * IMG_W)), cj = Math.min(IMG_H - 1, Math.floor((q.y * 0.5 + 0.5) * IMG_H));
      const k = cj * IMG_W + ci;
      if (q.z < best[k]) { best[k] = q.z; winner[k] = i; }
    }
    const isWinner = new Uint8Array(n), cellOf = new Int32Array(n).fill(-1);
    const cellColor = new Float32Array(IMG_W * IMG_H * 3);
    for (let k = 0; k < winner.length; k++) if (winner[k] >= 0) { isWinner[winner[k]] = 1; cellOf[winner[k]] = k; cellColor.set(pts[winner[k]].c, k * 3); }
    // 2) fill the rare empty cells from unused points (nearest colored neighbour, slightly dimmed)
    const pool = [];
    for (let i = 0; i < n; i++) if (!isWinner[i]) pool.push(i);
    for (let i = pool.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [pool[i], pool[j]] = [pool[j], pool[i]]; }
    let pi = 0;
    for (let k = 0; k < winner.length; k++) {
      if (winner[k] >= 0) continue;
      const cx = k % IMG_W, cy = Math.floor(k / IMG_W); let col = [0.05, 0.08, 0.14];
      for (let r = 1; r < 6; r++) {
        let found = false;
        for (const [dx, dy] of [[r, 0], [-r, 0], [0, r], [0, -r]]) {
          const x = cx + dx, y = cy + dy;
          if (x >= 0 && y >= 0 && x < IMG_W && y < IMG_H && winner[y * IMG_W + x] >= 0) { col = Array.from(cellColor.subarray((y * IMG_W + x) * 3, (y * IMG_W + x) * 3 + 3)).map((v) => v * 0.85); found = true; break; }
        }
        if (found) break;
      }
      const i = pool[pi++]; if (i === undefined) break;
      winner[k] = i; isWinner[i] = 1; cellOf[i] = k; pts[i].c = col; cellColor.set(col, k * 3);
    }
    // 3) edge map (Sobel on luminance) and pooled activations
    const lum = new Float32Array(IMG_W * IMG_H);
    for (let k = 0; k < lum.length; k++) lum[k] = 0.3 * cellColor[k * 3] + 0.59 * cellColor[k * 3 + 1] + 0.11 * cellColor[k * 3 + 2];
    const at = (x, y) => lum[clamp(y, 0, IMG_H - 1) * IMG_W + clamp(x, 0, IMG_W - 1)];
    const edge = new Float32Array(IMG_W * IMG_H);
    for (let y = 0; y < IMG_H; y++) for (let x = 0; x < IMG_W; x++) {
      const gx = -at(x - 1, y - 1) - 2 * at(x - 1, y) - at(x - 1, y + 1) + at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1);
      const gy = -at(x - 1, y - 1) - 2 * at(x, y - 1) - at(x + 1, y - 1) + at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1);
      edge[y * IMG_W + x] = Math.hypot(gx, gy);
    }
    const sorted = Array.from(edge).sort((a, b) => a - b), scale = sorted[Math.floor(sorted.length * 0.96)] || 1;
    const acts = [edge.map((v) => clamp(v / scale, 0, 1))];
    for (let l = 1; l < 4; l++) {
      const prev = acts[l - 1], pw = COLS[l - 1], ph = ROWS[l - 1], out = new Float32Array(COLS[l] * ROWS[l]);
      for (let y = 0; y < ROWS[l]; y++) for (let x = 0; x < COLS[l]; x++) {
        let m = 0; for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) m = Math.max(m, prev[Math.min(ph - 1, y * 2 + dy) * pw + Math.min(pw - 1, x * 2 + dx)]);
        out[y * COLS[l] + x] = m;
      }
      acts.push(out);
    }
    // 4) per-point attributes
    const STRIDE = 19, data = new Float32Array(n * STRIDE);
    const layerCells = [];
    for (let l = 1; l < 4; l++) for (let c = 0; c < COLS[l] * ROWS[l]; c++) layerCells.push([l, c]);
    // unused pool points each take one cell of feature layers 1..3
    const slotOf = new Int32Array(n).fill(-1);
    for (let k = 0; k < layerCells.length && pi + k < pool.length; k++) slotOf[pool[pi + k]] = k;
    const featTints = [null, [0.25, 0.95, 0.85], [0.62, 0.45, 1.0], [1.0, 0.72, 0.3]];
    for (let i = 0; i < n; i++) {
      const o = i * STRIDE, P = pts[i], q = proj[i];
      data.set(P.p, o);                                       // P0: position in the room
      let ix, iy;                                              // P1: position on the image plane
      if (isWinner[i]) { const k = cellOf[i]; ix = X0 + ((k % IMG_W) + 0.5) * CELL; iy = Y0 + (Math.floor(k / IMG_W) + 0.5) * CELL; }
      else if (q) { ix = clamp(q.x, -1, 1) * IMG_W * CELL / 2; iy = clamp(q.y, -1, 1) * IMG_H * CELL / 2; }
      else { ix = 0; iy = 0; }
      data[o + 3] = ix; data[o + 4] = iy; data[o + 5] = 0;
      let fx = ix, fy = iy, fz = 0, layer = 0, vis2 = 0, aux = 0, fcol = P.c.map((v) => v * 0.8);
      if (!isWinner[i] && slotOf[i] >= 0) {                    // P2: position in the feature volume
        const [l, c] = layerCells[slotOf[i]], cols = COLS[l], cell = CELL * Math.pow(2, l), act = acts[l][c];
        fx = X0 + ((c % cols) + 0.5) * cell; fy = Y0 + (Math.floor(c / cols) + 0.5) * cell; fz = LAYER_Z[l];
        layer = l; vis2 = 1; aux = c / (cols * ROWS[l]);
        const t = featTints[l], kk = 0.1 + 0.9 * act; fcol = [t[0] * kk, t[1] * kk, t[2] * kk];
      } else if (isWinner[i]) vis2 = 1;
      data[o + 6] = fx; data[o + 7] = fy; data[o + 8] = fz;
      data[o + 9] = P.c[0]; data[o + 10] = P.c[1]; data[o + 11] = P.c[2];
      data[o + 12] = fcol[0]; data[o + 13] = fcol[1]; data[o + 14] = fcol[2];
      data[o + 15] = isWinner[i] ? 1 : 0;                      // visible on the image plane
      data[o + 16] = vis2;                                     // visible in the feature volume
      data[o + 17] = layer + aux * 0.99;                       // layer id + raster position within the layer
      data[o + 18] = rand();                                   // per-point seed
    }
    // objects: projected 2D rectangles (in image-plane world units) for the "detect" phase
    const rects = objects.map((o) => {
      let minx = 1e9, miny = 1e9, maxx = -1e9, maxy = -1e9;
      for (const x of [o.min[0], o.max[0]]) for (const y of [o.min[1], o.max[1]]) for (const z of [o.min[2], o.max[2]]) {
        const q = project(VCAM, basis, [x, y, z]); if (!q) continue;
        minx = Math.min(minx, q.x); maxx = Math.max(maxx, q.x); miny = Math.min(miny, q.y); maxy = Math.max(maxy, q.y);
      }
      const sx = IMG_W * CELL / 2, sy = IMG_H * CELL / 2;
      return { label: o.label, x0: minx * sx, x1: maxx * sx, y0: miny * sy, y1: maxy * sy };
    });
    return { data, count: n, stride: STRIDE, objects, rects, basis };
  }

  // ------------------------------------------------------------------ shaders
  const POINT_VS = `#version 300 es
  precision highp float;
  in vec3 aP0; in vec3 aP1; in vec3 aP2; in vec3 aCol; in vec3 aFCol; in vec4 aMeta; // meta: vis1 vis2 layer+aux seed
  uniform mat4 uVP; uniform float uRoom, uTowerFrac; uniform float uPhase, uTime, uScan, uTowerX, uTowerH, uSweep, uDpr, uP11, uDim, uPulse;
  uniform vec2 uViewport;
  out vec4 vColor; out float vSquare;
  float ease(float t){ t = clamp(t,0.,1.); return t*t*(3.-2.*t); }
  void main(){
    float layer = floor(aMeta.z + 0.0001); float aux = (aMeta.z - layer) / 0.99; float seed = aMeta.w;
    float t = uPhase; vec3 pos; float vis; float sizeW; vec3 col; float square = 0.0; float alpha = 0.8;
    float room = uRoom; float cell = 0.1 * pow(2.0, layer);
    vec3 tower = vec3(uTowerX, 0.0, 0.0); float visT = step(seed, uTowerFrac);
    {
      float s2 = fract(seed * 43758.5453), s3 = fract(seed * 9781.123 + 0.37);
      float yy = fract(seed * 17.3 + uTime * 0.09);
      float ang = s2 * 6.2831 + uTime * (0.35 + s3 * 0.7);
      float r = (0.08 + 0.62 * s3) * (0.25 + 0.75 * sin(yy * 3.14159));
      tower = vec3(uTowerX + cos(ang) * r, yy * uTowerH, sin(ang) * r);
    }
    vec3 colT = mix(vec3(0.3, 0.95, 0.85), vec3(1.0, 0.72, 0.32), fract(seed * 17.3 + uTime * 0.11));
    if (t < 1.0) { float f = ease(t); pos = mix(aP0, aP1, f); vis = mix(1.0, aMeta.x, f); sizeW = mix(room, 0.098, f); col = aCol; square = f; alpha = mix(0.72, 0.95, f); }
    else if (t < 2.0) { float f = ease(t - 1.0); pos = mix(aP1, aP2, f); vis = mix(aMeta.x, aMeta.y, f); sizeW = mix(0.098, cell * 0.92, f); col = mix(aCol, aFCol, f); square = 1.0; alpha = 0.95; }
    else if (t < 3.0) { float f = ease(t - 2.0); pos = mix(aP2, aP1, f); vis = mix(aMeta.y, aMeta.x, f); sizeW = mix(cell * 0.92, 0.098, f); col = mix(aFCol, aCol, f); square = 1.0; alpha = 0.95; }
    else { float f = ease(t - 3.0); pos = mix(aP1, tower, f); vis = mix(aMeta.x, visT, f); sizeW = mix(0.098, 0.045, f); col = mix(aCol, colT * 0.8, f); square = 1.0 - f; alpha = mix(0.95, 0.32, f); }
    // convolution reveal: layers >= 1 fill in as the kernel sweeps (only while in the feature phase)
    float inFeat = 1.0 - smoothstep(0.0, 0.6, abs(t - 2.0) - 0.4);
    if (layer >= 1.0) { float rev = step(aux, uSweep - 0.12 * (layer - 1.0)); vis *= mix(1.0, mix(0.16, 1.0, rev), inFeat); }
    // scan band in the room phase
    float scan = exp(-pow((pos.x - uScan) * 1.4, 2.0)) * (1.0 - smoothstep(0.0, 0.6, t));
    col += vec3(0.25, 0.9, 0.8) * scan * 0.9;
    vec4 clip = uVP * vec4(pos, 1.0);
    gl_Position = clip;
    float px = sizeW * (uViewport.y * 0.5) * uP11 / max(clip.w, 0.1);
    gl_PointSize = max(px, 1.0) * (1.0 + scan * 0.8);
    vColor = vec4(col * (1.0 + uPulse * 0.0), alpha * vis * (1.0 - uDim * 0.82));
    vSquare = square;
    if (vis < 0.01) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  }`;
  const POINT_FS = `#version 300 es
  precision mediump float; in vec4 vColor; in float vSquare; out vec4 o;
  void main(){
    vec2 c = gl_PointCoord * 2.0 - 1.0; float circle = 1.0 - smoothstep(0.55, 1.0, length(c));
    float sq = 1.0 - smoothstep(0.82, 1.0, max(abs(c.x), abs(c.y)));
    o = vec4(vColor.rgb, vColor.a * mix(circle, sq, vSquare));
  }`;
  const LINE_VS = `#version 300 es
  precision highp float;
  in vec3 aA; in vec3 aB; in vec4 aC; in float aW; in vec2 aK;
  uniform mat4 uVP; uniform vec2 uViewport; out vec4 vC;
  void main(){
    vec4 ca = uVP * vec4(aA, 1.0), cb = uVP * vec4(aB, 1.0);
    vec2 sa = ca.xy / ca.w * uViewport * 0.5, sb = cb.xy / cb.w * uViewport * 0.5;
    vec2 d = sb - sa; float l = length(d); d = l > 1e-4 ? d / l : vec2(1.0, 0.0); vec2 n = vec2(-d.y, d.x);
    vec4 c = mix(ca, cb, aK.x); vec2 s = mix(sa, sb, aK.x) + n * aK.y * aW * 0.5 + d * (aK.x * 2.0 - 1.0) * aW * 0.5;
    gl_Position = vec4(s / (uViewport * 0.5) * c.w, c.z, c.w); vC = aC;
  }`;
  const FLAT_FS = `#version 300 es
  precision mediump float; in vec4 vC; out vec4 o; void main(){ o = vC; }`;
  const TRI_VS = `#version 300 es
  precision highp float; in vec3 aP; in vec4 aC; uniform mat4 uVP; out vec4 vC;
  void main(){ gl_Position = uVP * vec4(aP, 1.0); vC = aC; }`;

  function compile(gl, type, src) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  function program(gl, vs, fs) {
    const p = gl.createProgram(); gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs)); gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }

  // ------------------------------------------------------------------ the scene object
  const state = {
    phaseTarget: 0, phase: 0, override: null, dim: 0, dimTarget: 0, chosen: "s", mouse: [0, 0], mouseS: [0, 0],
    reduced: window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches, labels: [], towerSub: {},
  };

  function start(canvas, labelRoot, options = {}) {
    // Quality tiers. "ultra" renders at native resolution up to 4K (3840x2160) with a dense cloud and bloom.
    const lite = options.quality === "lite" || (!options.quality && ((navigator.hardwareConcurrency || 4) <= 4 || (navigator.deviceMemory || 8) <= 4));
    const bloom = !lite;
    const gl = canvas.getContext("webgl2", { antialias: false, alpha: true, premultipliedAlpha: bloom, powerPreference: "high-performance" });
    if (!gl) throw new Error("WebGL2 is not available");
    const D = lite ? 1 : 2.2;
    const geo = buildGeometry(lite, D);
    state.quality = lite ? "lite" : "ultra";

    // --- programs
    const pp = program(gl, POINT_VS, POINT_FS), lp = program(gl, LINE_VS, FLAT_FS), tp = program(gl, TRI_VS, FLAT_FS);
    const U = (p, names) => Object.fromEntries(names.map((n) => [n, gl.getUniformLocation(p, n)]));
    const pu = U(pp, ["uRoom", "uTowerFrac", "uVP", "uPhase", "uTime", "uScan", "uTowerX", "uTowerH", "uSweep", "uDpr", "uP11", "uDim", "uPulse", "uViewport"]);
    const lu = U(lp, ["uVP", "uViewport"]), tu = U(tp, ["uVP"]);

    // --- bloom: scene -> offscreen target, downsample + separable gaussian blur, then additive composite
    const FS_VS = `#version 300 es
    in vec2 aP; out vec2 vUv; void main(){ vUv = aP * 0.5 + 0.5; gl_Position = vec4(aP, 0.0, 1.0); }`;
    const BLUR_FS = `#version 300 es
    precision highp float; in vec2 vUv; uniform sampler2D uTex; uniform vec2 uDir; uniform float uGain; out vec4 o;
    void main(){
      vec3 c = texture(uTex, vUv).rgb * 0.227;
      c += (texture(uTex, vUv + uDir * 1.385).rgb + texture(uTex, vUv - uDir * 1.385).rgb) * 0.316;
      c += (texture(uTex, vUv + uDir * 3.231).rgb + texture(uTex, vUv - uDir * 3.231).rgb) * 0.070;
      o = vec4(c * uGain, 1.0);
    }`;
    const COMP_FS = `#version 300 es
    precision highp float; in vec2 vUv; uniform sampler2D uScene, uBloomA, uBloomB; uniform float uStrength; out vec4 o;
    void main(){
      vec3 c = texture(uScene, vUv).rgb + (texture(uBloomA, vUv).rgb * 0.75 + texture(uBloomB, vUv).rgb * 0.9) * uStrength;
      c = 1.0 - exp(-c * 1.35);                       // soft tone-map so dense glow never clips to flat white
      float a = clamp(max(c.r, max(c.g, c.b)) * 1.15, 0.0, 1.0);
      o = vec4(min(c, vec3(a)), a);                    // premultiplied output over the page background
    }`;
    let post = null;
    if (bloom) {
      try {
        const half = !!gl.getExtension("EXT_color_buffer_float") && !!gl.getExtension("OES_texture_float_linear");
        const bp = program(gl, FS_VS, BLUR_FS), cp = program(gl, FS_VS, COMP_FS);
        const fvao = gl.createVertexArray(); gl.bindVertexArray(fvao);
        const fb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, fb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
        for (const pr of [bp, cp]) { const l = gl.getAttribLocation(pr, "aP"); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 2, gl.FLOAT, false, 0, 0); }
        const target = () => ({ tex: gl.createTexture(), fbo: gl.createFramebuffer(), w: 0, h: 0 });
        const T = { scene: target(), a1: target(), b1: target(), a2: target(), b2: target() };
        const size = (t, w, h) => {
          if (t.w === w && t.h === h) return;
          t.w = w; t.h = h; gl.bindTexture(gl.TEXTURE_2D, t.tex);
          gl.texImage2D(gl.TEXTURE_2D, 0, half ? gl.RGBA16F : gl.RGBA8, w, h, 0, gl.RGBA, half ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE, null);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t.tex, 0);
          if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error("bloom target incomplete");
        };
        const bu = U(bp, ["uTex", "uDir", "uGain"]), cu = U(cp, ["uScene", "uBloomA", "uBloomB", "uStrength"]);
        const pass = (src, dst, dx, dy, gain) => {
          gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo); gl.viewport(0, 0, dst.w, dst.h);
          gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, src.tex);
          gl.uniform1i(bu.uTex, 0); gl.uniform2f(bu.uDir, dx / src.w, dy / src.h); gl.uniform1f(bu.uGain, gain); gl.drawArrays(gl.TRIANGLES, 0, 3);
        };
        post = {
          begin(w, h) {
            size(T.scene, w, h);
            const w1 = Math.max(1, w >> 2), h1 = Math.max(1, h >> 2), w2 = Math.max(1, w >> 3), h2 = Math.max(1, h >> 3);
            size(T.a1, w1, h1); size(T.b1, w1, h1); size(T.a2, w2, h2); size(T.b2, w2, h2);
            gl.bindFramebuffer(gl.FRAMEBUFFER, T.scene.fbo); gl.viewport(0, 0, w, h);
          },
          end(w, h, strength) {
            gl.disable(gl.BLEND); gl.useProgram(bp); gl.bindVertexArray(fvao);
            pass(T.scene, T.a1, 1.5, 1.5, 1.0);                       // downsample (blurred tap pattern hides aliasing)
            pass(T.a1, T.b1, 1, 0, 1.0); pass(T.b1, T.a1, 0, 1, 1.0);   // tight glow
            pass(T.a1, T.a2, 1, 1, 1.0);
            pass(T.a2, T.b2, 1.6, 0, 1.0); pass(T.b2, T.a2, 0, 1.6, 1.0); pass(T.a2, T.b2, 2.4, 0, 1.0); pass(T.b2, T.a2, 0, 2.4, 1.0); // wide halo
            gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, w, h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
            gl.useProgram(cp);
            [[T.scene, cu.uScene], [T.a1, cu.uBloomA], [T.a2, cu.uBloomB]].forEach(([t, loc], i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t.tex); gl.uniform1i(loc, i); });
            gl.uniform1f(cu.uStrength, strength); gl.drawArrays(gl.TRIANGLES, 0, 3);
          },
        };
      } catch (e) { console.warn("bloom disabled:", e.message); post = null; }
    }

    // --- point buffer
    const pvao = gl.createVertexArray(); gl.bindVertexArray(pvao);
    const pbuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pbuf); gl.bufferData(gl.ARRAY_BUFFER, geo.data, gl.STATIC_DRAW);
    [["aP0", 3, 0], ["aP1", 3, 3], ["aP2", 3, 6], ["aCol", 3, 9], ["aFCol", 3, 12], ["aMeta", 4, 15]].forEach(([name, size, off]) => {
      const loc = gl.getAttribLocation(pp, name); gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, geo.stride * 4, off * 4);
    });

    // --- dynamic line + triangle buffers
    const MAX_SEG = 2600, LSTRIDE = 13, segData = new Float32Array(MAX_SEG * 6 * LSTRIDE);
    const lvao = gl.createVertexArray(); gl.bindVertexArray(lvao);
    const lbuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, lbuf); gl.bufferData(gl.ARRAY_BUFFER, segData.byteLength, gl.DYNAMIC_DRAW);
    [["aA", 3, 0], ["aB", 3, 3], ["aC", 4, 6], ["aW", 1, 10], ["aK", 2, 11]].forEach(([name, size, off]) => {
      const loc = gl.getAttribLocation(lp, name); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, LSTRIDE * 4, off * 4);
    });
    const MAX_TRI = 1400, triData = new Float32Array(MAX_TRI * 3 * 7);
    const tvao = gl.createVertexArray(); gl.bindVertexArray(tvao);
    const tbuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, tbuf); gl.bufferData(gl.ARRAY_BUFFER, triData.byteLength, gl.DYNAMIC_DRAW);
    [["aP", 3, 0], ["aC", 4, 3]].forEach(([name, size, off]) => {
      const loc = gl.getAttribLocation(tp, name); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 7 * 4, off * 4);
    });
    let nseg = 0, ntri = 0;
    const CORNERS = [[0, -1], [0, 1], [1, 1], [0, -1], [1, 1], [1, -1]];
    function seg(a, b, c, alpha, w) {
      if (nseg >= MAX_SEG || alpha < 0.004) return;
      for (let k = 0; k < 6; k++) {
        const o = (nseg * 6 + k) * LSTRIDE;
        segData[o] = a[0]; segData[o + 1] = a[1]; segData[o + 2] = a[2]; segData[o + 3] = b[0]; segData[o + 4] = b[1]; segData[o + 5] = b[2];
        segData[o + 6] = c[0]; segData[o + 7] = c[1]; segData[o + 8] = c[2]; segData[o + 9] = alpha; segData[o + 10] = w;
        segData[o + 11] = CORNERS[k][0]; segData[o + 12] = CORNERS[k][1];
      }
      nseg++;
    }
    function tri(a, b, c, col, alpha) {
      if (ntri >= MAX_TRI || alpha < 0.004) return;
      [a, b, c].forEach((p, k) => { const o = (ntri * 3 + k) * 7; triData[o] = p[0]; triData[o + 1] = p[1]; triData[o + 2] = p[2]; triData[o + 3] = col[0]; triData[o + 4] = col[1]; triData[o + 5] = col[2]; triData[o + 6] = alpha; });
      ntri++;
    }
    const quad = (p0, p1, p2, p3, col, a) => { tri(p0, p1, p2, col, a); tri(p0, p2, p3, col, a); };
    function box3(min, max, c, a, w) {
      const [x0, y0, z0] = min, [x1, y1, z1] = max;
      const v = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
      [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]].forEach(([i, j]) => seg(v[i], v[j], c, a, w));
    }
    function rect(x0, y0, x1, y1, z, c, a, w) {
      seg([x0, y0, z], [x1, y0, z], c, a, w); seg([x1, y0, z], [x1, y1, z], c, a, w); seg([x1, y1, z], [x0, y1, z], c, a, w); seg([x0, y1, z], [x0, y0, z], c, a, w);
    }
    function brackets(x0, y0, x1, y1, z, c, a, w, len) {
      for (const [x, y, sx, sy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x1, y1, -1, -1], [x0, y1, 1, -1]]) {
        seg([x, y, z], [x + sx * len, y, z], c, a, w); seg([x, y, z], [x, y + sy * len, z], c, a, w);
      }
    }

    // --- labels (DOM)
    const labelDefs = [];
    function addLabel(text, kind, world, range) {
      const el = document.createElement("span"); el.className = "scene-label " + (kind || ""); el.textContent = text; labelRoot.appendChild(el);
      const def = { el, world, range, text }; labelDefs.push(def); return def;
    }
    const cyan = [0.37, 0.94, 0.83], violet = [0.62, 0.48, 1.0], amber = [1.0, 0.72, 0.32], white = [0.9, 0.96, 1.0];
    geo.objects.forEach((o) => addLabel(o.label, "", [(o.min[0] + o.max[0]) / 2, o.max[1] + 0.12, (o.min[2] + o.max[2]) / 2], [-1, -0.5, 0.5, 0.95]));
    geo.rects.forEach((r) => addLabel(r.label, "detect", [r.x0, r.y1, 0], [2.55, 2.85, 3.2, 3.6]));
    ["L0 · pixels", "L1 · edges", "L2 · pooled", "L3 · regions"].forEach((t, l) => addLabel(t, "layer", [IMG_W * CELL / 2 + 0.2, Y0 + 0.2, LAYER_Z[l]], [1.45, 1.8, 2.3, 2.6]));
    const towerLabels = LADDER.map((m, i) => addLabel(m.label + " · " + m.params + " M", "tower", [towerX(i), towerH(m.params) + 0.25, 0], [3.5, 3.85, 9, 9]));

    // --- sizing
    let W = 1, H = 1, dpr = 1, aspect = 1, shiftNdc = 0;
    function resize() {
      dpr = Math.min(window.devicePixelRatio || 1, lite ? 1.25 : 2.5);
      // never exceed a 4K (3840x2160) framebuffer
      const cap = Math.sqrt((3840 * 2160) / Math.max(1, canvas.clientWidth * canvas.clientHeight * dpr * dpr));
      if (cap < 1) dpr *= cap;
      W = Math.max(1, Math.floor(canvas.clientWidth * dpr)); H = Math.max(1, Math.floor(canvas.clientHeight * dpr));
      if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
      aspect = W / H; shiftNdc = canvas.clientWidth > 900 ? 0.28 : 0;
    }
    window.addEventListener("resize", resize); resize();
    window.addEventListener("pointermove", (e) => { state.mouse = [(e.clientX / innerWidth) * 2 - 1, (e.clientY / innerHeight) * 2 - 1]; }, { passive: true });

    // --- scroll → phase
    function scrollPhase() {
      const steps = Array.from(document.querySelectorAll("[data-phase]"));
      if (!steps.length) return 0;
      const mid = innerHeight * 0.5, pts = steps.map((el) => { const r = el.getBoundingClientRect(); return { y: r.top + r.height / 2 - mid, p: parseFloat(el.dataset.phase) }; });
      if (pts[0].y >= 0) return pts[0].p;
      for (let i = 0; i < pts.length - 1; i++) if (pts[i].y <= 0 && pts[i + 1].y > 0) return mix(pts[i].p, pts[i + 1].p, smooth(-pts[i].y / (pts[i + 1].y - pts[i].y)));
      return pts[pts.length - 1].p;
    }

    // --- camera
    const cams = [
      (t, ms) => { const yaw = 0.62 + (state.reduced ? 0 : Math.sin(t * 0.22) * 0.16); return { e: [Math.sin(yaw) * 9.6, 2.7, Math.cos(yaw) * 9.6], c: [0, 1.0, -0.5] }; },
      () => ({ e: [0, 0, 15.6], c: [0, 0, 0] }),
      () => ({ e: [9.4, 3.4, 12.8], c: [0, 0, -2.8] }),
      () => ({ e: [0.5, 0.15, 15.4], c: [0, 0, 0] }),
      () => ({ e: [0, 3.3, 12.4], c: [0, 1.65, 0] }),
    ];
    function camera(t, time) {
      const i = Math.min(3, Math.floor(t)), f = smooth(t - i), a = cams[i](time), b = cams[i + 1](time);
      const e = a.e.map((v, k) => mix(v, b.e[k], f)), c = a.c.map((v, k) => mix(v, b.c[k], f));
      // portrait screens: pull the camera back so the whole scene still fits
      const k = aspect < 1 ? 1 + (1 / aspect - 1) * 0.7 : 1; for (let q = 0; q < 3; q++) e[q] = c[q] + (e[q] - c[q]) * k;
      e[0] += state.mouseS[0] * 0.55; e[1] -= state.mouseS[1] * 0.35;
      return { e, c };
    }

    // --- frame
    let last = performance.now(), time = 0, frameSkip = 0, running = true, lastFrameMs = 0;
    const fpsCap = lite ? 40 : 60;
    document.addEventListener("visibilitychange", () => { running = !document.hidden; if (running) { last = performance.now(); loop(last); } });

    function frame(now) {
      const dt = Math.min(0.1, (now - last) / 1000); last = now; time += state.reduced ? 0 : dt;
      state.mouseS[0] += (state.mouse[0] - state.mouseS[0]) * (1 - Math.exp(-dt * 4)); state.mouseS[1] += (state.mouse[1] - state.mouseS[1]) * (1 - Math.exp(-dt * 4));
      const target = state.override != null ? state.override : scrollPhase();
      state.phase = state.override != null ? state.override : state.phase + (target - state.phase) * (1 - Math.exp(-dt * 6));
      state.dim += (state.dimTarget - state.dim) * (1 - Math.exp(-dt * 4));
      resize();
      const t = state.phase, cam = camera(t, time);
      const P = m4.perspective(38 * Math.PI / 180, aspect, 0.1, 80); P[8] = -shiftNdc; P[9] = -(aspect < 1 ? 0.34 : 0);  // landscape: subject right of the text; portrait: subject above it
      const VP = m4.mul(P, m4.lookAt(cam.e, cam.c, [0, 1, 0]));
      const P11 = P[5];

      // ---- build line/triangle geometry for this frame
      nseg = 0; ntri = 0;
      const pulse = 0.5 + 0.5 * Math.sin(time * 2.2);
      // phase 0: 3D object boxes + virtual camera frustum
      const a0 = 1 - smooth((t - 0.45) / 0.45);
      if (a0 > 0.01) {
        geo.objects.forEach((o) => box3([o.min[0] - 0.04, o.min[1] - 0.04, o.min[2] - 0.04], [o.max[0] + 0.04, o.max[1] + 0.04, o.max[2] + 0.04], cyan, 0.85 * a0, 1.6));
        const ce = VCAM.eye, b = geo.basis, th = Math.tan(VCAM.fovy / 2), d = 3.0;
        const corner = (sx, sy) => [ce[0] + b.f[0] * d + b.r[0] * sx * th * d * VCAM.aspect + b.u[0] * sy * th * d, ce[1] + b.f[1] * d + b.r[1] * sx * th * d * VCAM.aspect + b.u[1] * sy * th * d, ce[2] + b.f[2] * d + b.r[2] * sx * th * d * VCAM.aspect + b.u[2] * sy * th * d];
        const cs = [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)];
        cs.forEach((c, i) => { seg(ce, c, violet, 0.55 * a0, 1.2); seg(c, cs[(i + 1) % 4], violet, 0.7 * a0, 1.4); });
        box3([ce[0] - 0.22, ce[1] - 0.14, ce[2] - 0.12], [ce[0] + 0.22, ce[1] + 0.14, ce[2] + 0.2], violet, 0.9 * a0, 1.6);
      }
      // phases 0.5–3.4: the image frame
      const af = trap(t, 0.3, 0.9, 3.15, 3.6) * (1 - state.dim * 0.7);
      if (af > 0.01) {
        const hw = IMG_W * CELL / 2, hh = IMG_H * CELL / 2;
        rect(-hw, -hh, hw, hh, 0, cyan, 0.8 * af, 1.5); brackets(-hw - 0.15, -hh - 0.15, hw + 0.15, hh + 0.15, 0, white, 0.75 * af, 2, 0.5);
      }
      // phase 1.6–2.6: layer frames, kernel and links
      const aL = trap(t, 1.3, 1.9, 2.2, 2.7);
      if (aL > 0.01) {
        const hw = IMG_W * CELL / 2, hh = IMG_H * CELL / 2, tints = [cyan, cyan, violet, amber];
        for (let l = 0; l < 4; l++) {
          rect(-hw, -hh, hw, hh, LAYER_Z[l], tints[l], 0.5 * aL, 1.2);
          quad([-hw, -hh, LAYER_Z[l]], [hw, -hh, LAYER_Z[l]], [hw, hh, LAYER_Z[l]], [-hw, hh, LAYER_Z[l]], tints[l], 0.035 * aL);
        }
        const sweep = state.reduced ? 0.45 : (time * 0.055) % 1.35, prog = clamp(sweep, 0, 1);
        const idx = Math.min(COLS[1] * ROWS[1] - 1, Math.floor(prog * COLS[1] * ROWS[1])), ci = idx % COLS[1], cj = Math.floor(idx / COLS[1]);
        const kx = X0 + (ci * 2 + 1) * CELL, ky = Y0 + (cj * 2 + 1) * CELL, k = CELL * 1.5;
        rect(kx - k, ky - k, kx + k, ky + k, 0, amber, 0.95 * aL, 2.4);
        quad([kx - k, ky - k, 0], [kx + k, ky - k, 0], [kx + k, ky + k, 0], [kx - k, ky + k, 0], amber, 0.2 * aL);
        const ox = X0 + (ci + 0.5) * CELL * 2, oy = Y0 + (cj + 0.5) * CELL * 2, o = CELL;
        rect(ox - o, oy - o, ox + o, oy + o, LAYER_Z[1], cyan, 0.95 * aL, 2);
        [[-1, -1], [1, -1], [1, 1], [-1, 1]].forEach(([sx, sy]) => seg([kx + sx * k, ky + sy * k, 0], [ox + sx * o, oy + sy * o, LAYER_Z[1]], amber, 0.35 * aL, 1));
        state._sweep = sweep;
      }
      // phase 2.4–3.4: detection boxes on the image plane
      const aD = trap(t, 2.4, 2.95, 3.3, 3.7);
      if (aD > 0.01) geo.rects.forEach((r, i) => {
        const g = smooth(aD * 1.4 - i * 0.07), pad = 0.08;
        rect(r.x0 - pad, r.y0 - pad, r.x1 + pad, r.y1 + pad, 0.02, amber, 0.35 * g, 1.2);
        brackets(r.x0 - pad, r.y0 - pad, r.x1 + pad, r.y1 + pad, 0.02, amber, 0.98 * g, 2.6, Math.min(0.35, (r.x1 - r.x0) * 0.35));
      });
      // phase 3.5–5: tower ladder
      const aT = smooth((t - 3.35) / 0.65);
      let chosenIdx = LADDER.findIndex((m) => m.id === state.chosen); if (chosenIdx < 0) chosenIdx = 2;
      if (aT > 0.01) {
        // floor grid
        for (let i = -6; i <= 6; i++) { seg([i * 1.2, 0, -3.6], [i * 1.2, 0, 3.6], cyan, 0.08 * aT, 1); }
        for (let i = -3; i <= 3; i++) seg([-7.2, 0, i * 1.2], [7.2, 0, i * 1.2], cyan, 0.08 * aT, 1);
        LADDER.forEach((m, i) => {
          const x = towerX(i), h = towerH(m.params) * smooth(aT * 1.3 - i * 0.05), sel = i === chosenIdx, w = 0.42;
          const c = sel ? amber : cyan, a = (sel ? 0.95 : 0.55) * aT;
          box3([x - w, 0, -w], [x + w, h, w], c, a, sel ? 2.4 : 1.3);
          quad([x - w, h, -w], [x + w, h, -w], [x + w, h, w], [x - w, h, w], c, (sel ? 0.34 + 0.16 * pulse : 0.14) * aT);
          quad([x - w, 0, w], [x + w, 0, w], [x + w, h, w], [x - w, h, w], c, (sel ? 0.2 : 0.08) * aT);
        });
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, lbuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, segData, 0, nseg * 6 * LSTRIDE);
      gl.bindBuffer(gl.ARRAY_BUFFER, tbuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, triData, 0, ntri * 3 * 7);

      // ---- draw
      if (post) post.begin(W, H); else gl.viewport(0, 0, W, H);
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); gl.disable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
      gl.useProgram(tp); gl.uniformMatrix4fv(tu.uVP, false, VP); gl.bindVertexArray(tvao); gl.drawArrays(gl.TRIANGLES, 0, ntri * 3);
      gl.useProgram(pp); gl.bindVertexArray(pvao);
      gl.uniformMatrix4fv(pu.uVP, false, VP); gl.uniform1f(pu.uPhase, t); gl.uniform1f(pu.uTime, time);
      gl.uniform1f(pu.uScan, ((time * 1.6) % 14) - 7); gl.uniform1f(pu.uTowerX, towerX(chosenIdx)); gl.uniform1f(pu.uTowerH, towerH(LADDER[chosenIdx].params));
      gl.uniform1f(pu.uSweep, state._sweep != null ? state._sweep : 0); gl.uniform1f(pu.uDpr, dpr); gl.uniform1f(pu.uP11, P11); gl.uniform1f(pu.uDim, state.dim); gl.uniform1f(pu.uPulse, pulse);
      gl.uniform2f(pu.uViewport, W, H);
      gl.uniform1f(pu.uRoom, 0.034 / Math.sqrt(D) * (post ? 0.92 : 1)); gl.uniform1f(pu.uTowerFrac, 0.2 / D);
      gl.drawArrays(gl.POINTS, 0, geo.count);
      gl.useProgram(lp); gl.uniformMatrix4fv(lu.uVP, false, VP); gl.uniform2f(lu.uViewport, W, H); gl.bindVertexArray(lvao); gl.drawArrays(gl.TRIANGLES, 0, nseg * 6);
      if (post) post.end(W, H, 0.85 * (1 - state.dim * 0.6));

      // ---- labels
      const cw = canvas.clientWidth, ch = canvas.clientHeight;
      labelDefs.forEach((d) => {
        const op = trap(t, d.range[0], d.range[1], d.range[2], d.range[3]) * (1 - state.dim);
        if (op < 0.02) { d.el.style.opacity = 0; return; }
        const c = m4.apply(VP, d.world);
        if (c[3] <= 0) { d.el.style.opacity = 0; return; }
        d.el.style.opacity = op.toFixed(3);
        d.el.style.transform = `translate(${((c[0] / c[3]) * 0.5 + 0.5) * cw}px, ${(1 - ((c[1] / c[3]) * 0.5 + 0.5)) * ch}px) translate(-50%, -120%)`;
      });
      state.towerSub = towerLabels;
      state.frames = (state.frames || 0) + 1;
    }

    function loop(now) {
      if (!running) return;
      if (now - lastFrameMs >= 1000 / fpsCap - 1) { lastFrameMs = now; try { frame(now); } catch (e) { console.error(e); running = false; return; } }
      requestAnimationFrame(loop);
    }
    requestAnimationFrame(loop);
    return { lite, quality: state.quality, points: geo.count, bloom: !!post };
  }

  window.VBScene = {
    start,
    setChosen(id) { state.chosen = id; },
    setDim(v) { state.dimTarget = v; },
    setPhase(p) { state.override = p; },
    clearPhase() { state.override = null; },
    state, LADDER,
    setTowerNote(id, text) { /* reserved */ },
  };
})();
