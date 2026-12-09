// 3D replay of a simulated flight (three.js, z-up world frame of the engine:
// x forward at the start, y left, z up; quaternions stored as w, x, y, z).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
export const THREE_REVISION = THREE.REVISION;

const QS = 1 / 32767;
const tmpV = new THREE.Vector3();
const tmpV2 = new THREE.Vector3();
const tmpQ0 = new THREE.Quaternion();
const tmpQ1 = new THREE.Quaternion();
const Y_AXIS = new THREE.Vector3(0, 1, 0);

function css(name, fallback = '#888888') {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return new THREE.Color(v || fallback);
}

// ---------------------------------------------------------------------------------
// Model geometry (models/<name>.bin): built once per model, cloned per actor
// ---------------------------------------------------------------------------------

const modelCache = new Map();

function buildTextures(header, arrays) {
  const out = [];
  for (let j = 0; j < header.textures; j++) {
    const { data, shape } = arrays[`tex${j}`];
    const [h, w] = shape;
    const rgba = new Uint8Array(w * h * 4);
    for (let p = 0, q = 0; p < w * h; p++, q += 3) {
      rgba[4 * p] = data[q]; rgba[4 * p + 1] = data[q + 1]; rgba[4 * p + 2] = data[q + 2]; rgba[4 * p + 3] = 255;
    }
    // Row 0 = top row in MuJoCo; three.js DataTexture (flipY false) puts row 0 at v = 0,
    // which is where MuJoCo samples it (v measured from the first row).
    const tex = new THREE.DataTexture(rgba, w, h, THREE.RGBAFormat);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.generateMipmaps = true;
    tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.needsUpdate = true;
    out.push(tex);
  }
  return out;
}

function material(m, tex, ghost) {
  const [r, g, b, a] = m.rgba;
  const color = new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace);
  const transparent = a < 0.999 || ghost;
  const look = m.look;
  return new THREE.MeshStandardMaterial({
    color,
    map: tex ?? null,
    roughness: Math.min(0.95, Math.max(0.15, 1 - 0.8 * m.shininess)),
    metalness: look === 'metal' ? 0.6 : 0.0,
    emissive: color.clone().multiplyScalar(m.emission),
    transparent,
    opacity: ghost ? Math.min(a, 1) * 0.38 : a,
    depthWrite: !transparent,
    side: THREE.DoubleSide,
  });
}

function buildModelTemplate(container) {
  const { header, arrays } = container;
  const textures = buildTextures(header, arrays);
  const geoms = header.meshes.map((m, k) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(arrays[`m${k}_pos`].data, 3));
    g.setIndex(new THREE.BufferAttribute(arrays[`m${k}_idx`].data, 1));
    if (arrays[`m${k}_nrm`]) g.setAttribute('normal', new THREE.BufferAttribute(arrays[`m${k}_nrm`].data, 3, true));
    else g.computeVertexNormals();
    if (arrays[`m${k}_uv`]) g.setAttribute('uv', new THREE.BufferAttribute(arrays[`m${k}_uv`].data, 2));
    g.computeBoundingSphere();
    return g;
  });
  return { header, textures, geoms };
}

function instantiate(template, ghost) {
  const { header, textures, geoms } = template;
  const root = new THREE.Group();
  const parts = header.parts.map((name, j) => {
    if (j === 0) { root.name = name; return root; }
    const grp = new THREE.Group();
    grp.name = name;
    root.add(grp);
    return grp;
  });
  header.meshes.forEach((m, k) => {
    const tex = m.texture === null || m.texture === undefined ? null : textures[m.texture];
    const mesh = new THREE.Mesh(geoms[k], material(m, geoms[k].attributes.uv ? tex : null, ghost));
    mesh.name = m.name;
    mesh.renderOrder = ghost ? 2 : (m.rgba[3] < 0.999 ? 1 : 0);
    parts[m.part].add(mesh);
  });
  return { root, parts };
}

// ---------------------------------------------------------------------------------
// Actor: one model flying one replay
// ---------------------------------------------------------------------------------

class Actor {
  constructor(geometry, replay, { ghost = false, trailColor }) {
    if (!modelCache.has(geometry.header.model)) modelCache.set(geometry.header.model, buildModelTemplate(geometry));
    const template = modelCache.get(geometry.header.model);
    const { root, parts } = instantiate(template, ghost);
    this.root = root;
    this.parts = parts;
    this.replay = replay;
    this.geometry = geometry.header;
    this.ghost = ghost;
    this.length = Math.max(geometry.header.wingspan, geometry.header.body_length);
    const h = replay.h;
    if (h.parts.join() !== geometry.header.parts.join()) {
      throw new Error(`part lists differ: replay ${h.parts} vs geometry ${geometry.header.parts}`);
    }
    this.P = h.parts.length - 1;
    this.movingIndex = new Map(h.moving_pos.map((k, m) => [k, m]));
    this.nMoving = h.moving_pos.length;
    this.posScale = h.scales.part_pos ?? 0;
    this.pos = new THREE.Vector3();
    this.quat = new THREE.Quaternion();

    // Trail: telemetry positions (30 Hz).
    const n = replay.nTel;
    const pts = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      pts[3 * i] = replay.tel.x[i]; pts[3 * i + 1] = replay.tel.y[i]; pts[3 * i + 2] = replay.tel.z[i];
    }
    const tg = new THREE.BufferGeometry();
    tg.setAttribute('position', new THREE.BufferAttribute(pts, 3));
    this.trail = new THREE.Line(tg, new THREE.LineBasicMaterial({ color: trailColor, transparent: true, opacity: ghost ? 0.75 : 0.95 }));
    this.trail.frustumCulled = false;
    const fg = new THREE.BufferGeometry();
    fg.setAttribute('position', new THREE.BufferAttribute(pts, 3));
    this.fullPath = new THREE.Line(fg, new THREE.LineBasicMaterial({ color: trailColor, transparent: true, opacity: 0.18, depthWrite: false }));
    this.fullPath.frustumCulled = false;
    // Drop line to the ground (reads altitude).
    const dg = new THREE.BufferGeometry();
    dg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
    this.drop = new THREE.Line(dg, new THREE.LineDashedMaterial({ color: trailColor, dashSize: 0.5, gapSize: 0.5, transparent: true, opacity: 0.5 }));
    this.drop.frustumCulled = false;
    const sg = new THREE.CircleGeometry(0.35 * this.length, 32);
    this.spot = new THREE.Mesh(sg, new THREE.MeshBasicMaterial({ color: trailColor, transparent: true, opacity: 0.35, depthWrite: false }));
    this.group = new THREE.Group();
    this.group.add(this.root, this.trail, this.fullPath, this.drop, this.spot);
  }

  update(t) {
    const r = this.replay;
    const a = r.a;
    t = Math.min(t, r.tEnd);
    const { i, f } = r.poseAt(t);
    const j = i + 1 < r.nPose ? i + 1 : i;
    const bp = a.body_pos.data;
    const bq = a.body_quat.data;
    this.pos.set(bp[3 * i], bp[3 * i + 1], bp[3 * i + 2]).lerp(tmpV.set(bp[3 * j], bp[3 * j + 1], bp[3 * j + 2]), f);
    tmpQ0.set(bq[4 * i + 1], bq[4 * i + 2], bq[4 * i + 3], bq[4 * i]).normalize();
    tmpQ1.set(bq[4 * j + 1], bq[4 * j + 2], bq[4 * j + 3], bq[4 * j]).normalize();
    this.quat.slerpQuaternions(tmpQ0, tmpQ1, f);
    this.root.position.copy(this.pos);
    this.root.quaternion.copy(this.quat);
    const P = this.P;
    const pq = a.part_quat.data;
    const pp = a.part_pos ? a.part_pos.data : null;
    const M = this.nMoving;
    const s = this.posScale;
    const statics = r.h.static_pos;
    for (let k = 0; k < P; k++) {
      const part = this.parts[k + 1];
      const o0 = 4 * (i * P + k);
      const o1 = 4 * (j * P + k);
      tmpQ0.set(pq[o0 + 1], pq[o0 + 2], pq[o0 + 3], pq[o0]).normalize();
      tmpQ1.set(pq[o1 + 1], pq[o1 + 2], pq[o1 + 3], pq[o1]).normalize();
      part.quaternion.slerpQuaternions(tmpQ0, tmpQ1, f);
      const m = this.movingIndex.get(k);
      if (m === undefined) {
        const sp = statics[k];
        part.position.set(sp[0], sp[1], sp[2]);
      } else {
        const p0 = 3 * (i * M + m);
        const p1 = 3 * (j * M + m);
        part.position.set(pp[p0] * s, pp[p0 + 1] * s, pp[p0 + 2] * s)
          .lerp(tmpV2.set(pp[p1] * s, pp[p1 + 1] * s, pp[p1 + 2] * s), f);
      }
    }
    // Trail up to t.
    const ti = r.telIndex(t);
    this.trail.geometry.setDrawRange(0, Math.min(r.nTel, ti.i + 1 + (ti.f > 0 ? 1 : 0)));
    const d = this.drop.geometry.attributes.position.array;
    d[0] = this.pos.x; d[1] = this.pos.y; d[2] = this.pos.z; d[3] = this.pos.x; d[4] = this.pos.y; d[5] = 0.02;
    this.drop.geometry.attributes.position.needsUpdate = true;
    this.drop.computeLineDistances();
    this.spot.position.set(this.pos.x, this.pos.y, 0.03);
  }

  dispose() {
    this.group.traverse((o) => {
      if (o.isMesh && o.material) o.material.dispose();
      if ((o.isLine) && o.geometry) o.geometry.dispose();
    });
  }
}

// ---------------------------------------------------------------------------------
// Challenge scene (what the challenge really simulates; see the replay header)
// ---------------------------------------------------------------------------------

function line(points, color, opacity = 1, dashed = false) {
  const g = new THREE.BufferGeometry().setFromPoints(points);
  const m = dashed
    ? new THREE.LineDashedMaterial({ color, transparent: opacity < 1, opacity, dashSize: 1, gapSize: 1 })
    : new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity });
  const l = new THREE.Line(g, m);
  if (dashed) l.computeLineDistances();
  l.frustumCulled = false;
  return l;
}

function solidArrow(color) {
  // Unit-length arrow along +y from the origin (shaft + head); scale (w, len, w).
  const g = new THREE.Group();
  const mat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.85 });
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.8, 10), mat);
  shaft.position.y = 0.4;
  const head = new THREE.Mesh(new THREE.ConeGeometry(0.05, 0.2, 14), mat);
  head.position.y = 0.9;
  g.add(shaft, head);
  return g;
}

class SceneElements {
  constructor(replay, length) {
    this.group = new THREE.Group();
    this.replay = replay;
    this.length = length;
    const h = replay.h;
    const sc = h.scene;
    this.kind = h.challenge;
    // Start marker: a post from the ground to the start point.
    const [sx, sy, sz] = sc.start;
    this.startPost = line([new THREE.Vector3(sx, sy, 0), new THREE.Vector3(sx, sy, sz)], css('--muted'), 0.5);
    this.group.add(this.startPost);
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.25 * length, 0.32 * length, 40),
      new THREE.MeshBasicMaterial({ color: css('--muted'), side: THREE.DoubleSide, transparent: true, opacity: 0.6 }));
    ring.position.set(sx, sy, sz);
    ring.rotation.y = Math.PI / 2;
    this.group.add(ring);
    this.maxX = Math.max(...replay.tel.x) + 5;
    this.minX = Math.min(...replay.tel.x) - 5;

    if (sc.gates) this.buildGates(sc);
    if (sc.pace) this.buildPace(sc.pace);
    if (sc.ribbon) this.buildRibbon(sc.ribbon);
    if (sc.altitude_tolerance !== undefined) this.buildBand(sc);
    if (sc.pace || sc.ribbon) {
      this.arrow = solidArrow(css('--gate-active'));
      this.arrow.visible = false;
      this.group.add(this.arrow);
    }
  }

  buildGates(sc) {
    const r = sc.gate_radius;
    const tube = Math.max(0.035 * r, 0.004);
    const geo = new THREE.TorusGeometry(r, tube, 10, 72);
    this.gates = sc.gates.map(([x, y, z], k) => {
      const mat = new THREE.MeshStandardMaterial({ color: css('--gate'), roughness: 0.6, emissive: new THREE.Color(0x000000) });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(x, y, z);
      mesh.rotation.y = Math.PI / 2;       // ring plane x = const (normal along +x)
      this.group.add(mesh);
      this.group.add(line([new THREE.Vector3(x, y, 0), new THREE.Vector3(x, y, z - r)], css('--gate'), 0.35));
      return { mesh, index: k + 1 };
    });
    this.gateEvents = new Map(sc.gate_events.map((e) => [e.gate, e]));
    this.colors = { idle: css('--gate'), active: css('--gate-active'), ok: css('--gate-ok'), miss: css('--gate-miss') };
  }

  buildPace(p) {
    const R = p.fail_radius;
    const tEnd = this.replay.tEnd;
    const x1 = p.speed * tEnd;
    this.pace = p;
    this.target = new THREE.Mesh(new THREE.SphereGeometry(0.03 * this.length + 0.004, 16, 12),
      new THREE.MeshBasicMaterial({ color: css('--gate-active') }));
    this.failSphere = new THREE.Mesh(new THREE.SphereGeometry(R, 40, 24),
      new THREE.MeshBasicMaterial({ color: css('--accent'), transparent: true, opacity: 0.07, depthWrite: false, side: THREE.DoubleSide }));
    this.failRing = new THREE.Mesh(new THREE.TorusGeometry(R, 0.006 * R + 0.003, 6, 96),
      new THREE.MeshBasicMaterial({ color: css('--accent'), transparent: true, opacity: 0.55 }));
    this.group.add(this.target, this.failSphere, this.failRing);
    if (x1 > 0.01) {
      this.group.add(line([new THREE.Vector3(0, 0, 20), new THREE.Vector3(x1, 0, 20)], css('--gate-active'), 0.6, true));
    }
  }

  buildRibbon(rb) {
    const { amplitude: A, wavelength: L, width: w, peak } = rb;
    this.ribbon = rb;
    const x0 = Math.min(-40, this.minX - 40);
    const x1 = this.maxX + 80;
    const nx = Math.ceil((x1 - x0) / 2);
    const ny = 13;
    const pos = [];
    const col = [];
    const idx = [];
    const c = css('--ribbon');
    const k = (2 * Math.PI) / L;
    for (let i = 0; i <= nx; i++) {
      const x = x0 + (i * (x1 - x0)) / nx;
      const yc = A * Math.sin(k * x);
      for (let j = 0; j < ny; j++) {
        const d = -2.5 + (5 * j) / (ny - 1);  // in widths
        pos.push(x, yc + d * w, 0.05);
        col.push(c.r, c.g, c.b, 0.55 * Math.exp(-d * d));
      }
    }
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny - 1; j++) {
        const a = i * ny + j; const b = a + ny;
        idx.push(a, b, a + 1, a + 1, b, b + 1);
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute('color', new THREE.Float32BufferAttribute(col, 4));
    g.setIndex(idx);
    this.group.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, side: THREE.DoubleSide })));
    // A faint vertical curtain on the centreline: the lift does not depend on altitude.
    const top = Math.max(100, Math.max(...this.replay.tel.z) + 30);
    const cp = []; const ci = []; const cc = [];
    for (let i = 0; i <= nx; i++) {
      const x = x0 + (i * (x1 - x0)) / nx;
      const yc = A * Math.sin(k * x);
      cp.push(x, yc, 0, x, yc, top);
      cc.push(c.r, c.g, c.b, 0.16, c.r, c.g, c.b, 0.0);
    }
    for (let i = 0; i < nx; i++) { const a = 2 * i; ci.push(a, a + 2, a + 1, a + 1, a + 2, a + 3); }
    const cg = new THREE.BufferGeometry();
    cg.setAttribute('position', new THREE.Float32BufferAttribute(cp, 3));
    cg.setAttribute('color', new THREE.Float32BufferAttribute(cc, 4));
    cg.setIndex(ci);
    this.group.add(new THREE.Mesh(cg, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, side: THREE.DoubleSide })));
    // Updraft arrows along the centreline near the model (length ~ local w).
    this.updrafts = [];
    for (let n = 0; n < 7; n++) {
      const ar = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 1, c);
      this.updrafts.push(ar);
      this.group.add(ar);
    }
    this.updraftAt = (x, y) => peak * Math.exp(-(((y - A * Math.sin(k * x)) / w) ** 2));
    this.centre = (x) => A * Math.sin(k * x);
  }

  buildBand(sc) {
    const tol = sc.altitude_tolerance;
    const z0 = sc.start[2];
    const r = this.replay;
    const ys = Array.from(r.tel.y);
    const y0 = Math.min(...ys) - 3; const y1 = Math.max(...ys) + 3;
    const x0 = this.minX - 5; const x1 = this.maxX + 5;
    const mat = new THREE.MeshBasicMaterial({ color: css('--accent'), transparent: true, opacity: 0.06, depthWrite: false, side: THREE.DoubleSide });
    for (const z of [z0 - tol, z0 + tol]) {
      const plane = new THREE.Mesh(new THREE.PlaneGeometry(x1 - x0, y1 - y0), mat);
      plane.position.set((x0 + x1) / 2, (y0 + y1) / 2, z);
      this.group.add(plane);
      this.group.add(line([new THREE.Vector3(x0, 0, z), new THREE.Vector3(x1, 0, z)], css('--accent'), 0.45, true));
    }
    this.distLine = line([new THREE.Vector3(0, 0, 0.05), new THREE.Vector3(1, 0, 0.05)], css('--gate-active'), 0.9);
    this.group.add(this.distLine);
  }

  update(t, actor) {
    const r = this.replay;
    const L = this.length;
    const p = actor.pos;
    if (this.gates) {
      const active = r.step('gate', t);
      for (const g of this.gates) {
        const e = this.gateEvents.get(g.index);
        let c = this.colors.idle;
        if (e && e.t <= t + 1e-6) c = e.cleared ? this.colors.ok : this.colors.miss;
        else if (g.index === active) c = this.colors.active;
        g.mesh.material.color.copy(c);
        g.mesh.material.emissive.copy(c).multiplyScalar(g.index === active ? 0.35 : 0.1);
      }
    }
    if (this.pace) {
      const tx = this.pace.speed * Math.min(t, r.tEnd);
      this.target.position.set(tx, 0, 20);
      this.failSphere.position.set(tx, 0, 20);
      this.failRing.position.set(tx, 0, 20);
      const out = r.value('target_dist', t) > this.pace.fail_radius;
      this.failRing.material.color.copy(out ? css('--gate-miss') : css('--accent'));
    }
    if (this.arrow) {
      let wx = r.value('wind_x', t); let wy = r.value('wind_y', t); let wz = r.value('wind_z', t);
      const mag = Math.hypot(wx, wy, wz);
      if (this.pace && mag > 1e-3) {
        // Gust: the wind is uniform in space. Drawn blowing onto the model,
        // tip just above it; 1 m/s = 0.25 wingspans.
        const len = 0.25 * L * mag;
        tmpV.set(wx / mag, wy / mag, wz / mag);
        this.arrow.position.set(p.x, p.y, p.z + 0.45 * L).addScaledVector(tmpV, -len);
        this.arrow.quaternion.setFromUnitVectors(Y_AXIS, tmpV);
        this.arrow.scale.set(L, len, L);
        this.arrow.visible = true;
      } else this.arrow.visible = false;
    }
    if (this.updrafts) {
      const step = 15;
      const base = Math.round(p.x / step) * step;
      const scale = Math.max(0.8, 1.2 * L);   // arrow length per m/s
      this.updrafts.forEach((ar, n) => {
        const x = base + (n - 3) * step;
        const y = this.centre(x);
        const w = this.updraftAt(x, y);
        ar.position.set(x, y, Math.max(1, p.z - 6));
        ar.setLength(w * scale, 0.18 * w * scale, 0.07 * w * scale);
      });
    }
    if (this.distLine) {
      const a = this.distLine.geometry.attributes.position.array;
      a[3] = p.x; a[4] = p.y;
      this.distLine.geometry.attributes.position.needsUpdate = true;
    }
  }

  dispose() {
    this.group.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose?.(); });
  }
}

// ---------------------------------------------------------------------------------
// Viewer
// ---------------------------------------------------------------------------------

export class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, logarithmicDepthBuffer: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.005, 6000);
    this.camera.up.set(0, 0, 1);
    this.hemi = new THREE.HemisphereLight(0xffffff, 0x8c8c80, 1.6);
    this.sun = new THREE.DirectionalLight(0xffffff, 2.2);
    this.sun.position.set(-0.5, -0.8, 1.4);
    this.scene.add(this.hemi, this.sun, this.sun.target);
    this.ground = new THREE.Mesh(new THREE.PlaneGeometry(30000, 30000), new THREE.MeshBasicMaterial({ color: 0xdddddd }));
    this.ground.position.z = -0.01;
    this.scene.add(this.ground);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enabled = false;
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.mode = 'chase';
    this.actors = [];
    this.elements = null;
    this.heading = new THREE.Vector3(1, 0, 0);
    this.lastTarget = null;
    this.applyTheme();
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => this.applyTheme());
    const ro = new ResizeObserver(() => this.resize());
    ro.observe(canvas.parentElement);
    this.resize();
  }

  applyTheme() {
    this.sky = css('--sky');
    this.scene.background = this.sky;
    this.ground.material.color.copy(css('--ground'));
    if (this.gridMajor) { this.scene.remove(this.gridMajor, this.gridMinor); }
    this.gridMajor = new THREE.GridHelper(2000, 200, css('--grid'), css('--grid'));
    this.gridMinor = new THREE.GridHelper(100, 100, css('--grid-minor'), css('--grid-minor'));
    for (const g of [this.gridMajor, this.gridMinor]) {
      g.rotation.x = Math.PI / 2;      // XZ plane -> XY plane (ground, z up)
      g.material.transparent = true;
      g.material.opacity = g === this.gridMajor ? 0.9 : 0.55;
      g.material.depthWrite = false;
      this.scene.add(g);
    }
    this.gridMinor.position.z = 0.005;
    this.gridMajor.position.z = 0.01;
    this.setFog();
  }

  setFog() {
    const L = this.actors[0]?.length ?? 0.5;
    this.scene.fog = new THREE.Fog(this.sky, Math.max(40, 60 * L), Math.max(350, 700 * L));
  }

  resize() {
    const el = this.canvas.parentElement;
    const w = Math.max(1, el.clientWidth); const h = Math.max(1, el.clientHeight);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  /** main/ghost: { replay: Replay, geometry: container } (ghost optional). */
  load(main, ghost = null) {
    for (const a of this.actors) { this.scene.remove(a.group); a.dispose(); }
    if (this.elements) { this.scene.remove(this.elements.group); this.elements.dispose(); }
    this.actors = [new Actor(main.geometry, main.replay, { trailColor: css('--trail') })];
    if (ghost) this.actors.push(new Actor(ghost.geometry, ghost.replay, { ghost: true, trailColor: css('--trail-ghost') }));
    for (const a of this.actors) this.scene.add(a.group);
    this.elements = new SceneElements(main.replay, this.actors[0].length);
    this.scene.add(this.elements.group);
    this.setFog();
    this.lastTarget = null;
    this.snapCamera = true;
  }

  setMode(mode) {
    this.mode = mode;
    this.controls.enabled = mode === 'orbit';
    this.snapCamera = true;
    if (mode === 'orbit') {
      const L = this.actors[0]?.length ?? 1;
      this.controls.minDistance = 0.25 * L;
      this.controls.maxDistance = 800;
    }
  }

  frame(t, dt) {
    if (!this.actors.length) { this.renderer.render(this.scene, this.camera); return; }
    for (const a of this.actors) a.update(t);
    const main = this.actors[0];
    this.elements.update(t, main);
    const p = main.pos;
    const L = main.length;
    // Ground grids follow the model (snapped to their cells).
    this.gridMinor.position.x = Math.round(p.x); this.gridMinor.position.y = Math.round(p.y);
    this.gridMajor.position.x = Math.round(p.x / 10) * 10; this.gridMajor.position.y = Math.round(p.y / 10) * 10;
    this.ground.position.x = p.x; this.ground.position.y = p.y;
    this.sun.position.set(p.x - 5, p.y - 8, p.z + 14);
    this.sun.target.position.copy(p);
    const k = this.snapCamera ? 1 : 1 - Math.exp(-Math.max(dt, 0) * 5);
    const cam = this.camera;
    if (this.mode === 'chase') {
      // Heading: horizontal velocity when moving, else the body's x axis.
      const r = main.replay;
      const vx = r.value('x', t + 0.05) - r.value('x', Math.max(0, t - 0.05));
      const vy = r.value('y', t + 0.05) - r.value('y', Math.max(0, t - 0.05));
      if (Math.hypot(vx, vy) > 0.1 * 0.1 * 1) tmpV.set(vx, vy, 0).normalize();
      else tmpV.set(1, 0, 0).applyQuaternion(main.quat).setZ(0).normalize();
      if (tmpV.lengthSq() > 0.5) this.heading.lerp(tmpV, this.snapCamera ? 1 : 1 - Math.exp(-Math.max(dt, 0) * 2)).normalize();
      const d = 1.7 * L + 0.12;
      tmpV2.copy(p).addScaledVector(this.heading, -d).add(tmpV.set(this.heading.y, -this.heading.x, 0).multiplyScalar(-0.35 * d));
      tmpV2.z += 0.45 * d;
      cam.position.lerp(tmpV2, k);
      cam.lookAt(p);
    } else if (this.mode === 'side') {
      const d = 2.2 * L + 0.25;
      tmpV2.set(p.x, p.y - d, p.z + 0.12 * d);
      cam.position.lerp(tmpV2, k);
      cam.lookAt(p);
    } else {
      if (this.snapCamera || !this.lastTarget) {
        const d = 2 * L + 0.2;
        cam.position.set(p.x - 0.6 * d, p.y - 0.8 * d, p.z + 0.35 * d);
      } else {
        cam.position.add(tmpV.copy(p).sub(this.lastTarget));
      }
      this.controls.target.copy(p);
      this.controls.update();
    }
    this.lastTarget = (this.lastTarget ?? new THREE.Vector3()).copy(p);
    this.snapCamera = false;
    this.renderer.render(this.scene, cam);
  }
}
