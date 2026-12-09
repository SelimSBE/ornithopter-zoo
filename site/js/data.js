// Loading the site data written by `ornizoo site build` (see ornizoo/website.py).
// No three.js here: the leaderboard works even if the 3D library fails to load.

export class LoadError extends Error {
  constructor(url, detail) {
    super(`Could not load ${url}: ${detail}`);
    this.url = url;
  }
}

const cache = new Map();

async function fetchOk(url) {
  let res;
  try {
    res = await fetch(url);
  } catch (err) {
    const hint = location.protocol === 'file:'
      ? ' (pages opened as file:// cannot load data; serve the folder, e.g. `python -m http.server` in site/)'
      : '';
    throw new LoadError(url, `${err.message}${hint}`);
  }
  if (!res.ok) throw new LoadError(url, `HTTP ${res.status}${res.status === 404 ? ' (run `ornizoo site build`)' : ''}`);
  return res;
}

export function fetchJSON(url) {
  if (!cache.has(url)) {
    cache.set(url, fetchOk(url).then((r) => r.json()).catch((e) => { cache.delete(url); throw e; }));
  }
  return cache.get(url);
}

const TYPES = { f4: Float32Array, i2: Int16Array, i1: Int8Array, u1: Uint8Array, u2: Uint16Array, u4: Uint32Array, i4: Int32Array };

/** Parse an ORZ1 container: magic, uint32 header length, JSON header, 8-byte aligned arrays. */
export function parseContainer(buf, url = 'file') {
  const magic = new TextDecoder().decode(new Uint8Array(buf, 0, 4));
  if (magic !== 'ORZ1') throw new LoadError(url, 'not an ornizoo site file');
  const n = new DataView(buf).getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n)));
  const start = 8 + n;
  const arrays = {};
  for (const [name, m] of Object.entries(header.arrays)) {
    const T = TYPES[m.dtype];
    const count = m.shape.reduce((a, b) => a * b, 1);
    arrays[name] = { data: new T(buf, start + m.offset, count), shape: m.shape };
  }
  return { header, arrays };
}

export function fetchContainer(url) {
  if (!cache.has(url)) {
    cache.set(url, fetchOk(url).then((r) => r.arrayBuffer()).then((b) => parseContainer(b, url))
      .catch((e) => { cache.delete(url); throw e; }));
  }
  return cache.get(url);
}

/** Replay: time base, telemetry columns and interpolation (pose maths is in viewer.js). */
export class Replay {
  constructor({ header, arrays }) {
    this.h = header;
    this.a = arrays;
    this.tEnd = header.t_end;
    this.rate = header.pose_rate;
    this.nPose = header.pose_count;
    // Telemetry: de-interleave the (rows, columns) float32 table.
    const tel = arrays.telemetry;
    const [rows, cols] = tel.shape;
    this.tel = {};
    header.telemetry_columns.forEach((name, j) => {
      const col = new Float32Array(rows);
      for (let i = 0; i < rows; i++) col[i] = tel.data[i * cols + j];
      this.tel[name] = col;
    });
    this.telRate = header.telemetry_rate;
    this.nTel = rows;
  }

  /** Pose sample index and fraction for time t (samples at i / rate, the last at tEnd). */
  poseAt(t) {
    t = Math.min(Math.max(t, 0), this.tEnd);
    const n = this.nPose;
    let i = Math.min(Math.floor(t * this.rate), n - 2);
    if (i < 0) return { i: 0, f: 0 };
    const t0 = Math.min(i / this.rate, this.tEnd);
    const t1 = i + 1 === n - 1 ? this.tEnd : Math.min((i + 1) / this.rate, this.tEnd);
    const f = t1 > t0 ? Math.min(Math.max((t - t0) / (t1 - t0), 0), 1) : 0;
    return { i, f };
  }

  telIndex(t) {
    t = Math.min(Math.max(t, 0), this.tEnd);
    const n = this.nTel;
    const tc = this.tel.t;
    let i = Math.min(Math.floor(t * this.telRate), n - 2);
    if (i < 0) return { i: 0, f: 0 };
    while (i > 0 && tc[i] > t) i--;
    while (i < n - 2 && tc[i + 1] < t) i++;
    const span = tc[i + 1] - tc[i];
    return { i, f: span > 0 ? Math.min(Math.max((t - tc[i]) / span, 0), 1) : 0 };
  }

  has(name) { return name in this.tel; }

  /** Linear interpolation of a telemetry column (NaN if absent). */
  value(name, t) {
    const c = this.tel[name];
    if (!c) return NaN;
    if (this.nTel === 1) return c[0];
    const { i, f } = this.telIndex(t);
    return c[i] + (c[i + 1] - c[i]) * f;
  }

  /** Step value (counts such as gates cleared): last sample at or before t. */
  step(name, t) {
    const c = this.tel[name];
    if (!c) return NaN;
    const { i, f } = this.telIndex(t);
    return f >= 1 - 1e-6 || t >= this.tEnd ? c[Math.min(i + 1, this.nTel - 1)] : c[i];
  }
}
