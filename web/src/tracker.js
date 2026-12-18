// Port of xlerobot_rl.perception.ballistic.BallTracker (Apache-2.0, same authors): a ballistic Kalman filter fed by
// camera rays that arrive late. Each measurement is applied at its capture time by rewinding to a checkpoint and
// replaying. Same arithmetic as the Python, step for step; `web/scripts/test.mjs` replays a recorded session of the
// Python tracker through this one and compares the state and covariance after every call.

const GZ = -9.81;

// Small dense matrices as arrays of rows ------------------------------------------------------------------------------

function zeros(r, c) {
  return Array.from({ length: r }, () => new Array(c).fill(0));
}

function eye(n) {
  const m = zeros(n, n);
  for (let i = 0; i < n; i++) m[i][i] = 1;
  return m;
}

function matmul(a, b) {
  const r = a.length, k = b.length, c = b[0].length;
  const out = zeros(r, c);
  for (let i = 0; i < r; i++) {
    for (let j = 0; j < c; j++) {
      let s = 0;
      for (let t = 0; t < k; t++) s += a[i][t] * b[t][j];
      out[i][j] = s;
    }
  }
  return out;
}

function transpose(a) {
  return a[0].map((_, j) => a.map((row) => row[j]));
}

function inverse(a) {
  // Gauss-Jordan with partial pivoting (S is 1x1 or 3x3 and positive definite).
  const n = a.length;
  const m = a.map((row, i) => [...row, ...eye(n)[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(m[r][col]) > Math.abs(m[piv][col])) piv = r;
    [m[col], m[piv]] = [m[piv], m[col]];
    const p = m[col][col];
    for (let j = 0; j < 2 * n; j++) m[col][j] /= p;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = m[r][col];
      if (f !== 0) for (let j = 0; j < 2 * n; j++) m[r][j] -= f * m[col][j];
    }
  }
  return m.map((row) => row.slice(n));
}

const copyMat = (m) => m.map((row) => row.slice());
const diag6 = (pos, vel) => {
  const m = zeros(6, 6);
  for (let i = 0; i < 3; i++) { m[i][i] = pos; m[i + 3][i + 3] = vel; }
  return m;
};

function bisectRight(arr, x) {
  let lo = 0, hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (x < arr[mid]) hi = mid; else lo = mid + 1;
  }
  return lo;
}

export const DEFAULT_TRACKER = {
  drag: 0.14, restitution: 0.85, contact_offset: 0.028, contact_time: 0.01, accel_noise: 4.0,
  bounce_pos_noise: 0.005, bounce_vel_noise: 0.3, history: 0.6, gate: 5.0, max_innovation: 0.15,
  max_rejections: 3, relock_pos_sigma: 0.1, relock_vel_sigma: 2.0, max_step: 1 / 240,
};

export class BallTracker {
  constructor(cfg = {}) {
    this.cfg = { ...DEFAULT_TRACKER, ...cfg };
    this.t = 0;
    this.x = new Array(6).fill(0);
    this.P = eye(6);
    this.plane = null;
    this.bounced = false;
    this._dwell = 0;
    this._pend = 0;
    this._pendQ = [0, 0, 0];
    this._batch = null;
    this._checkpoints = [];
    this._measurements = [];
    this._planes = [];
    this._planeTimes = [];
    this.rejected = 0;
    this.relocks = 0;
    this._consecutive = 0;
  }

  reset(t, pos, vel = null, posSigma = 0.05, velSigma = 1.0) {
    this.t = t;
    this.x = [...pos, ...(vel ?? [0, 0, 0])];
    this.P = diag6(posSigma ** 2, velSigma ** 2);
    this._pend = 0;
    this._pendQ = [0, 0, 0];
    this.bounced = false;
    this.rejected = 0;
    this.relocks = 0;
    this._consecutive = 0;
    this._dwell = 0;
    this._checkpoints = [[this.t, this.x.slice(), copyMat(this.P), 0]];
    this._measurements = [];
    this._planes = this.plane ? [[this.t, this.plane]] : [];
    this._planeTimes = this.plane ? [this.t] : [];
  }

  get pos() { return this.x.slice(0, 3); }
  get vel() { return this.x.slice(3); }

  get lastSeen() {
    let best = null;
    for (const m of this._measurements) if (m.gated && (best === null || m.t > best)) best = m.t;
    return best;
  }

  setPlane(plane, t = null) {
    this.plane = plane;
    t = t === null ? this.t : t;
    const n = this._planeTimes.length;
    if (n && t <= this._planeTimes[n - 1]) {
      this._planes[n - 1] = [t, plane];
      this._planeTimes[n - 1] = t;
    } else {
      this._planes.push([t, plane]);
      this._planeTimes.push(t);
    }
    const drop = bisectRight(this._planeTimes, t - this.cfg.history) - 1;
    if (drop > 0) {
      this._planes.splice(0, drop);
      this._planeTimes.splice(0, drop);
    }
  }

  // Process model ---------------------------------------------------------------------------------------------------

  _flush() {
    const T = this._pend;
    if (T <= 0) return;
    const [qpp, qpv, qvv] = this._pendQ;
    this._pend = 0;
    this._pendQ = [0, 0, 0];
    // P <- F P F^T + Q, F = [[I, T I], [0, I]], written out per block.
    const P = this.P;
    const out = zeros(6, 6);
    for (let i = 0; i < 6; i++) {
      for (let j = 0; j < 6; j++) {
        // (F P)[i][j]
        out[i][j] = i < 3 ? P[i][j] + T * P[i + 3][j] : P[i][j];
      }
    }
    const res = zeros(6, 6);
    for (let i = 0; i < 6; i++) {
      for (let j = 0; j < 6; j++) {
        // (F P F^T)[i][j] = sum_k (FP)[i][k] F[j][k]
        res[i][j] = j < 3 ? out[i][j] + T * out[i][j + 3] : out[i][j];
      }
    }
    for (let i = 0; i < 3; i++) {
      res[i][i] += qpp;
      res[i][i + 3] += qpv;
      res[i + 3][i] += qpv;
      res[i + 3][i + 3] += qvv;
    }
    this.P = res;
  }

  _predictTo(t) {
    const cfg = this.cfg;
    let tt = this.t;
    if (tt < t - 1e-12) {
      let [px, py, pz, vx, vy, vz] = this.x;
      const { drag, restitution: e, contact_offset: off } = cfg;
      const an2 = cfg.accel_noise ** 2;
      let pend = this._pend;
      let [qpp, qpv, qvv] = this._pendQ;
      const times = this._planeTimes, planes = this._planes, nPlanes = times.length;
      let i = nPlanes ? bisectRight(times, tt + 1e-12) - 1 : -1;
      let plane = undefined;
      let pl = null;
      while (tt < t - 1e-12) {
        const dt = Math.min(cfg.max_step, t - tt);
        let cur;
        if (nPlanes) {
          while (i + 1 < nPlanes && times[i + 1] <= tt + 1e-12) i++;
          cur = planes[Math.max(i, 0)][1];
        } else {
          cur = this.plane;
        }
        if (cur !== plane) {
          plane = cur;
          pl = plane ? [...plane.point, ...plane.normal, ...plane.velocity] : null;
        }
        if (this._dwell > 0) {
          this._pend = pend; this._pendQ = [qpp, qpv, qvv];
          this._flush();
          pend = 0; qpp = 0; qpv = 0; qvv = 0;
          this._dwell -= dt;
          if (pl) { px += pl[6] * dt; py += pl[7] * dt; pz += pl[8] * dt; }
          const q = (cfg.accel_noise * dt) ** 2;
          for (let k = 3; k < 6; k++) this.P[k][k] += q;
          tt += dt;
          continue;
        }
        let ax, ay, az;
        if (drag === 0) { ax = 0; ay = 0; az = GZ; } else {
          const k = drag * Math.sqrt(vx * vx + vy * vy + vz * vz);
          ax = -k * vx; ay = -k * vy; az = GZ - k * vz;
        }
        const h2 = 0.5 * dt * dt;
        px = px + vx * dt + ax * h2; py = py + vy * dt + ay * h2; pz = pz + vz * dt + az * h2;
        vx = vx + ax * dt; vy = vy + ay * dt; vz = vz + az * dt;
        const q = an2 * dt * dt;
        [qpp, qpv, qvv] = [qpp + 2 * dt * qpv + dt * dt * qvv + q * dt * dt / 4, qpv + dt * qvv + q * dt / 2, qvv + q];
        pend += dt;
        if (pl) {
          const [nx, ny, nz] = [pl[3], pl[4], pl[5]];
          const height = (px - pl[0]) * nx + (py - pl[1]) * ny + (pz - pl[2]) * nz - off;
          const vn = (vx - pl[6]) * nx + (vy - pl[7]) * ny + (vz - pl[8]) * nz;
          if (height < 0 && vn < 0) {
            const c = (1 + e) * vn;
            vx -= c * nx; vy -= c * ny; vz -= c * nz;
            px -= height * nx; py -= height * ny; pz -= height * nz;
            this._pend = pend; this._pendQ = [qpp, qpv, qvv];
            this._flush();
            pend = 0; qpp = 0; qpv = 0; qvv = 0;
            for (let k = 0; k < 3; k++) {
              this.P[k][k] += cfg.bounce_pos_noise ** 2;
              this.P[k + 3][k + 3] += cfg.bounce_vel_noise ** 2;
            }
            this.bounced = true;
            this._dwell = cfg.contact_time;
          }
        }
        tt += dt;
      }
      this.x = [px, py, pz, vx, vy, vz];
      this._pend = pend;
      this._pendQ = [qpp, qpv, qvv];
    }
    this.t = t;
    this._flush();
  }

  // Measurements ----------------------------------------------------------------------------------------------------

  _apply(m) {
    const nb = Math.sqrt(m.b[0] ** 2 + m.b[1] ** 2 + m.b[2] ** 2);
    const d = m.b.map((v) => v / nb);
    let Hp, z, R;
    if (m.kind === 'line') {
      Hp = [0, 1, 2].map((i) => [0, 1, 2].map((j) => (i === j ? 1 : 0) - d[i] * d[j]));
      z = Hp.map((row) => row[0] * m.a[0] + row[1] * m.a[1] + row[2] * m.a[2]);
      R = eye(3).map((row) => row.map((v) => v * m.sigma ** 2));
    } else if (m.kind === 'depth') {
      Hp = [d];
      z = [d[0] * m.a[0] + d[1] * m.a[1] + d[2] * m.a[2] + m.depth];
      R = [[m.sigma ** 2]];
    } else {
      throw new Error(m.kind);
    }
    const x3 = this.x.slice(0, 3);
    const y = z.map((zi, i) => zi - (Hp[i][0] * x3[0] + Hp[i][1] * x3[1] + Hp[i][2] * x3[2]));
    const HpT = transpose(Hp);
    let PHt = matmul(this.P.map((row) => row.slice(0, 3)), HpT);
    let S = matmul(Hp, PHt.slice(0, 3)).map((row, i) => row.map((v, j) => v + R[i][j]));
    let Sinv = inverse(S);
    const cfg = this.cfg;
    if (m.gated && cfg.gate > 0) {
      const ny = Math.sqrt(y.reduce((s, v) => s + v * v, 0));
      let maha = 0;
      for (let i = 0; i < y.length; i++) for (let j = 0; j < y.length; j++) maha += y[i] * Sinv[i][j] * y[j];
      if (ny > cfg.max_innovation || maha > cfg.gate ** 2 * y.length) {
        this.rejected++;
        this._consecutive++;
        if (this._consecutive < cfg.max_rejections) return false;
        this.relocks++;
        this._consecutive = 0;
        this.P = diag6(cfg.relock_pos_sigma ** 2, cfg.relock_vel_sigma ** 2);
        PHt = matmul(this.P.map((row) => row.slice(0, 3)), HpT);
        S = matmul(Hp, PHt.slice(0, 3)).map((row, i) => row.map((v, j) => v + R[i][j]));
        Sinv = inverse(S);
      } else {
        this._consecutive = 0;
      }
    }
    const K = matmul(PHt, Sinv);
    for (let i = 0; i < 6; i++) this.x[i] += K[i].reduce((s, k, j) => s + k * y[j], 0);
    const KH = matmul(K, Hp);
    const IKH = eye(6);
    for (let i = 0; i < 6; i++) for (let j = 0; j < 3; j++) IKH[i][j] -= KH[i][j];
    const KRKt = matmul(matmul(K, R), transpose(K));
    this.P = matmul(matmul(IKH, this.P), transpose(IKH)).map((row, i) => row.map((v, j) => v + KRKt[i][j]));
    return true;
  }

  beginBatch() { this._batch = []; }

  endBatch() {
    const ms = this._batch;
    this._batch = null;
    this._ingestAll(ms);
  }

  _ingest(m) {
    if (this._batch) this._batch.push(m); else this._ingestAll([m]);
  }

  _ingestAll(ms) {
    // Stable sort by stamp, like Python's sorted().
    ms = ms.filter((m) => m.t >= this.t - this.cfg.history).map((m, i) => [m, i])
      .sort((a, b) => a[0].t - b[0].t || a[1] - b[1]).map(([m]) => m);
    if (!ms.length) return;
    if (ms[0].t >= this.t) {
      for (const m of ms) {
        this._predictTo(m.t);
        if (this._apply(m)) this._measurements.push(m);
        this._checkpoint();
      }
      return;
    }
    let idx = -1;
    this._checkpoints.forEach((c, i) => { if (c[0] <= ms[0].t + 1e-12) idx = i; });
    const [t0, x0, P0, dwell0] = this._checkpoints[idx];
    const now = this.t;
    this.t = t0; this.x = x0.slice(); this.P = copyMat(P0); this._dwell = dwell0;
    this._pend = 0; this._pendQ = [0, 0, 0];
    const later = [...this._measurements.filter((mm) => mm.t > t0), ...ms].map((m, i) => [m, i])
      .sort((a, b) => a[0].t - b[0].t || a[1] - b[1]).map(([m]) => m);
    this._measurements = this._measurements.filter((mm) => mm.t <= t0);
    this._checkpoints = this._checkpoints.slice(0, idx + 1);
    for (const mm of later) {
      this._predictTo(mm.t);
      if (this._apply(mm)) this._measurements.push(mm);
      this._checkpoint();
    }
    this._predictTo(now);
    this._checkpoint();
  }

  _checkpoint() {
    this._checkpoints.push([this.t, this.x.slice(), copyMat(this.P), this._dwell]);
    const cutoff = this.t - this.cfg.history;
    while (this._checkpoints.length > 2 && this._checkpoints[1][0] < cutoff) this._checkpoints.shift();
    this._measurements = this._measurements.filter((m) => m.t >= cutoff);
  }

  updateRay(t, origin, direction, sigma) {
    this._ingest({ t, kind: 'line', a: [...origin], b: [...direction], sigma, depth: 0, gated: true });
  }

  updateLine(t, point, direction, sigma) {
    this._ingest({ t, kind: 'line', a: [...point], b: [...direction], sigma, depth: 0, gated: false });
  }

  updateDepth(t, origin, direction, depth, sigma) {
    this._ingest({ t, kind: 'depth', a: [...origin], b: [...direction], sigma, depth, gated: true });
  }

  // Queries ---------------------------------------------------------------------------------------------------------

  advance(t) {
    if (t > this.t) {
      this._predictTo(t);
      this._checkpoint();
    }
  }

  estimate(t) {
    if (t <= this.t) return [this.pos, this.vel];
    const saved = [this.t, this.x.slice(), copyMat(this.P), this._dwell];
    this._predictTo(t);
    const out = [this.pos, this.vel];
    [this.t, this.x, this.P, this._dwell] = saved;
    return out;
  }

  predictCrossing(plane = null, horizon = 1.0) {
    plane = plane ?? this.plane;
    if (!plane) return null;
    const { drag, contact_offset: off, max_step: dt } = this.cfg;
    const [ox, oy, oz] = plane.point;
    const [nx, ny, nz] = plane.normal;
    let [px, py, pz, vx, vy, vz] = this.x;
    const h2 = 0.5 * dt * dt;
    let t = 0;
    let hPrev = (px - ox) * nx + (py - oy) * ny + (pz - oz) * nz - off;
    while (t < horizon) {
      const k = drag * Math.sqrt(vx * vx + vy * vy + vz * vz);
      const ax = -k * vx, ay = -k * vy, az = GZ - k * vz;
      px = px + vx * dt + ax * h2; py = py + vy * dt + ay * h2; pz = pz + vz * dt + az * h2;
      vx += ax * dt; vy += ay * dt; vz += az * dt;
      t += dt;
      const h = (px - ox) * nx + (py - oy) * ny + (pz - oz) * nz - off;
      if (h <= 0 && hPrev > 0 && vx * nx + vy * ny + vz * nz < 0) {
        const back = dt * (1 - hPrev / (hPrev - h));
        return [this.t + t - back, [px - vx * back, py - vy * back, pz - vz * back]];
      }
      hPrev = h;
    }
    return null;
  }
}
