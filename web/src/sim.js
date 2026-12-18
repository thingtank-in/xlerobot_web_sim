// Port of xlerobot_playground's JuggleSim and JuggleEnv (the parts the browser needs): both arms bounce a ball each
// with the mirror law, optionally plus the RL residual policy, from the true ball state or through the head-camera
// model and the latency-replaying tracker. One `step()` is one 30 Hz control tick of 16 physics steps.
//
// Ball sources: `state` (the truth) and `synthetic` (the true ball projected into the head and wrist cameras with
// pixel noise, drops, outliers, 18-30 fps and 70-160 ms of latency, as in the env the policy trained in). The
// rendered-image detector (`camera` in Python) is not ported.

import { Pinhole } from './camera.js';
import { HeadAim, MirrorLawJuggler } from './juggler.js';
import { createRng } from './rng.js';
import { BallTracker } from './tracker.js';

export const ARMS = ['left', 'right'];
const MJ_NGAIN = 10;
const MJ_NBIAS = 10;
const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

export function restitutionToSolref(e, stiffness) {
  e = clip(e, 1e-3, 0.999);
  const a = -Math.log(e) / Math.PI;
  const zeta = a / Math.sqrt(1 + a * a);
  return [-stiffness, -2 * zeta * Math.sqrt(stiffness)];
}

/** The policy's 30 inputs for one arm (juggle_env.JuggleEnv.observe), from plain values: testable on its own. */
export function buildObservation(s) {
  const { mirror: m, pos, vel, pDiag, lastSeen, time, p0, restOffset, kappa, plane, nominal, a1, a2, G } = s;
  const flip = [1, m, 1];
  const rel = [0, 1, 2].map((i) => (pos[i] - p0[i] - (i === 2 ? restOffset : 0)) * flip[i]);
  const v = vel.map((x, i) => x * flip[i]);
  let sd, age;
  if (pDiag) {
    sd = pDiag.map((x) => Math.sqrt(Math.max(x, 0)));
    age = lastSeen !== null ? Math.min(time - lastSeen, 0.5) : 0.5;
  } else {
    sd = [0, 0, 0, 0, 0, 0];
    age = 0;
  }
  const h = Math.max(rel[2], 0);
  const tHit = (v[2] + Math.sqrt(v[2] ** 2 + 2 * G * h)) / G;
  const hit = [rel[0] + v[0] * tHit, rel[1] + v[1] * tHit];
  const blade = [plane.point[2] - p0[2], plane.normal[0], plane.normal[1] * m, plane.velocity[2]];
  const nom = [nominal[0], nominal[1][0], nominal[1][1] * m, kappa];
  return [...rel, ...v, ...sd, age, tHit, ...hit, ...blade, ...nom, ...a1, ...a2];
}

export const DEFAULT_OPTIONS = {
  ballSource: 'synthetic',
  residual: true,
  randomize: true,
  restitution: null, // true restitution; null: drawn from the env's range when randomising, else the belief (0.85)
  latency: null, // s; null: drawn from the camera model's range
  fps: null,
  commandDelay: null, // ticks; null: drawn when randomising, else 0
  dropHeight: null, // [lo, hi] m above rest; null: the env's range
};

export class JuggleSim {
  constructor(mujoco, model, cfg, policy = null) {
    this.mj = mujoco;
    this.model = model;
    this.cfg = cfg;
    this.policy = policy;
    this.data = new mujoco.MjData(model);
    this.velBuf = new mujoco.DoubleBuffer(6);
    this.arms = ARMS;
    this.jugglers = Object.fromEntries(ARMS.map((a) => [a, new MirrorLawJuggler(a, cfg)]));
    this.head = new HeadAim(cfg);
    this.headCam = Pinhole.fromConfig(cfg, 'head');
    this.wristCams = Object.fromEntries(ARMS.map((a) => [a, Pinhole.fromConfig(cfg, `${a}_wrist`)]));
    this.base = { solref: ARMS.map((a) => [...model.geom_solref.subarray(cfg.arms[a].blade_geom * 2, cfg.arms[a].blade_geom * 2 + 2)]) };
    this.opts = { ...DEFAULT_OPTIONS };
    this.reset(1);
  }

  dispose() {
    this.velBuf.delete();
    this.data.delete();
  }

  get time() {
    return this.data.time;
  }

  get tracked() {
    return this.opts.ballSource !== 'state';
  }

  // Episode -----------------------------------------------------------------------------------------------------------

  _randomize() {
    const { cfg, model, rng, opts } = this;
    const ec = cfg.env.config;
    const rand = opts.randomize;
    const e = opts.restitution ?? (rand ? rng.uniform(...ec.restitution) : ec.restitution_belief);
    for (const a of ARMS) model.geom_solref.set(restitutionToSolref(e, cfg.contact_stiffness), cfg.arms[a].blade_geom * 2);
    const acts = cfg.env.wrist_actuators;
    acts.forEach((act, i) => {
      const kp = cfg.env.servo_kp[i] * (rand ? rng.uniform(...ec.servo_kp_scale) : 1);
      const kv = cfg.env.servo_kv[i] * (rand ? rng.uniform(...ec.servo_kv_scale) : 1);
      model.actuator_gainprm[act * MJ_NGAIN] = kp;
      model.actuator_biasprm[act * MJ_NBIAS + 1] = -kp;
      model.actuator_biasprm[act * MJ_NBIAS + 2] = -kv;
    });
    const [d0, d1] = ec.command_delay_ticks;
    this.commandDelay = opts.commandDelay ?? (rand ? rng.integers(d0, d1 + 1) : 0);
    const cam = cfg.camera_model;
    this.fps = opts.fps ?? rng.uniform(...cam.fps);
    this.latency = opts.latency ?? rng.uniform(...cam.latency);
    this.params = { restitution: e, commandDelay: this.commandDelay, fps: this.fps, latency: this.latency };
  }

  /** A new episode: randomise (as the env does), arms home, a ball dropped on each paddle. */
  reset(seed = 1, options = {}) {
    Object.assign(this.opts, options);
    this.rng = createRng(seed);
    const { mj, model, data, cfg } = this;
    this._randomize();
    mj.mj_resetData(model, data);
    data.qpos.set(cfg.qpos_home);
    data.ctrl.set(cfg.ctrl_home);
    mj.mj_forward(model, data);
    this.trackers = {};
    this.cmd = {};
    this.residual = {};
    this.nominal = {};
    this.stats = {};
    this.contact = {};
    this.rising = {};
    this.prevApexes = {};
    this.lastGood = {};
    this.act = {};
    for (const a of ARMS) {
      this.jugglers[a].reset();
      this.cmd[a] = Array.from({ length: this.commandDelay }, () => this.jugglers[a].qHome.slice());
      this.residual[a] = [0, 0, 0];
      this.act[a] = [[0, 0, 0], [0, 0, 0]];
      if (this.tracked) {
        this.trackers[a] = new BallTracker(cfg.tracker);
      }
    }
    this.head.reset(data);
    this.ticks = 0;
    this.inViewTicks = 0;
    this.pending = [];
    this.nextCapture = data.time;
    const dh = this.opts.dropHeight ?? cfg.env.config.drop_height;
    const so = cfg.env.config.start_offset;
    for (const a of ARMS) this.dropBall(a, this.rng.uniform(...dh), [this.rng.uniform(-so, so), this.rng.uniform(-so, so)]);
    this.sense();
  }

  /** Put arm `a`'s ball `height` m above its rest position over the blade, `offset` m off centre, still. */
  dropBall(a, height = 0.06, offset = [0, 0]) {
    const { mj, model, data, cfg } = this;
    const c = cfg.arms[a];
    const s = c.blade_site;
    const p = data.site_xpos.subarray(s * 3, s * 3 + 3);
    const x = data.site_xmat.subarray(s * 9, s * 9 + 9);
    const n = [x[2], x[5], x[8]];
    const j = this.jugglers[a];
    const k = j.restOffset + height;
    data.qpos.set([p[0] + n[0] * k + offset[0], p[1] + n[1] * k + offset[1], p[2] + n[2] * k, 1, 0, 0, 0], c.ball_qpos);
    data.qvel.fill(0, c.ball_dof, c.ball_dof + 6);
    mj.mj_forward(model, data);
    j.reset();
    this.stats[a] = { bounces: 0, good: 0, apexes: [], lostAt: null, done: null, maxOffset: 0, lastApex: null };
    this.contact[a] = false;
    this.rising[a] = false;
    this.prevApexes[a] = 0;
    this.lastGood[a] = data.time;
    if (this.tracked) {
      const tr = this.trackers[a];
      tr.setPlane(this.plane(a));
      tr.reset(data.time, this.ballState(a)[0], null, 0.02);
    }
  }

  // State -------------------------------------------------------------------------------------------------------------

  ballState(a) {
    const c = this.cfg.arms[a];
    const b = c.ball_body * 3;
    const d = this.data;
    return [[d.xpos[b], d.xpos[b + 1], d.xpos[b + 2]], Array.from(d.qvel.subarray(c.ball_dof, c.ball_dof + 3))];
  }

  estimatedState(a) {
    return this.tracked ? this.trackers[a].estimate(this.data.time) : this.ballState(a);
  }

  plane(a) {
    const { mj, model, data } = this;
    const s = this.cfg.arms[a].blade_site;
    mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_SITE.value, s, this.velBuf, 0);
    const v = this.velBuf.GetView();
    const x = data.site_xmat.subarray(s * 9, s * 9 + 9);
    return {
      point: Array.from(data.site_xpos.subarray(s * 3, s * 3 + 3)),
      normal: [x[2], x[5], x[8]],
      velocity: [v[3], v[4], v[5]],
    };
  }

  contacts() {
    const out = { left: false, right: false };
    const data = this.data;
    if (!data.ncon) return out;
    const vec = data.contact;
    const n = vec.size();
    for (let i = 0; i < n; i++) {
      const c = vec.get(i);
      const g1 = c.geom1, g2 = c.geom2;
      c.delete();
      for (const a of ARMS) {
        const { ball_geom: b, blade_geom: p } = this.cfg.arms[a];
        if ((g1 === b && g2 === p) || (g1 === p && g2 === b)) out[a] = true;
      }
    }
    vec.delete();
    return out;
  }

  // The camera model ----------------------------------------------------------------------------------------------------

  _synthPixel(cam, point) {
    const cm = this.cfg.camera_model;
    const rng = this.rng;
    const [px, py, depth] = cam.pixel(this.data, point);
    const w = cam.width, h = cam.height;
    if (depth <= 0.03 || !(px >= 0 && px < w && py >= 0 && py < h) || rng.uniform() < cm.drop) return null;
    if (rng.uniform() < cm.outlier) return [rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.1, 0.6)];
    const R = this.cfg.ball_radius;
    const rPx = cam.radiusPx(depth, R) + rng.normal(0, cm.radius_noise_px);
    return [px + rng.normal(0, cm.pixel_noise), py + rng.normal(0, cm.pixel_noise), (cam.focalPx * R) / Math.max(rPx, 1)];
  }

  _capture() {
    const cm = this.cfg.camera_model;
    const { data, headCam } = this;
    const now = data.time;
    const deliver = now + this.latency + this.rng.uniform(-cm.jitter, cm.jitter);
    for (const a of ARMS) {
      const ball = this.ballState(a)[0];
      const found = this._synthPixel(headCam, ball);
      const wrist = cm.wrist ? this._synthPixel(this.wristCams[a], ball) : null;
      const s = this.cfg.arms[a].blade_site;
      const bladeDepth = headCam.pixel(data, data.site_xpos.subarray(s * 3, s * 3 + 3))[2];
      if (found) {
        const [px, py, depth] = found;
        const [origin, dir] = headCam.ray(data, px, py);
        const sigma = (Math.max(cm.pixel_noise, cm.sigma_floor_px) * bladeDepth) / headCam.focalPx;
        const m = { deliver, stamp: now, arm: a, origin, dir, sigma };
        if (cm.radius_noise_px > 0) {
          const rPx = headCam.radiusPx(depth, this.cfg.ball_radius);
          m.depth = headCam.rangeAlongRay(px, py, depth);
          m.depthSigma = (Math.max(2.0, cm.radius_noise_px) * depth) / rPx;
        }
        this.pending.push(m);
      }
      if (wrist) {
        const wc = this.wristCams[a];
        const [px, py, depth] = wrist;
        const [origin, dir] = wc.ray(data, px, py);
        const sigma = (Math.max(cm.pixel_noise, cm.sigma_floor_px) * depth) / wc.focalPx;
        this.pending.push({ deliver, stamp: now, arm: a, origin, dir, sigma });
      }
    }
    this.nextCapture += 1 / this.fps;
  }

  _deliver() {
    const now = this.data.time;
    const due = this.pending.filter((m) => m.deliver <= now);
    this.pending = this.pending.filter((m) => m.deliver > now);
    for (const a of ARMS) {
      const mine = due.filter((m) => m.arm === a).sort((x, y) => x.stamp - y.stamp);
      if (!mine.length) continue;
      const tr = this.trackers[a];
      tr.beginBatch();
      for (const m of mine) {
        tr.updateRay(m.stamp, m.origin, m.dir, m.sigma);
        if (m.depth !== undefined) tr.updateDepth(m.stamp, m.origin, m.dir, m.depth, m.depthSigma);
      }
      tr.endBatch();
    }
  }

  // The tick ------------------------------------------------------------------------------------------------------------

  sense() {
    const t = this.data.time;
    if (this.tracked) {
      this._deliver();
      for (const a of ARMS) {
        const tr = this.trackers[a];
        tr.setPlane(this.plane(a), t);
        tr.advance(t);
        tr.updateLine(t, tr.plane.point, [0, 0, 1], this.cfg.camera_model.prior_sigma);
      }
    }
    for (const a of ARMS) {
      const [pos, vel] = this.estimatedState(a);
      this.nominal[a] = this.jugglers[a].command(pos, vel);
    }
  }

  observe(a) {
    const j = this.jugglers[a];
    const [pos, vel] = this.estimatedState(a);
    const tr = this.tracked ? this.trackers[a] : null;
    return buildObservation({
      mirror: this.cfg.arms[a].mirror, pos, vel, pDiag: tr ? tr.P.map((row, i) => row[i]) : null,
      lastSeen: tr ? tr.lastSeen : null, time: this.data.time, p0: j.p0, restOffset: j.restOffset, kappa: j.kappa,
      plane: this.plane(a), nominal: this.nominal[a], a1: this.act[a][0], a2: this.act[a][1], G: this.cfg.g,
    });
  }

  /** One control tick. With the residual on and a policy, the policy adds its correction to the mirror law. */
  step() {
    const scale = this.cfg.env.action_scale;
    for (const a of ARMS) {
      let act = [0, 0, 0];
      if (this.opts.residual && this.policy) {
        const out = this.policy(this.observe(a));
        act = out.map((v, i) => clip(v / scale[i], -1, 1));
      }
      const res = act.map((v, i) => v * scale[i]);
      res[2] *= this.cfg.arms[a].mirror;
      this.residual[a] = res;
      this.act[a] = [act, this.act[a][0]];
    }
    this._act();
    this.sense();
    const t = this.data.time;
    const ec = this.cfg.env.config;
    for (const a of ARMS) {
      const st = this.stats[a];
      for (const apex of st.apexes.slice(this.prevApexes[a])) {
        if (apex > ec.min_apex) {
          st.good += 1;
          this.lastGood[a] = t;
        }
      }
      this.prevApexes[a] = st.apexes.length;
      if (st.done === null && (st.lostAt !== null || t - this.lastGood[a] > ec.dead_after)) {
        st.done = { bounces: st.bounces, time: t };
      }
    }
  }

  _act() {
    const { mj, model, data, cfg } = this;
    for (const a of ARMS) {
      const j = this.jugglers[a];
      const [dz0, tilt] = this.nominal[a];
      const r = this.residual[a];
      const dz = clip(dz0 + r[0], -j.g.max_drop, j.g.max_rise);
      const q = j.joints(dz, j.clipTilt([tilt[0] + r[1], tilt[1] + r[2]]));
      this.cmd[a].push(q);
      const target = this.cmd[a].shift();
      cfg.arms[a].actuators.forEach((id, i) => { data.ctrl[id] = target[i]; });
    }
    const est = ARMS.map((a) => this.estimatedState(a)[0]);
    this.head.step(data, [0, 1, 2].map((i) => (est[0][i] + est[1][i]) / 2));
    for (let k = 0; k < cfg.substeps; k++) {
      mj.mj_step(model, data);
      const touching = this.contacts();
      for (const a of ARMS) {
        if (this.tracked) this.trackers[a].setPlane(this.plane(a), data.time);
        const c = touching[a];
        if (c && !this.contact[a]) this.stats[a].bounces += 1;
        this.contact[a] = c;
      }
    }
    if (this.tracked && this.nextCapture <= data.time) this._capture();
    this.ticks += 1;
    let allSeen = true;
    for (const a of ARMS) {
      const [pos, vel] = this.ballState(a);
      const st = this.stats[a];
      const j = this.jugglers[a];
      const rising = vel[2] > 0;
      if (this.rising[a] && !rising) {
        st.lastApex = pos[2] - (j.p0[2] + j.restOffset);
        st.apexes.push(st.lastApex);
      }
      this.rising[a] = rising;
      const off = Math.hypot(pos[0] - j.p0[0], pos[1] - j.p0[1]);
      st.maxOffset = Math.max(st.maxOffset, off);
      const s = cfg.arms[a].blade_site;
      if (st.lostAt === null && (pos[2] < data.site_xpos[s * 3 + 2] - 0.03 || off > 0.08)) st.lostAt = data.time;
      if (!this.headCam.inView(data, pos, 0.02)) allSeen = false;
    }
    if (allSeen) this.inViewTicks += 1;
  }
}
