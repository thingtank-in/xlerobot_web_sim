// Port of xlerobot_playground.sim.juggle.MirrorLawJuggler and HeadAim. The constants (gains, the home pose and the
// wrist's height and tilt per radian measured there) come from config.json, written by the Python exporter.

const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

export class MirrorLawJuggler {
  constructor(arm, cfg) {
    const a = cfg.arms[arm];
    this.arm = arm;
    this.g = cfg.gains;
    this.G = cfg.g;
    this.e = cfg.restitution_belief;
    this.kappa0 = cfg.kappa0;
    this.restOffset = cfg.blade_half_thickness + cfg.ball_radius;
    this.qHome = a.q_home.slice();
    this.p0 = a.p0.slice();
    this.dzDflex = a.dz_dflex;
    this.dn = a.dn;
    this.lo = a.lo;
    this.hi = a.hi;
    this.reset();
  }

  reset() {
    this.kappa = this.kappa0;
    this.kappaInt = 0;
    this.lastApex = null;
    this.rising = false;
    this.toss = 0;
  }

  _onApex(apex) {
    const g = this.g;
    this.lastApex = apex;
    this.kappaInt = clip(this.kappaInt + g.kappa_integral * (g.apex_target - apex), g.kappa_int_range[0], g.kappa_int_range[1]);
    const ff = (Math.sqrt(g.apex_target / Math.max(apex, 1e-3)) - this.e) / (1 + this.e);
    this.kappa = clip(ff + this.kappaInt, g.kappa_min, g.kappa_max);
  }

  /** Ball position and velocity in, paddle command out: [dz (m), tilt [x, y]]. Call once per tick. */
  command(pos, vel) {
    const g = this.g, G = this.G;
    const zRest = this.p0[2] + this.restOffset;
    const hNow = pos[2] - zRest, vzNow = vel[2];
    if (this.rising && vzNow <= 0) this._onApex(hNow);
    this.rising = vzNow > 0;
    const t = g.lead_time;
    const h = pos[2] + vel[2] * t - 0.5 * G * t * t - zRest;
    const dead = this.lastApex !== null && this.lastApex < 0.01 && Math.abs(vzNow) < 0.3 && hNow < 0.01;
    if (dead && this.toss === 0) this.toss = g.toss_ticks;
    let dz;
    if (this.toss) {
      dz = g.toss_lift;
      this.toss -= 1;
    } else if (g.one_sided && vzNow > 0 && !dead) {
      dz = -this.kappa * g.apex_target;
    } else {
      dz = -this.kappa * h;
    }
    dz = clip(dz, -g.max_drop, g.max_rise);
    const tl = g.lateral_lead;
    const posL = [pos[0] + vel[0] * tl, pos[1] + vel[1] * tl];
    const apex = Math.max(this.lastApex !== null ? this.lastApex : g.apex_target, 0.04);
    const u = Math.sqrt(2 * G * apex);
    const flight = 2 * Math.sqrt(2 * apex / G);
    const tilt = [0, 1].map((i) => g.lateral_gain * (-(posL[i] - this.p0[i]) / flight - vel[i]) / ((1 + this.e) * u));
    return [dz, this.clipTilt(tilt)];
  }

  clipTilt(tilt) {
    const mag = Math.hypot(tilt[0], tilt[1]);
    return mag > this.g.max_tilt ? tilt.map((v) => v * (this.g.max_tilt / mag)) : tilt.slice();
  }

  /** Joint targets for a paddle command: only the wrist moves (the linear map measured at home). */
  joints(dz, tilt) {
    const [[a, b], [c, d]] = this.dn;
    const det = a * d - b * c;
    const flex = (d * tilt[0] - b * tilt[1]) / det;
    const roll = (-c * tilt[0] + a * tilt[1]) / det;
    const q = this.qHome.slice();
    q[3] += dz / this.dzDflex + flex;
    q[4] += roll;
    return q.map((v, i) => clip(v, this.lo[i], this.hi[i]));
  }
}

export class HeadAim {
  constructor(cfg) {
    this.h = cfg.head;
    this.goal = [0, 0];
  }

  reset(data) {
    this.goal = [data.qpos[this.h.pan_q], data.qpos[this.h.tilt_q]];
  }

  step(data, point) {
    const h = this.h;
    const b = h.tilt_body * 3;
    const d = [point[0] - data.xpos[b], point[1] - data.xpos[b + 1], point[2] - data.xpos[b + 2]];
    const want = [Math.atan2(d[1], d[0]), Math.atan2(-d[2], Math.hypot(d[0], d[1]))];
    for (let i = 0; i < 2; i++) {
      let err = want[i] - this.goal[i];
      if (Math.abs(err) < h.dead_zone) err = 0;
      this.goal[i] += clip(err, -h.max_step, h.max_step);
    }
    this.goal[0] = clip(this.goal[0], h.pan_range[0], h.pan_range[1]);
    this.goal[1] = clip(this.goal[1], h.tilt_range[0], h.tilt_range[1]);
    data.ctrl[h.pan_act] = this.goal[0];
    data.ctrl[h.tilt_act] = this.goal[1];
    return this.goal;
  }
}
