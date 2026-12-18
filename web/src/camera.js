// Port of xlerobot_rl.sim.camera.Pinhole: projection for a MuJoCo camera (looks along its -z, +y up, `fovy`
// vertical field of view, the horizontal one from the resolution's aspect ratio).

export class Pinhole {
  constructor(camId, width, height, fovyDeg) {
    Object.assign(this, { camId, width, height, fovyDeg });
    this.tan = Math.tan((fovyDeg * Math.PI) / 180 / 2);
    this.aspect = width / height;
    this.focalPx = height / 2 / this.tan;
  }

  static fromConfig(cfg, name) {
    const c = cfg.cameras[name];
    return new Pinhole(c.id, c.resolution[0], c.resolution[1], c.fovy);
  }

  _frame(data) {
    const p = this.camId * 3, r = this.camId * 9;
    return [data.cam_xpos.subarray(p, p + 3), data.cam_xmat.subarray(r, r + 9)];
  }

  /** [u, v, depth]: u, v in -1..1 across the image (u right, v down), depth along the optical axis. */
  project(data, point) {
    const [o, R] = this._frame(data);
    const d = [point[0] - o[0], point[1] - o[1], point[2] - o[2]];
    // p = R^T d (R row-major)
    const p = [0, 1, 2].map((j) => R[j] * d[0] + R[3 + j] * d[1] + R[6 + j] * d[2]);
    const depth = -p[2];
    if (depth <= 1e-9) return [NaN, NaN, depth];
    return [p[0] / depth / (this.tan * this.aspect), -p[1] / depth / this.tan, depth];
  }

  pixel(data, point) {
    const [u, v, depth] = this.project(data, point);
    return [((u + 1) / 2) * this.width, ((v + 1) / 2) * this.height, depth];
  }

  /** The world-frame ray through a pixel: [origin, unit direction]. */
  ray(data, px, py) {
    const [o, R] = this._frame(data);
    const u = (2 * px) / this.width - 1, v = (2 * py) / this.height - 1;
    const dc = [u * this.tan * this.aspect, -v * this.tan, -1];
    const dw = [0, 1, 2].map((i) => R[3 * i] * dc[0] + R[3 * i + 1] * dc[1] + R[3 * i + 2] * dc[2]);
    const n = Math.hypot(...dw);
    return [Array.from(o), dw.map((x) => x / n)];
  }

  radiusPx(depth, radius) {
    return (this.focalPx * radius) / depth;
  }

  rangeAlongRay(px, py, depth) {
    const u = (2 * px) / this.width - 1, v = (2 * py) / this.height - 1;
    return depth * Math.sqrt(1 + (u * this.tan * this.aspect) ** 2 + (v * this.tan) ** 2);
  }

  inView(data, point, margin = 0) {
    const [u, v, depth] = this.project(data, point);
    return depth > 0 && Math.abs(u) < 1 - margin && Math.abs(v) < 1 - margin;
  }
}
