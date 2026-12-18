// Node tests for the JavaScript ports, against the Python implementations they port.
//
//   uv run xlerobot-web-export --golden && (cd web && npm test)
//
// 1. Tracker: a recorded session of the Python BallTracker (every call of a randomised synthetic-camera episode with
//    the policy acting) replayed through tracker.js; state, covariance and outputs must agree after every call.
// 2. Mirror law: every command() and joints() call of both arms, from the same state.
// 3. Observation and policy: the env's 30 inputs from the logged values, and the policy's action.
// 4. The whole sim in MuJoCo WASM: the mirror law from the true state juggles both balls for 20 s; through the
//    camera model, with everything randomised, the policy keeps the balls longer than the mirror law alone. WASM and
//    native MuJoCo differ in the last bits, so this part is checked on outcomes, not trajectories.

import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { gunzipSync } from 'node:zlib';
import loadMujoco from '@mujoco/mujoco';
import { loadPhysics, loadVisuals } from '../src/assets.js';
import { MirrorLawJuggler } from '../src/juggler.js';
import { createPolicy } from '../src/policy.js';
import { JuggleSim, buildObservation } from '../src/sim.js';
import { BallTracker } from '../src/tracker.js';

const read = async (name, gz = false) => {
  const file = await readFile(new URL(`../public/demo/${name}`, import.meta.url));
  const bytes = gz ? gunzipSync(file) : file;
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
};

const close = (a, b, tol, what) => {
  const fa = [a].flat(Infinity), fb = [b].flat(Infinity);
  assert.equal(fa.length, fb.length, `${what}: length`);
  fa.forEach((x, i) => {
    const y = fb[i];
    if (x === null || y === null) return assert.equal(x, y, `${what}[${i}]`);
    assert.ok(Math.abs(x - y) <= tol * Math.max(1, Math.abs(y)), `${what}[${i}]: ${x} vs ${y}`);
  });
};

let passed = 0;
async function test(name, fn) {
  const t0 = performance.now();
  await fn();
  passed += 1;
  console.log(`ok  ${name} (${((performance.now() - t0) / 1000).toFixed(1)} s)`);
}

const golden = JSON.parse(await readFile(new URL('../test/golden.json', import.meta.url), 'utf8'));
const mujoco = await loadMujoco();
const { model, config, policy: weights } = await loadPhysics(mujoco, read);
const policy = createPolicy(weights);

await test('tracker replays the Python session', () => {
  const tr = new BallTracker(golden.tracker_cfg);
  const check = (after, where) => {
    close(tr.t, after.t, 1e-12, `${where} t`);
    close(tr.x, after.x, 1e-9, `${where} x`);
    close(tr.P, after.P, 1e-9, `${where} P`);
    close(tr.lastSeen, after.last_seen, 1e-12, `${where} last_seen`);
    assert.equal(tr.rejected, after.rejected, `${where} rejected`);
    assert.equal(tr.relocks, after.relocks, `${where} relocks`);
  };
  golden.tracker.forEach((e, i) => {
    const w = `#${i} ${e.op}`;
    switch (e.op) {
      case 'set_plane': tr.setPlane(e.plane, e.t); break;
      case 'reset': tr.reset(e.t, e.pos, e.vel, e.pos_sigma, e.vel_sigma); check(e.after, w); break;
      case 'batch_begin': tr.beginBatch(); break;
      case 'batch_end': tr.endBatch(); check(e.after, w); break;
      case 'update_ray': tr.updateRay(e.t, e.a, e.b, e.sigma); if (e.after) check(e.after, w); break;
      case 'update_line': tr.updateLine(e.t, e.a, e.b, e.sigma); if (e.after) check(e.after, w); break;
      case 'update_depth': tr.updateDepth(e.t, e.a, e.b, e.depth, e.sigma); if (e.after) check(e.after, w); break;
      case 'advance': tr.advance(e.t); check(e.after, w); break;
      case 'estimate': { const [p, v] = tr.estimate(e.t); close([p, v], [e.pos, e.vel], 1e-9, w); break; }
      case 'predict_crossing': {
        const c = tr.predictCrossing(e.plane, e.horizon);
        assert.equal(c === null, e.out === null, w);
        if (c) close(c, e.out, 1e-9, w);
        break;
      }
      default: throw new Error(e.op);
    }
  });
  assert.ok(golden.tracker.length > 1000);
});

await test('mirror law matches command() and joints()', () => {
  for (const [arm, calls] of Object.entries(golden.mirror)) {
    const j = new MirrorLawJuggler(arm, config);
    for (const c of calls) {
      if (c.op === 'command') {
        Object.assign(j, { kappa: c.before.kappa, kappaInt: c.before.kappa_int, lastApex: c.before.last_apex,
          rising: c.before.rising, toss: c.before.toss });
        const [dz, tilt] = j.command(c.pos, c.vel);
        close([dz, tilt, j.kappa], [c.dz, c.tilt, c.kappa], 1e-12, `${arm} command`);
      } else {
        close(j.joints(c.dz, c.tilt), c.q, 1e-12, `${arm} joints`);
      }
    }
    assert.ok(calls.length > 100);
  }
});

await test('observation and policy match the env and onnxruntime', () => {
  for (const s of golden.observe) {
    const obs = buildObservation({
      mirror: config.arms[s.arm].mirror, pos: s.pos, vel: s.vel, pDiag: s.P_diag, lastSeen: s.last_seen,
      time: s.time, p0: s.p0, restOffset: s.rest_offset, kappa: s.kappa, plane: s.plane, nominal: s.nominal,
      a1: s.a1, a2: s.a2, G: config.g,
    });
    close(obs, s.obs, 1e-5, 'obs'); // the env casts to float32
    const act = policy(s.obs).map((v, i) => v / config.env.action_scale[i]);
    close(act, s.action, 2e-4, 'action');
  }
});

await test('visuals load and every body exists in the physics model', async () => {
  const v = await loadVisuals(read);
  assert.equal(v.verts.length, v.nvert * 3);
  for (const g of v.geoms) assert.ok(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY.value, g.body) >= 0, g.body);
});

function episode(sim, seed, seconds, options) {
  sim.reset(seed, options);
  for (let i = 0; i < Math.round(seconds * config.control_hz); i++) {
    sim.step();
    if (sim.arms.every((a) => sim.stats[a].done)) break;
  }
  return sim.arms.map((a) => (sim.stats[a].done ? sim.stats[a].done.bounces : sim.stats[a].bounces));
}

const sim = new JuggleSim(mujoco, model, config, policy);

await test('mirror law from the true state juggles both balls for 20 s', () => {
  const b = episode(sim, 1, 20, { ballSource: 'state', residual: false, randomize: false, dropHeight: [0.06, 0.06] });
  for (const a of sim.arms) assert.equal(sim.stats[a].lostAt, null, `${a} lost`);
  assert.ok(b.every((n) => n >= 60), `bounces ${b}`);
  assert.ok(sim.inViewTicks / sim.ticks > 0.99, 'head sees both balls');
});

await test('through the camera model, the policy keeps the balls longer than the mirror law', () => {
  const seeds = [1, 2, 3, 4, 5, 6, 7, 8];
  const run = (residual) => seeds.flatMap((s) => episode(sim, 1000 + s, 10, { ballSource: 'synthetic', randomize: true, residual }));
  const mean = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;
  const base = run(false), rl = run(true);
  console.log(`    10 s episodes, bounces before the first loss: mirror law ${mean(base).toFixed(1)}, with policy ${mean(rl).toFixed(1)}`);
  assert.ok(mean(rl) > mean(base) + 5, `${mean(rl)} vs ${mean(base)}`);
});

sim.dispose();
console.log(`${passed} passed`);
