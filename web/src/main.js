import { browserReader, loadPhysics, loadVisuals } from './assets.js';
import { createPolicy } from './policy.js';
import { JuggleSim } from './sim.js';
import './style.css';

const $ = (id) => document.getElementById(id);
const status = (text) => { $('loading-text').textContent = text; };

async function main() {
  status('Loading MuJoCo (WebAssembly)…');
  const [{ default: loadMujoco }, { createView }] = await Promise.all([import('@mujoco/mujoco'), import('./view.js')]);
  const mujoco = await loadMujoco();
  const read = browserReader();
  status('Loading the XLeRobot model…');
  const [{ model, config, policy }, visuals] = await Promise.all([loadPhysics(mujoco, read), loadVisuals(read)]);
  const sim = new JuggleSim(mujoco, model, config, createPolicy(policy));
  const view = createView($('view'), { mujoco, model, config, visuals });
  view.setInsets([{ name: 'head' }, { name: 'left_wrist' }, { name: 'right_wrist' }]);

  const ui = {
    controller: () => document.querySelector('input[name=controller]:checked').value,
    source: () => document.querySelector('input[name=source]:checked').value,
  };
  let seed = 1;
  let paused = false;

  function options() {
    const randomize = $('randomize').checked;
    return {
      residual: ui.controller() === 'rl',
      ballSource: ui.source(),
      randomize,
      latency: randomize ? null : Number($('latency').value) / 1000,
      fps: randomize ? null : Number($('fps').value),
      restitution: randomize ? null : Number($('restitution').value),
      commandDelay: randomize ? null : 0,
    };
  }

  function syncControls() {
    const camera = ui.source() === 'synthetic';
    const rand = $('randomize').checked;
    for (const id of ['latency', 'fps']) $(id).disabled = !camera || rand;
    $('restitution').disabled = rand;
    $('latency-out').textContent = `${$('latency').value} ms`;
    $('fps-out').textContent = `${$('fps').value}`;
    $('restitution-out').textContent = Number($('restitution').value).toFixed(2);
    $('ghost-row').hidden = !camera;
  }

  function restart() {
    seed += 1;
    sim.reset(seed, options());
    syncControls();
  }

  document.querySelectorAll('input[name=controller]').forEach((el) => el.addEventListener('change', () => {
    sim.opts.residual = ui.controller() === 'rl'; // no restart: switch the policy on or off mid-run
  }));
  for (const el of document.querySelectorAll('input[name=source], #randomize, #latency, #fps, #restitution')) {
    el.addEventListener('input', syncControls);
    el.addEventListener('change', restart);
  }
  $('drop').addEventListener('click', restart);
  $('pause').addEventListener('click', () => { paused = !paused; $('pause').textContent = paused ? 'Resume' : 'Pause'; });
  $('home').addEventListener('click', () => view.home());
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' && e.target.type === 'range') return;
    if (e.code === 'Space') { e.preventDefault(); restart(); }
    if (e.code === 'KeyP') $('pause').click();
    if (e.code === 'KeyV') view.home();
  });

  // Click near a paddle: drop that arm's ball there, 8 cm above rest.
  let down = null;
  view.canvas.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
  view.canvas.addEventListener('pointerup', (e) => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return; // a drag, not a click
    for (const a of sim.arms) {
      const j = sim.jugglers[a];
      const hit = view.pick(e, j.p0[2]);
      if (!hit) continue;
      const off = [hit[0] - j.p0[0], hit[1] - j.p0[1]];
      if (Math.hypot(...off) < 0.05) {
        sim.dropBall(a, 0.08, off);
        return;
      }
    }
  });

  const fmtArm = (a) => {
    const st = sim.stats[a];
    const lost = st.done !== null;
    $(`${a}-bounces`).textContent = lost ? st.done.bounces : st.bounces;
    $(`${a}-apex`).textContent = st.lastApex !== null ? `${(st.lastApex * 100).toFixed(1)} cm` : '–';
    $(`${a}-state`).textContent = lost ? `lost at ${st.done.time.toFixed(1)} s` : 'juggling';
    $(`${a}-state`).className = lost ? 'lost' : 'ok';
  };

  let last = performance.now(), acc = 0;
  const dt = 1 / config.control_hz;
  function frame(now) {
    const speed = Number($('speed').value);
    acc += Math.min((now - last) / 1000, 0.1) * speed;
    last = now;
    if (!paused) {
      let n = 0;
      while (acc >= dt && n < 6) { sim.step(); acc -= dt; n += 1; }
    } else {
      acc = 0;
    }
    view.sync(sim, $('ghost').checked);
    view.render();
    sim.arms.forEach(fmtArm);
    const p = sim.params;
    $('time').textContent = `${sim.time.toFixed(1)} s`;
    $('params').textContent = sim.tracked
      ? `camera ${Math.round(p.latency * 1000)} ms late at ${p.fps.toFixed(0)} fps · restitution ${p.restitution.toFixed(2)} · command delay ${p.commandDelay}`
      : `true ball state · restitution ${p.restitution.toFixed(2)} · command delay ${p.commandDelay}`;
    view.insets.forEach((inset, i) => {
      const el = document.querySelectorAll('.inset-label')[i];
      if (el && inset.rect) Object.assign(el.style, { left: `${inset.rect.x + 6}px`, top: `${inset.rect.y + 4}px`, display: 'block' });
    });
    requestAnimationFrame(frame);
  }

  restart();
  $('loading').hidden = true;
  requestAnimationFrame(frame);
}

main().catch((err) => {
  console.error(err);
  status(`Could not start: ${err.message}`);
});
