# AGENTS.md

XLeRobot ping-pong juggling in the browser: MuJoCo WASM plus JavaScript ports of the playground's controller.

## Commands

```sh
uv sync --locked
uv run ruff check . && uv run pytest -q          # the exporter (physics swap, policy weights, constants)
uv run xlerobot-web-export --golden              # web/public/demo/ (deployed) and web/test/golden.json (tests only)
cd web && npm ci && npm test                     # the JS ports against golden.json, then the sim in MuJoCo WASM
npm run dev | npm run build                      # local page | static site in web/dist/
```

Export before `npm test`, `npm run dev` or `npm run build`: the exported files are generated and gitignored.

## Map

- `src/xlerobot_web_sim/export.py`: everything the page loads, and why it is shaped that way (module docstring).
  - `web_spec`: the hull swap.
  - `export_visuals`: the visual meshes.
  - `controller_config`: constants from `JuggleEnv` / `JuggleSim`.
  - `policy_weights`: the weights, from ONNX.
  - `golden`: recorded Python calls for the JS tests.
- `policies/juggle.onnx|toml`: the policy shown. A copy of `xlerobot_playground/experiments/pingpong/policies/`.
- `web/src/` holds the ports, each a counterpart of one Python file, kept in step by hand and checked by
  `web/scripts/test.mjs`:
  - `tracker.js`: `xlerobot_rl.perception.ballistic.BallTracker`.
  - `juggler.js`: `MirrorLawJuggler` and `HeadAim` from `xlerobot_playground.sim.juggle`.
  - `camera.js`: `xlerobot_rl.sim.camera.Pinhole`.
  - `sim.js`: `JuggleSim` and `JuggleEnv`, state and synthetic ball sources.
  - `policy.js`: the MLP.
- The page itself: `view.js` (three.js), `main.js` (UI) and `assets.js` (loading).
- `.github/workflows/ci.yml` runs the tests. `pages.yml` exports, tests, builds and deploys to GitHub Pages.
- `hf/README.md` is the Hugging Face Space card. `scripts/publish_hf_space.sh` publishes the same build to
  `princep/xlerobot-pingpong` by hand.

## Rules

- A change to a ported Python file (tracker, mirror law, env observation, camera model) needs the same change in its JS
  port. `npm test` fails until the two agree again.
- Keep `@mujoco/mujoco` at the MuJoCo version xlerobot_rl pins (3.17.0). The `.mjb` format is tied to the version.
- The page runs the env's physics model. Do not add visual geometry to it: visuals go through `visuals.gzbin`.
