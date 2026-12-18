# xlerobot_web_sim

XLeRobot in the browser. Both arms bounce a ping-pong ball each in MuJoCo compiled to WebAssembly. You can run the
mirror-law controller on its own or with the RL residual policy from
[xlerobot_playground](https://github.com/thingtank-in/xlerobot_playground). Nothing needs installing: open the page.

**[Open the simulation](https://thingtank-in.github.io/xlerobot_web_sim/)**, or open the same page on Hugging Face:
[princep/xlerobot-pingpong](https://huggingface.co/spaces/princep/xlerobot-pingpong).

What you can do on the page:

- **Switch the controller:** the mirror law alone, or the mirror law plus the RL policy. You can switch while the balls
  are in the air.
- **Choose where the ball position comes from:**
  - the simulator's exact state, or
  - the head and wrist cameras as the robot will see them: 18-30 fps, 70-160 ms late, with pixel noise, dropped
    frames and outliers.

  In camera mode, the latency-replaying tracker turns those frames into a ball estimate. The estimate is drawn in
  orange.
- **Set the conditions:** draw them at random on each drop, as in training, or set the camera latency, frame rate and
  ball restitution yourself.
- **Watch through the robot's cameras:** the head camera and both wrist cameras are shown as insets. Click near a
  paddle to drop that ball there.

With the exact ball state, the mirror law keeps both balls up. Through the late camera it loses them, and the policy
was trained to fix that. In this browser port, over 10 s randomised episodes, the policy roughly doubles the bounces
before the first loss (34 against 19, `web/scripts/test.mjs`). The playground's 400-episode evaluation has the full
numbers.

## How it works

```
xlerobot_rl            xlerobot_playground            this repo
scene, tracker   -->   mirror law, juggle env,  -->  xlerobot-web-export (Python)  -->  web/public/demo/
                       committed policy               web/ (MuJoCo WASM + three.js)  <--   (physics, visuals,
                                                                                            constants, policy)
```

- **Physics:** the juggle env's own model (`SceneConfig(light_model=True)`) is compiled by MuJoCo 3.17.0 and loaded
  by `@mujoco/mujoco` 3.17.0, the same version.
  - Its collision meshes are replaced by simplified convex hulls, which cuts the file from 106 MB to 3.4 MB gzipped.
  - The swap changes no trajectory: `tests/test_export.py` checks 5 s of two-arm juggling bit for bit.
  - WASM and native MuJoCo still differ in the last bits (about 3e-6 after 4000 bouncing steps), so the whole-sim
    test checks outcomes rather than trajectories.
- **Visuals:** the full model's visual meshes, decimated to 250 k faces. They are placed every frame from the physics
  model's body poses, by body name, so they cannot drift from the physics.
- **Controller:** JavaScript ports of the mirror law, head aim, pinhole camera, synthetic camera model, ball tracker,
  observation and policy (`web/src/`).
  - The constants come from the Python objects through `config.json`. Nothing is retyped.
  - The Node tests replay recorded Python sessions through each port. The tracker matches to 1e-9 over 2,369 calls,
    and the mirror law, observation and policy match too.
- **Not ported:** the rendered-image detector. In camera mode the page uses the synthetic camera model the policy
  trained on.

## Run it locally

```sh
uv sync                                  # Python 3.12, pulls xlerobot_playground and xlerobot_rl from git
uv run xlerobot-web-export --golden      # writes web/public/demo/ and web/test/golden.json
cd web && npm ci
npm test                                 # the ports against Python, and the sim in MuJoCo WASM (about 10 s)
npm run dev                              # http://127.0.0.1:5173
```

To show a new policy, copy `juggle.onnx` and `juggle.toml` from `xlerobot_playground/experiments/pingpong/policies/`
into `policies/`, then export again.

## Publishing

- **GitHub Pages:** deployed by `.github/workflows/pages.yml` on every push to `main`.
- **Hugging Face Space:** a static Space, which is free and needs no server.
  - Publish it by hand: `uv run xlerobot-web-export && scripts/publish_hf_space.sh`. This needs `hf auth login`.
  - The script builds with relative paths, uses `hf/README.md` as the Space card, and replaces the old bundles.
  - It uses the Python API rather than the `hf` CLI. The CLI creates the Space without its SDK, and the Hub then
    refuses with 402.

## Licence

Apache-2.0. See `NOTICE` for the parts from elsewhere.
