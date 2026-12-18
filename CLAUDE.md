# Working in this repository

`AGENTS.md` has the map and the commands. The things that are easy to get backwards:

- **The exported files are generated.** `web/public/demo/` and `web/test/golden.json` come from `uv run
  xlerobot-web-export --golden` and are gitignored. Re-export after changing the policy, or after a new commit of
  xlerobot_rl or xlerobot_playground (`uv lock --upgrade-package xlerobot-playground --upgrade-package xlerobot-rl`).
- **The JS files are ports, not originals.** The Python in xlerobot_rl and xlerobot_playground is the reference. Fix a
  behaviour there first, then port it; `npm test` compares the two.
- **Same MuJoCo on both sides.** `mujoco==3.17.0` (Python) and `@mujoco/mujoco` 3.17.0 (npm) move together.
- **Gzipped assets end in `.gzbin`.** A `.gz` name makes servers add `Content-Encoding: gzip`, and the page would then
  unpack the data twice.
