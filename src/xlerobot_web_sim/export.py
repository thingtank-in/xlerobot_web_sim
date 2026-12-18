"""Export what the browser needs from xlerobot_rl and xlerobot_playground into `web/public/demo/`.

    uv run xlerobot-web-export            # physics, visuals, constants, policy
    uv run xlerobot-web-export --golden   # also the reference values the Node tests compare against

What is written, and why it is shaped this way:

- `physics.mjb.gzbin`: the juggle env's own physics model (`SceneConfig(light_model=True)`, the one the policy trained
  on), compiled by MuJoCo 3.17.0, the same version as `@mujoco/mujoco` in the browser. Its 26 collision meshes are
  replaced by simplified convex hulls: MuJoCo collides mesh geoms through their convex hull anyway and the SO-101 links
  carry explicit inertia, and the ball only ever touches the blade (a cylinder) and the floor, so a 20 s two-arm
  juggling run is bit-identical with and without the swap (`tests/test_export.py`). The full hulls made a 106 MB file.
- `visuals.json` + `visuals.gzbin`: the full model's visual meshes (group 2), decimated, in their geom frames, keyed by
  body name. The browser places them with the physics model's body poses, so they can never drift from the physics.
- `config.json`: every constant the browser's controller needs, read from the Python objects that define them (the
  mirror law's gains and its home-pose Jacobian per arm, the camera model, the tracker, the env's action scale and
  randomisation ranges), so nothing is retyped in JavaScript.
- `policy.json`: the committed juggle policy's weights, from its ONNX initializers (normaliser, layers, output scale).
- `web/test/golden.json` (`--golden`, not deployed): recorded inputs and outputs of the tracker, the mirror law, the
  observation and the policy, from the Python implementations; `web/scripts/test.mjs` replays them through the
  JavaScript ports.

Gzipped files end in `.gzbin`, not `.gz`: servers that see `.gz` add `Content-Encoding: gzip` and the browser would
unpack them before the page's own DecompressionStream does.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import fast_simplification
import mujoco
import numpy as np
import onnx
import trimesh
from onnx import numpy_helper
from xlerobot_playground.sim import juggle as J
from xlerobot_playground.tasks import juggle_env as E
from xlerobot_rl.perception.ballistic import BallTracker
from xlerobot_rl.robot import xlerobot_scene as XS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web" / "public" / "demo"
GOLDEN = ROOT / "web" / "test" / "golden.json"
POLICY = ROOT / "policies" / "juggle.onnx"
HULL_FACES = 200
VISUAL_FACES = 2500
"""Faces per visual mesh at most (the full model has 780 k in all)."""


# Physics -----------------------------------------------------------------------------------------------------------


def web_spec(cfg: XS.SceneConfig, hull_dir: Path) -> mujoco.MjSpec:
    """`build_scene(cfg)` with every mesh replaced by a simplified convex hull (see the module docstring)."""
    spec = XS.build_scene(cfg)
    meshdir = Path(spec.compiler.meshdir)
    hull_dir.mkdir(parents=True, exist_ok=True)
    for me in spec.meshes:
        dst = hull_dir / f"{me.name}.stl"
        if not dst.exists():
            src = Path(me.file) if os.path.isabs(me.file) else meshdir / me.file
            hull = trimesh.load(str(src), force="mesh").convex_hull
            v, f = np.asarray(hull.vertices, np.float32), np.asarray(hull.faces, np.int32)
            if len(f) > HULL_FACES:
                v, f = fast_simplification.simplify(v, f, target_reduction=1 - HULL_FACES / len(f))
            trimesh.Trimesh(v, f).convex_hull.export(str(dst))
        me.file = str(dst)
    return spec


def physics_model(hull_dir: Path) -> mujoco.MjModel:
    return web_spec(XS.SceneConfig(light_model=True), hull_dir).compile()


# Visuals -----------------------------------------------------------------------------------------------------------


def export_visuals(out: Path) -> dict:
    full = XS.build_scene(XS.SceneConfig()).compile()
    geoms, meshes, verts, faces = [], [], [], []
    mesh_index: dict[int, int] = {}
    nv = nf = 0
    for g in range(full.ngeom):
        if full.geom_group[g] != 2:  # group 2: visual only (3 is collision, 0 the floor and balls, drawn by the page)
            continue
        if full.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = int(full.geom_dataid[g])
        if mid not in mesh_index:
            a, n = full.mesh_vertadr[mid], full.mesh_vertnum[mid]
            fa, fn = full.mesh_faceadr[mid], full.mesh_facenum[mid]
            v = full.mesh_vert[a : a + n].astype(np.float32)
            f = full.mesh_face[fa : fa + fn].astype(np.int32)
            if len(f) > VISUAL_FACES:
                v, f = fast_simplification.simplify(v, f, target_reduction=1 - VISUAL_FACES / len(f))
            mesh_index[mid] = len(meshes)
            meshes.append({"name": full.mesh(mid).name, "vert": nv, "nvert": len(v), "face": nf, "nface": len(f)})
            verts.append(np.asarray(v, np.float32).ravel())
            faces.append(np.asarray(f, np.uint32).ravel())
            nv += len(v)
            nf += len(f)
        mat = int(full.geom_matid[g])
        rgba = full.mat_rgba[mat] if mat >= 0 else full.geom_rgba[g]
        geoms.append({"body": full.body(full.geom_bodyid[g]).name, "mesh": mesh_index[mid],
                      "pos": full.geom_pos[g].tolist(), "quat": full.geom_quat[g].tolist(),
                      "rgba": [round(float(c), 4) for c in rgba]})
    blob = np.concatenate(verts).tobytes() + np.concatenate(faces).tobytes()
    (out / "visuals.gzbin").write_bytes(gzip.compress(blob, 9, mtime=0))
    info = {"geoms": geoms, "meshes": meshes, "nvert": nv, "nface": nf}
    (out / "visuals.json").write_text(json.dumps(info))
    return info


# Constants ---------------------------------------------------------------------------------------------------------


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def controller_config(model: mujoco.MjModel) -> dict:
    """Constants for the browser's port of `JuggleSim` / `JuggleEnv`, from the objects that define them."""
    env = E.JuggleEnv()  # builds its own light model: the ids and the home pose are the same as `model`'s
    sim = env.sim
    for a in sim.arms:  # same model layout: same ids
        assert model.actuator(f"{a}_wrist_flex").id == sim.model.actuator(f"{a}_wrist_flex").id
    d = mujoco.MjData(model)
    XS.reset_scene(model, d, XS.SceneConfig(light_model=True))
    arms = {}
    for a in sim.arms:
        j = sim.jugglers[a]
        bj = model.joint(f"ball_{a}")
        arms[a] = {
            "mirror": E.MIRROR[a],
            "q_home": j.q_home, "p0": j.p0, "dz_dflex": j._dz_dflex, "dn": j._dn, "lo": j.ik.lo, "hi": j.ik.hi,
            "actuators": XS.arm_actuator_ids(model, a), "qpos": XS.arm_joint_qpos_adr(model, a),
            "wrist_actuators": [XS.arm_actuator_ids(model, a)[i] for i in E.WRIST],
            "blade_site": model.site(f"{a}_blade_center").id, "blade_geom": model.geom(f"{a}_paddle_blade").id,
            "ball_geom": model.geom(f"ball_{a}").id, "ball_body": model.body(f"ball_{a}").id,
            "ball_qpos": bj.qposadr[0], "ball_dof": bj.dofadr[0],
            "wrist_cam": model.camera(f"{a}_wrist").id,
        }
    tracker = sim.trackers.get("left").cfg if sim.trackers else None
    cam = env.cfg.camera
    return _jsonable({
        "control_hz": J.CONTROL_HZ, "substeps": J.SUBSTEPS, "timestep": model.opt.timestep, "g": J.G,
        "ball_radius": XS.BALL_RADIUS, "blade_half_thickness": XS.BLADE_HALF_THICKNESS,
        "restitution_belief": sim.cfg.scene.restitution, "contact_stiffness": sim.cfg.scene.contact_stiffness,
        "gains": asdict(sim.cfg.gains), "kappa0": sim.jugglers["left"].kappa0,
        "qpos_home": d.qpos, "ctrl_home": d.ctrl,
        "arms": arms,
        "head": {
            "pan_act": model.actuator("head_pan").id, "tilt_act": model.actuator("head_tilt").id,
            "pan_q": model.joint("head_pan").qposadr[0], "tilt_q": model.joint("head_tilt").qposadr[0],
            "tilt_body": model.body("head_tilt").id, "cam": model.camera("head").id,
            "dead_zone": sim.head.dead, "max_step": sim.head.max_step,
            "pan_range": model.actuator_ctrlrange[model.actuator("head_pan").id],
            "tilt_range": model.actuator_ctrlrange[model.actuator("head_tilt").id],
        },
        "cameras": {model.camera(i).name: {"id": i, "fovy": model.cam_fovy[i], "resolution": model.cam_resolution[i]}
                    for i in range(model.ncam)},
        "camera_model": asdict(cam),
        "tracker": asdict(tracker) if tracker is not None else None,
        "env": {
            "action_scale": E.ACTION_SCALE, "obs_dim": E.OBS_DIM, "act_dim": E.ACT_DIM,
            "config": {k: v for k, v in asdict(env.cfg).items() if k != "camera"},
            "servo_kp": env._kp, "servo_kv": env._kv, "wrist_actuators": env._acts,
        },
    })


def policy_weights(path: Path) -> dict:
    g = onnx.load(str(path)).graph
    w = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    layers = []
    i = 0
    while f"w{i}" in w:
        layers.append({"w": w[f"w{i}"].astype(np.float64).tolist(), "b": w[f"b{i}"].astype(np.float64).tolist()})
        i += 1
    return {
        "source": path.name, "obs_mean": w["obs_mean"].tolist(), "obs_inv_std": w["obs_inv_std"].tolist(),
        "obs_lo": float(np.asarray(w["obs_lo"]).ravel()[0]), "obs_hi": float(np.asarray(w["obs_hi"]).ravel()[0]),
        "act_lo": float(np.asarray(w["act_lo"]).ravel()[0]), "act_hi": float(np.asarray(w["act_hi"]).ravel()[0]),
        "act_scale": w["act_scale"].ravel().tolist(), "layers": layers, "activation": "tanh",
    }


# Golden values -----------------------------------------------------------------------------------------------------


class RecordingTracker(BallTracker):
    """A BallTracker that logs every call the sim makes and the state after it, for the JavaScript port's test."""

    log: list

    def _snap(self) -> dict:
        return {"t": self.t, "x": self.x.tolist(), "P": self.P.tolist(), "last_seen": self.last_seen,
                "rejected": self.rejected, "relocks": self.relocks, "bounced": self.bounced}

    @staticmethod
    def _plane(p) -> dict:
        return {"point": p.point.tolist(), "normal": p.normal.tolist(), "velocity": p.velocity.tolist()}

    def set_plane(self, plane, t=None):
        super().set_plane(plane, t)
        if hasattr(self, "log"):
            self.log.append({"op": "set_plane", "plane": self._plane(plane), "t": t})

    def reset(self, t, pos, vel=None, pos_sigma=0.05, vel_sigma=1.0):
        super().reset(t, pos, vel, pos_sigma, vel_sigma)
        self.log.append({"op": "reset", "t": t, "pos": np.asarray(pos).tolist(),
                         "vel": None if vel is None else np.asarray(vel).tolist(), "pos_sigma": pos_sigma,
                         "vel_sigma": vel_sigma, "after": self._snap()})

    def batch(self):
        import contextlib

        @contextlib.contextmanager
        def cm():
            self.log.append({"op": "batch_begin"})
            with super(RecordingTracker, self).batch():
                yield self
            self.log.append({"op": "batch_end", "after": self._snap()})

        return cm()

    def update_ray(self, t, origin, direction, sigma):
        super().update_ray(t, origin, direction, sigma)
        self.log.append({"op": "update_ray", "t": t, "a": np.asarray(origin).tolist(),
                         "b": np.asarray(direction).tolist(), "sigma": sigma,
                         "after": None if self._batch is not None else self._snap()})

    def update_line(self, t, point, direction, sigma):
        super().update_line(t, point, direction, sigma)
        self.log.append({"op": "update_line", "t": t, "a": np.asarray(point).tolist(),
                         "b": np.asarray(direction).tolist(), "sigma": sigma,
                         "after": None if self._batch is not None else self._snap()})

    def update_depth(self, t, origin, direction, depth, sigma):
        super().update_depth(t, origin, direction, depth, sigma)
        self.log.append({"op": "update_depth", "t": t, "a": np.asarray(origin).tolist(),
                         "b": np.asarray(direction).tolist(), "depth": depth, "sigma": sigma,
                         "after": None if self._batch is not None else self._snap()})

    def advance(self, t):
        super().advance(t)
        self.log.append({"op": "advance", "t": t, "after": self._snap()})

    def estimate(self, t):
        p, v = super().estimate(t)
        self.log.append({"op": "estimate", "t": t, "pos": p.tolist(), "vel": v.tolist()})
        return p, v

    def predict_crossing(self, plane=None, horizon=1.0):
        c = super().predict_crossing(plane, horizon)
        self.log.append({"op": "predict_crossing", "plane": None if plane is None else self._plane(plane),
                         "horizon": horizon, "out": None if c is None else [c[0], c[1].tolist()]})
        return c


def golden(seconds: float = 3.0) -> dict:
    """Reference inputs and outputs from the Python implementations (see the module docstring)."""
    from xlerobot_playground.tasks.juggle_eval import OnnxPolicy

    env = E.JuggleEnv(E.JuggleEnvConfig(seconds=seconds))
    sim = env.sim
    # Tracker: the left arm's, every call of a randomised synthetic-camera episode with the policy acting.
    rec = RecordingTracker(sim.trackers["left"].cfg)
    rec.log = []
    sim.trackers["left"] = rec
    # Mirror law: every command() and joints() call of both arms.
    mirror = {a: [] for a in sim.arms}
    for a, j in sim.jugglers.items():
        def wrap(j=j, a=a):
            cmd, jnt = j.command, j.joints

            def command(pos, vel):
                before = {"kappa": j.kappa, "kappa_int": j.kappa_int, "last_apex": j.last_apex,
                          "rising": j._rising, "toss": j._toss}
                out = cmd(pos, vel)
                mirror[a].append({"op": "command", "pos": pos.tolist(), "vel": vel.tolist(), "before": before,
                                  "dz": out[0], "tilt": out[1].tolist(), "kappa": j.kappa})
                return out

            def joints(dz, tilt):
                q = jnt(dz, tilt)
                mirror[a].append({"op": "joints", "dz": dz, "tilt": np.asarray(tilt).tolist(), "q": q.tolist()})
                return q

            j.command, j.joints = command, joints

        wrap()
    policy = OnnxPolicy(POLICY)
    obs_log = []
    obs = env.reset(12345)
    for _ in range(round(seconds * J.CONTROL_HZ)):
        act = policy(obs)
        for i, a in enumerate(sim.arms):
            tr = sim.trackers[a]
            pos, vel = sim.estimated_state(a)
            plane = sim._plane(a)
            j = sim.jugglers[a]
            obs_log.append({
                "arm": a, "time": sim.time, "pos": pos.tolist(), "vel": vel.tolist(),
                "P_diag": np.diag(tr.P).tolist(), "last_seen": tr.last_seen, "p0": j.p0.tolist(),
                "rest_offset": j.rest_offset, "kappa": j.kappa, "plane": RecordingTracker._plane(plane),
                "nominal": [sim.nominal[a][0], sim.nominal[a][1].tolist()],
                "a1": env._act[a][0].tolist(), "a2": env._act[a][1].tolist(),
                "obs": obs[i].astype(np.float64).tolist(), "action": act[i].astype(np.float64).tolist(),
            })
        obs, *_ = env.step(act)
    return _jsonable({"tracker_cfg": asdict(rec.cfg), "tracker": rec.log, "mirror": mirror, "observe": obs_log})


# Main --------------------------------------------------------------------------------------------------------------


def export(out: Path = OUT, with_golden: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        model = physics_model(Path(tmp) / "hulls")
        mjb = Path(tmp) / "physics.mjb"
        mujoco.mj_saveModel(model, str(mjb))
        (out / "physics.mjb.gzbin").write_bytes(gzip.compress(mjb.read_bytes(), 9, mtime=0))
    vis = export_visuals(out)
    cfg = controller_config(model)
    (out / "config.json").write_text(json.dumps(cfg))
    (out / "policy.json").write_text(json.dumps(policy_weights(POLICY)))
    if with_golden:
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(golden()))
    sizes = {p.name: p.stat().st_size for p in sorted(out.iterdir())}
    return {"visual_faces": vis["nface"], "sizes": sizes}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--golden", action="store_true", help="also write golden.json for the Node tests")
    a = p.parse_args(argv)
    info = export(a.out, a.golden)
    print(f"{a.out}: {info['visual_faces']} visual faces")
    for name, size in info["sizes"].items():
        print(f"  {name:20s} {size / 1e6:7.2f} MB")


if __name__ == "__main__":
    main()
