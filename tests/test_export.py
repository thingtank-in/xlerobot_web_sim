"""The exporter's two claims: the browser's physics is the training physics, and its policy is the committed one."""

import numpy as np
import pytest
from xlerobot_playground.sim import juggle as J
from xlerobot_rl.robot import xlerobot_scene as XS

from xlerobot_web_sim import export


def test_policy_weights_reproduce_the_onnx_graph():
    ort = pytest.importorskip("onnxruntime")
    p = export.policy_weights(export.POLICY)
    sess = ort.InferenceSession(str(export.POLICY), providers=["CPUExecutionProvider"])
    obs = np.random.default_rng(0).normal(0, 1, (64, len(p["obs_mean"]))).astype(np.float32)
    want = sess.run(None, {sess.get_inputs()[0].name: obs})[0]
    h = np.clip((obs - np.array(p["obs_mean"])) * np.array(p["obs_inv_std"]), p["obs_lo"], p["obs_hi"])
    for k, layer in enumerate(p["layers"]):
        h = h @ np.array(layer["w"]).T + np.array(layer["b"])
        if k < len(p["layers"]) - 1:
            h = np.tanh(h)
    got = np.clip(h, p["act_lo"], p["act_hi"]) * np.array(p["act_scale"])
    np.testing.assert_allclose(got, want, atol=1e-5)


def test_web_physics_juggles_exactly_like_the_training_physics(tmp_path, monkeypatch):
    """The hull swap changes no trajectory: 5 s of both arms juggling, through the camera model, bit for bit."""

    def run(build):
        monkeypatch.setattr(J, "build_scene", build)
        sim = J.JuggleSim(J.JuggleConfig(scene=XS.SceneConfig(light_model=True), ball_source="synthetic", seed=3))
        qs = []
        sim.run(5.0, on_tick=lambda s: qs.append(s.data.qpos.copy()))
        return sim, np.array(qs)

    ref_sim, ref = run(XS.build_scene)
    web_sim, web = run(lambda cfg=None: export.web_spec(cfg, tmp_path / "hulls"))
    assert web_sim.model.nmeshvert < ref_sim.model.nmeshvert / 10
    assert sum(ref_sim.stats[a].bounces for a in ref_sim.arms) > 20
    np.testing.assert_array_equal(web, ref)


def test_controller_config_comes_from_the_juggle_env(tmp_path):
    model = export.physics_model(tmp_path / "hulls")
    cfg = export.controller_config(model)
    assert set(cfg["arms"]) == {"left", "right"}
    assert cfg["control_hz"] * cfg["substeps"] * cfg["timestep"] == pytest.approx(16 * 30 / 480)
    assert cfg["arms"]["right"]["mirror"] == -1.0
    assert len(cfg["qpos_home"]) == model.nq and len(cfg["ctrl_home"]) == model.nu
    assert cfg["tracker"]["drag"] == 0.0  # MuJoCo has no air drag on the ball, so neither does the tracker
