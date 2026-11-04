import numpy as np, pytest
from ctm_robotics.analysis.decodability import project_pca, project_random, mlp_probe_r2_cv, linear_decodability
from ctm_robotics.analysis.controls import select_matched, gate1

def test_pca_too_few_samples():
    with pytest.raises(ValueError): project_pca(np.random.randn(10, 64), k=16)

def test_projections_shape():
    z = np.random.randn(500, 64)
    assert project_pca(z).shape == (500,16) and project_random(z, seed=1).shape == (500,16)

def test_mlp_probe_recovers_nonlinear_target():
    rng = np.random.default_rng(0); z = rng.normal(size=(2000, 4)); y = np.sin(z[:,0]) * z[:,1]
    lin = linear_decodability(z, {"y": y})["y"]["r2_cv"]; mlp = mlp_probe_r2_cv(z, {"y": y})["y"]["r2_cv"]
    assert mlp > lin + 0.3

def test_select_matched():
    a = [{"step":1,"ret":10.},{"step":2,"ret":50.},{"step":3,"ret":80.}]
    b = [{"step":1,"ret":20.},{"step":2,"ret":45.},{"step":3,"ret":52.}]
    assert select_matched(a, b) == (1, 2)      # target = min(80,52)=52 → a:50 (idx1), b:52 (idx2)

def test_gate1_floor_blocks_tiny_denominator():
    d_arm = {"vx_b":.05,"vy_b":.05,"omega":.05}; d_ctrl = {"vx_b":.01,"vy_b":.01,"omega":.01}
    assert gate1(d_arm, d_ctrl, ret_arm=100, ret_lstm=100)["pass"] is False
    d_arm = {k: .3 for k in d_arm}
    assert gate1(d_arm, d_ctrl, ret_arm=91, ret_lstm=100)["pass"] is True
    assert gate1(d_arm, d_ctrl, ret_arm=89, ret_lstm=100)["pass"] is False

def test_gate1_ratio_binding():
    d_arm = {"vx_b":.3,"vy_b":.3,"omega":.3}
    out = gate1(d_arm, {k: .2 for k in d_arm}, ret_arm=100, ret_lstm=100)   # floor ok, 1.5x < 2x
    assert out["pass"] is False and out["decod_ok"] is False
    out = gate1(d_arm, {k: .15 for k in d_arm}, ret_arm=100, ret_lstm=100)  # exactly 2x
    assert out["decod_ok"] is True
