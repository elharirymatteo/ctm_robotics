import numpy as np, torch
from ctm_robotics.analysis.intervention import ridge_direction, action_shift

def test_ridge_direction_unit_and_aligned():
    rng = np.random.default_rng(0); z = rng.normal(size=(1000, 8)); y = 3*z[:,2] + 0.1*rng.normal(size=1000)
    w = ridge_direction(z, y)
    assert np.isclose(np.linalg.norm(w), 1.0) and abs(w[2]) > 0.95

def test_action_shift_sign_consistency_on_known_head():
    # head: logit[dec] = +z·w, logit[inc] = -z·w  → pushing along w must favour dec
    w = np.zeros(4); w[0] = 1.0
    head = torch.nn.Linear(4, 7, bias=False)
    with torch.no_grad(): head.weight.zero_(); head.weight[2,0] = 1.0; head.weight[1,0] = -1.0
    z = np.random.default_rng(0).normal(size=(50, 4))
    out = action_shift(head, z, w, deltas=[1.0, -1.0], brake_pair=(1, 2))
    assert out["sign_consistency"] == [1.0, 1.0] and out["mean_shift"][0] > 0 > out["mean_shift"][1]
