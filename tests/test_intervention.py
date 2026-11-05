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

def test_ridge_direction_controls_for_visible():
    rng = np.random.default_rng(0); z = rng.normal(size=(1000, 4)); vis = rng.normal(size=(1000, 2))
    z[:, 1] += vis[:, 0]   # z1 correlates with the visible confound
    y = z[:, 0] + vis[:, 0]
    w = ridge_direction(z, y, visible=vis)
    assert w.shape == (4,) and np.isclose(np.linalg.norm(w), 1.0) and abs(w[0]) > 0.95

def test_ridge_direction_zero_fit_returns_zeros_and_run_skips():
    from ctm_robotics.analysis.intervention import run_intervention
    z = np.zeros((100, 4)); y = np.random.default_rng(0).normal(size=100)
    w = ridge_direction(z, y)
    assert np.all(w == 0) and not np.any(np.isnan(w))
    policy = torch.nn.Module(); policy.actor_head = torch.nn.Linear(4, 7)
    out = run_intervention(policy, z, {"v": y}, {"v": (1, 2)})
    assert out["v"] == {"skipped": "degenerate direction"}


def test_action_shift_with_head_extra():
    torch.manual_seed(0)
    head = torch.nn.Linear(4 + 3, 7)
    rng = np.random.default_rng(0)
    z, ex = rng.normal(size=(20, 4)), rng.normal(size=(20, 3))
    w = np.array([1.0, 0, 0, 0])
    out = action_shift(head, z, w, deltas=[0.5], brake_pair=(1, 2), head_extra=ex)
    W = head.weight.detach().numpy()
    expected = 0.5 * (W[2, 0] - W[1, 0])
    assert np.isclose(out["mean_shift"][0], expected, atol=1e-5)
    head2 = torch.nn.Linear(4, 7)
    assert "mean_shift" in action_shift(head2, z, w, deltas=[0.5], brake_pair=(1, 2))
