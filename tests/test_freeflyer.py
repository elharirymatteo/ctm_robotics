# tests/test_freeflyer.py
import numpy as np, gymnasium as gym, pytest
import ctm_robotics.envs.freeflyer as ff

@pytest.mark.parametrize("env_id,dim", [("FreeFlyer-GoToPose-v0",15),("FreeFlyer-GoToPose-PO-v0",15),
                                        ("FreeFlyer-TrackVel-v0",17),("FreeFlyer-TrackVel-PO-v0",17)])
def test_shapes(env_id, dim):
    env = gym.make(env_id); obs, _ = env.reset(seed=0)
    assert obs.shape == (dim,) and env.action_space.n == 7
    obs2, r, term, trunc, info = env.step(1)
    assert obs2.shape == (dim,) and np.isfinite(r) and info["hidden"].shape == (3,)

def test_po_hides_velocity_but_full_obs_keeps_it():
    env = gym.make("FreeFlyer-TrackVel-PO-v0").unwrapped; env.reset(seed=0)
    for _ in range(5): obs, *_ = env.step(1)
    assert np.all(obs[14:17] == 0.0)
    assert abs(env.last_full_obs[14]) > 1e-4   # +x thrust produced vx_b

def test_thrust_changes_velocity_by_F_dt_over_m():
    env = gym.make("FreeFlyer-GoToPose-v0", disturbance_std=0.0).unwrapped; env.reset(seed=0)
    env.step(1)
    assert np.isclose(env.last_full_obs[5], 1.0*0.1/5.0, atol=1e-6)

def test_boundary_terminates():
    env = gym.make("FreeFlyer-GoToPose-v0", disturbance_std=0.0).unwrapped; env.reset(seed=0)
    env.state[0] = 6.5   # x beyond boundary
    obs, r, term, trunc, info = env.step(0)
    assert term and r == pytest.approx(-10.0) and np.all(np.isfinite(env.last_full_obs))

def test_trackvel_segment_resample_and_meta():
    env = gym.make("FreeFlyer-TrackVel-v0").unwrapped; obs0, _ = env.reset(seed=0)
    for _ in range(200): obs, *_ = env.step(0)
    assert not np.allclose(obs[:3], obs0[:3])          # target changed at step 200
    m = ff.META["FreeFlyer-TrackVel-PO-v0"]
    assert m["hidden_idx"] == [14,15,16] and m["hidden_names"] == ["vx_b","vy_b","omega"]
    assert m["brake_actions"] == {"vx_b": (1,2), "vy_b": (3,4), "omega": (5,6)}
