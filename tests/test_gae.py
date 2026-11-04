import numpy as np

from ctm_robotics.training.rollout_buffer import RolloutBuffer


def test_gae_masks_bootstrap_with_dones_t():
    buf = RolloutBuffer(n_steps=4, n_envs=1, obs_dim=1, action_dim=1,
                        gamma=1.0, gae_lambda=1.0, is_recurrent=False,
                        continuous=False, device="cpu")
    dones = [False, True, False, False]
    for d in dones:
        buf.add(obs=np.zeros((1, 1), dtype=np.float32),
                action=np.zeros(1, dtype=np.int64),
                reward=np.ones(1, dtype=np.float32),
                done=np.array([d]),
                value=np.zeros(1, dtype=np.float32),
                log_prob=np.zeros(1, dtype=np.float32))
    buf.compute_returns_and_advantages(last_values=np.array([0.0]),
                                       last_dones=np.array([False]))
    np.testing.assert_allclose(buf.returns[:, 0], [2, 1, 2, 1])
