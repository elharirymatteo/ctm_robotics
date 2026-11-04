import numpy as np
import ctm_robotics.envs  # noqa: F401  (registers PO envs)
from ctm_robotics.envs.cartpole_po import make_vec_env


def test_same_step_autoreset_returns_reset_obs():
    env = make_vec_env("CartPole-PO-v1", n_envs=2, seed=0)
    env.reset(seed=0)
    for _ in range(500):
        obs, _, term, trunc, _ = env.step(np.zeros(2, dtype=np.int64))
        done = term | trunc
        if done.any():
            break
    assert done.any()
    # SAME_STEP: the obs returned on the done step is already the next episode's reset obs
    assert np.all(np.abs(obs[done]) < 0.1)
    env.close()
