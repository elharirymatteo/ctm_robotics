# tests/test_trainer_hidden.py
import torch, numpy as np
from ctm_robotics.training.rollout_buffer import RolloutBuffer

def test_snapshot_three_tuple():
    buf = RolloutBuffer(n_steps=4, n_envs=2, obs_dim=3, action_dim=1, gamma=.99, gae_lambda=.95,
                        is_recurrent=True, continuous=False, device="cpu")
    hid = (torch.ones(1,2,5), torch.zeros(1,2,5), torch.full((8,2,5), 2.0))
    buf.store_hidden_snapshot(0, hid)
    snap = buf.hidden_snapshots[0]
    assert len(snap) == 3 and snap[2].shape == (8,2,5) and snap[2][0,0,0] == 2.0

def test_reset_tuple_hidden_partial():
    from ctm_robotics.training.ppo import PPOTrainer
    class P(torch.nn.Module):
        def init_hidden(self, b, d): return (torch.zeros(1,b,5), torch.zeros(1,b,5), torch.zeros(8,b,5))
    t = PPOTrainer.__new__(PPOTrainer); t.policy = P(); t.device = torch.device("cpu")
    hid = tuple(torch.full(s, 7.0) for s in [(1,4,5),(1,4,5),(8,4,5)])
    out = t._reset_hidden_for_dones(hid, np.array([False,False,True,False]), 4)
    for x in out:
        assert torch.all(x[:,2] == 0) and torch.all(x[:,[0,1,3]] == 7.0)

def test_save_writes_eval_checkpoints(tmp_path):
    from ctm_robotics.training.ppo import PPOTrainer
    pol = torch.nn.Linear(2, 2)
    t = PPOTrainer.__new__(PPOTrainer); t.policy = pol
    t.optimizer = torch.optim.Adam(pol.parameters()); t._best_policy_state = None
    t.eval_steps, t.eval_returns, t.total_steps = [10], [1.5], 10
    t.eval_checkpoints = [{"step": 10, "ret": 1.5, "policy_state": pol.state_dict()}]
    t.save(str(tmp_path / "run.pt"))
    ev = torch.load(tmp_path / "run_evals.pt", weights_only=False)["eval_checkpoints"]
    assert len(ev) == 1 and ev[0]["step"] == 10 and set(ev[0]["policy_state"]) == {"weight", "bias"}
