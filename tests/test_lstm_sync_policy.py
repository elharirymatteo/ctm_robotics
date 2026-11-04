# tests/test_lstm_sync_policy.py
import torch, pytest
from ctm_robotics.models.lstm_sync_policy import LSTMSyncActorCritic

@pytest.mark.parametrize("readout,window", [("sync",8),("sync",1),("lin16",8)])
def test_window_one_shape(readout, window):
    p = LSTMSyncActorCritic(obs_dim=5, action_dim=7, hidden_size=32, readout=readout, window=window)
    hid = p.init_hidden(3, torch.device("cpu"))
    assert len(hid) == 3 and hid[2].shape[0] == (1 if readout=="lin16" else window)
    logits, values, hid = p(torch.randn(3,5), hid)
    assert logits.shape == (3,7) and values.shape == (3,) and p.get_representation().shape == (3,16)

def test_hist_slides():
    p = LSTMSyncActorCritic(5, 7, hidden_size=8, window=4)
    hid = p.init_hidden(1, torch.device("cpu"))
    for _ in range(6): _, _, hid = p(torch.randn(1,5), hid)
    h, c, hist = hid
    assert torch.allclose(hist[-1,0], h[-1,0])          # newest h at the end
    assert not torch.allclose(hist[0], hist[-1])

def test_evaluate_actions_matches_forward():
    p = LSTMSyncActorCritic(5, 7, hidden_size=8, window=4); p.eval()
    obs = torch.randn(2, 10, 5); acts = torch.randint(0, 7, (2, 10))
    h0 = p.init_hidden(2, torch.device("cpu"))
    lp, ent, val = p.evaluate_actions(obs, acts, h0)
    assert lp.shape == (20,) and val.shape == (20,)
    hid = h0; step_lp = []
    for t in range(10):
        logits, v, hid = p(obs[:, t], hid)
        step_lp.append(torch.distributions.Categorical(logits=logits).log_prob(acts[:, t]))
    assert torch.allclose(torch.stack(step_lp, 1).reshape(-1), lp, atol=1e-5)
