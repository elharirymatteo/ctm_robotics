# tests/test_ctm_variants.py
import torch, pytest
from ctm_robotics.models.ctm_core import CTMCore
from ctm_robotics.models.ctm import CTMActorCritic
KW = dict(d_model=32, synapse_hidden=32, synapse_depth=2, memory_length=10, nlm_hidden=4,
          nlm_depth=2, n_synch_out=16, synch_window=8, synch_decay=0.9, n_ticks=5, input_hidden=32)

def test_linear_readout_shape_and_bypasses_sync():
    core = CTMCore(obs_dim=4, readout="linear", **KW)
    hid = core.init_hidden(2, torch.device("cpu"))
    rep, _ = core(torch.randn(2,4), hid)
    assert rep.shape == (2,16)
    assert core.sync_head.proj.weight.grad is None
    rep.sum().backward()
    assert core.sync_head.proj.weight.grad is None and core.lin_readout.weight.grad is not None

def test_gated_changes_carry():
    torch.manual_seed(0)
    a = CTMCore(obs_dim=4, gated=False, **KW); b = CTMCore(obs_dim=4, gated=True, **KW)
    b.load_state_dict(a.state_dict(), strict=False)
    with torch.no_grad(): b.gate.bias.fill_(-10.0)      # gate ≈ closed → carry ≈ prev
    hid_a = a.init_hidden(1, torch.device("cpu")); hid_b = b.init_hidden(1, torch.device("cpu"))
    x = torch.randn(1,4)
    _, (_, pl_a) = a(x, hid_a); _, (_, pl_b) = b(x, hid_b)
    assert not torch.allclose(pl_a[-1], pl_b[-1])
    assert torch.allclose(pl_b[-1], hid_b[1][-1], atol=1e-2)

def test_gated_statedict_keys():
    sd = CTMActorCritic(4, 2, gated=False, **KW).state_dict()
    with pytest.raises(RuntimeError):
        CTMActorCritic(4, 2, gated=True, **KW).load_state_dict(sd, strict=True)

def test_post_norm_passthrough():
    m = CTMActorCritic(4, 2, use_post_norm=False, **KW)
    assert isinstance(m.post_norm, torch.nn.Identity)

@pytest.mark.parametrize("kw", [dict(gated=True), dict(readout="linear")])
def test_variant_checkpoint_roundtrip(kw):
    sd = CTMActorCritic(4, 2, **kw, **KW).state_dict()
    CTMActorCritic(4, 2, **kw, **KW).load_state_dict(sd, strict=True)
