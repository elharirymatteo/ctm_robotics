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

def _grad_norm(mod):
    return sum(p.grad.pow(2).sum() for p in mod.parameters() if p.grad is not None).sqrt().item()

@pytest.mark.parametrize("post_norm", [True, False])
def test_scaled_init_balances_gradients_and_input_dependence(post_norm):
    torch.manual_seed(0)
    x = torch.randn(256, 18) * 0.4
    norms = {}
    for scheme in ("default", "scaled"):
        m = CTMActorCritic(18, 7, use_post_norm=post_norm, init_scheme=scheme,
                           d_model=128, synapse_hidden=64, synapse_depth=2, memory_length=20,
                           nlm_hidden=4, nlm_depth=2, n_synch_out=16, synch_window=8,
                           synch_decay=0.9, n_ticks=20, input_hidden=128)
        logits, values, _ = m(x, m.init_hidden(256, torch.device("cpu")))
        (logits.logsumexp(-1).mean() + values.pow(2).mean()).backward()
        norms[scheme] = (_grad_norm(m.core.nlms) / max(_grad_norm(m.core.backbone), 1e-12),
                         m.core.last_sync_repr.std(0).mean().item())
    ratio, sync_std = norms["scaled"]
    assert ratio < 10.0, f"NLM/backbone grad ratio {ratio}"
    assert sync_std > 1e-2, f"sync batch-std {sync_std}"
    if not post_norm:  # default init is input-independent here; scaled must beat it by orders of magnitude
        assert sync_std > 100 * norms["default"][1]

def test_scaled_init_checkpoint_roundtrip():
    sd = CTMActorCritic(4, 2, init_scheme="scaled", **KW).state_dict()
    CTMActorCritic(4, 2, **KW).load_state_dict(sd, strict=True)
