import subprocess, sys, os, pytest
PY = sys.executable
ARMS = ["ppo_mlp","ppo_lstm","ppo_lstm_lin16","ppo_lstm_sync","ppo_ctm","ppo_ctm_nosync","ppo_ctm_gated"]

@pytest.mark.parametrize("arm", ARMS)
def test_arm_trains_two_rollouts(tmp_path, arm):
    r = subprocess.run([PY, "run_comparison.py", "--agents", arm, "--envs", "ff_tv_po", "--steps", "1200",
                        "--seed", "1", "--results-dir", str(tmp_path), "--no-ctm-analysis", "--quiet",
                        "--eval-every", "400", "--device", "cpu"],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    assert os.path.exists(tmp_path / f"{arm}_FreeFlyer_TrackVel_PO_v0_evals.pt")


def test_lstm_sync_window1_trains(tmp_path):
    r = subprocess.run([PY, "run_comparison.py", "--agents", "ppo_lstm_sync", "--envs", "ff_tv_po", "--steps", "1200",
                        "--seed", "1", "--results-dir", str(tmp_path), "--no-ctm-analysis", "--quiet",
                        "--eval-every", "400", "--device", "cpu", "--sync-window", "1"],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    assert os.path.exists(tmp_path / "ppo_lstm_sync_FreeFlyer_TrackVel_PO_v0_evals.pt")
