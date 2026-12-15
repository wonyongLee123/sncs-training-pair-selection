"""TEST-18: synthetic success and failure conditions."""
from memprobe.manifest import read_json
from memprobe.toy import run_toy


def test_toy_directions(tmp_path):
    run_toy(tmp_path, noises=(0.0, 0.3), c_regs=(1.0,), n_train_pairs=(256,), reps=3, log=lambda *a: None)
    v = read_json(tmp_path / "toy_verdict.json")
    assert v["expected_direction"]
    assert v["noiseless_A_max_abs_w_axis1"] < 1e-6
