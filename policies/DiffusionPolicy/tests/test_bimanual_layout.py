"""Bimanual action width: 8 or 11 per arm, offline metrics stay per arm, and
ood_check reads single-arm and bimanual evaluate.py dumps.

Run from policies/DiffusionPolicy:
    python -m pytest tests/test_bimanual_layout.py
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

analyze = pytest.importorskip("analyze_dataset")
offline = pytest.importorskip("offline_eval")
ood = pytest.importorskip("ood_check")
cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")


def test_action_layout():
    assert analyze.action_layout(8) == (8, False)
    assert analyze.action_layout(11) == (11, True)
    assert analyze.action_layout(16) == (8, False)
    assert analyze.action_layout(22) == (11, True)
    assert analyze.action_layout(7) is None
    # 88 divides both; the raw width wins, matching the rest of the pipeline.
    assert analyze.action_layout(88) == (8, False)


def test_episode_metrics_does_not_drop_the_second_arm():
    n = 80  # longer than gripper_lag's search window
    pred = np.zeros((n, 22))
    gt = np.zeros((n, 22))
    gt[:, 11] = 0.01
    wave = np.linspace(0, 1, n)
    pred[:, 9] = gt[:, 9] = wave
    pred[:, 20] = gt[:, 20] = wave
    m = offline.episode_metrics(pred, gt)
    # arm 0 matches; arm 1's position error is mean((0.01, 0, 0)^2) = 1e-4 / 3.
    assert m["mse_pos"] == pytest.approx((0.01 ** 2) / 3 / 2)
    with pytest.raises(ValueError):
        offline.episode_metrics(np.zeros((2, 16)), np.zeros((2, 16)))


@pytest.mark.parametrize("arms,separate", [
    ([None], False), (["left", "right"], False), (["left", "right"], True)])
def test_ood_check_reads_an_evaluate_dump(tmp_path, arms, separate):
    """evaluate.py --dump_obs, single arm or bimanual, through ood_check's reader and encoder."""
    cams = [f"observation.images.{a}_cam0" if a else "observation.images.cam0" for a in arms]
    values = [10, 200][:len(arms)]
    for step in range(2):
        for a, v in zip(arms, values):
            cv2.imwrite(str(tmp_path / f"obs_{step:05d}{'_' + a if a else ''}.png"),
                        np.full((4, 6, 3), v, np.uint8))
        with open(tmp_path / "state.jsonl", "a") as f:
            f.write(json.dumps({"step": step, "t": 0.1 * step, "state": [0.5] * 2 * len(arms),
                                "arms": [{"arm": a, "cmd": None} for a in arms]}) + "\n")

    frames, states = ood.image_dir_frames(tmp_path, cams)
    assert len(frames) == 2 and states.shape == (2, 2 * len(arms))

    def mean_rgb():
        return torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())

    encoder = torch.nn.ModuleList([mean_rgb() for _ in cams]) if separate else mean_rgb()
    policy = SimpleNamespace(
        diffusion=SimpleNamespace(rgb_encoder=encoder),
        config=SimpleNamespace(image_features=dict.fromkeys(cams),
                               robot_state_feature=SimpleNamespace(shape=(2 * len(arms),))))
    feats = ood.FeatureExtractor(policy, lambda b: b, "cpu")(frames)
    assert np.allclose(feats, np.repeat(values, 3) / 255.0)
