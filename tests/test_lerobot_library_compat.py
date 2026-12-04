"""The LeRobot library itself reads what Relay-D writes: a labelled dataset loads (with next.reward / next.done)
and ACT trains on it. Needs the lerobot environment (Train tab > Set up environment): skipped without it, so not
in CI. Takes ~1 min (a few CPU training steps)."""

import json
import subprocess

import pytest

from relay_d.acquisition import outcomes as oc
from relay_d.training import envsetup

from helpers import DATA_CONFIG, write_recording

LEROBOT_PY = envsetup.ready_python("lerobot")
pytestmark = pytest.mark.skipif(LEROBOT_PY is None, reason="no lerobot environment (Train tab > Set up environment)")

LOAD = """
import json, sys
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("local/labelled", root=sys.argv[1])
ends = [i - 1 for i in range(1, len(ds)) if int(ds[i]["episode_index"]) != int(ds[i - 1]["episode_index"])] + [len(ds) - 1]
print(json.dumps({"frames": len(ds), "episodes": ds.num_episodes, "keys": sorted(ds[0]),
                  "last": [[float(ds[i]["next.reward"]), bool(ds[i]["next.done"])] for i in ends]}))
"""


@pytest.fixture(scope="module")
def labelled_dataset(tmp_path_factory):
    pytest.importorskip("av")
    from relay_d.acquisition.qt_app.ui.postprocess.yaml_driven_converter import YAMLDrivenConverter

    tmp = tmp_path_factory.mktemp("compat")
    for name, n, label in (("a.h5", 12, ("success", None)), ("b.h5", 10, ("failure", "timeout")), ("c.h5", 9, None)):
        write_recording(tmp / name, [n], seed=n)
        if label:
            oc.set_outcome(str(tmp / name), *label)
    out = tmp / "labelled"
    conv = YAMLDrivenConverter(data_config=json.loads(json.dumps(DATA_CONFIG)))
    assert conv.convert_multiple_files("lerobot", [str(tmp / n) for n in ("a.h5", "b.h5", "c.h5")], str(out))
    return out


def test_the_lerobot_library_loads_the_reward_columns(labelled_dataset):
    res = subprocess.run([LEROBOT_PY, "-c", LOAD, str(labelled_dataset)], capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-3000:]
    got = json.loads(res.stdout.strip().splitlines()[-1])
    assert (got["frames"], got["episodes"]) == (31, 3)
    assert {"next.reward", "next.done", "action", "observation.state"} <= set(got["keys"])
    assert got["last"] == [[1.0, True], [0.0, False], [1.0, True]]  # success, timeout (truncated), unlabelled


def test_act_trains_on_a_labelled_dataset(labelled_dataset, tmp_path):
    out = tmp_path / "train"
    cmd = [LEROBOT_PY, "-m", "lerobot.scripts.lerobot_train", "--dataset.repo_id=local/labelled",
           f"--dataset.root={labelled_dataset}", "--policy.type=act", "--policy.push_to_hub=false",
           f"--output_dir={out}", "--steps=4", "--batch_size=2", "--num_workers=0", "--save_freq=4",
           "--policy.device=cpu", "--policy.chunk_size=4", "--policy.n_action_steps=2", "--wandb.enable=false"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert res.returncode == 0, (res.stdout[-2000:], res.stderr[-3000:])
    assert (out / "checkpoints" / "000004" / "pretrained_model" / "model.safetensors").is_file()
