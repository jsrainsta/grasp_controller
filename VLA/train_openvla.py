"""Register the project dataset and launch the official OpenVLA fine-tuner."""
import runpy
import sys

from prismatic.vla.datasets.rlds.oxe.configs import (
    ActionEncoding,
    OXE_DATASET_CONFIGS,
    StateEncoding,
)
from prismatic.vla.datasets.rlds.oxe.transforms import OXE_STANDARDIZATION_TRANSFORMS


def remove_last_observation(trajectory):
    """The final photo has no following action and is excluded from training."""
    import tensorflow as tf

    length = tf.shape(trajectory["action"])[0]
    for key in ("action", "language_instruction"):
        trajectory[key] = trajectory[key][:length - 1]
    trajectory["observation"]["image"] = trajectory["observation"]["image"][:length - 1]
    return trajectory


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: train_openvla.py PATH_TO_FINETUNE [OpenVLA options]")
    name = "medicine_near_demo"
    OXE_DATASET_CONFIGS[name] = {
        "image_obs_keys": {"primary": "image"},
        "depth_obs_keys": {},
        "state_obs_keys": None,
        "state_encoding": StateEncoding.NONE,
        "action_encoding": ActionEncoding.EEF_POS,
    }
    OXE_STANDARDIZATION_TRANSFORMS[name] = remove_last_observation
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
