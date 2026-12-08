from pathlib import Path
import sys, json, time
from io import BytesIO
from zipfile import ZipFile
from hashlib import sha256
import numpy as np
from PIL import Image
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.configs.types import PolicyFeature, FeatureType
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

steps, run_id = int(sys.argv[1]), sys.argv[2]
if steps < 100 or steps > 1000:
    raise ValueError("Choose 100 to 1000 updates")

torch.manual_seed(42)
torch.cuda.reset_peak_memory_stats()
camera, state = "observation.images.k210", "observation.state"
base, backbone = Path("model_paths.txt").read_text().splitlines()
dataset = LeRobotDataset("medicine/acyclovir-train", root="official_data/train",
                         download_videos=False,video_backend="pyav")
test = LeRobotDataset("medicine/acyclovir-test", root="official_data/test",
                      download_videos=False, video_backend="pyav")
assert len(dataset) == 85 and len(test) == 5
# Read the extra archive without extracting paths or writing image files.
extra = []
with ZipFile("acyclovir_extra_corrections.zip") as archive:
    rows = [json.loads(line) for line in archive.read("extra.jsonl").splitlines()]
    assert len(rows) == 34
    for row in rows:
        data = archive.read(row["image"])
        assert sha256(data).hexdigest() == Path(row["image"]).stem
        with Image.open(BytesIO(data)) as image:
            assert image.size == (640,480) and image.mode == "RGB"
            pixels = torch.from_numpy(np.array(image)).permute(2,0,1).float().div_(255)
        state_value = torch.tensor(row["state"], dtype=torch.float32)
        action = torch.tensor(row["action_cm"], dtype=torch.float32)
        assert state_value.shape == (6,) and action.shape == (3,)
        assert torch.isfinite(state_value).all() and torch.isfinite(action).all()
        extra.append({camera:pixels,state:state_value,"action":action,"task":row["instruction"]})

config = PreTrainedConfig.from_pretrained(base, local_files_only=True)
if not isinstance(config, SmolVLAConfig):
    raise TypeError(f"Expected SmolVLAConfig, got {type(config).__name__}")
original_backbone_id = config.vlm_model_name
config.vlm_model_name = backbone
config.device = "cpu"
config.chunk_size = config.n_action_steps = 1
config.input_features = {camera: PolicyFeature(FeatureType.VISUAL,(3,480,640)),
                         state: PolicyFeature(FeatureType.STATE,(6,))}
config.output_features = {"action": PolicyFeature(FeatureType.ACTION,(3,))}
config.push_to_hub = False
policy = SmolVLAPolicy.from_pretrained(base, config=config, local_files_only=True)
policy = policy.float().to("cuda").train()
config.device = "cuda"
# Use the repository ID in the saved config and processor for portability.
config.vlm_model_name = original_backbone_id
# Keep v1's normalization so changes in prediction can be compared on the same scale.
pre, post = make_smolvla_pre_post_processors(config, dataset.meta.stats)
print(f"Training examples: {len(dataset)} original + {len(extra)} paired historical steps", flush=True)
params = [p for p in policy.parameters() if p.requires_grad]
print("可训练参数", sum(p.numel() for p in params), flush=True)
optimizer = torch.optim.AdamW(params,lr=1e-4)
baseline = np.median(np.stack([dataset[i]["action"].numpy() for i in range(len(dataset))]),axis=0)
out = Path(run_id)
out.mkdir()
evaluations = []
losses = []

def evaluate(step):
    predictions, labels = [], []
    policy.eval()
    with torch.inference_mode(), torch.random.fork_rng(devices=[0]):
        torch.manual_seed(4242)
        for index in range(len(test)):
            item = test[index]
            policy.reset()
            prediction = post(policy.select_action(pre({camera:item[camera][None],
                                     state:item[state][None],"task":[item["task"]]})))
            predictions.append(prediction.reshape(-1).cpu().numpy())
            labels.append(item["action"].numpy())
    guess, actual = np.stack(predictions), np.stack(labels)
    if guess.shape != actual.shape or not np.isfinite(guess).all():
        raise ValueError("Invalid offline actions")
    record = {
        "step":step, "samples":len(test),
        "policy_mean_error_mm":float(np.linalg.norm((guess-actual)*10,axis=1).mean()),
        "median_baseline_mean_error_mm":float(np.linalg.norm((baseline-actual)*10,axis=1).mean()),
        "mean_signed_xyz_error_mm":((guess-actual)*10).mean(axis=0).tolist(),
        "mean_absolute_xyz_error_mm":(np.abs(guess-actual)*10).mean(axis=0).tolist(),
        "z_sign_agreements":int((np.sign(guess[:,2])==np.sign(actual[:,2])).sum()),
        "predicted_xyz_mm":(guess*10).tolist(), "reference_xyz_mm":(actual*10).tolist(),
    }
    evaluations.append(record)
    (out/"progress_evaluations.json").write_text(json.dumps(evaluations,indent=2))
    print(json.dumps(record),flush=True)
    policy.train()
    return record

evaluate(0)
schedule = ({100,300,steps} & set(range(1,steps+1)))
rng = torch.Generator().manual_seed(42)
order = []
clock = time.monotonic()
for step in range(1,steps+1):
    if time.monotonic()-clock > 1800:
        raise TimeoutError("Training exceeded the 30-minute limit. Review the saved progress metrics.")
    if not order:
        order = torch.randperm(len(dataset)+len(extra),generator=rng).tolist()
    idx = order.pop()
    item = dataset[idx] if idx < len(dataset) else extra[idx-len(dataset)]
    batch = pre({camera:item[camera][None], state:item[state][None],
                 "action":item["action"][None,None], "task":[item["task"]]})
    assert batch["action"].shape == (1,1,3)
    optimizer.zero_grad(set_to_none=True)
    loss,_ = policy(batch)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params,10.0,error_if_nonfinite=True)
    optimizer.step()
    losses.append(float(loss.detach()))
    if step == 1 or step % 25 == 0 or step == steps:
        print(f"step={step}/{steps} mean_recent_loss={np.mean(losses[-25:]):.6f} "
              f"peak_cuda_MiB={torch.cuda.max_memory_allocated()/2**20:.0f}",flush=True)
    if step in schedule:
        final_score = evaluate(step)

config.load_vlm_weights = False
policy.save_pretrained(out)
pre.save_pretrained(out, config_filename="policy_preprocessor.json")
post.save_pretrained(out, config_filename="policy_postprocessor.json")
(out/"offline_summary.json").write_text(json.dumps(final_score,indent=2))
(out/"training_summary.json").write_text(json.dumps({
    "steps":steps, "original_examples":len(dataset), "extra_examples":len(extra),
    "losses":losses, "base_revision":Path(base).name, "backbone_revision":Path(backbone).name,
    "peak_cuda_allocated_MiB":torch.cuda.max_memory_allocated()/2**20},indent=2))
print("Saved final checkpoint",out,flush=True)
