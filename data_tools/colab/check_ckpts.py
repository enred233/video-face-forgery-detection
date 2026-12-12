import glob
import torch

for f in sorted(glob.glob("/content/work/exp_outputs/ckpts/*.pt")):
    meta = torch.load(f, map_location="cpu", weights_only=True).get("meta")
    print(f, "->", meta)
