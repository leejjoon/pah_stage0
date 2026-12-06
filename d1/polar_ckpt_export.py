# Export one epoch checkpoint of a PolarMACE fine-tune (d1/mace_torch_polar.sh ... --save_all_checkpoints) as a model
# file, for scoring a chosen epoch rather than the best-validation one (the pilot's validation set is dataset_v7's, which
# says nothing about the new frames). The architecture comes from a model file of the same config (the POLAR_INIT one);
# the checkpoint's `model` state (EMA weights when ema is on) is loaded into it, strict.
#   python polar_ckpt_export.py <template.model> <checkpoint.pt> <out.model>       (container B)
import sys
import torch

tmpl, ckpt, out = sys.argv[1:4]
m = torch.load(tmpl, map_location="cpu", weights_only=False)
st = torch.load(ckpt, map_location="cpu", weights_only=False)
m.load_state_dict(st["model"], strict=True)
torch.save(m, out)
print(f"{out}: {ckpt} (epoch checkpoint) in the architecture of {tmpl}")
