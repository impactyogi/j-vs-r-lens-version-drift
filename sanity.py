"""Check the layer convention before trusting anything.

Known J-lens behaviour: on a factual prompt, middle layers already put the
answer near the top. Whichever hs_offset gives the better mid-layer rank for
" Paris" is the right one. Also checks J at the target layer is the identity.

  python sanity.py --model qwen3.5-4b
"""
import argparse
import torch
from transformers import AutoTokenizer
from lens import Lens, fetch_lens, find_norm_and_unembed, read
from run import MODELS, LENS_REPO, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=MODELS)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(MODELS[args.model])
model = load_model(MODELS[args.model]).eval()
norm, unembed = find_norm_and_unembed(model)
lens = Lens(fetch_lens(LENS_REPO, f"{args.model}/j-lens/lens.pt"))
t = lens.provenance.get("target_layer")
eye = torch.eye(lens.J.shape[-1], device=lens.J.device, dtype=lens.J.dtype)
print("target layer", t, "J==I:", torch.allclose(lens.J[lens.row[t]], eye) if t in lens.row else "n/a")

ids = tok("Fact: the Eiffel Tower is in the city of", return_tensors="pt").to("cuda")
target = tok(" Paris", add_special_tokens=False)["input_ids"][0]
with torch.no_grad():
    hs = model(**ids, output_hidden_states=True).hidden_states
mid = [l for l in lens.source_layers if 0.4 * t <= l <= 0.8 * t]
for off in (0, 1):
    for name, ident in (("jlens", False), ("logit", True)):
        p = read(lens, hs, mid, norm, unembed, hs_offset=off, identity=ident)
        ranks = [int((p[l] > p[l][target]).sum()) for l in mid]
        print(f"offset={off} {name:5s} median rank of ' Paris' over layers {mid[0]}-{mid[-1]}: "
              f"{sorted(ranks)[len(ranks) // 2]}")
