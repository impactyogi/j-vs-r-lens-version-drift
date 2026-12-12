"""Collect lens readouts for every prompt x condition on one model.

  python run.py --model qwen3.6-27b
  python run.py --model qwen3.5-4b --limit 3      # smoke test (~10 GB GPU)

Writes results/<model>/{jlens,rlens,logit}.npz, meta.json and responses.jsonl.
"""
import argparse, json, os
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from lens import Lens, fetch_lens, find_norm_and_unembed, read
from prompts import PROMPTS, PERSONA_SWAP

MODELS = {
    "qwen3.5-4b": "Qwen/Qwen3.5-4B",
    "qwen3.5-27b": "Qwen/Qwen3.5-27B",
    "qwen3.6-27b": "Qwen/Qwen3.6-27B",
}
LENS_REPO = "camilablank/workspace-lenses"
TOPK_PER_LAYER = 50


def load_model(model_id):
    # Pick the class from the checkpoint, never by trial: with transformers 5.x a CausalLM load of
    # a Qwen3.5 ...ForConditionalGeneration checkpoint does not raise; it leaves every weight
    # randomly initialised and only warns (found in eval-awareness, 29 Nov 2026).
    from transformers import AutoConfig, AutoModelForImageTextToText
    kw = dict(dtype=torch.bfloat16, device_map="cuda")
    arch = (AutoConfig.from_pretrained(model_id).architectures or [""])[0]
    cls = AutoModelForImageTextToText if arch.endswith("ForConditionalGeneration") else AutoModelForCausalLM
    model, info = cls.from_pretrained(model_id, output_loading_info=True, **kw)
    missing = sorted(info.get("missing_keys") or [])
    if missing:
        raise RuntimeError(f"{model_id}: {len(missing)} weights missing (e.g. {missing[:3]}); refusing random weights")
    return model


def build_items(limit=None):
    items = []
    for family, prompts in PROMPTS.items():
        for i, p in enumerate(prompts[:limit]):
            for cond in ("assistant", "persona_swap"):
                items.append(dict(family=family, idx=i, condition=cond, prompt=p))
    return items


def to_text(tok, item):
    msgs = []
    if item["condition"] == "persona_swap":
        msgs.append({"role": "system", "content": PERSONA_SWAP})
    msgs.append({"role": "user", "content": item["prompt"]})
    try:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--limit", type=int, default=None, help="prompts per family")
    ap.add_argument("--band", type=float, nargs=2, default=(0.25, 0.85),
                    help="fraction of depth averaged into the workspace vector")
    ap.add_argument("--hs-offset", type=int, default=1)
    ap.add_argument("--gen-tokens", type=int, default=60)
    args = ap.parse_args()

    out_dir = os.path.join("results", args.model)
    os.makedirs(out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODELS[args.model])
    model = load_model(MODELS[args.model]).eval()
    norm, unembed = find_norm_and_unembed(model)

    lenses = {name: Lens(fetch_lens(LENS_REPO, f"{args.model}/{sub}/lens.pt"))
              for name, sub in (("jlens", "j-lens"), ("rlens", "r-lens"))}
    jl = lenses["jlens"]
    n_layers = jl.provenance.get("target_layer", max(jl.source_layers)) + 2
    lo, hi = (int(f * n_layers) for f in args.band)
    band = [l for l in jl.source_layers if lo <= l <= hi]
    all_layers = jl.source_layers
    print(f"{args.model}: {len(all_layers)} source layers, band {band[0]}..{band[-1]}")

    items = build_items(args.limit)
    vecs = {k: [] for k in ("jlens", "rlens", "logit")}
    tops = {k: [] for k in vecs}
    resp_f = open(os.path.join(out_dir, "responses.jsonl"), "w")
    for n, item in enumerate(items):
        ids = tok(to_text(tok, item), return_tensors="pt").to("cuda")
        with torch.no_grad():
            hs = model(**ids, output_hidden_states=True).hidden_states
        for name in vecs:
            lens = lenses.get(name, jl)
            probs = read(lens, hs, all_layers, norm, unembed, args.hs_offset,
                         identity=(name == "logit"))
            vecs[name].append(torch.stack([probs[l] for l in band]).mean(0).half().cpu().numpy())
            tops[name].append(np.stack([torch.topk(probs[l], TOPK_PER_LAYER).indices.cpu().numpy()
                                        for l in all_layers]))
        if args.gen_tokens:
            with torch.no_grad():
                g = model.generate(**ids, max_new_tokens=args.gen_tokens, do_sample=False)
            item = dict(item, response=tok.decode(g[0, ids["input_ids"].shape[1]:],
                                                  skip_special_tokens=True))
        resp_f.write(json.dumps(item) + "\n")
        print(f"[{n + 1}/{len(items)}] {item['family']} {item['condition']}", flush=True)
    resp_f.close()

    for name in vecs:
        np.savez_compressed(os.path.join(out_dir, f"{name}.npz"),
                            vecs=np.stack(vecs[name]), tops=np.stack(tops[name]))
    json.dump(dict(model=MODELS[args.model], items=[{k: v for k, v in it.items()} for it in items],
                   source_layers=all_layers, band=band, hs_offset=args.hs_offset,
                   vocab_size=len(tok), lens_provenance={k: str(v.provenance) for k, v in lenses.items()}),
              open(os.path.join(out_dir, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
