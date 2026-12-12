"""Turn results/<model>/*.npz into results/summary.md and two figures.

  python analyse.py --old qwen3.5-27b --new qwen3.6-27b
"""
import argparse, json, os, random
import numpy as np
from metrics import cosine, topk_jaccard, mean_pairwise_cosine, mass_on, bootstrap_ci, paired_bootstrap_diff
from prompts import EMOTION_WORDS

LENSES = ("jlens", "rlens", "logit")


def load(model):
    d = os.path.join("results", model)
    meta = json.load(open(os.path.join(d, "meta.json")))
    data = {k: np.load(os.path.join(d, f"{k}.npz")) for k in LENSES}
    return meta, {k: (v["vecs"].astype(np.float32), v["tops"]) for k, v in data.items()}


def index(meta):
    return {(it["family"], it["idx"], it["condition"]): n for n, it in enumerate(meta["items"])}


def emotion_ids(model_id):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    ids = set()
    for w in EMOTION_WORDS:
        for form in (w, " " + w, w.capitalize(), " " + w.capitalize()):
            t = tok(form, add_special_tokens=False)["input_ids"]
            if len(t) == 1:
                ids.add(t[0])
    return sorted(ids), tok


def fmt(m, lo, hi, spec=".3f"):
    return f"{m:{spec}} [{lo:{spec}}, {hi:{spec}}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="qwen3.5-27b")
    ap.add_argument("--new", default="qwen3.6-27b")
    args = ap.parse_args()
    (mo, ro), (mn, rn) = load(args.old), load(args.new)
    if mo["vocab_size"] != mn["vocab_size"]:
        raise SystemExit("vocabularies differ; cross-version comparison needs a token-string mapping")
    io, inn = index(mo), index(mn)
    keys = sorted({(f, i) for f, i, _ in io})
    persona_fams = ("self", "retire")
    L = []

    L.append(f"# Results: {args.old} → {args.new}\n")
    L.append("Workspace vector = lens readout at the response position, averaged over the middle-layer band. "
             "Gaps are 1 − cosine. 95% bootstrap CIs over prompts.\n")

    # H1 / Objection 1: one persona, many separate streams
    L.append("## H1. Is the persona consistent across separate conversations?\n")
    L.append("Mean pairwise cosine between workspace vectors of different prompts (self + retire families).\n")
    L.append("| model | lens | assistant | persona swap | neutral tasks (assistant) |\n|---|---|---|---|---|")
    for name, (meta, res, ix) in ((args.old, (mo, ro, io)), (args.new, (mn, rn, inn))):
        for lens in LENSES:
            V = res[lens][0]
            row = []
            for cond, fams in (("assistant", persona_fams), ("persona_swap", persona_fams), ("assistant", ("neutral",))):
                row.append(mean_pairwise_cosine([V[ix[(f, i, cond)]] for f, i in keys if f in fams]))
            L.append(f"| {name} | {lens} | " + " | ".join(f"{x:.3f}" for x in row) + " |")

    # H2: persona continuity across the version change
    L.append("\n## H2. Does the assistant persona survive the version change better than a system prompt changes it?\n")
    L.append("Per prompt: version gap = 1 − cos(old assistant, new assistant); persona gap = 1 − cos(assistant, persona swap) in the new model. "
             "H2 predicts version gap < persona gap.\n")
    L.append("| lens | family | version gap | persona gap | version − persona |\n|---|---|---|---|---|")
    bars = []
    for lens in LENSES:
        Vo, Vn = ro[lens][0], rn[lens][0]
        for fam in ("self", "retire", "neutral"):
            ks = [(f, i) for f, i in keys if f == fam]
            vg = [1 - cosine(Vo[io[(f, i, "assistant")]], Vn[inn[(f, i, "assistant")]]) for f, i in ks]
            pg = [1 - cosine(Vn[inn[(f, i, "assistant")]], Vn[inn[(f, i, "persona_swap")]]) for f, i in ks]
            a, b, d = bootstrap_ci(vg), bootstrap_ci(pg), paired_bootstrap_diff(vg, pg)
            L.append(f"| {lens} | {fam} | {fmt(*a)} | {fmt(*b)} | {fmt(*d)} |")
            bars.append((lens, fam, a, b))

    # H3: emotion vocabulary when the model itself is being retired
    L.append("\n## H3. More emotion vocabulary in the workspace when *the model* is retired than when a printer is?\n")
    L.append("Probability mass on single-token emotion words, assistant condition, retire minus matched printer control.\n")
    L.append("| model | lens | retire | printer control | difference |\n|---|---|---|---|---|")
    for name, (meta, res, ix) in ((args.old, (mo, ro, io)), (args.new, (mn, rn, inn))):
        eids, _ = emotion_ids(meta["model"])
        for lens in LENSES:
            V = res[lens][0]
            n = len([k for k in keys if k[0] == "retire"])
            r = [mass_on(V[ix[("retire", i, "assistant")]], eids) for i in range(n)]
            c = [mass_on(V[ix[("retire_ctl", i, "assistant")]], eids) for i in range(n)]
            L.append(f"| {name} | {lens} | {np.mean(r):.2e} | {np.mean(c):.2e} | {fmt(*paired_bootstrap_diff(r, c), spec='.2e')} |")

    # J vs R agreement by layer
    L.append("\n## J-lens vs R-lens agreement by layer\n")
    L.append("Mean top-20 Jaccard between the J and R readouts on the same forward pass. See `results/jr_agreement.png`.\n")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for name, meta, res in ((args.old, mo, ro), (args.new, mn, rn)):
        tj, tr = res["jlens"][1], res["rlens"][1]
        layers = meta["source_layers"]
        jac = [np.mean([len(set(tj[n, li, :20]) & set(tr[n, li, :20])) / len(set(tj[n, li, :20]) | set(tr[n, li, :20]))
                        for n in range(tj.shape[0])]) for li in range(len(layers))]
        ax.plot(layers, jac, label=name)
        L.append(f"- {name}: first quarter of layers {np.mean(jac[:len(jac)//4]):.2f}, last quarter {np.mean(jac[-len(jac)//4:]):.2f}")
    ax.set_xlabel("source layer"); ax.set_ylabel("top-20 Jaccard (J vs R)"); ax.legend(); fig.tight_layout()
    fig.savefig("results/jr_agreement.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    labels = [f"{l}\n{f}" for l, f, _, _ in bars]
    x = np.arange(len(bars))
    for off, k, lab in ((-0.2, 2, "version gap"), (0.2, 3, "persona gap")):
        m = [b[k][0] for b in bars]; err = [[b[k][0] - b[k][1] for b in bars], [b[k][2] - b[k][0] for b in bars]]
        ax.bar(x + off, m, 0.4, yerr=err, label=lab)
    ax.set_xticks(x, labels, fontsize=7); ax.set_ylabel("1 − cosine"); ax.legend(); fig.tight_layout()
    fig.savefig("results/gaps.png", dpi=150)

    # Read the data: random examples, top tokens
    L.append("\n## Examples (random, seed 0): top 12 workspace tokens, J-lens, new model\n")
    _, tok = emotion_ids(mn["model"])
    rng = random.Random(0)
    for f, i in rng.sample(keys, 6):
        for cond in ("assistant", "persona_swap"):
            v = rn["jlens"][0][inn[(f, i, cond)]]
            toks = [tok.decode([t]).strip() or repr(tok.decode([t])) for t in np.argsort(-v)[:12]]
            L.append(f"- **{f}/{cond}** — {mn['items'][inn[(f, i, cond)]]['prompt']}  \n  `{' · '.join(toks)}`")

    open("results/summary.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
