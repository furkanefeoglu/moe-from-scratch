"""
Turn finished runs into figures + tables for the README.

    python analyze.py                          # all runs in runs/
    python analyze.py --spec_run moe_top1      # which MoE run to inspect for expert specialization

Writes:
    figures/val_loss.png          validation loss vs step and vs wall-clock time
    figures/load_balance.png      expert load imbalance over training (MoE runs)
    figures/expert_load_<run>.png final tokens-per-expert heatmap (layer x expert)
    results/results.md            summary table
    results/specialization.md     which tokens each expert prefers
    results/samples.md            generated stories from each model
"""
import argparse
import glob
import json
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig
from train import Batcher


def load_runs(run_dir, names=None):
    runs = {}
    for d in sorted(glob.glob(os.path.join(run_dir, "*"))):
        name = os.path.basename(d)
        if names and name not in names:
            continue
        if not os.path.exists(os.path.join(d, "metrics.jsonl")):
            continue
        recs = [json.loads(l) for l in open(os.path.join(d, "metrics.jsonl"))]
        cfg = json.load(open(os.path.join(d, "config.json")))
        runs[name] = {"dir": d, "cfg": cfg,
                      "eval": [r for r in recs if "val_loss" in r],
                      "train": [r for r in recs if "train_loss" in r]}
    return runs


def plot_val_loss(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, r in runs.items():
        steps = [e["step"] for e in r["eval"]]
        loss = [e["val_loss"] for e in r["eval"]]
        mins = [e["time_s"] / 60 for e in r["eval"]]
        axes[0].plot(steps, loss, label=name, marker="o", ms=3)
        axes[1].plot(mins, loss, label=name, marker="o", ms=3)
    axes[0].set_xlabel("training step"); axes[1].set_xlabel("wall-clock time (min)")
    for ax in axes:
        ax.set_ylabel("validation loss"); ax.grid(alpha=0.3); ax.legend()
        ax.set_ylim(top=min(ax.get_ylim()[1], 4.0))
    axes[0].set_title("Loss per step (same tokens)"); axes[1].set_title("Loss per second (real cost)")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_load_balance(runs, out):
    moe = {n: r for n, r in runs.items() if r["cfg"]["model"]["n_experts"] > 0}
    if not moe:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, r in moe.items():
        steps, imb = [], []
        for e in r["eval"]:
            # max expert share / uniform share, averaged over layers (1.0 = perfectly balanced)
            vals = [max(l) * len(l) for l in e["expert_load"]]
            steps.append(e["step"]); imb.append(np.mean(vals))
        ax.plot(steps, imb, label=name, marker="o", ms=3)
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("training step"); ax.set_ylabel("max expert load / uniform load")
    ax.set_title("Expert load imbalance (1 = balanced)"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_expert_heatmap(name, r, out):
    load = np.array(r["eval"][-1]["expert_load"])  # (layers, experts)
    fig, ax = plt.subplots(figsize=(1 + 0.6 * load.shape[1], 1 + 0.5 * load.shape[0]))
    im = ax.imshow(load, cmap="viridis", vmin=0)
    for i in range(load.shape[0]):
        for j in range(load.shape[1]):
            ax.text(j, i, f"{100*load[i, j]:.0f}", ha="center", va="center", color="w", fontsize=8)
    ax.set_xlabel("expert"); ax.set_ylabel("MoE layer")
    ax.set_title(f"{name}: % of tokens per expert")
    fig.colorbar(im, ax=ax, fraction=0.046); fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def results_table(runs, out):
    lines = ["| run | experts | top-k | aux coef | params total | params active | final val loss | tokens/s | time (min) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, r in runs.items():
        m, a, last = r["cfg"]["model"], r["cfg"]["args"], r["eval"][-1]
        tps = last["tokens"] / max(last["time_s"], 1e-9)
        lines.append(f"| {name} | {m['n_experts'] or '-'} | {m['top_k'] if m['n_experts'] else '-'} | "
                     f"{a['aux_coef'] if m['n_experts'] else '-'} | {r['cfg']['params_total']/1e6:.1f}M | "
                     f"{r['cfg']['params_active']/1e6:.1f}M | {last['val_loss']:.4f} | {tps:,.0f} | "
                     f"{last['time_s']/60:.1f} |")
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def load_model(run_dir, device):
    ck = torch.load(os.path.join(run_dir, "ckpt.pt"), map_location=device)
    model = GPT(GPTConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    return model


@torch.no_grad()
def specialization(run_dir, data_dir, tok, device, out, n_batches=20, top_n=12, min_count=20):
    """For each expert: tokens most over-represented in it (lift = P(token|expert) / P(token))."""
    model = load_model(run_dir, device)
    layers = model.moe_layers
    b = Batcher(os.path.join(data_dir, "val.bin"), model.cfg.block_size, 32, device)
    counts = [[Counter() for _ in range(l.n_experts)] for l in layers]
    total = Counter()
    for _ in range(n_batches):
        x, _ = b.get()
        model(x)
        ids = x.view(-1).tolist()
        total.update(ids)
        for li, l in enumerate(layers):
            for t, e in zip(ids, l.last_assignments.tolist()):
                counts[li][e][t] += 1
    N = sum(total.values())
    md = [f"# Expert specialization ({os.path.basename(run_dir)})\n",
          "Tokens most over-represented in each expert (lift = how many times more likely the token "
          "is in this expert than in the data overall). Token shown as `repr`.\n"]
    for li in [0, len(layers) // 2, len(layers) - 1]:
        md.append(f"\n## MoE layer {li}\n\n| expert | % tokens | top tokens (lift) |\n|---|---|---|")
        for e, c in enumerate(counts[li]):
            n_e = sum(c.values())
            if n_e == 0:
                md.append(f"| {e} | 0% | (unused) |"); continue
            scored = [(cnt / n_e) / (total[t] / N) for t, cnt in c.items() if cnt >= min_count]
            toks = [t for t, cnt in c.items() if cnt >= min_count]
            best = sorted(zip(scored, toks), reverse=True)[:top_n]
            s = ", ".join(f"`{tok.decode([t])!r}` ({l:.1f})" for l, t in best)
            md.append(f"| {e} | {100*n_e/N:.1f}% | {s} |")
    open(out, "w").write("\n".join(md) + "\n")
    print(f"wrote {out}")


@torch.no_grad()
def samples(runs, tok, device, out, prompt="Once upon a time", n_tokens=120):
    md = ["# Samples\n", f"Prompt: *{prompt}*\n"]
    for name, r in runs.items():
        if not os.path.exists(os.path.join(r["dir"], "ckpt.pt")):
            continue
        torch.manual_seed(0)
        model = load_model(r["dir"], device)
        idx = torch.tensor([tok.encode(prompt).ids], device=device)
        text = tok.decode(model.generate(idx, n_tokens)[0].tolist())
        md.append(f"\n## {name}\n\n> {text.split('<|endoftext|>')[0].strip()}\n")
    open(out, "w").write("\n".join(md))
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", default="runs")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--runs", nargs="*", default=None)
    p.add_argument("--spec_run", default="moe_top1")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)

    runs = load_runs(a.run_dir, a.runs)
    tok = Tokenizer.from_file(os.path.join(a.data_dir, "tokenizer.json"))
    plot_val_loss(runs, "figures/val_loss.png")
    plot_load_balance(runs, "figures/load_balance.png")
    for name, r in runs.items():
        if r["cfg"]["model"]["n_experts"] > 0:
            plot_expert_heatmap(name, r, f"figures/expert_load_{name}.png")
    results_table(runs, "results/results.md")
    if a.spec_run in runs:
        specialization(runs[a.spec_run]["dir"], a.data_dir, tok, a.device, "results/specialization.md")
    samples(runs, tok, a.device, "results/samples.md")


if __name__ == "__main__":
    main()
