"""
Train a dense or MoE GPT on the prepared data.

    python train.py --name dense
    python train.py --name moe_top1 --n_experts 8 --top_k 1
    python train.py --name moe_top2 --n_experts 8 --top_k 2
    python train.py --name moe_top1_noaux --n_experts 8 --top_k 1 --aux_coef 0

Writes runs/<name>/{config.json, metrics.jsonl, ckpt.pt}
"""
import argparse
import json
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from model import GPT, GPTConfig


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="runs")
    # model
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=8)
    p.add_argument("--n_embd", type=int, default=256)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--ffn_mult", type=int, default=4)
    p.add_argument("--n_experts", type=int, default=0)
    p.add_argument("--top_k", type=int, default=1)
    p.add_argument("--moe_every", type=int, default=1)
    # training
    p.add_argument("--aux_coef", type=float, default=0.01)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min_lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


class Batcher:
    def __init__(self, path, block_size, batch_size, device):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.T, self.B, self.device = block_size, batch_size, device

    def get(self):
        ix = np.random.randint(0, len(self.data) - self.T - 1, self.B)
        x = torch.stack([torch.from_numpy(self.data[i:i + self.T].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(self.data[i + 1:i + 1 + self.T].astype(np.int64)) for i in ix])
        if self.device == "cuda":
            return x.pin_memory().to("cuda", non_blocking=True), y.pin_memory().to("cuda", non_blocking=True)
        return x.to(self.device), y.to(self.device)


def lr_at(step, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    progress = (step - a.warmup) / max(1, a.max_steps - a.warmup)
    return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate(model, batcher, iters, ctx):
    model.eval()
    losses = []
    loads = [torch.zeros(m.n_experts) for m in model.moe_layers]
    for _ in range(iters):
        x, y = batcher.get()
        with ctx:
            _, loss, _ = model(x, y)
        losses.append(loss.item())
        for i, m in enumerate(model.moe_layers):
            loads[i] += m.last_expert_counts.cpu()
    model.train()
    loads = [(l / l.sum()).tolist() for l in loads]  # fraction of tokens per expert, per layer
    return float(np.mean(losses)), loads


def main():
    a = get_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    run_dir = os.path.join(a.out_dir, a.name)
    os.makedirs(run_dir, exist_ok=True)

    with open(os.path.join(a.data_dir, "tokenizer.json")) as f:
        vocab_size = len(json.load(f)["model"]["vocab"])

    cfg = GPTConfig(vocab_size=vocab_size, block_size=a.block_size, n_layer=a.n_layer,
                    n_head=a.n_head, n_embd=a.n_embd, ffn_mult=a.ffn_mult,
                    n_experts=a.n_experts, top_k=a.top_k, moe_every=a.moe_every)
    model = GPT(cfg).to(a.device)
    total, active = model.param_counts()
    print(f"[{a.name}] params: total {total/1e6:.2f}M | active per token {active/1e6:.2f}M")

    # mixed precision: bf16 on Ampere+ (A100, L4), fp16 + GradScaler on T4, fp32 on CPU
    if a.device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        ctx = torch.autocast("cuda", dtype=dtype)
    else:
        dtype = torch.float32
        ctx = torch.autocast("cpu", enabled=False)
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))

    train_b = Batcher(os.path.join(a.data_dir, "train.bin"), a.block_size, a.batch_size, a.device)
    val_b = Batcher(os.path.join(a.data_dir, "val.bin"), a.block_size, a.batch_size, a.device)

    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({"args": vars(a), "model": asdict(cfg),
                   "params_total": total, "params_active": active}, f, indent=2)
    log = open(os.path.join(run_dir, "metrics.jsonl"), "w")

    t0, tokens_seen = time.time(), 0
    for step in range(a.max_steps + 1):
        if step % a.eval_every == 0 or step == a.max_steps:
            val_loss, loads = evaluate(model, val_b, a.eval_iters, ctx)
            elapsed = time.time() - t0
            rec = {"step": step, "val_loss": val_loss, "tokens": tokens_seen,
                   "time_s": elapsed, "expert_load": loads}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"step {step:5d} | val {val_loss:.4f} | {tokens_seen/max(elapsed,1e-9):,.0f} tok/s")
        if step == a.max_steps:
            break

        for g in opt.param_groups:
            g["lr"] = lr_at(step, a)
        x, y = train_b.get()
        with ctx:
            _, loss, aux = model(x, y)
            total_loss = loss + a.aux_coef * aux
        opt.zero_grad(set_to_none=True)
        scaler.scale(total_loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        scaler.step(opt)
        scaler.update()
        tokens_seen += x.numel()

        if step % 50 == 0:
            rec = {"step": step, "train_loss": loss.item(), "aux_loss": float(aux), "lr": lr_at(step, a)}
            log.write(json.dumps(rec) + "\n")
            if step % 250 == 0:
                print(f"step {step:5d} | train {loss.item():.4f} | aux {float(aux):.3f}")

    log.close()
    torch.save({"model": model.state_dict(), "config": asdict(cfg)}, os.path.join(run_dir, "ckpt.pt"))
    print(f"done in {(time.time()-t0)/60:.1f} min -> {run_dir}")


if __name__ == "__main__":
    main()
