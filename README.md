# Mixture-of-Experts from Scratch: Dense vs. Sparse Transformers on TinyStories

A from-scratch PyTorch implementation of a small GPT with **top-k Mixture-of-Experts (MoE)** feed-forward layers, plus a controlled comparison against a dense baseline. Every component (attention, router, experts, load-balancing loss) is in a single readable file, [`model.py`](model.py).

**Questions this project answers:**
1. With the **same compute per token**, does a sparse MoE model beat a dense model?
2. What does the **load-balancing loss** actually do? What happens without it?
3. Do experts **specialize**, and on what?

> ⚠️ TODO: replace every `TODO` below with your own numbers and observations after running the experiments.

## Results

| run | experts | top-k | aux coef | params total | params active | final val loss | tokens/s |
|---|---|---|---|---|---|---|---|
| dense | – | – | – | TODO | TODO | TODO | TODO |
| moe_top1 | 8 | 1 | 0.01 | TODO | TODO | TODO | TODO |
| moe_top2 | 8 | 2 | 0.01 | TODO | TODO | TODO | TODO |
| moe_top1_noaux | 8 | 1 | 0 | TODO | TODO | TODO | TODO |

*(copy from `results/results.md`; all runs: 6 layers, d=256, context 256, 3000 steps × 16k tokens ≈ 49M tokens, 1× T4 GPU)*

![validation loss](figures/val_loss.png)

**Load balancing:** without the auxiliary loss, the router collapses onto a few experts.

![load balance](figures/load_balance.png)

**Expert specialization** (layer × expert token share, and top tokens per expert in [`results/specialization.md`](results/specialization.md)):

![expert load](figures/expert_load_moe_top1.png)

### Key findings
- TODO: e.g. "At equal active parameters, MoE top-1 reached X lower val loss than dense, but ran Y% slower per second because of …"
- TODO: e.g. "Without the aux loss, N of 8 experts received < 1% of tokens by step …"
- TODO: e.g. "In early layers, experts specialize by token type (punctuation / names / verbs …)"

## Implementation

- **Router:** linear layer → softmax → top-k. For k > 1 weights are renormalized over the chosen experts (Mixtral-style); for k = 1 the raw probability is kept so the router still gets gradient from the LM loss (Switch-style).
- **Load-balancing loss** (Switch Transformer): `L_aux = N · Σ_i f_i · P_i`, where `f_i` is the fraction of tokens dispatched to expert `i` and `P_i` the mean router probability. Total loss = `L_LM + α · L_aux`, α = 0.01.
- **Dispatch:** token-choice, no capacity limit / token dropping. Experts run in a Python loop over gathered tokens (simple and readable, not throughput-optimal).
- **Rest of the model:** pre-LN GPT, causal `scaled_dot_product_attention`, GELU FFN, tied embeddings, AdamW + cosine schedule, mixed precision.
- **Tokenizer:** 4096-token byte-level BPE trained on TinyStories (a small vocab keeps embedding params from dominating a small model).

## Reproduce

```bash
pip install -r requirements.txt
python data.py             # TinyStories → data/{tokenizer.json,train.bin,val.bin}
./run_all.sh               # 4 training runs + analyze.py
```
Or open [`colab_run.ipynb`](colab_run.ipynb) in Google Colab (free T4 GPU).

| file | purpose |
|---|---|
| `model.py` | GPT + MoE layer |
| `data.py` | tokenizer training and data preparation |
| `train.py` | training loop, logs to `runs/<name>/metrics.jsonl` |
| `analyze.py` | figures, results table, specialization analysis, samples |

## Limitations & next steps
- Single seed per configuration; differences smaller than run-to-run noise are not meaningful.
- Expert loop is not optimized (no grouped GEMM / expert parallelism), so wall-clock numbers understate what an optimized MoE achieves.
- Ideas: capacity factor + token dropping, expert-choice routing, router z-loss, shared expert (DeepSeekMoE), scaling the number of experts.

## References
- Shazeer et al., 2017 — *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*
- Fedus, Zoph & Shazeer, 2021 — *Switch Transformers*
- Jiang et al., 2024 — *Mixtral of Experts*
- Eldan & Li, 2023 — *TinyStories*
