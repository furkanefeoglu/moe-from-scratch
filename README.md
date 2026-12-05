# Mixture-of-Experts from Scratch: Dense vs. Sparse Transformers on TinyStories

A from-scratch PyTorch implementation of a small GPT with **top-k Mixture-of-Experts (MoE)** feed-forward layers, plus a controlled comparison against a dense baseline. Every component (attention, router, experts, load-balancing loss) is in a single readable file, [`model.py`](model.py).

**Questions:**
1. With the **same compute per token**, does a sparse MoE model beat a dense model?
2. What does the **load-balancing loss** actually do, and what happens without it?
3. Do experts **specialize**, and on what?

## TL;DR
- **MoE wins at equal compute.** Top-1 MoE (8 experts) reaches **1.889** val loss vs **1.956** for the dense model with the same active parameters (5.85M), i.e. perplexity 7.07 → 6.61.
- **…but wall-clock matters.** Top-1 MoE still beats dense at equal training *time*; top-2 MoE has the best loss per step but is *behind* dense at equal time with this naive implementation.
- **Without the aux loss, routing collapses**: one MoE layer sent **100%** of tokens to a single expert, and another left 3 of 8 experts unused. At this scale, final loss was nearly unaffected.
- **Experts specialize on interpretable token classes** in deeper layers: characters/people, spatial prepositions, past-tense action verbs, narrative transitions, negation.

## Setup
All runs: 6 layers, d_model = 256, 8 heads, context 256, 4096-token BPE vocab, batch 64 × 256 tokens, 3000 steps (≈ 49M tokens) on TinyStories, AdamW + cosine schedule, single NVIDIA T4 (Colab). MoE runs replace the FFN in **every** block with 8 experts, each the same size as the dense FFN.

## Results

| run | experts | top-k | aux coef | params total | params active | final val loss | tokens/s | time (min) |
|---|---|---|---|---|---|---|---|---|
| dense | – | – | – | 5.8M | 5.8M | 1.9560 | 39,747 | 20.6 |
| moe_top1 | 8 | 1 | 0.01 | 27.9M | 5.9M | **1.8890** | 34,303 | 23.9 |
| moe_top1_noaux | 8 | 1 | 0 | 27.9M | 5.9M | 1.8914 | 34,613 | 23.7 |
| moe_top2 | 8 | 2 | 0.01 | 27.9M | 9.0M | **1.8493** | 26,239 | 31.2 |

![validation loss](figures/val_loss.png)

### 1. MoE vs dense at equal compute
`moe_top1` uses the same compute per token as `dense` (one expert of identical size per token) but has 4.8× more total parameters. It ends 0.067 lower in val loss. `moe_top2` doubles the active FFN compute and is best per step (1.849).

Matching **wall-clock** instead of steps changes the picture. At the 20.6 min the dense run took, `moe_top1` was at ≈ step 2580 (val ≈ 1.92), still ahead of dense, while `moe_top2` was only at ≈ step 1980 (val ≈ 1.97), behind dense. The experts run in a Python loop here, so this penalty is larger than in optimized MoE kernels, but it shows that "better per step" ≠ "better per GPU-hour".

### 2. Load balancing

![load balance](figures/load_balance.png)

| moe_top1 (aux = 0.01) | moe_top1_noaux (aux = 0) | moe_top2 |
|---|---|---|
| ![](figures/expert_load_moe_top1.png) | ![](figures/expert_load_moe_top1_noaux.png) | ![](figures/expert_load_moe_top2.png) |

- **Without aux loss**, the router collapses: layer 1 routes **100%** of tokens to expert 3 (the layer degenerates into a single dense FFN), and layer 3 leaves experts 0, 3 and 7 completely unused. Imbalance (max load / uniform load) stays around 3.2–3.4 for the whole run.
- **With aux loss (α = 0.01)**, layers 1–5 are reasonably balanced (7–23% per expert), but **layer 0 is not**: expert 0 takes 66% of tokens. α = 0.01 was not strong enough to balance the first layer.
- **Top-2** is the most balanced (imbalance ≈ 1.4 throughout): a second expert per token spreads the load.
- **Surprise:** despite the collapse, `moe_top1_noaux` ends at 1.891 vs 1.889, a difference within run-to-run noise. At this scale and training length, the lost capacity did not measurably hurt quality. The main benefits of balancing (even per-device load in expert parallelism, avoiding dead experts in long runs) do not show up in a single-GPU 3000-step experiment.

### 3. Expert specialization
Top tokens per expert by *lift* (how much more frequent a token is inside an expert than in the data overall), from `moe_top1`. Full tables: [`results/specialization.md`](results/specialization.md).

| layer | expert | share | tokens it attracts | interpretation |
|---|---|---|---|---|
| 0 | 0 | 66% | generic content words (lift ≈ 1.5) | "default" expert |
| 0 | 1 | 11% | with, for, at, on, very | prepositions / function words |
| 0 | 2 | 2% | said, but, quotes | dialogue markers |
| 3 | 1 | 15% | listened, agreed, cried, sorry, yes | speech & reaction verbs |
| 3 | 3 | 19% | climbed, down, out, up, off | motion verbs & particles |
| 5 | 0 | 14% | behind, through, near, under, across, into | spatial prepositions |
| 5 | 3 | 18% | It, There, He, She, they | sentence subjects / pronouns |
| 5 | 4 | 9% | woman, dragon, Tommy, mother, Mom, Ben | characters & people |
| 5 | 5 | 11% | never, n't, not, anymore | negation |
| 5 | 6 | 11% | Finally, When, Then, After, Suddenly | narrative transitions |
| 5 | 7 | 12% | skipped, dropped, threw, climbed | past-tense action verbs |

In deeper layers many tokens have lift exactly 1/(expert share), meaning **every** occurrence of that token goes to the same expert: routing is largely determined by token identity rather than context. This matches observations in larger MoE models.

### Samples
All models produce fluent TinyStories-style text from "Once upon a time"; see [`results/samples.md`](results/samples.md). (Single samples; not a quality metric.)

## Implementation

- **Router:** linear layer → softmax → top-k. For k > 1 the weights are renormalized over the chosen experts (Mixtral-style). For k = 1 the raw probability is kept, so the router still gets gradient from the LM loss (Switch-style).
- **Load-balancing loss** (Switch Transformer): `L_aux = N · Σ_i f_i · P_i`, where `f_i` is the fraction of tokens dispatched to expert `i` and `P_i` is the mean router probability. Total loss = `L_LM + α · L_aux`.
- **Dispatch:** token-choice, no capacity limit / token dropping. Experts run in a Python loop over gathered tokens (readable, not throughput-optimal).
- **Rest of the model:** pre-LN GPT, causal `scaled_dot_product_attention`, GELU FFN, tied embeddings, mixed precision.
- **Tokenizer:** 4096-token byte-level BPE trained on TinyStories (a small vocab keeps embedding parameters from dominating a small model).

## Reproduce

```bash
pip install -r requirements.txt
python data.py             # TinyStories → data/{tokenizer.json,train.bin,val.bin}
./run_all.sh               # 4 training runs + analyze.py
```
Or open [`colab_run.ipynb`](colab_run.ipynb) in Google Colab (free T4 GPU, ≈ 2 h for all runs).

| file | purpose |
|---|---|
| `model.py` | GPT + MoE layer |
| `data.py` | tokenizer training and data preparation |
| `train.py` | training loop, logs to `runs/<name>/metrics.jsonl` |
| `analyze.py` | figures, results table, specialization analysis, samples |

## Limitations & next steps
- **Single seed per configuration.** Eval noise is visible (e.g. `moe_top1` val loss rose from 2.056 to 2.079 between steps 1750 and 2000), so differences of ~0.01 are not meaningful; 0.07–0.1 gaps are likely real but should be confirmed with more seeds.
- The naive expert loop understates MoE throughput compared to grouped-GEMM / expert-parallel implementations.
- Some TinyStories texts contain mis-encoded characters (e.g. `â`, `€`), which show up as tokens.
- Next: multiple seeds, stronger α or router z-loss for layer 0, capacity factor + token dropping, a shared expert (DeepSeekMoE), scaling the number of experts.

## References
- Shazeer et al., 2017. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*
- Fedus, Zoph & Shazeer, 2021. *Switch Transformers*
- Jiang et al., 2024. *Mixtral of Experts*
- Eldan & Li, 2023. *TinyStories*
