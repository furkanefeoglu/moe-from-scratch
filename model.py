"""
Small GPT with an optional Mixture-of-Experts (MoE) feed-forward layer.

Dense block:  x -> Attention -> FFN
MoE block:    x -> Attention -> Router -> top-k of N expert FFNs (weighted sum)

Everything is written from scratch in plain PyTorch so that every part is readable.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 256      # context length
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    ffn_mult: int = 4          # hidden size of each FFN / expert = ffn_mult * n_embd
    dropout: float = 0.0
    # MoE settings (n_experts = 0 -> dense model)
    n_experts: int = 0
    top_k: int = 1
    moe_every: int = 1         # put an MoE layer in every k-th block (1 = all blocks)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class FFN(nn.Module):
    """Standard 2-layer MLP. Used as the dense FFN and as each expert."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = cfg.ffn_mult * cfg.n_embd
        self.fc = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.proj = nn.Linear(hidden, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class MoE(nn.Module):
    """
    Token-choice top-k MoE (no token dropping, no capacity factor).

    Auxiliary load-balancing loss (Switch Transformer, Fedus et al. 2021):
        L_aux = N * sum_i f_i * P_i
    f_i = fraction of routing slots sent to expert i
    P_i = mean router probability of expert i
    It is minimized (=1) when tokens are spread uniformly over experts.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.router = nn.Linear(cfg.n_embd, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList([FFN(cfg) for _ in range(cfg.n_experts)])
        # filled during forward, read by train.py / analyze.py
        self.aux_loss = torch.tensor(0.0)
        self.last_expert_counts = None   # (n_experts,) tokens per expert
        self.last_assignments = None     # (B*T,) top-1 expert of every token

    def forward(self, x):
        B, T, C = x.shape
        x_flat = x.view(-1, C)                                  # (N, C)
        logits = self.router(x_flat).float()                    # (N, E)
        probs = F.softmax(logits, dim=-1)
        topk_p, topk_idx = probs.topk(self.top_k, dim=-1)       # (N, k)
        if self.top_k > 1:
            # Mixtral-style: renormalize weights over the chosen experts.
            # (For top-1 we keep the raw prob, otherwise the weight is always 1
            #  and the router would get no gradient from the LM loss.)
            topk_p = topk_p / topk_p.sum(dim=-1, keepdim=True)

        out = torch.zeros_like(x_flat)
        for e, expert in enumerate(self.experts):
            token_idx, slot = (topk_idx == e).nonzero(as_tuple=True)
            if token_idx.numel() == 0:
                continue
            y = expert(x_flat[token_idx])
            w = topk_p[token_idx, slot].unsqueeze(-1).to(y.dtype)
            out.index_add_(0, token_idx, (y * w).to(out.dtype))

        # load-balancing loss
        one_hot = F.one_hot(topk_idx, self.n_experts).float().sum(dim=1)  # (N, E)
        f = one_hot.mean(dim=0) / self.top_k
        P = probs.mean(dim=0)
        self.aux_loss = self.n_experts * (f * P).sum()

        self.last_expert_counts = one_hot.sum(dim=0).detach()
        self.last_assignments = topk_idx[:, 0].detach()
        return out.view(B, T, C)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig, use_moe: bool):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ffn = MoE(cfg) if use_moe else FFN(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList([
            Block(cfg, use_moe=cfg.n_experts > 0 and (i % cfg.moe_every == cfg.moe_every - 1))
            for i in range(cfg.n_layer)
        ])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying
        self.apply(self._init_weights)
        for name, p in self.named_parameters():  # GPT-2 style scaled init for residual projections
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    @property
    def moe_layers(self):
        return [b.ffn for b in self.blocks if isinstance(b.ffn, MoE)]

    def param_counts(self):
        """Total params and params *active* per token (only top_k experts run)."""
        total = sum(p.numel() for p in self.parameters())
        inactive = 0
        for moe in self.moe_layers:
            per_expert = sum(p.numel() for p in moe.experts[0].parameters())
            inactive += per_expert * (moe.n_experts - moe.top_k)
        return total, total - inactive

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))
        aux = sum((m.aux_loss for m in self.moe_layers), torch.tensor(0.0, device=idx.device))
        if self.moe_layers:
            aux = aux / len(self.moe_layers)
        return logits, loss, aux

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=50):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
