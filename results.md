| run | experts | top-k | aux coef | params total | params active | final val loss | tokens/s | time (min) |
|---|---|---|---|---|---|---|---|---|
| dense | - | - | - | 5.8M | 5.8M | 1.9560 | 39,747 | 20.6 |
| moe_top1 | 8 | 1 | 0.01 | 27.9M | 5.9M | 1.8890 | 34,303 | 23.9 |
| moe_top1_noaux | 8 | 1 | 0.0 | 27.9M | 5.9M | 1.8914 | 34,613 | 23.7 |
| moe_top2 | 8 | 2 | 0.01 | 27.9M | 9.0M | 1.8493 | 26,239 | 31.2 |
