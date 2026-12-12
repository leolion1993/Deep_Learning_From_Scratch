# Stage 4 and 5 results: read this first

**Off-spec warning (2026-12-12).** leo's rule is at most 1 switch ON + 1 switch OFF per neuron per
learning event. From stage 4 on, the code used one coin per neuron and then flipped EVERY eligible
switch, up to 25 on + 25 off per event (`max_flip=25`). So every stage 4 number (including the
**91.6%** at 1,000 switches per neuron) and every stage 5 run before commit "single switch" used an
off-spec rule. (Stages 1-3 gave each switch its own coin, which was the spec at the time.)

From now on `max_flip=1` and `ng_step=1` are the defaults and SPEC_V5.md is the reference.

## First on-spec runs (SPEC_V5 layout: 99 feature, 10 answer, 10 no-go tiles; 1 pass of 60,000 pictures)
| Run | Test accuracy |
|---|---|
| multi-flip features/answers (off-spec), 1 no-go switch per mistake | 18.1% |
| **1 on + 1 off everywhere** | **53.1%** |
| 1 on + 1 off everywhere, 3 passes | 42.6% (no-go switches keep filling: 78 of 100 on) |
| 1 on + 1 off, no no-go drains, 3 passes | 36.9% |

No-go helps (+6 points) but slowly fills up, so accuracy drops with more passes (53.1% after 1 pass, 42.6% after 3).
