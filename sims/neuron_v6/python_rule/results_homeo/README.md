# 5-neuron cell with homeostasis + 50 random starters (2026-12-13)

Run: `HOMEO=1 SEED=1 python3 cell5.py interleaved random50` (or `sequential`). Defaults = settings below.

## What was added
- Homeostasis (Bartolozzi & Indiveri 2006 form): one slow homeostasis capacitor per learner. Charges while the
  neuron is quiet (0.1 V/s), drains while its spike line is low (5 V/s). Its voltage scales that neuron's input
  current (DPI gain, exp(dv / 40 mV)): quiet neuron turned up (max x2), busy neuron turned down (max x0.25).
- 50 random starters per neuron (leo): 50 of 100 switches on at start, scattered at random.
- Nothing else changed (gate 40 us, input x0.08, jumps x0.5, core-high 0.25 V, calcium start 0.005, latch cut, leak 14 mV/s).

## Results (correct = each neuron owns exactly one of A, B, C, D)
| setting | mixed (4 seeds) | sequential (4 seeds) |
|---|---|---|
| 50 starters, no homeostasis (try1, seed 1 only) | 1/1 | 0/1 (one neuron takes all 4) |
| homeostasis x0.08-x5 (try2) | 1/1 | 0/1 (winners forget) |
| homeostasis x0.5-x5 (final/) | 1 of 4 | 2 of 4 |
| homeostasis x0.25-x2, 2.4 s (final2/, DEFAULT) | 4 of 4, background 0-4 | 0 of 4 |
| homeostasis x0.25-x2, 5x slower, 4.8 s (long/) | 1 of 4 | 2 of 4 |

Failed tries: published Brader 2007 calcium windows (try4: nothing weakened, all neurons grab everything);
weakening stop at calcium 0.03 / 0.06 (try6: no help, background creeps).

## Remaining failure
One neuron ends up owning two patterns and another ends empty. A turned-down owner of 20 on switches still
beats a turned-up neuron with ~4 left. In sequential, homeostasis also turns a winner down inside its own block.

## Switch budget (leo approved 2026-12-13 18:30), results_budget/
Budget 12: a neuron with 12+ ON switches can't turn any new switch on; existing ones untouched.
All of leo's parts on together (budget 12, homeostasis x0.25-x2, 50 random starters, leak to OFF log-normal 14 mV/s,
gated inhibitor 40 us, calcium brake, jumps x0.5, no latch).
- mixed: 4 of 4 perfect, background 0 at 2.4 s
- sequential: 0 of 4. Neurons start with 50 ON (over budget) and are still over budget (~17 ON) when each 0.6 s block ends, so nothing new can grow.
- tried (results_budget/sag/): over budget, all ON switches drift off at 2 V/s -> everything collapses to ~0 switches, nothing learned. Removed.

## 12 random starters (= budget, leo 2026-12-13 20:13), results_budget/start12, start12_up5
- x2 turn-up: mixed 1 of 4 perfect (others 2-3 patterns claimed), sequential 0 of 4
- x5 turn-up: mixed 1 of 4, sequential 0 of 4
Trace: with ~2 lines per pattern each, all 4 neurons fire weakly and the inhibitor splits the firing
between them (0.4-1.4 spikes per showing each); nobody fires enough to reach the calcium learning start.
