# Working 5-neuron cell (spike-by-spike Python model)

Run: `SEED=1 python3 cell5.py sequential compete` (or `interleaved`). Defaults = working settings.
4 learners + 1 inhibitor. Neurons 1 and 2 both start on pattern A (3 different A lines each),
neuron 3 on B, neuron 4 on C. 10% background noise, 10% per-switch mismatch, 2.4 s.

## Result (seeds 1, 2, 3, 7): 8 of 8 correct
| run | A owner | other A neuron | B | C | background switches (max per neuron) |
|---|---|---|---|---|---|
| sequential s1 | n1 10/10 | n2 stays 3 | 10/10 | 10/10 | 1 |
| sequential s2 | n2 10/10 | n1 stays 3 | 10/10 | 10/10 | 2 |
| sequential s3 | n1 10/10 | n2 stays 3 | 10/10 | 10/10 | 1 |
| sequential s7 | n2 10/10 | n1 stays 3 | 10/10 | 10/10 | 1 |
| mixed s1 | n1 10/10 | n2 stays 3 | 10/10 | 10/10 | 0 |
| mixed s2 | n2 10/10 | n1 stays 3 | 10/10 | 10/10 | 0 |
| mixed s3 | n1 10/10 | n2 stays 3 | 10/10 | 10/10 | 0 |
| mixed s7 | n2 10/10 | n1 stays 3 | 10/10 | 10/10 | 2 |

Pattern D (no starters) is not claimed by anyone (same as before).

## Settings that differ from the earlier 5-neuron runs
- gate: each learner's inhibitor input shut while it spikes and 40 us after (leo approved the gate; the 40 us hold is new)
- input current x0.08 (~0.07 nA per ON line; e.g. longer line transistor or DPI gain bias)
- jumps x0.5 (fix 1 value), weaken = strengthen (ratio 1)
- core-high level 0.25 V (was 0.5), calcium start 0.005 V (was 0.02)
- slow calcium, latch cut, leak 14 mV/s median (log-normal spread) - unchanged

## What failed on the way (tuning/)
- c6: jumps x1.0: one noise blip flips a background switch -> winner picks up 10-18 background switches, fires on noise, blocks others
- c7: weaken 1.5x erased pattern A; 2x learned nothing
- c8: jumps x0.5 / x0.35 fixed background; A tie stuck in 1 of 2 sequential seeds (gate hold 90 us)
- c9: gate hold 0 us or stronger inhibitor did not settle the tie; 40 us did
