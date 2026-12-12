# Stack D, stage 3: the core spec (results, 2026-12-12)

The design is in [SPEC.md](SPEC.md). Code: `stack_d3.py`. Runs: `run_stage3.py`. Raw numbers: `results_stage3.txt`.
Same task as before (MNIST). Runs vary by about ±1.5 points, so read small gaps as "the same".
The 1600- and 6400-neuron runs ran on leo's PC. The PC reproduced the cloud exactly on a reference run
(stage 1 at 1600 neurons: 89.43% on both).

## The short answer

- **Step 1 (the core) works: 85.3% at 400 neurons** (2 runs: 86.1, 84.4), with every neuron in use. That's close to v2b (87.5%),
  and the features themselves score 87.4-88.3%, as good as v2b's.
  It does this with **no long-term threshold**: the drain groups' learned balance does that job.
- **Step 2 (growth and recycling) costs about 3 points** at 400 (82.3, 82.6).
- **Step 3 (a second layer) adds nothing yet** (84.3% on top of step 2, 85.3% on top of step 1).
- 1600 and 6400: see the table below (from leo's PC).

| Version | 400 neurons (3 passes) | 1600 neurons (10 passes) | 6400 neurons (15 passes) |
|---|---|---|---|
| Stage 1 | 86.6% | 89.4% | 86.8% |
| v2b (stage 2) | 87.5% | 90.4% | 88.5% |
| **Step 1: core** | **85.3%** (86.1, 84.4) | STEP1_1600 | STEP1_6400 |
| Step 2: + growth and recycling | 82.4% (82.3, 82.6) | STEP2_1600 | STEP2_6400 |
| Step 3: + second layer | 84.3% | STEP3_1600 | STEP3_6400 |

## What each piece of the core does (400 neurons, step 1, one change at a time)

| Change | Chip accuracy | Features (computer-labelled) |
|---|---|---|
| Step 1 as specified | 86.1% / 84.4% | 88.3% / 87.4% |
| **No no-go drains** | **9.8%** | 86.4% |
| **No learned balance on the drain synapses** | **14.1%** (395 of 400 neurons never fire) | 20.7% |
| No "one on, one off" | 81.6% | 87.7% |
| 1 group x 4 winners instead of 4 groups x 1 | 86.3% | 88.9% |
| Layer 2 on the core (step 3 without step 2) | 85.3% | 87.6% |

- **The no-go drains are essential.** Without them the answer lines lock into a wrong habit early and never get out (10%).
  The features are still good; only the answer lines fail.
- **The learned balance is essential.** Without it one neuron per group wins everything.
- **"One on, one off" helps the answer lines** (+3 to 4 points) by keeping every neuron's template the same size.
- **Grouping** (4 groups of 100, 1 winner each, vs one group with 4 winners) makes no difference at this size.

## Why step 2 and step 3 don't help yet

- **Growth makes strong neurons stronger.** A full synapse that is still pushed gains a switch, so the templates of
  busy neurons grow past 26 switches and their charge outgrows their drain balance. At first (with a growth coin of
  0.3) more than half the neurons went idle and were released. With a slow growth coin (0.01) it costs ~3 points.
- **Releasing idle synapses mostly cuts the always-black border pixels** (45% of synapses released). Nothing is lost there,
  but nothing gained either, and the freed switches sit in the reserve.
- **New synapses are rarely needed**: a neuron's helpful synapses are almost never all full at once, so it grew only
  a few hundred synapses.
- **The second layer** commits almost all of its neurons (99 of 100) quickly. With only 4 layer-1 winners per picture
  it mostly re-learns the same digit groups the answer lines already see, so the answer lines gain nothing new.

## Switch wear
Step 1 flips each feature synapse about **117 times** over 3 passes, against 12 to 23 in stages 1 and 2. Four winners
per picture means four neurons learn from every picture, and "one on, one off" moves two switches per step.

## What I had to add or decide (please check)

1. **The drain neuron fires once as each picture arrives** (it listens to the input lines), so its learned balance
   acts before the race. If it only fired after the winners, it couldn't hold back a busy neuron at all.
   After a group has its winners, it fires every step (20 drain spikes per step) to hold the rest down.
2. **Balance chances**: +1 drain switch with chance 0.3 when the neuron fires. −1 with a chance set so that the target rate is a fair share.
   Drain synapses can use up to 100 switches (the spec's 1-100 range). One drain switch = 30 packets.
3. **Short-term threshold**: +20 packets per spike, keeps 80% after each picture.
   (The simulation runs 16 pictures side by side, so this only acts between groups of 16. That's a known weakness.)
4. **Coin**: floor 0.3, ×1.5 after the right answer (push synapses) or after a wrong one (no-go synapses).
5. **No-go learning**: when an answer line fires, features that fired before it are "tagged". Wrong answer → tagged features
   gain a no-go switch (boosted coin). Right answer → they lose one (floor coin). The no-go drain checks the same spikes just
   before its answer line, so it can block it in time.
6. **The answer** is the first answer line to fire (others are drained). If none fires, it's the one with the most charge.
7. **The starting budget is smaller** (0 to 6 switches on per synapse, so about 2,350 on-switches per neuron). With 0 to 13 it
   learned blurry templates (74%).
8. **Bug fix**: with the wider "before" window, black pixels (which spike at the very end) could count as "before" for a
   late-firing neuron. Fixed in all stages; v2b re-run with the fix: 87.2% (was 87.5%).
9. **Step 2 numbers**: growth coin 0.01, idle-release coin 0.005 per check (every 1,000 pictures), 10% of neurons in reserve at
   power-on, a 5-check grace period for new parts, "idle neuron" = firing under 10% of a fair share,
   "all helpful synapses full" = 90% of them.
10. **Step 3**: layer 2 = 1 reserve neuron per 4 layer-1 neurons, one drain group, loose start (0-4 switches), committed
    after it has fired 30 times. Only committed layer-2 neurons are wired to the answer lines.
