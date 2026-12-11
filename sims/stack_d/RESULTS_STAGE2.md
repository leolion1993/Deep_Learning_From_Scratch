# Stack D, stage 2 ("v2"): results (2026-12-11)

Same task and setup as stage 1 ([RESULTS.md](RESULTS.md)): MNIST, 784 inputs → N feature neurons → 10 answer lines.
Code: `stack_d2.py` (v2 is built on top of `stack_d.py`). Runs: `run_stage2.py`. Raw numbers: `results_stage2.txt`.
Runs vary by about ±1 point, so gaps under 2 points mean "the same".

## The short answer

- **v2 exactly as agreed reaches about 80% at 400 neurons and 83% at 1600, worse than stage 1.** The cause is
  **dopamine setting the coin for the feature layer**: features then learn only from pictures the chip already got right,
  and a quarter of the neurons never get going.
- **v2b** keeps all the new structure (rules 2 and 3) but lets features learn on every picture, with dopamine steering the
  answer lines the stage 1 way. It's **the best so far at every size: 87.3-87.6% at 400, 90.4% at 1600, 88.5% at 6400.**
- **The new structure itself (rules 2 and 3) is neutral.** Turning all of it off gives the same accuracy (88.5% at 400, 88.7% at 6400).
  The gain over stage 1 comes from the **wider "before" window** (about +2 points).
- **Fixed thresholds don't work.** With the budget alone doing the balancing, one neuron wins everything: **22%**.
- **Unused neurons are not fixed**: about 40% at 6400 never fire at test, the same as without the new rules.

| Version | 400 neurons (3 passes) | 1600 neurons (10 passes) | 6400 neurons (15 passes) |
|---|---|---|---|
| Stage 1 | 86.6% | 89.4% | 86.8% |
| v2 as agreed (dopamine sets the coin chip-wide) | 80.0% (2 runs: 80.7, 79.2) | 83.0% | not run |
| **v2b** (all new structure; features learn on every picture) | **87.5%** (2 runs: 87.6, 87.3) | **90.4%** | **88.5%** |
| v2b with all new structure off | 88.5% | | 88.7% |

All accuracies are the chip answering by itself (dopamine answer lines).

## What each new piece does (400 neurons, 3 passes, one change at a time from v2b)

| Change from v2b | Chip accuracy |
|---|---|
| v2b, everything on | 87.6% / 87.3% |
| no floating budget | 87.8% |
| no 20-30 switch float (all synapses stay at 26) | 88.8% |
| no pruning and rerouting | 87.0% |
| no recycling | 87.6% |
| **no wider "before" window** | **85.5%** |
| none of the new structure | 88.5% |
| fixed thresholds, budget alone balances | **21.6%** |
| fixed thresholds, faster budget (5% per check) | 12.5% |

Only the wider window and the threshold nudge matter at this size.

And with v2 exactly as agreed (dopamine sets the coin chip-wide), at 400 neurons:

| Change from v2 as agreed | Chip accuracy |
|---|---|
| v2 as agreed | 80.7% / 79.2% |
| no floating budget | 80.4% / 81.3% |
| no recycling | 82.0% |
| features learn on every picture, but answer lines only gated | 61.2% (wrong habits on the answer lines are never unlearned) |
| **features learn on every picture, answer lines pushed (= v2b)** | **87.6%** |

## Why things turned out this way

### Dopamine on the feature layer starves it
With the coin set by dopamine everywhere, a feature neuron only learns when the chip answered right. Early on that's ~10% of
pictures, and neurons whose pictures are often answered wrong barely learn at all. About a quarter of neurons ended up never firing
(109 of 400, vs 26 in v2b). Feature learning works best **unsupervised** (on every picture), with dopamine only teaching the answer lines.

### The threshold nudge and the budget do different jobs (they don't fight)
leo's question: are the floating budget and the adaptive threshold fighting? Test: fix the thresholds and let the budget do all the balancing.
Result: collapse (22%). A busy neuron with a smaller budget doesn't lose; it packs its few switches onto the ink almost every digit shares
(the centre of the picture) and still fires first on nearly everything. Only a higher threshold makes it wait.
So: **the threshold decides who gets a turn; the budget sets how big each template is.**

### Why rules 2 and 3 don't add accuracy yet
- **Pruning and rerouting** are busy (at 400 neurons: 383,000 synapses pruned and 244,000 rerouted, with 56% of synapses still connected),
  but they mostly prune the always-black border pixels and reconnect the same few stroke pixels. With every input already wired
  at power-on there's nothing new to reach. They would matter more on a chip that starts sparsely wired.
- **The 20-30 switch float** works as designed (average 27 switches on connected synapses, chip total exactly fixed). But the
  switches freed by pruning mostly sit unused in the pool: about 40% of all switches at 400 neurons.
- **Recycling** almost never fires in v2b (0 at 400 and 1600, 25 at 6400). The unused neurons still win a picture now and then while learning,
  because their thresholds sink low, so they never count as "idle long enough". But with thresholds frozen for testing, they never fire.

### 6400 neurons: why the readout matters
At 6400 the computer-labelled score is only ~81%. Each neuron fires for very few of the 10,000 labelling pictures, so its label is a guess.
The dopamine answer lines learn from all 60,000 pictures over many passes and do better (88.5%).

## Switches, synapses and wear (v2b)

| | 400 neurons | 1600 neurons | 6400 neurons |
|---|---|---|---|
| Synapses still connected | 56% | 62% | 72% |
| Switches per connected synapse (20-30) | 27.3 | 27.3 | 26.7 |
| Switch flips per synapse (all training) | 22.6 | 16.8 | 9.1 |
| Flip-flops | 29% | 21% | 13% |
| Feature neurons never firing at test | 30 (8%) | 393 (25%) | 2,496 (39%) |

## What I had to add or decide (please check)

1. **"Near miss" = the 5 losers that got closest to the winner** (within 90% of the winner's fill). At first every loser counted, because almost all of them reach their threshold in the first time slot.
2. **A new synapse from rerouting starts with 6 switches on** (so it can help right away), and takes 26 switches from the pool. It is only made if the pool has at least 20.
3. **Pruning = 5 checks in a row (5,000 pictures) at zero switches on.** Structural checks run every 1,000 pictures.
4. **The budget moves by up to 1% per check**, from the neuron's win rate compared with a fair share (1 / N). Range 260 to 7,800 on-switches.
5. **Recycling = no win for 20 × N pictures**; the neuron gets random switches, threshold back to zero, a median budget, and fresh answer-line synapses.
6. The training pictures all have labels, so the "no label → middle dopamine" case never came up.

## Suggested next steps

1. **Grouped drain neurons + a short drain delay** (leo's next idea): several winners per picture. In stage 1, letting 3 winners through was already one of the best runs (88.2%).
2. **A second feature layer** that learns which layer-1 winners occur together.
3. **Fix unused neurons properly**: recycle by "never fires at a normal threshold" (e.g. threshold sunk below the base for a long time) instead of "no win at all".
4. **Start sparsely wired** (e.g. 30% of inputs per neuron) so rerouting has something to find.
