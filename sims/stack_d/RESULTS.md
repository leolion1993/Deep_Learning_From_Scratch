# Stack D, stage 1: results (2026-12-11)

Task: handwritten digits (MNIST). 60,000 training pictures, 10,000 test pictures.
Network: 784 input lines (one per pixel) → N feature neurons → 10 answer lines. Fixed wiring (no growth or pruning yet).
Every number came from `run_stage1.py`, and the raw numbers are in `results.txt`.
**Runs vary by about ±1 point** just from the random start, so treat gaps smaller than 2 points as "the same".

## The short answer

**leo's simplified chip learns digits on its own: 87% with 400 feature neurons and 89.4% with 1600, with the chip answering by itself.**
That's the same level as Stack C's best (87.6 to 89%), but it gets there **without backprop-style hints, without random feedback wires,
and without per-synapse counters**. Learning is just switch timing, one drain neuron per layer, and one dopamine wire.

It is still below the ~95% backprop bound and below Diehl & Cook's 2015 spiking network (about 92% at 1600 neurons).
**The cause is not timing and not the 26 switches**: details in "What holds it back" below.

| What | Test accuracy |
|---|---|
| Backprop upper bound (Stack C network, a big computer trains it) | ~95% |
| Diehl & Cook 2015 (STDP + inhibition, 1600 neurons / 6400 neurons, computer labels the neurons) | ~92% / 95% |
| Stack C, best (leo's recipe + counters + finer FFI synapse) | 87.6 to 89.1% |
| **Stack D, 100 feature neurons** (3 passes) | **81.0%** |
| **Stack D, 400 feature neurons** (3 passes, 3 runs) | **86.6%** (85.8 to 87.1) |
| **Stack D, 1600 feature neurons** (10 passes, 2 runs) | **89.4%** |
| Stack D, 6400 feature neurons (15 passes) | 86.8% (too many neurons never got going) |

"Pass" = one trip through all 60,000 training pictures. The last extra pass trains only the answer lines.

## Dopamine answer lines vs. a computer labelling the neurons

| Feature neurons | Chip answers by itself (dopamine) | Computer labels each neuron afterwards |
|---|---|---|
| 100 | 81.0% | 81.5% |
| 400 | 86.6% | 87.1% |
| 1600 | 89.4% | 88.9% |

**The dopamine answer lines are as good as a computer reading the features.** So the answer layer isn't the bottleneck; the features are.

## Sparsity and switch wear

- **Exactly 1 feature neuron fires per picture** (the drain neuron stops the rest). That's 0.25% of the layer at 400 neurons and 0.06% at 1600. Very sparse, so very little energy.
- **Switch flips per synapse over all training**: about 12 at 400 neurons (3 passes) and about 10 at 1600 neurons (10 passes). Answer-line synapses flip about 3 times.
  That's very low wear compared with Stack C (35 to 245).
- About **a quarter of flips undo that synapse's previous flip** ("flip-flops").

## What I had to add or change (please check you're OK with these)

1. **A switch budget.** Each time a neuron learns, it turns off exactly as many switches as it turned on (the ones turned off are picked at random among the "after" inputs).
   Its total number of on-switches never changes. Without it, rule 1 exactly as written gets **83.4%** at 400 neurons (3 runs) instead of 86.6%.
   This is like the brain's "synaptic scaling". It's the only real extra mechanism. You can switch it off with `balance=False`.
2. **Dopamine compared to *half* the usual rightness.** With the full running average the chip reaches only **76 to 80%**. That's because a feature neuron that's less reliable
   than the chip's average gets punished more than rewarded, even for its best answer, so it never settles. At half, it settles as long as it's right more than about 40% of the time.
   This is one number, not a new part.
3. **Ties go either way.** When two neurons are exactly level, a tiny bit of random "electrical noise" picks one. Without it, the lowest-numbered neuron always won ties.
4. **Smooth time inside a step.** If several neurons cross their threshold in the same time step, the one furthest over fired first, and the drain neuron reacts at once.
   On a real chip time is smooth, so this is just simulating it properly. Without it, dozens of neurons fired together and nothing learned.
5. **Black pixels spike at the very end**, at the moment capacitors are emptied, so they add no charge but count as "after" for rule 1. That's how dark pixels get switched off.

Settings I tuned by hand (normal design choices): threshold 300 packets, homeostasis +20 per spike leaking away over 20 × N pictures, coin chance 0.3, 4 time slots.

## leo's ideas, tested (400 neurons, 3 passes, averages of 3 runs)

| Variant | Chip accuracy | Flips per synapse | Flip-flops |
|---|---|---|---|
| Coin chance 0.1 | 84.6% | 7.3 | 18% |
| **Coin chance 0.3 (default)** | **86.6%** | 11.6 | 26% |
| Coin chance 1.0 (no coin) | 86.2% | 20.8 | 46% |
| Adaptive coin (chance cut to 10% after a flip, recovers over ~20 wins) | 85.1% | 9.2 | 19% |
| Adaptive coin, 6 passes (1 run) | 84.4% | 12.6 | 28% |
| Dopamine only sets the coin, answer lines only | 58.7% | | |
| Dopamine only sets the coin, whole chip | 84.5% | 9.2 | 28% |

- **The coin flip** barely changes accuracy, but it **halves the wear** (0.3 vs 1.0), and at 1.0 about 10% of neurons end up never used.
- **The adaptive coin** does what it should: fewer flip-flops (19% vs 26%) and fewer flips. It doesn't improve accuracy, though; it acts like a smaller coin.
- **"Dopamine only sets the coin"** fails on the answer lines alone: a wrong habit learned early is never unlearned, because bad results only stop learning, they never push back.
  **Chip-wide it works (84.5%)**: the features then only learn from pictures the chip got right, so they stop drifting away from what the answer lines expect. That's close to the default,
  and it's a simpler, purer rule, which makes it a good candidate for stage 2.

## What holds it back

### Not timing (leo's suspect): worth 1 to 2 points at most

| Change (400 neurons, 1 run each) | Chip accuracy |
|---|---|
| Default: 4 time slots, first to fire wins | 86.6% (3-run average) |
| 2 time slots (each pixel just on or off) | 87.3% |
| 16 time slots | 84.0% |
| Winner decided at the end of the picture (most charge wins) | 87.2% |
| 3 winners per picture | 88.2% |
| Wider "before" window (+1 / +2 steps) | 86.5% / 87.5% |
| 16 slots + wider window (+6 steps) | 82.6% |
| Brighter = more spikes, instead of earlier | 79.8% |

All within a couple of points of the default.

### Not the 26 switches
Perfect computer-made templates rounded to 26 levels lose nothing (92.7% → 92.7%).
(One run with 104 switches was also not better, 82.7%. Dropped at leo's request.)

### The real limit: big templates win just for being big
With one winner per picture, each feature neuron is a stored template, and the chip answers with the label of the template that matches best.
I checked the ceiling for that kind of machine with perfect templates made by a normal computer (k-means, 400 templates):

| Same perfect templates, matched by... | Accuracy |
|---|---|
| distance (the normal way) | 92.7% |
| **most charge (the chip's way)** | **71.0%** |
| charge minus half the template's size | 92.7% |

Matching by charge favours templates with many switches on. The switch budget fixes part of this (all neurons have the same total), which is why it helps.
A threshold that grows 0.5 packet per on-switch got 86.5% (1 run), so no gain yet. That's the most promising direction to work on next.

### Unused neurons, at large sizes
Neurons that lose early never win again, because homeostasis can only *raise* thresholds. At 1600 neurons about 9% are never used, and at 6400 neurons about 29% (1,869),
which is why 6400 did worse than 1600. A homeostasis that can also lower thresholds ("target" mode) revived them, but wasn't better at 400 neurons (83.7%, 1 run).

## Suggested next steps

1. **Fix the "big templates win" problem** in a chip-friendly way, e.g. each neuron's threshold tied to its own switch count, with homeostasis that can also go down. Ceiling: ~93% at 400 neurons.
2. **Stage 2, use-it-or-lose-it:** recycle neurons that never win (re-randomise their switches). This attacks the unused-neuron problem directly and fits leo's rule 2.
3. Try **"dopamine only sets the coin, chip-wide"** as the default learning rule. It's the simplest rule that works.
