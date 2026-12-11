# Stack C feasibility: results (2026-12-11)

Task: handwritten digits (MNIST), 60,000 training pictures, 10,000 test pictures.
Network: 1568 input lines (784 ON + 784 OFF) → 200 hidden neurons → 10 outputs, 20 time steps per picture.
Every number below came from running the scripts in this folder (one seed each).

## The short answer

**leo's recipe, exactly as designed, reaches 76%.** That's below the ~90% bar we set, so
Stack C as designed doesn't pass the feasibility test yet.

**With two cheap add-ons it reaches 87.6 to 89.1%**, just under the bar. And the reason it falls
short is now clear and fixable, so I'd call Stack C **"promising, not proven"** rather than a dead end.

| What | Test accuracy | Script |
|---|---|---|
| Stack A, perfect digital math (784→100→10) | 97.33% | PR 1, `mnist_chip.py` |
| Stack A, whole chip design | 96.1 to 96.7% | PR 1 |
| Stack C, trained by a big computer (surrogate-gradient backprop), perfect weights | 94.97% | `backprop_upper_bound.py` |
| ...same weights copied onto 26 switches | 94.75% | `backprop_upper_bound.py` |
| **Stack C, leo's recipe exactly as designed (26 switches)** | **75.99%** | `mnist_stack_c.py` |
| **Stack C, leo's recipe + 2 add-ons, 6 passes** | **87.57%** (89.1% in an earlier run) | `mnist_stack_c.py` |
| Stack C, node perturbation (one global better/worse number) | 10.37% (chance) | `compare_rules.py` |
| Stack C, reward only (one global right/wrong wire) | 10.94% (chance) | `compare_rules.py` |

## What we learned, one finding at a time

### 1. 26 switches are plenty to *hold* a good answer
When a big computer trains the spiking network and we copy the result onto 26 switches,
it only drops from 94.97% to 94.75%. So the switch design is fine for **running** a trained network.

### 2. The problem is *learning* in steps of whole switches
With nothing else changed, more switches per synapse (finer steps) climbs steadily
(`switch_count_sweep.py`, 3 passes each):

| Switches per synapse | 26 | 52 | 104 | 260 |
|---|---|---|---|---|
| Accuracy | 76.0% | 82.9% | 87.0% | 88.4% |
| Flips per synapse (hidden / output) | 35 / 146 | 60 / 220 | 108 / 332 | 245 / 665 |

Why: many pictures disagree about which way a synapse should go. Perfect decimal weights let
those small pushes cancel out. Whole switches can't cancel a push smaller than one switch:
each coin win really flips a switch, and the next picture flips it back. So the weights keep
jiggling by about one switch, and with only 26 steps that jiggle is big. (Making the coin
rarer doesn't fix it: the jiggle stays the same size, learning just gets slower.)

### 3. Two cheap add-ons close most of the gap
- **A finer FFI synapse.** Each neuron has exactly *one* feedforward-inhibition synapse, which sets
  its baseline. With 26 switches, every flip there makes the whole neuron jump. Giving that one
  synapse 260 finer switches costs very little (one per neuron, not one per synapse).
- **A 3-bit counter per synapse.** Coin wins go into a tiny up/down counter; a real switch only
  flips after 8 wins in the same direction. Pushes that disagree cancel in the counter. That's
  3 extra memory bits per synapse, small next to 26 switches, and far smaller than Stack A's
  capacitor. Honest note: this is a small version of the "hidden accumulator" idea, the same job
  Stack A's capacitor does.

Together: 76% → 87.6 to 89.1%. Accuracy was still creeping up at the end, but slowly.

### 4. The global-signal rules didn't learn
Node perturbation and reward-only both stayed at chance (about 10%) after 3 passes. One number for
the whole chip carries about one bit per picture, and it has to be shared among 300,000 synapses,
so it's far too weak a signal here. A few settings were tried; none worked. **leo's per-neuron
right/wrong wire is the clear winner**, and the reason is the extra information it carries
(one bit *per output neuron*, plus each neuron knowing whether it fired).

### 5. Extras (`extras.py`, recipe + add-ons, 3 passes)

| Variant | Accuracy | Flips per synapse (hidden / output) |
|---|---|---|
| 26 equal switches, perfect | 88.40% | 23 / 69 |
| 26 equal switches, 10% mismatch | 87.76% | 24 / 68 |
| 5 binary switches (1,2,4,8,16), perfect | 86.74% | 43 / 125 |
| 5 binary switches, 10% mismatch | 88.02% | 44 / 116 |
| 80% exciting / 20% draining neurons (leo's design) | 88.40% | 23 / 69 |
| Plain +/- synapses, no 80/20 split | 89.60% | 22 / 47 |

- **Mismatch barely matters** (under 1 point) because the chip learns around its own flaws. Same
  lesson as Stack A.
- **Binary-weighted switches did as well with 5 cells instead of 26**, but they flip about twice as
  often (15 → 16 flips all five), so they wear faster. The "16" switch also needs a 16x bigger
  current, which eats some of the area saving.
- **The 80/20 split costs about 1 point** compared with plain +/- synapses, which need twice the
  switches (26 filling + 26 draining). A fair trade.

### 6. Activity (energy stand-in)
- About **3,000 input spikes per picture**, then 1,500 to 2,500 hidden spikes and about 10 output spikes.
- The hidden layer ends up busy (40 to 60% of steps firing), so this isn't the sparse, quiet
  activity that makes brains efficient yet. Input spike rates were never tuned for energy.
- About 7.6 to 9 million charge packets per picture (one switch passing charge for one spike).
  These aren't comparable with Stack A's 130 fJ per multiply-add yet; that needs SPICE.

## Things I had to add to make it work at all
These aren't in the original spec, so leo should know about them:
- **Feedforward inhibition must be balanced at power-on.** With all-exciting inputs, every hidden
  neuron got the same "everything is on" push and fired the same for every digit (random features
  were only 28 to 40% readable). A draining FFI neuron per layer, set at power-on to cancel the
  average push, fixed it (68 to 75% readable before any learning).
- **Evenly spaced input spikes.** With coin-flip (random) input spikes, the noise swamped the signal.
  Treating each input line as a tiny integrate-and-fire encoder (evenly spaced spikes, which is what a
  real sensor circuit would make) fixed that.
- **Per-neuron threshold trims** at power-on, like Stack A's calibration trim.
- **"Active" means "each input spike is a coin-flip chance"**, not just "did it spike at all". With
  the yes/no version almost every line counts as active and learning has nothing to go on.

## Suggested next steps
1. **Try the remaining fixes for the jiggle**: a slightly bigger counter (4 to 5 bits), letting the
   coin get rarer only for synapses that keep flipping back and forth, or more hidden neurons.
2. **Sparser activity** (fewer input spikes, a lower hidden firing rate) for the energy story.
3. If that gets C past 90 to 95%, move on to step 2 of the plan (depth, noise, RRAM flakiness and
   wear), then SPICE.

## Simplifications in this simulation
- 20 pictures are simulated side by side, and their coin flips are added up before switches move.
  A real chip does one at a time; this makes the sim slightly kinder.
- RRAM switches are perfect on/off here (no flakiness, no wear-out, no "off" leakage).
- One random seed per result; reruns move results by about ±1 point.
