# Capacitor + flash learning chip: simulation

This folder simulates the chip design leo came up with on 2026-12-11:

- **Each weight = flash + capacitor.** Flash holds everything learned so far (no power, no leak).
  The capacitor holds only the *recent change*. Its middle level means "add nothing".
- **Training:** a charge pump drips packets of charge into the cap. When the cap passes a set
  level, a comparator fires **one** flash pulse in that direction and resets the cap to the middle.
- **Plus/minus flash pair:** flash is easy to push up but hard to push down, so "down" pushes the
  *minus* cell up. When a cell gets nearly full, the pair is rewritten fresh (a "refresh").
- **Learning switch:** off = caps go to the middle and flash alone sets the weights.
- **Attention:** labels and contents live in capacitor grids. Leak is a free eraser.
- **Wear and healing:** every write wears a flash cell. Heat heals it but scrambles its value, so
  each group of cells keeps one spare: copy into the spare, swap it in, heat the old cell, and it
  becomes the new spare.

Claude wrote this code (an exception to the "leo types it" rule) so leo can review it.
The small sims are plain Python with no extra installs. The digit test uses numpy (see below). **All physical numbers are made up** but in a plausible
range. They're in "weight units", like the weights in the lesson files, not real volts.

## The files

| File | What it shows |
|---|---|
| `chip_parts.py` | The parts of one synapse: flash cells (with wear), cap, charge pump, comparator, leak, refresh, and healing with a rotating spare. All the chip settings are at the top. Nothing runs on its own. |
| `weather_neuron.py` | Lesson 1 beach neuron trained in perfect digital math and on the chip, side by side. |
| `xor_network.py` | Lesson 2 XOR network (A, B, output), digital and on the chip. |
| `sweep.py` | Experiments: changes one chip setting at a time and counts how often XOR gets learned, plus flash wear. Takes about 3 minutes. |
| `wear_and_healing.py` | A long "keep learning" run where the beach rule keeps changing, with and without healing. Part 2 adds heat drift in the neighbors of each healed cell. |
| `get_mnist.py` | Downloads the handwritten digit pictures (MNIST, 11 MB) into `data/`. Run it once. Not saved in git. |
| `chip_grid.py` | The same chip as `chip_parts.py`, but for a whole grid of weights at once, using numpy (see below). |
| `mnist_chip.py` | The big test: a 784 → 100 → 10 network reads handwritten digits, digital vs chip, then with wear, with and without healing. About 6 minutes. |
| `mnist_heat_drift.py` | Digits again, now each heal's heat makes the neighboring cells drift. Healing during training vs while idle. About 7 minutes. |
| `mnist_smart_healing.py` | Which cells to heal: every cell in turn, only cells the comparator flags (with spares), or flagged cells healed in place with no spares. About 12 minutes. |
| `mnist_no_converters.py` | Passing signals layer to layer with no converters: fixed offsets, random noise, a capacitor filter, deeper networks, sigmoid vs clamped ReLU, and finally the whole design together. About 15 minutes. |
| `mnist_uneven_pumps.py` | What if each pump's "up" packets are bigger than its "down" packets? Sweep the unevenness on the whole design, and try a calibration fix. About 12 minutes. |
| `mnist_depth.py` | How deep can a converter-free chip go? Better starting weights + skip connections, 4 to 16 layers, perfect math vs converter-free vs the whole chip. About 16 minutes. |
| `mnist_grow_prune.py` | A chip that rewires itself: a tiny controller grows new neurons when training is stuck and switches off connections that do nothing. Starts too small. About 7 minutes. |
| `attention_demo.py` | Part 2: "the cat sat on the mat because it was tired", and who "it" is, with the caps leaking over time. |

## How to run it in Codespaces

1. Open your Codespace for the repo (github.com/leolion1993/Deep_Learning_From_Scratch, then the green **Code** button, then the **Codespaces** tab, then your codespace).
2. This code is on a separate branch until you merge it. In the terminal at the bottom, type:
   ```
   git fetch origin claude/project-thread-mww8fc
   git checkout claude/project-thread-mww8fc
   ```
3. Go into the folder:
   ```
   cd sims/capacitor_chip
   ```
4. Run any file, for example:
   ```
   python weather_neuron.py
   python xor_network.py
   python attention_demo.py
   python wear_and_healing.py
   python sweep.py
   python get_mnist.py
   python mnist_chip.py
   python mnist_heat_drift.py
   python mnist_smart_healing.py
   python mnist_no_converters.py
   python mnist_uneven_pumps.py
   python mnist_depth.py
   python mnist_grow_prune.py
   ```
   If `mnist_chip.py` says `No module named 'numpy'`, type `pip install numpy` and try again.
5. When you're done, go back to your own branch with `cd ../..` and then `git checkout main`.

To try your own experiment, change a number at the top of `chip_parts.py` (for example
`leak_per_step = 0.01`) and run `xor_network.py` again.

## numpy in 2 minutes (used by `chip_grid.py` and `mnist_chip.py`)

The digit network has about 80,000 weights. Doing them one at a time with Python `for` loops, like
`chip_parts.py` does, would take hours. **numpy** is an add-on that does math on a whole table of
numbers in one go, about 100x faster. You only need a few pieces to read the code:

| Code | Meaning |
|---|---|
| `import numpy as np` | load numpy, and call it `np` for short |
| `a = np.zeros((3, 4))` | a table (numpy calls it an "array") of 3 rows x 4 columns, all 0 |
| `a + 1`, `a * 2` | math on every number in the table at once, no loop needed |
| `a[1, 2]` | row 1, column 2 |
| `x @ W` | inputs `x` go in on the rows of weight grid `W`, and each column adds up input x weight. That's Ohm + Kirchhoff for a whole layer, in one line. |
| `mask = a > 0.5` | a table of True/False, one for each number |
| `a[mask] = 0` | change only the numbers where `mask` is True |
| `np.where(mask, b, c)` | take from `b` where True, from `c` where False |

## What came out (results from the runs)

**Beach neuron:** the chip learned it perfectly, 8 of 8 days, same as digital. Weights ended close
to digital (sunny 11.1 vs 11.3, raining -11.4 vs -11.7). Each weight took about 130 flash pulses,
which is about 1.4% of a flash cell's lifetime (~10,000 writes).

**XOR (seed 3):** the chip got 4 of 4, same as digital. About 80 flash pulses per weight.

**The sweep (XOR, 20 random starts each).** Perfect digital math solves 14 of 20 at the normal setting.
The sweep only *counts* wear. Worn cells don't get worse there (see the wear section below).

1. **Nudge size matters most for wear.** With your lesson's learning rate of 0.5, one nudge is
   bigger than the overflow level, so almost every step fires a pulse: up, down, up, down
   ("ping-pong"). That's about 1,500 pulses per weight. At 0.2, one cell hit 10,477 writes, which is
   past the endurance limit. At 0.1 (with more epochs) the cap does its job, soaking up the wiggles,
   and it's about 130 pulses per weight. **Rule: one nudge must be much smaller than the overflow level.**
2. **The charge-pump packet size has to be small.** A nudge smaller than half a packet rounds to
   zero and is lost. With big packets (0.002 or 0.005) the hidden neurons' tiny nudges vanish, and the
   network solves only 9 to 12 of 20. With 0.0005 (200 packets per overflow) it solves 16 of 20.
3. **Leak has to be slow compared with how fast nudges arrive.** Losing 0.1% per step was fine
   (16 of 20). At 1% per step it broke (1 of 20), because the caps drained before they could overflow.
   So the cap must hold its charge for roughly 1,000 training steps or more.
4. **Overflow level has a sweet spot.** At 0.02, flash follows every wiggle (about 9,700 pulses per weight,
   cells worn out). At 0.3 the weights are too coarse (9 of 20). Around 0.1 was best.
5. **Sloppy flash pulses barely hurt.** Even 50% error on each pulse still solved 15 of 20, because
   training keeps correcting the errors. That's a big plus for learning *on* the chip.

The chip sometimes solved more runs than perfect digital (16 vs 14). That's probably the noise
acting like a small shake that knocks the network out of a stuck spot, but 20 runs is a small
sample, so don't read too much into it.

**Wear and healing (`wear_and_healing.py`).** Here worn cells really get worse: as a cell nears
its endurance limit its pulses get smaller and sloppier and it holds less, and at the limit a pulse
does nothing. The endurance is scaled down to 1,000 writes so it happens in a short run. The beach
neuron has to relearn a new rule every round, for 20 rounds.

- **No healing:** the worst cells reach 100% wear in round 7. The neuron still gets 8 of 8 through
  round 8, then drops to 3 or 4 of 8 days from round 10 on and never recovers. Stuck cells also make
  things worse: the comparator keeps firing pulses that do nothing, so writes balloon to about 78,000.
- **Healing:** 8 of 8 in every round. The worst cell never passes about 5% wear. It took 160 heals
  (one cell every 2,000 steps), and about 10,000 writes in total, including the copies into spares.
- Even healing one cell every 8,000 steps (40 heals in all) kept it at 8 of 8.

**Heat drift (part 2 of `wear_and_healing.py`).** Now each heal also warms the 2 cells next to it.
They lose some of their stored charge (made-up amount, 0% to 40% per heal), and their capacitors leak
extra. Average days right over the 20 rounds:

| Neighbor drift per heal | Heal during training | Heal while idle (end of round, right before the test) |
|---|---|---|
| 0% to 10% | 8.0 of 8 | 8.0 of 8 |
| 20% | 8.0 of 8 | 7.7 of 8 (worst round 6 of 8) |
| 40% | 7.9 of 8 | 6.5 of 8 (worst round 4 of 8) |

**Training cleans up the drift.** When healing happens while the chip is learning, the next few
nudges push the drifted weights right back, the same way they correct sloppy flash pulses. Healing
while idle is worse, because the drift sits there uncorrected until the next training round.
That's the opposite of what you'd guess. Idle looks safer because no nudges are in the caps, but a
chip that keeps learning can heal itself on the fly.

So a single spare per group, healed slowly in rotation, is enough to keep learning going forever in
this sim. The copy step is the only cost: it adds one write and a little copy error each time.

**Handwritten digits (`mnist_chip.py`).** A 784 → 100 → 10 network (79,510 weights) learns to
read MNIST digits in 3 passes over the 60,000 training pictures, then is tested on 10,000 pictures
it has never seen. For this network the flash step is 0.01 (about 200 steps across the weight
range, roughly an 8-bit weight), because its weights are much smaller than the beach neuron's.

| Version | Test pictures read correctly |
|---|---|
| Digital, perfect math | 97.33% |
| Chip (flash + capacitor) | 97.13% |
| Chip, wear on (endurance 1,000), no healing | 97.09% |
| Chip, wear on, healing | 97.10% |

- **The chip is only 0.2 points behind perfect math** on a real task, while learning directly in
  analog with noisy, imprecise flash pulses.
- **Wear is very uneven.** The average flash cell took about 55 writes, but the busiest took about
  4,000. Every one of the busiest cells is in the small **output layer** (10 neurons, 1,010 weights).
  No hidden-layer cell went past about 850.
- **Here wear barely hurt.** With endurance scaled to 1,000, 586 cells (0.4%) wore out, all in the
  output layer, and accuracy only dipped from 97.13% to 97.09%. A big network shrugs off a few dead
  cells. In 3 passes, healing had almost nothing to rescue. Healing does start to matter when a
  chip keeps learning for a long time, like in the beach test above.
- **Healing everything evenly is wasteful.** It took about 1.8 million heals, which added about
  7 copy writes per cell, to protect a few hundred busy cells. A smarter chip would heal only the busy
  cells, for example only the output layer, or any cell whose write counter passes a limit.

**Heat drift on the digits (`mnist_heat_drift.py`).** Same idea on the 79,510-weight network: wear on,
healing on, 2 passes. Each heal step heals 1 cell in every group of 16, so in an "idle" heal at the
end of a pass every cell gets healed about 4 times in a row. That means its neighbors are heated
about 8 times, with no training in between.

| Neighbor drift per heal | Heal during training | Heal while idle (end of pass) |
|---|---|---|
| 0% | 96.53% | (same) |
| 5% | 96.16% | 95.12% |
| 20% | 93.67% | 37.67% |

Same story, but stronger. During training, even 20% drift only costs about 3 points, because
learning keeps pulling the weights back. Healing a big batch of cells while idle with 20% drift
wrecks the network: all those small losses stack up, the weights shrink toward 0, and nothing
corrects them before the test. **Lesson: heal a little at a time while learning, or follow an idle
heal with a short burst of training to clean up.**

**Smarter healing (`mnist_smart_healing.py`).** No write counters at all. The write-and-check
comparator already compares a cell's current before and after every training pulse. If a pulse moved
the cell less than a quarter of a normal step, it "didn't take", which is what a worn cell does, so
that cell gets flagged. Every group gets the same single spare, because a multipurpose chip can't know
ahead of time which cells will be busy. The comparator finds the worn cells wherever they are.
Setup: wear on (endurance 1,000), 5% heat drift, heal during training, 3 passes.

| How cells are healed | Accuracy | Heals | Total writes | Worn out at end |
|---|---|---|---|---|
| No healing | 96.87% | 0 | 8.4 million | 598 |
| Rotate: every cell in turn, with spares | 96.68% | 1,788,980 | 11.2 million | 0 |
| Flagged by comparator (below 25% of a step), with spares | 96.93% | 22,252 | 8.6 million | 0 |
| Flagged by comparator (below 35% of a step), with spares | **97.11%** | 41,908 | 8.4 million | 0 |
| Flagged, healed **in place, no spares** (25%) | 20.68% | 94,635 | 25.4 million | 118 |
| Flagged, healed in place, no spares (35%) | 43.17% | 197,622 | 34.0 million | 557 |

- **The comparator check works.** It needs about 40 to 80 times fewer heals than rotating, wastes
  no extra writes, wears nothing out, and gives the best accuracy. Cells get flagged at about 11%
  wear, which is early. That's because pulse noise sometimes makes a healthy pulse look weak. The
  flag level trades early heals against missed worn cells.
- **Spares are needed.** Healing in place throws away the weight that cell had learned. A busy cell
  can hold a weight that took hundreds of pulses to learn, and learning it back takes hundreds more
  pulses. Those pulses wear cells out again, which causes more heals, which cause more relearning.
  It runs away: writes triple and accuracy collapses. The spare costs 1 extra cell per 16 (about 6%)
  plus a switch to swap it in, and in return no learned value is ever lost.

**No converters (`mnist_no_converters.py`).** With converters (like Mythic), each layer's output is
turned into 8-bit digital numbers and back into clean voltages for the next layer. With **no
converters**, each layer's analog squash amp drives the next layer directly. Every amp has a **fixed
offset and gain error** (the same every time), and every signal has **random noise** (different every
time). The optional **capacitor filter** averages 16 readings, which makes random noise 4x smaller
but each layer 16x slower. All the noise numbers are placeholders. These runs use plain-number
weights so they're fast, and they only test the signal path. 2 passes of training.

| Hidden layers | Ideal | Converters | No conv, trained digital then copied | No conv, trained on chip | No conv, on chip, + cap filter |
|---|---|---|---|---|---|
| 1 | 96.9% | 96.9% | 96.2% | 96.6% | 96.6% |
| 2 | 96.7% | 96.3% | 96.0% | 95.5% | 96.0% |
| 3 | 94.6% | 95.2% | 94.5% | 94.8% | 95.4% |
| 4 | 71.4% | 58.1% | 60.7% | 79.0% | **91.2%** |

Turning all noise and offsets up or down (3 hidden layers):

| Noise × | Converters | No conv, trained digital | No conv, trained on chip | + cap filter |
|---|---|---|---|---|
| 0.5 | 95.2% | 94.7% | 95.4% | 95.4% |
| 1 | 95.2% | 94.5% | 94.8% | 95.4% |
| 2 | 94.6% | 91.0% | 59.5% | 94.8% |
| 4 | 95.0% | 43.6% | 10.3% | 94.7% |

- **At normal noise, no converters works.** It's within about 1 point of converters at 1 to 3 hidden
  layers, and with the cap filter it ties or beats them.
- **The capacitor filter is the key piece.** As noise grows, the filter keeps the converter-free chip
  level with converters (94.7% vs 95.0% at 4x noise), while without it accuracy collapses.
- **Too much noise while training can break training itself** (59.5% and 10.3% at 2x and 4x). The
  random wobble swamps the small nudges. Filtering fixes that too.
- **4 layers is hard for this simple sigmoid network** even in perfect math (71% after 2 passes,
  because blame fades going backwards through many sigmoids). Oddly, the noisy on-chip versions did
  better there, probably because the noise helped shake training loose. Deeper networks will need a
  better squash (like ReLU) and more training, which is a good next step.

**Clamped ReLU squash (part 3).** Instead of the sigmoid curve, each neuron uses a **clamped ReLU**:
0 below 0, a straight line from 0 to 1, and flat at 1. On a chip that's a current mirror that only
passes current one way (the 0 part) and runs out of supply current at the top (the clamp). Its slope
is just 1 or 0, so backprop's blame only needs a switch: "was this neuron in its straight part?"
It needs smaller nudges (learning rate 0.01).

| Hidden layers | Ideal | Converters | No conv, trained on chip | + cap filter |
|---|---|---|---|---|
| 2 | 96.2% | 96.0% | 95.5% | 95.1% |
| 4 | 93.2% | 94.3% | 93.2% | 94.2% |
| 6 | 93.5% | 92.8% | 90.6% | 89.6% |
| 8 | 11.4% | 9.8% | 10.5% | 11.4% |

- **ReLU goes much deeper than sigmoid.** At 4 layers it reaches 93 to 94% (sigmoid: 58 to 91%),
  and converter-free with the filter matches converters.
- **6 layers still works,** but the converter-free versions start falling behind (about 90%).
- **8 layers fails everywhere, even in perfect math.** That's a training-recipe problem, not a chip
  problem. Starting weights and nudge sizes need to be chosen per layer for very deep networks
  (a smaller learning rate got perfect math to 85%). Fixing the recipe is a good next step.

**The whole design together** (part 4): flash + capacitor weights, no converters, 2 hidden layers,
trained on chip, cap filter, wear on (endurance 1,000), comparator-flagged healing with 1 spare per
16 cells, and 5% heat drift. Now that uneven pumps with trim-cell calibration are part of the standard design (all the standard
settings live in `use_standard_design()` in `chip_grid.py`), the result is **96.45%** test accuracy,
with 0 worn-out cells out of 179,220, 39,587 heals (cells were flagged at about 11% wear), and about
49 writes per cell on average.

**Uneven charge pumps (`mnist_uneven_pumps.py`).** Each pump pushes charge up with one transistor and
down with another, so "up" packets can be bigger than "down" packets. Then the up and down nudges a
busy weight gets no longer cancel, and the weight creeps. The sweep uses the whole design (no
converters, flash + capacitor weights, wear, flagged healing with spares, heat drift, cap filter,
2 hidden layers, 2 passes). "Up X% stronger" means chip-wide X%, plus a random X% for each pump.

| Up packets vs down packets | Accuracy | Heals |
|---|---|---|
| Even | 96.40% | 39,653 |
| Up 2% stronger | 96.40% | 45,442 |
| Up 5% stronger | 96.02% | 62,242 |
| Up 10% stronger | 94.31% | 73,265 |
| Up 20% stronger | 93.48% | 80,747 |
| Up 10% stronger, **calibrated** | **96.59%** | 39,971 |
| Up 20% stronger, **calibrated** | **96.46%** | 39,209 |

- **Small unevenness (2%) does nothing.** Training corrects the creep as it goes.
- **Past about 5% it starts to hurt,** and it also wears flash faster. The creep makes extra
  overflow pulses, so heals went up by 60% to 100%. Calibrated chips are back to normal.
- **Calibration fixes it completely.** At power-on, each synapse pumps the same number of packets
  up and down, and its own comparator checks whether the cap came back to the middle. A trim, stored
  in one more flash cell so it stays analog, adjusts the down-pump until it does. With a 0.5% leftover
  error, even 20% unevenness gives the same accuracy as perfect pumps. The cost is one extra flash
  cell per synapse and a short calibration routine that reuses parts the synapse already has.

**How deep can it go? (`mnist_depth.py`).** Two standard tricks fix the deep-training problem from
above:
- **Better starting weights (He initialization):** each layer's starting weights are scaled to its
  number of inputs, so signals don't fade or blow up as they pass through the layers.
- **Skip connections:** each hidden layer *adds* its result onto its input instead of replacing it.
  Signals and blame get a straight shortcut through the whole stack. On the chip that's just joining
  two currents on one wire.

Clamped ReLU, 2 passes. "Whole chip" is the full standard design.

| Hidden layers | Perfect math | Converter-free | Whole chip | Worn-out cells |
|---|---|---|---|---|
| 4 | 95.2% | 95.7% | 96.1% | 0 |
| 8 | 95.4% | 95.9% | 96.1% | 0 |
| 12 | 94.9% | 95.3% | 95.5% | 0 |
| 16 | 93.8% | 95.2% | **96.4%** | 0 |

- **No depth limit showed up through 16 layers.** With skip connections and the cap filter, noise
  doesn't pile up, because each layer only adds a small correction on top of a signal that passes
  straight through.
- **The noisy chip did slightly better than perfect math at every depth.** Don't read this as "noise
  is good" in general. With only 2 passes of training, a little noise acts like a shake that helps
  training (a known effect, used on purpose in digital training too). With longer training, perfect
  math would likely catch up.
- The real limit is still out there. Next steps would be more layers, wider layers, or turning the
  noise up until it breaks.

**A chip that rewires itself (`mnist_grow_prune.py`).** The controller has two levels, and both are
digital and tiny. Each tile has a little **state machine** for routine local jobs like heal swaps. One
small **chip-level processor** (a microcontroller) handles the rare big decisions: the routing table,
calibration, heal scheduling, the learn switch, and growing and pruning. It never sees the data. It
only gets yes/no flags from comparators the chip already has ("wrong answer", "neuron pinned at its
clamp", "weight at its flash limit", "weight near zero"), and it sends back settings like "connect
column 37".
- **Grow:** if training is still above 10% wrong and stopped improving, or neurons are pinned, or
  weights are at their limit, the controller wires in 5 spare columns. Their outgoing weights start at
  0, so nothing that already works is disturbed.
- **Prune:** a weight that's near zero at 3 checks in a row gets switched off. New neurons get a
  grace period.

Whole standard design, no converters, clamped ReLU, 1 hidden layer, 3 passes, a pool of 100 columns:

| Network | Accuracy | Neurons | Weights in use | Grow events | Pruned |
|---|---|---|---|---|---|
| Fixed 100 neurons | 96.43% | 100 | 79,510 | 0 | 0 |
| Stuck at 10 neurons | 89.61% | 10 | 7,960 | 0 | 0 |
| **Starts at 10, grows + prunes** | 94.93% | 70 | 50,891 | 12 | 4,769 |

- **It grew itself to a sensible size.** It added 5 neurons at a time while it was stuck and stopped
  at 70, about 90,000 pictures in, once it was good enough. It ended up with 36% fewer weights than
  the fixed network, and about 5 points better than staying small.
- **It was 1.5 points behind the fixed 100.** Neurons added late get less training time. Growing
  earlier or faster, or training a bit longer after the last growth, would likely close the gap.
- **The rules are rules of thumb, and they matter.** With a stricter target (5% wrong), it never felt
  done and grew to all 100 columns. A key signal was output weights hitting their flash limit, which
  made it grow even when the error looked fine. Tuning these rules is real research, and the sim makes
  it easy to try.

**Attention:** fresh caps pick "cat" at 90% (digital: 86%), and the same grid picks "mat" for
"...it was flat". As the caps leak, the pick blurs: 85% after 100 microseconds, 60% after 500,
33% after 1000, and a coin flip by 3000. A sentence takes far less than 100 microseconds to
process, so leak is harmless there, and after about 10 ms the grid has cleared itself for free.

## What this sim does NOT model (yet)

- Real circuit physics (voltages, transistor curves, temperature). Everything is in weight units,
  and all values are placeholders until the draft design is settled.
- How the chip computes the backward blame for hidden neurons. It's assumed to exist.
- How long a heal takes, or heat reaching cells further than one step away.
- Pumping once per picture. The digit test sends each batch of 10 pictures' nudges to the pumps
  together, to run faster.
- Speed and energy. A next step could add time per step and energy per pulse.
