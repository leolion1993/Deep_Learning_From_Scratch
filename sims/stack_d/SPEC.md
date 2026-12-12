# Stack D core spec (leo, 2026-12-12)

One page. This is the whole design. Anything the simulation needs beyond it is flagged in RESULTS_STAGE3.md.

## Parts
Only three kinds: **switch**, **capacitor**, **coin**. Every synapse flips its own coin (its own randomness), but
chances are shared (one "chance" wire for a group of synapses).

## Synapse
- A bank of switches. **Weight = switches on** (changes fast).
- **Switch count floats from 1 to 100** (start about 26). A synapse that stays full and is still being pushed up gains a switch.
  Idle switches go back to a **reserve pool**. Chip-wide totals of switches, synapses and neurons are fixed.

## Neuron
- **Charge capacitor**: leaks, fires at its threshold, then empties.
- **Short-term threshold capacitor**: rises a little with each spike and leaks back over a few pictures.
  There is **no long-term threshold** store.
- Every neuron is either **push** (fills capacitors) or **drain** (empties them).

## Chip layout
- **Blocks (tiles)** with a crossbar inside. **Several drain neurons per block**; which neurons a drain neuron
  covers (its group) is set by wiring. Routing between blocks is wiring (in the sim, a connectivity map).

## Competition and balance
- **Drain groups**: in each group the first few neurons to fire win (short drain delay; start with 3-5 winners in all).
- **Drain synapses learn balance** (Vogels et al. 2011 style), replacing the long-term threshold:
  - the target neuron fires → small coin chance to **add** a drain switch;
  - the drain fires but the target stays quiet → smaller chance to **remove** one.
  - The ratio of the two chances sets each neuron's target firing rate.

## Learning
- **Rule 1 (switch timing)**: when a neuron fires, inputs that spiked before it (with the wider "before" window
  from stage 2) → switch on; inputs that spiked after → switch off. Coin flip on each.
- **One on, one off** (part of rule 1, added 2026-12-12): every switch turned on is matched by one turned off among
  that neuron's unhelpful ("after") synapses, so each neuron's total of on-switches stays constant (like synaptic scaling).
- **Coin with a floor** (dopamine): push synapses' coin is **boosted after a correct answer**; no-go drain synapses'
  coin is **boosted after a wrong answer**; otherwise everything learns at the floor chance (features always learn,
  even without a label).

## Answer lines
- **Push synapses** from the feature neurons learn the names.
- Each answer line has its **own no-go drain neuron** (a drain group of one, with learnable inputs) that learns to block wrong answers.
- A new label gets a new answer line (MNIST: 10).

## Growth and recycling: one rule at three scales
- **Grow where a working part is full and still pushed**:
  - a full synapse gains a switch;
  - a neuron whose helpful synapses are all maxed gains a synapse, wired to an input that is active when it fires;
  - a full, busy group gains a neuron.
- **Idle parts are released to the reserve** on a slow coin. New parts get a grace period. This catches parts used
  "rarely" as well as "never".

## Depth
- When the same few winners keep firing together, a **reserve neuron is placed above them**, listening loosely
  through rule 1. If it starts firing reliably, it is **committed**.

## Build order
1. Core + learned-balance drain groups + no-go drains, one feature layer.
2. + growth and recycling.
3. + emerging depth (second layer).

Each step is compared with v2b (87.5% / 90.4% / 88.5% at 400 / 1600 / 6400 feature neurons).
