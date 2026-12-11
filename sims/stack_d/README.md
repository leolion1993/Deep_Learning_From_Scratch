# Stack D: leo's simplified brain-like chip, stage 1

This folder tests **Stack D**, the simpler brain-style chip leo designed on 2026-12-11.
No backprop and no random feedback wires. Just switches, capacitor neurons, timing, and one dopamine wire.
The question: **how well can it learn to read handwritten digits with only those parts?**
The answer and all the numbers are in [RESULTS.md](RESULTS.md).

Claude wrote this code (an exception to the "leo types it" rule) so leo can review it.
**All physical numbers are made up** but sensible. Charge is counted in "packets": one switch
passes one packet for one spike.

## The design being tested

- **Synapse = 26 identical on/off switches.** Strength = how many are on (0 to 26).
- **Neuron = a leaky capacitor.** It fills up, leaks a little every step, fires a spike at its threshold, then empties.
- **Input: brighter = earlier.** Every pixel's line spikes once per picture. White pixels spike first;
  black ones spike at the very end, as the capacitors are being emptied, so they add no charge.
- **Feature layer (rule 1, switch STDP).** Nothing changes unless the neuron fires. When it fires, inputs
  that spiked *before* it turn a switch **on** and inputs that spiked *after* it turn a switch **off**.
  Each of those is a **coin flip**: only a share of them (the "coin chance", 0.3) actually flip.
- **Drain neuron.** It is a standard neuron whose packets *empty* capacitors, with fixed synapses. It listens to the whole
  feature layer and drains everyone as soon as one neuron fires. First to fire wins.
- **Homeostasis.** A neuron's threshold goes up a little each time it fires and slowly leaks back. Busy neurons calm down
  and quiet ones get a turn.
- **Answer lines (dopamine).** 10 output neurons (one per digit) with their own drain neuron. The first one to fire is the answer.
  One dopamine wire for the layer: D = (1 if right, 0 if wrong) minus the usual rightness. A synapse whose feature neuron fired
  before its output neuron fired is "tagged", and it flips a switch up (D > 0) or down (D < 0) on a coin flip.

What had to be added or changed to make it work is listed in RESULTS.md under "What I had to add".

## The files

| File | What it does |
|---|---|
| `stack_d.py` | All the chip parts and the learning rules. All settings are at the top in `default_settings()`. Nothing runs on its own. |
| `run_stage1.py` | Runs the experiments and adds one line per run to `results.txt`. |
| `get_mnist.py` | Downloads the digit pictures (11 MB) into `data/`. Run it once. They aren't saved in git. |
| `RESULTS.md` | What came out, in plain words. |
| `results.txt` | The raw numbers from every run (one line per run). |

## How to run it in Codespaces

1. Open your Codespace for the repo (github.com/leolion1993/Deep_Learning_From_Scratch, then the green **Code** button,
   the **Codespaces** tab, and your codespace).
2. If this isn't merged yet, switch to its branch. In the terminal at the bottom, type:
   ```
   git fetch origin claude/project-thread-iw0do5
   git checkout claude/project-thread-iw0do5
   ```
3. Go into the folder and download the pictures once:
   ```
   cd sims/stack_d
   python get_mnist.py
   ```
4. Run a group of experiments, for example:
   ```
   python run_stage1.py sizes
   ```
   The groups are listed at the top of `run_stage1.py`: `sizes` (100, 400, 1600 neurons, about 5 minutes), `coin`, `pure`,
   `adaptive`, `gate`, `dopamine`, `timing`, `grace`, `budget`, `size`, `seed1`, and the slow ones `long` and `big15`. If it says `No module named 'numpy'`, type `pip install numpy` and try again.

## What you'll see

```
=== 400 feature neurons, 3 passes ===
    pass 1:  20000 pictures, dopamine answer right on last 2000:  18.6%  (6 s)
    ...
    RESULT (58 s):
      dopamine answer lines (all on chip): ...
      post-hoc labels (computer reads features): ...
      perfect digital readout of the same features: ...
      feature spikes per picture: ...
      switch flips per synapse: ...
```

- **pass**: one trip through all 60,000 training pictures. The last pass only trains the answer lines; the features are frozen.
- **dopamine answer lines**: the score on the 10,000 test pictures when the chip answers by itself.
- **post-hoc labels**: a computer looks at which digit each feature neuron fires for and labels it. This is how
  Diehl & Cook (2015) scored their network, so it's the fair comparison with them.
- **perfect digital readout**: the best a normal computer layer could do with these features. A reference only.
- **feature spikes per picture**: how busy the feature layer is (sparsity).
- **switch flips per synapse**: wear on the switches over all training.
- **flip-flops**: the share of flips that undo that synapse's previous flip.

## One simplification to know about

Pictures run **16 at a time** (`batch=16`) to make it fast, and the thresholds are updated after each group of 16.
Switches still flip after every single picture. A real chip would do one picture at a time.

## Stage 2 ("v2"): rules 2 and 3

`stack_d2.py` adds leo's stage 2 design on top of `stack_d.py`: floating switch budgets per neuron, a wider "before" window,
20-30 switches per synapse from one fixed chip-wide pool, pruning, rerouting to "near-miss" neurons, recycling idle neurons,
and the option of dopamine only setting the coin chance. Each piece has an on/off setting at the top of `stack_d2.py`.
Run it with `python run_stage2.py v2b_400` (the groups are listed at the top of `run_stage2.py`).
Results are in [RESULTS_STAGE2.md](RESULTS_STAGE2.md) and `results_stage2.txt`.

The extra numbers printed for v2:
- **synapses still connected**: share of input slots that are wired (pruning cuts, rerouting adds).
- **switches per connected synapse**: floats between 20 and 30; the chip-wide total never changes.
- **spare switches in the pool**: switches freed by pruning and not yet reused.
- **pruned / rerouted / recycled / switch moves**: how often each structural rule acted.
- **budgets**: the on-switch budget of the 10%, 50% and 90% neuron.
