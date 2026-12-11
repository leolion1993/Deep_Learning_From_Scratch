# Stack C: brain-style spiking chip, feasibility test

This folder tests **Stack C**, the brain-style chip design leo worked out on 2026-12-11.
The question: **can it learn to read handwritten digits on its own, using leo's learning recipe?**
The answer and all the numbers are in [RESULTS.md](RESULTS.md).

Claude wrote this code (an exception to the "leo types it" rule) so leo can review it.
**All physical numbers are made up** but in a sensible range. Everything is in "packets"
(one switch letting through one packet of charge for one spike), not real volts or amps.

## The design being tested

- **Neuron = a capacitor** that fills up, leaks a little every time step, and **fires a spike**
  when it reaches its threshold, then empties. ("Leaky integrate-and-fire".)
- **Synapse = 26 identical on/off switches.** When the input spikes, each switch that's on
  drips one packet into the neuron. Strength = how many are on (0 to 26). Default switch: binary RRAM.
- **80% exciting, 20% draining neurons.** The sign belongs to the sending neuron, never the synapse.
- **Inputs:** each pixel gets an **ON line** (spikes when bright) and an **OFF line** (spikes when dark).
  Both are exciting.
- **Feedforward inhibition (FFI):** one extra draining neuron per layer listens to everything coming
  in and cancels the "everything is on" push, so a neuron only fires for *its* pattern.
- **Learning (leo's recipe):** each output neuron gets one right/wrong wire. Wrong + fired = too high,
  turn a switch off. Wrong + quiet = too low, turn one on. Hidden neurons mix the output wires through
  **fixed random +/- signs** (feedback alignment). A synapse steps one switch only if its input was
  active, its neuron's hint isn't zero, and a coin flip says yes.

## The files

| File | What it does | Time |
|---|---|---|
| `stack_c.py` | All the chip parts: input lines, switches, capacitor neurons, FFI, the learning rules, the report. All settings are at the top in `default_settings()`. Nothing runs on its own. | |
| `get_mnist.py` | Downloads the digit pictures (11 MB) into `data/`. Run it once. Not saved in git. | 10 s |
| `mnist_stack_c.py` | **The main test.** leo's recipe exactly as designed, then with two cheap add-ons. | 6 min |
| `compare_rules.py` | leo's recipe vs node perturbation vs reward-only, same chip. | 5 min |
| `backprop_upper_bound.py` | The "cheating" best case: the same spiking network trained by a big computer (surrogate-gradient backprop), then copied onto 26 switches. | 2 min |
| `switch_count_sweep.py` | Same recipe with 26, 52, 104 and 260 switches per synapse, to see why it stalls. | 6 min |
| `extras.py` | 26 equal switches vs 5 binary-weighted switches (1, 2, 4, 8, 16), with and without mismatch; 80/20 neurons vs plain +/- synapses. | 10 min |
| `RESULTS.md` | What came out, in plain words. | |

The times are for one run on a 4-core machine. Codespaces may be slower.

## How to run it in Codespaces

1. Open your Codespace for the repo (github.com/leolion1993/Deep_Learning_From_Scratch, then the
   green **Code** button, then the **Codespaces** tab, then your codespace).
2. This code is on its own branch until you merge it. In the terminal at the bottom, type:
   ```
   git fetch origin claude/project-thread-hdi2s8
   git checkout claude/project-thread-hdi2s8
   ```
3. Go into the folder and download the pictures once:
   ```
   cd sims/stack_c
   python get_mnist.py
   ```
4. Run any test, for example:
   ```
   python mnist_stack_c.py
   ```
   If it says `No module named 'numpy'`, type `pip install numpy` and try again.
5. When you're done, go back with `cd ../..` and then `git checkout main`.

## What you'll see

Each experiment prints lines like:

```
=== 1. leo's recipe, exactly as designed (3 passes) ===
    after  20,000 pictures: quick test  46.9%
    ...
    RESULT: 75.99% of the 10,000 test digits right after 180,000 training pictures (75 s)
    switch flips per synapse: layer 1: 35.1, layer 2: 145.9
    spikes per picture: inputs 3015, layer 1: 2488, layer 2: 8
    charge packets per picture (energy stand-in): 8.95 million
```

- **quick test**: the score on 2,000 test pictures the chip has never seen, checked during training.
- **RESULT**: the final score on all 10,000 test pictures.
- **switch flips per synapse**: how many times, on average, each synapse's switches changed during
  training. This is the wear on the switches. Layer 1 = input to hidden, layer 2 = hidden to output.
- **spikes per picture**: how busy each layer is. Fewer spikes = less energy.
- **charge packets**: every packet is one switch passing charge for one spike. Our stand-in for energy.

## Trying your own experiment

Open `stack_c.py`, find `default_settings()` near the top, and change one number, for example
`hidden=[400]` (more hidden neurons) or `units=52` (more switches per synapse). Then run
`python mnist_stack_c.py` again.

## Two simplifications to know about

- **Pictures are simulated 20 at a time** (`batch=20`) to make it fast. The coin flips for those 20
  are added up before any switch moves. A real chip would do one picture at a time. This makes the
  simulation slightly kinder than the real chip.
- **Power-on trims.** At start-up each neuron's threshold and each FFI synapse are set once from 300
  sample pictures, like Stack A's calibration trim. They aren't changed afterwards (except that the
  FFI synapse learns like any other synapse).

## numpy in 2 minutes

numpy is an add-on that does math on a whole table of numbers in one go. You only need a few pieces:

- `np.zeros((3, 4))` makes a table of zeros with 3 rows and 4 columns.
- `a @ b` multiplies two tables the "matrix" way: each row of `a` times each column of `b`, added up.
  `spikes @ W` = for every neuron, add up the charge from every input line that spiked. That's one
  line of code for a whole layer.
- `a.T` flips a table on its side (rows become columns).
- `a.sum(1)` adds up along each row. `a.mean(0)` averages down each column.
- `(v >= th)` gives a table of True/False; `.astype(np.float32)` turns that into 1.0 / 0.0.
- `np.clip(k, 0, 26)` keeps every number between 0 and 26.
