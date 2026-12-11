# SPICE: the chip's circuits, transistor by transistor

The Python simulation in `sims/capacitor_chip/` treats the chip's parts as math
with made-up numbers ("a pump is about 10% off", "noise is about 0.05").
This folder builds the same parts out of **real transistors** and asks a circuit
simulator what they actually do. The answers replace those made-up numbers.

> **Honest warning.** These are AI-drawn first drafts, not a finished chip design.
> They run and give believable numbers, but an analog chip designer should review
> them before anyone trusts them. In particular: the flash cells are *modeled*
> (open process kits don't include flash), there is no layout (the area is a careful
> count, not a drawing), and only the "typical" corner at room temperature is tested
> (plus one leak test at 85 °C).

Claude wrote this code (an exception to the "leo types it" rule), like the Python sim.

## The tools (all free)

- **ngspice**: a circuit simulator. You give it a list of parts and which wires
  connect them (a "netlist"). It solves Ohm's and Kirchhoff's laws plus the
  transistor equations, millions of times, and tells you every voltage and current.
- **SkyWater 130 nm (sky130)**: an open-source set of transistor models from a
  real chip factory. "130 nm" is the size of the smallest transistor gate. Old by
  phone-chip standards, but real, open and free. Mythic used 40 nm.
- **Python** runs ngspice for us, reads its answers and prints them in plain words.

## The three parts

| File | What it builds | Picture |
|---|---|---|
| `part1_synapse.py` | One weight: the capacitor, the up/down charge pumps, the trim + power-on calibration, the comparator (overflow), leakage, and the transistor that adds the cap's share to the weight. About 10 minutes. | [diagrams/synapse.svg](diagrams/synapse.svg) |
| `part2_column.py` | One neuron: 16 (and 64) flash cells on plus/minus columns, the column regulators, plus-minus, clamped ReLU, filter cap, output buffer. Accuracy, ReLU curve, mismatch, speed, energy, noise. About 10 minutes. | [diagrams/neuron.svg](diagrams/neuron.svg) |
| `part3_network.py` | A tiny 2-layer network (2 inputs + bias, 8 hidden, 1 output) that decides "is this point inside a circle?", with the hidden layer wired straight into the output layer. No converters. About 6 minutes. | [diagrams/network.svg](diagrams/network.svg) |
| `area.py` | How much chip area one weight takes, from the device sizes above and the sky130 layout rules. 130 nm and a 40 nm estimate. Instant. | |
| `RESULTS.md` | All the measured numbers, and which Python placeholders they replace. | |

Helpers: `spice.py` (runs ngspice from Python), `chip.py` (pieces parts 2 and 3 share),
`lib/blocks.spice` (every circuit block, with comments: **read this one** to see the
actual circuits), `lib/sky130_mini.spice` (loads the transistor models), `setup.sh`.

Every netlist a script runs is saved in `results/netlists/` (open the `.cir` files to
see exactly what was simulated). Plots go in `results/`.

## How to run it in Codespaces

1. Open your Codespace (github.com/leolion1993/Deep_Learning_From_Scratch, green
   **Code** button, **Codespaces** tab, your codespace).
2. This is on its own branch until you merge it. In the terminal at the bottom:
   ```
   git fetch origin claude/project-thread-gxee2w
   git checkout claude/project-thread-gxee2w
   cd sims/spice
   ```
3. Install the tools, once (about 2 minutes, downloads ~25 MB of transistor models):
   ```
   bash setup.sh
   ```
4. Run any part:
   ```
   python part1_synapse.py
   python part2_column.py
   python part3_network.py
   python area.py
   ```
5. To see a plot, click it in the file list on the left (`results/part2_column.png`).

## SPICE in 2 minutes

A netlist is a list of parts, one per line. Each part names the wires it touches:

```
Vdd vdd 0 1.8                  a 1.8 V battery from wire "vdd" to ground ("0")
C1 cap 0 100f                  a 100 femtofarad capacitor from "cap" to ground
Xs1 cap up_b su vdd pmos W=0.42 L=0.15
                               a P transistor: drain=cap, gate=up_b, source=su,
                               body=vdd, 0.42 um wide, 0.15 um long
```

Then you say what to simulate: `op` (just settle, give me the voltages),
`dc` (sweep a battery and record), `tran` (play time forward, like a video),
`noise` (add up the random noise of every part). That's all there is.
`lib/blocks.spice` starts with a longer cheat sheet.

## What we learned, in plain words

Full numbers are in [RESULTS.md](RESULTS.md). The big ones:

1. **The design works at the transistor level.** Pumps move small, steady packets;
   the comparator catches overflow; the plus/minus columns, ReLU and clamp behave;
   a 2-layer network with no converters gets 90% right where perfect math gets 98%.
2. **Real mismatch is about what the Python sim guessed, sometimes worse.** Pump
   up/down unevenness came out around 10% average with 7 to 12% random spread (Python
   used 5% + 5%). Neuron gain spread came out ~24% (Python 10%), offset ~0.17 (Python 0.3).
   Copying perfect-math weights onto a mismatched chip drops the network to 62%. That
   is exactly why on-chip learning matters.
3. **Calibration helps, but needs many up/down pairs.** The comparator's own offset
   gets divided by the number of pairs in the test.
4. **A new effect the Python sim doesn't have: "pull to the middle".** Every pump pulse
   tugs the cap a little back toward its middle (a tiny wire inside the pump shares its
   charge). It acts like a leak that only happens while learning.
5. **Leak is small at room temperature, real when hot.** Seconds-scale at 27 °C,
   about 0.3 s for the full window at 85 °C.
6. **The cap's share of the weight is too strong** with an affordable transistor:
   a full cap window is worth ~7 flash steps, not 1. Cheapest fix: feed that transistor
   from a second row wire at 1/7 of the input voltage.
7. **Energy is ruled by the neurons' fixed bias currents, not the flash cells.** About
   130 fJ per multiply-add for a 64-row column, better with longer columns.
8. **Area: about 60 um^2 per weight at 130 nm** with the fixes (138 as simulated), and
   18 to 60 at 40 nm depending on how small the cap can get. Much bigger than our
   early 7.6 um^2 guess. The cap and the analog transistors dominate.
