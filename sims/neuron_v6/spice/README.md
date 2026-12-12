# SPICE model of the single switch neuron (neuron_v6)

These files build leo's neuron from real transistors (the SkyWater 130 nm open
models) and run it in ngspice. Only leo's 6 rules are built, with no learning.
See `../neuron.py` for the Python version.
Circuit picture: `results/neuron_schematic.png`. Numbers: `RESULTS.md`.

## Setup (once)
    bash setup.sh            # installs ngspice + downloads the transistor models

## Files
| File | What it does |
|---|---|
| `lib/neuron.spice` | the circuit blocks: input line, comparator, core, threshold, leak bucket, output tap |
| `build.py` | writes the circuit for one or more neurons, plus the tick timing (1 tick = 1 us) |
| `spice.py` | runs ngspice from Python and reads the answers back (reused from `sims/spice`) |
| `part1_parts.py` | measures each part: charge per line, leak, comparator offset, noise |
| `part2_neuron.py` | the whole SPICE neuron next to the Python neuron on the demo inputs |
| `part3_reliability.py` | neuron-to-neuron spread and noise for each base threshold |
| `kick_test.py` | leo's idea 1: the comparator's nudge as the threshold step (it doesn't work) |
| `tap_test.py` | leo's idea 2: sip the step from the output pulse (it works; now the default) |
| `line1_test.py` | leo's idea 3: a 1-transistor input line |
| `rline_test.py` | leo's idea 4: 1 switch + series resistor input line |
| `draw_schematic.py` | draws `results/neuron_schematic.png` |
| `indiveri/indiveri.py` | Indiveri's published DPI adaptive neuron (Chicca 2014 Fig. 2) with leo's 100 switch lines as input |
| `indiveri/test.py` | Q1-Q3 + 30 mismatched neurons for it (`results/indiveri_output.txt`) |
| `indiveri/proto.py` | the same neuron fed by an ideal current, as published |
| `draw_schematic_indiveri.py` | draws `results/neuron_schematic_indiveri.png` |

## Reused from `sims/spice` (PR 3)
This folder reuses the tool setup (sky130 sparse clone, `.spiceinit`, gmin 1e-18) and
the mismatch method (a random threshold shift per transistor). It also reuses the
5-transistor P-input comparator, the current-steering idea for the input lines, and
the 100 fF cap size as starting points.

## Ideal (not transistors yet)
The tick timing pulses, the latch that holds the comparator's answer, and the
FIRE driver. The caps are ideal, so cap-to-cap mismatch is not modeled.
