# Results (first SPICE run, 2026-12-11)

SkyWater 130 nm, typical corner, 27 °C unless noted, ngspice 42. Full printouts are in
`results/part1_output.txt`, `part2_output.txt`, `part3_output.txt`, `area_output.txt`.
AI first drafts: numbers to review with an analog designer, not final.

## Design choices these numbers depend on

| Thing | Value | Why |
|---|---|---|
| Supply | 1.8 V | sky130 core transistors |
| Synapse cap | 100 fF, middle at 1.4 V, overflow at ±0.1 V | 1.4 V keeps the cap-read transistor linear (at 1.2 V it was 7.7x lopsided) |
| Pump | 5 nA for 40 ns = 2 mV packet, 50 packets per overflow | smaller packets (0.5 mV, 200 per overflow) got eaten by charge sharing, see below |
| Pump style | current steering (sources always on, switches steer into cap or a "dump" wire) | switching the sources on and off gave packets 2-4x the intended size |
| Inputs | row voltage = 0.5 V + 0.1 V x input | columns held at 0.5 V |
| Flash cell (modeled) | N transistor W 0.42 L 4 µm, read at 1.5 V; stored charge = threshold shift | 641 nA at weight 2, input 1 |
| Neuron | 2 column regulators, current mirrors, double-ReLU clamp, 312 kΩ + filter cap, buffer | output in the same voltage format as the inputs |

## Numbers for the Python sim's placeholders

Suggested only. **The Python defaults were NOT changed** (leo decides).

| Python setting | Placeholder | SPICE says | Notes |
|---|---|---|---|
| `pump_mismatch` (packet size spread) | 0.10 | **0.05** | 16 synapses, real mismatch |
| `pump_up_bias` | +0.05 | **-0.10** | down packets are *bigger* than up |
| `pump_up_spread` | 0.05 | **0.08** | random part, per synapse |
| `pump_trim_error` (after calibration) | 0.005 | **0.02** (100 pairs), 0.13 (10 pairs) | limited by comparator offset / pairs; 1000 pairs should reach ~0.005 |
| `leak_per_step` | 0.0001 | 27 °C: ~0.0000005 at a 28 µs step; 85 °C: 0.0001 at a 28 µs step | full window leaks away in ~60 s at 27 °C, ~0.3 s at 85 °C |
| NEW: pull to middle per pulse | none | ~1% of the cap's distance from the middle, per up pulse (less for down) | from charge sharing in the pump; up packet 2.56 mV at the bottom of the window vs 0.69 mV at the top |
| `offset_spread` (neuron) | 0.3 | **0.17** | 12 mismatched neurons |
| `gain_spread` (neuron) | 0.10 | **0.24** | bigger mirror transistors would shrink it (costs area) |
| `grid_noise` + `line_noise` | 0.1 + 0.05 | **0.03** total at a neuron output, **0.04** after 2 layers | thermal + flicker above 100 kHz; slower drift acts like offset |
| comparator offset | n/a | ~10 mV random (0.1 of the window) | 2-stage comparator, 1 µA |
| ReLU clamp | exactly 1 | 0.93 | plus a -0.05 offset at 0 |

## Speed, energy, accuracy

| Measurement | Result |
|---|---|
| One neuron, 16 inputs, vs perfect math | 0.04 typical error, gain 0.98, offset -0.05 |
| Neuron settling (1%) | 450-680 ns (16 or 64 rows; bigger filter cap = slower) |
| Neuron power | 11-17 µW, mostly fixed bias currents |
| Energy per multiply-add | 320 fJ (16 rows), **130 fJ (64 rows)** ≈ 15 TOPS/W. Longer columns share the fixed cost further |
| Filter cap 16x bigger | noise only 1.1x lower: the buffer after it dominates. Move the filter after the buffer |
| 2-layer network, perfect transistors | **90% right** (perfect math 98%) |
| 2-layer network, real mismatch, weights copied from perfect math | **62% right**: the outputs shift up. This is the case on-chip learning exists for |
| 2-layer network settling | ~600 ns per answer |
| 2-layer network energy | 58 pJ per answer (only 33 multiply-adds, so 1.8 pJ each: tiny layers waste the fixed cost) |
| Pump power while learning | 18 nW per synapse (0.18 W for 10M synapses if all learn at once, so bias only the rows being updated) |
| Comparator | 1.8 µW, shared by 16 synapses |

## Area per weight (area.py)

| Version | µm² per weight | 10M weights (+30% for neurons etc.) |
|---|---|---|
| 130 nm, exactly as simulated | **138** | 18 cm² (too big for one chip) |
| 130 nm, with the 3 fixes below | **60** (set by the 100 fF MIM cap) | 7.8 cm² |
| 40 nm, 100 fF cap | ~60 (cap-limited) | 7.8 cm² |
| 40 nm, 25 fF cap | ~18 | 2.4 cm² |
| Earlier guess | 7.6 | 1.1 cm² |

What dominates: at 130 nm as simulated, the cap-read transistor pair (56 of 99 µm²
of devices), then the 100 fF cap. With the fixes, the **capacitor** sets the size,
everywhere. So the cap's size (set by packet charge vs. charge sharing and leak) is
the number to attack.

The 3 fixes: (1) feed the cap-read transistor from a second row wire at 1/7 of the
input voltage, so it can be L 6 instead of L 40; (2) shrink the pump sources to L 2
(the trim already corrects their mismatch); (3) build the cap as a MIM capacitor in
the metal layers above the transistors.

Cross-check: IBM's capacitor-plus-PCM training cell (Ambrogio et al., Nature 2018)
is the closest published design. They note that truly linear capacitor current sources
can take up to ~12 transistors. Our flash pair, pumps, switches and cap read come to ~19
transistors per synapse plus a shared comparator, so the same order. A real layout in
Magic or KLayout with the full sky130 kit is the next step to pin this within ±30%.

## Problems found that the Python sim didn't have

1. **Charge sharing in the pumps** pulls the cap toward the middle on each pulse and
   made small (0.5 mV) packets unusable. Bigger packets (2 mV) work. A per-synapse
   buffer that holds the dump wire at the cap's voltage would fix it, at an area cost.
2. **The cap's share is ~7 flash steps, not 1**, with an affordable cap-read transistor
   (fix 1 above).
3. **The flash cell isn't perfectly linear in the input**: half input gives ~0.59 of
   full current, not 0.5 (triode curve). Training absorbs it, but perfect-math weights
   copied over won't match exactly.
4. **Comparator offset limits calibration** and shifts the overflow point by ~10% of the
   window. More up/down pairs per calibration test fixes the first.
5. **Energy is set by the neurons, not the cells.** Making columns long (256+ rows)
   matters more than making cells small.

## Not simulated yet

- Real flash physics (programming pulses, high voltage, erase in blocks). Modeled only.
- The digital controller (reset, pulse, spare swap): logic, played by Python.
- Corners (slow/fast transistors), temperature sweep beyond one leak test, supply noise.
- On-chip learning in SPICE (backprop through the grid). Next: run a few training steps
  with the real pumps, to see the 62% go back up.
- Layout.
