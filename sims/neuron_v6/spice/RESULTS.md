# Results: the single switch neuron in SPICE (2026-12-12)

SkyWater 130 nm, typical corner, 27 °C, ngspice 42. 1 tick = 1 µs.
**1 line-charge = 16.25 mV on the 100 fF core (1.6 fC).** Every number below is
given in line-charges so it can go straight into `neuron.py`.
AI first draft: an analog designer should review it. The full printouts are in `results/*_output.txt`.

## Numbers for the Python placeholders (suggested only, `neuron.py` NOT changed)

| Python setting | Now | SPICE says | Notes |
|---|---|---|---|
| `CHARGE_PER_LINE` | 1.0 | **1.0** (the unit) | lines differ by **3%** from each other. A line with its switch OFF still adds 1.3% (switching kick) |
| (new) many lines at once | exactly additive | additive up to ~20 lines; 40 → 38, 60 → 52, 100 → 68 | the current sources run out of room above ~0.3 V on the core |
| `CORE_LEAK` | 0.9 | **0.92** (bucket leak) | 0.915-0.925 for 4-10 line-charges, 0.95 near 1 line-charge (switch kick). A leak *transistor* doesn't keep a fixed fraction: 0.92 at 10 line-charges but 0.70 near 1 |
| `BASE_THRESHOLD` | 3.0 | 3 is fine (see below) | set it halfway between whole line counts (e.g. 2.5 or 3.5). Exactly 3.0 makes "3 lines" a coin flip on a real chip |
| `THRESHOLD_STEP` | 1.0 | **~0.9** first step, shrinking as the threshold rises | leo's output tap, 2.3 fF: 0.9 line-charges at base, ~0.45 when the threshold is ~6 line-charges above base. Spread 2% |
| `THRESHOLD_LEAK` | 0.8 | **0.8** (bucket leak to base) | set by a cap ratio, and it can't go below base |

## Base threshold: how small can it be?

30 SPICE neurons with random part variation for each k (`part3_reliability.py`):

| base k | neurons fire at (average) | fixed spread neuron-to-neuron | as % of k | random noise toss-up zone, as % of k |
|---|---|---|---|---|
| 1 | 1.50 | ±0.30 (3 of 30 never fired) | 30% | ±15% |
| 3 | 3.29 | ±0.40 | 13% | ±5% |
| 5 | 5.03 | ±0.43 | 9% | ±3% |
| 10 | 9.68 | ±0.28 | 3% | ±1.5% |
| 15 | 14.28 | ±0.27 | 2% | ±1.0% |
| 20 | 19.02 | ±0.10 | 0.5% | ±0.7% |

- **Fixed differences** (each neuron is built slightly differently) are about ±0.3-0.4
  line-charges at every k. Most of it is comparator offset (±0.33 line-charges, part1 1e).
  They don't grow with k, so a bigger k only makes them smaller *as a percentage*.
  They stay the same for each neuron over time, so learning can absorb them.
- The **average shift** (e.g. 3.29 instead of 3) is the same for every neuron, so the
  shared base voltage can correct it once.
- **Random noise** is ±0.07 line-charges per decision (comparator 1.16 mV, plus kT/C 0.2 mV
  on each cap and 0.15 mV of line shot noise). A neuron only gives different answers
  to the same input when that input lands within ±0.15 line-charges of its own threshold.
- **The claim "10-20 is safer than 3" is only true in percent.** Counted in lines, a neuron
  with base 3 is as exact as one with base 15. k = 1 is shaky: the switching kicks are
  about as big as one line.
- The k = 20 spread (0.10) is lower than the trend suggests. With only 30 neurons, treat it
  as "≤ 0.3".

## Python vs SPICE, same inputs as demo.py (`part2_neuron.py`)

Both use base 3, core keep 0.92, step 1.0, threshold keep 0.8. They agree tick for tick
until tick 6. There the core (3.89) and the threshold (3.88) were equal to within 0.01
line-charges. Python fired and SPICE didn't, and after that the histories differ.
Near-ties are decided by tiny circuit effects, so the Python model should add a small
random noise (±0.07) and a per-neuron offset (±0.3) if it is meant to behave like the chip.

## leo's ideas tested

| Idea | Result |
|---|---|
| Use the comparator's nudge on the threshold wire as the threshold step | **No.** The nudge goes up as the core charges and back down at reset: net −0.01 mV per fire (`kick_test.py`) |
| Sip the step from the output pulse (tiny cap + 2 one-way valves) | **Yes, now the default.** 2.3 fF → 0.9 line-charges per fire at base, 2% spread, no pump or bias needed. The step shrinks as the threshold rises, giving a soft ceiling (`tap_test.py`) |
| 1-transistor input line, plain switch (spike straight through) | **No.** The charge flows back out when the spike ends, and it drains the core too (`line1_test.py`) |
| 1-transistor input line, switch that only lets a trickle through (P transistor, gate at a shared 0.87 V) | **Works, with a catch.** 15.8 mV per spike at any core level, 3-4% spread, 1.6 fC drawn from the sender. But a spike 1% lower gives 32% less charge (2% lower: −54%). The 4-transistor line doesn't care about spike height. It only works if every spike has exactly the same height |

## Design choices behind these numbers

| Part | Value |
|---|---|
| Input line | 4 transistors: switch, current source (P 2×4 µm, ~16 nA), steer-in, steer-away (reused current-steering idea from PR 3) |
| Core cap / threshold cap | 100 fF / 100 fF (reused size from PR 3) |
| Leaks | "bucket" = 2 switches + 11 fF (core) or 25 fF (threshold, to base), once per tick |
| Comparator | PR 3's 5-transistor P-input amplifier + 2 inverters, full 1 µA only around the check (otherwise it nudged the threshold wire by 16%) |
| Threshold stepper | leo's output tap: 2.3 fF + 2 diode-wired N transistors |
| Per neuron | ~416 transistors (400 in the lines), ~1.8 µW comparator while checking |

## leo's idea 4: 1 switch + series resistor input line (`rline_test.py`)

The input wire goes through a resistor and the switch (fully on) straight into the core.
R = 112 MΩ gives 14.7 mV (0.9 line-charges) per full 1.8 V, 100 ns spike.

| Test | Result |
|---|---|
| Spike height | **exactly proportional**: 25/50/75% height → 25/50/75% charge |
| Core already holding charge (net over the tick) | 50 mV → 71%, 100 mV → 43%, 200 mV → **negative** (it loses more than the spike adds) |
| Back-flow, input wire at 0 V | the core keeps **0.916 per tick per ON line** (10 ON lines: 0.42 per tick) |
| Switch mismatch | 0% (the resistor sets everything). Resistor spread isn't in the sky130 models, so it wasn't tested |
| Continuous sensor input (0.3 V held) | the core creeps toward 0.3 V (25, 48, 70 … 176 mV) and can never pass the sensor voltage |
| Size | 112 MΩ of sky130's highest-value poly (2000 Ω/sq) = 19.6 mm of strip, **~20,000 µm² per line** vs ~15-20 µm² for the 4-transistor line |

So it is simple and gives proportional inputs. But the core can only charge up to roughly the
input voltage, every ON line leaks the core back into the wire when the input is low, and
the resistor is about 1000x bigger than the whole 4-transistor line.

# Continuous version (leo, 2026-12-12 afternoon): `continuous/`

Built only from leo's continuous design: no clock, an always-on comparator, input line =
diode + long-thin switch (0.42 × 100 µm), a 4.5 pF core with natural leak only, a core
dump onto the output wire as the fire, and a threshold cap on the base voltage stepped by
the output tap. Values leo hasn't set yet: base 0.3 V, threshold cap 1 pF, tap 23 fF.
The output wire's test load is 1 or 100 next-neuron input lines. Printout:
`results/continuous_output.txt`.

| Test | Result |
|---|---|
| Fill vs input strength (1 line) | start rate 10 / 45 / 78 / 102 / 114 mV/µs for 0.6 / 0.9 / 1.2 / 1.5 / 1.8 V. Not proportional: nothing passes below ~0.5 V (diode drop) |
| Slow-down as the core fills (1.8 V input) | 121 mV/µs at 0, 81 at 200 mV, 49 at 400, 25 at 600, 9 at 800; the ceiling is ~950 mV |
| Line-to-line spread | 0.1% (transistor mismatch only, 30 lines) |
| Neuron-to-neuron firing point | fires at 309 mV average for a 300 mV base, spread 7 mV (comparator offset) |
| Natural leak, core | −0.16 mV in 2 ms at 250 mV: time constant about 3 s, roughly 300,000× slower than the fill |
| Natural leak, threshold | −0.12 mV of 100 mV in 2 ms: it takes seconds to get back to base |
| **Firing** | **the core never empties.** When it crosses threshold, the dump connects it to the output wire, but that wire can only pass charge as fast as the next neurons' input strips take it. The core keeps rising (fan-out 1: up to 0.86-1.12 V while "firing") or hovers above threshold while passing its extra charge through (fan-out 100, 1 line on: 303-435 mV, 9 fire starts in 60 µs) |

What it would take for the core to really empty (each one is an addition, **not built**, for leo to decide):
(a) a path from the core to ground during the fire, or (b) the fire staying on until the core
is empty instead of stopping at the threshold (comparator hysteresis or a hold).

Area (estimate): line ≈ 42 µm² of strip + diode ≈ 50 µm² with spacing, × 100 = ~5,000 µm².
At ~2 fF/µm² (estimate for MIM caps), the 4.5 pF core is ~2,250 µm² and the 1 pF threshold cap is ~500 µm². Caps can sit above the transistors.

## Continuous version + leo's emptying fix (`continuous/hold_test.py`)

Added (leo approved): an exit switch from the core to the output wire, held on by a
2-transistor hold (while firing, the comparator compares the core with ground instead of
the threshold) until the core is empty. Past the switch the wire splits to the next
neurons' input lines and to a drain to ground (strip 0.42 × 120 µm, a bit harder to pass
than an input line's 0.42 × 100 µm). Values not set by leo: base 0.6 V (at 0.3 V the core
can't push through the next lines' diodes) and tap cap 60 fF (with 23 fF the hold's
switching pulled the threshold back down by more than the step).
Printout: `results/hold_output.txt`.

| Test | Result |
|---|---|
| Input ON 12 µs then OFF, 1 line | **the core empties: 606 mV → 3 mV**, one fire, lasting 31-33 µs |
| Where the charge goes (1 / 10 / 100 next lines) | next neurons 0.04 / 0.26 / 0.77 pC, ground 3.07 / 2.83 / 2.31 pC. Most goes to ground: at ≤ 0.6 V the core barely gets past the next lines' diodes, and the drain has no diode |
| Threshold step per fire | +27 mV net (60 fF tap). Without the tap the fire alone moves the threshold −25 mV, see th_kick_test.py |
| 30 neurons with real mismatch | all fired; 22 emptied (to 0.6-12 mV, fire lasting 24-42 µs); **8 of 30 stayed stuck on**: their comparator offset means "core above ground" never reads false |
| Input stays ON (1 / 10 / 100 lines) | **never turns off**: the inputs refill the core faster than the drain empties it. The core sits at 353 / 779 / 986 mV while firing |

Needed for reliable emptying (**additions, not built**, for leo to decide):
(a) a small "empty" level a little above ground (e.g. ~30 mV) for the hold to compare with, instead of ground itself (fixes the 8 stuck neurons);
(b) for inputs that stay on: a drain stronger than the inputs, or inputs cut off while firing.

### Threshold wire through one fire, tap disconnected (`continuous/th_kick_test.py`, measurement only)

| | fire starts | during | fire ends | NET per fire |
|---|---|---|---|---|
| real circuit | −0.1 mV | 0.0 | −25.1 mV | **−25.2 mV** |
| ideal comparator (only the 2 hold switches act) | −0.3 mV | −2.6 mV (leak through the off hold switch) | −5.7 mV | −8.6 mV |
| difference = the real comparator's share | +0.2 | +2.6 | −19.4 | −16.6 mV |

It does not cancel out: each fire lowers the threshold about 25 mV, mostly when the fire ends
and the comparator's input is switched back from ground onto the threshold wire.

# Clean 5-part neuron (leo, 2026-12-12 15:23 onward): `clean/`

Inputs: diode + RRAM (ASSUMED on 2 MΩ / off 200 MΩ, 10% spread). Core 4.5 pF. Firing: Mead's axon
hillock (2 inverters + 1 pF feedback cap + reset transistor dumping the core onto the output wire).
The threshold cap (1 pF) sits in series between the core and the hillock, and the base (0.2 V) is the first
inverter's N source. Output goes to 10 next lines + a 2.4 MΩ drain. Printout: `results/final_output.txt`.

| Test | Result |
|---|---|
| 1 firing transistor | no snap; core settles at 1.09 V |
| 2 core-powered transistors | no snap; core sags to 0.35 V |
| Axon hillock, 1 line steady | 7 spikes / 100 µs, every 12.6 µs, each 1.7 µs; core fires at 834 mV and drops to 486 mV |
| 30 mismatched neurons | all fire; fire point 824 ± 5 mV; core after spike 485 ± 5 mV |
| 10 / 100 lines steady | one spike that never ends (the inputs out-feed the drain) |
| Core ceiling (RRAM, 1 line, 1.8 V) | 1.19 V |
| Threshold, no tap | does not climb (6 mV, flat) |
| Threshold, tap's 2 valves only | climbs ~10 mV per spike, but keeps rising after the input stops (45 → 97 mV over 5 ms): no cool-down |
| Threshold, full tap 60 fF | climbs ~55 mV per spike, also keeps rising (179 → 224 mV over 5 ms) |
| Size (estimate) | 100 lines ≈ 300-500 µm² (RRAM sits above the transistors); caps 4.5 + 1 + 1 pF ≈ 3,250 µm² at ~2 fF/µm² (estimate); hillock ≈ 10 µm² |

Correction: an earlier message said "the fire itself raises the threshold". That was wrong.
The climb came from the tap's valves, which were still connected in that run.

# v7 neuron, exactly as in `results/neuron_schematic_v7.png` (`clean/v7_test.py`, 2026-12-12 16:30)

Values chosen (not set by leo): switch on 2 MΩ / off 200 MΩ (no spread in these runs), core 4.5 pF,
threshold cap 1 pF, tap cap 60 fF, valves N 0.42 × 0.5 µm, feedback cap 1 pF and 4.5 pF (both run),
inverter 1 P 0.42 × 2 / N 0.42 × 1 µm, inverter 2 P 0.84 × 0.15 / N 0.42 × 0.15 µm, reset N 1 × 0.15 µm,
drain 2.4 MΩ, 10 next-neuron lines (switch on), supply 1.8 V, senders 0 / 1.8 V.

| Question | 1 pF feedback | 4.5 pF feedback |
|---|---|---|
| Q1 gap cools down after firing stops? | **No**: 194 → 190 mV over 5 ms | **No**: 277 → 261 mV over 5 ms |
| Q2 1 line active | burst of 8 spikes (9-79 µs), then stops for good (gap 18 → 232 mV) | 2 spikes, then stops |
| Q2 10 / 100 lines active | **stuck**: one spike that never ends; gap stays ~10 mV | **stuck**, same |
| Q3 10 on, 1 / 3 active | core holds at 165 / 495 mV (quiet ON lines pull it down), no spikes | same |
| Q3 10 on, 5 / 10 active | 6 / 1 spikes (10 active: stuck) | 2 / 1 spikes (10 active: stuck) |

# Indiveri's adaptive neuron + leo's switch inputs (`indiveri/`, 2026-12-12 ~17:30)

Circuit: the published DPI adaptive integrate-and-fire neuron (Chicca, Stefanini, Bartolozzi &
Indiveri 2014, Proc. IEEE, Fig. 2), copied wire by wire (every wire checked against the paper's
figure file). Picture: `results/neuron_schematic_indiveri.png`. Code: `indiveri/indiveri.py`,
test `indiveri/test.py`, numbers `results/indiveri_output.txt`. Check of the published form with
an ideal 1 nA input current: `indiveri/proto.py`.

Changes from the paper (all flagged):
1. Input: the paper's input current source is replaced by leo's 100 lines (sender 0 V quiet /
   1.8 V active -> switch resistance -> input node n1). No diode.
2. Supply 1.8 V (the paper's chip ran at 3.3 V), so every bias voltage is chosen fresh (below).
3. No address bus: the neuron acknowledges its own spike (/ACK wired to /REQ).

Values chosen (not from leo or the paper): Cmem 500 fF, C_P 500 fF, C_R 100 fF; Vthr 0.50 V,
Vlk 0.20 V, Vahp 1.30 V, Vthrahp 0.25 V, Vlkahp 0.15 V, Vref 0.35 V; all transistors W 1 × L 1 µm
(sky130 1.8 V); switch ON 1 GΩ, OFF 100 GΩ, 10% spread (1 GΩ ≈ 0.9 nA per active line).

Test: senders active 0-100 ms, quiet 100-300 ms, active again 300-350 ms.

| Question | Result |
|---|---|
| Q1 adaptation recovers after firing stops? | **Yes.** Adaptation voltage 0.30 V at stop → 0.11 V after 50 ms → 0.00 V by 200 ms. On restart the first gaps between spikes are exactly the fresh ones (0.32 ms). |
| Q2 10 lines active (10 ON) | fires 3,000/s at the start → 2,550/s at the end (adapts 15%), stops the moment input stops. Not stuck. |
| Q2 100 lines active (100 ON) | 7,700/s → 7,450/s (adapts 3%), stops when input stops. Not stuck. |
| Q3 quiet closed lines as the leak | **Works, strongly.** With 10 ON: 1, 3, 5 active = no spikes (n1 held at 0.17 / 0.50 / 0.83 V); 7 active = 19 spikes then silent. With 100 ON: 10 or 50 active = no spikes. The neuron needs about 2/3 of its ON lines active. |
| 1 ON, 1 active (99 OFF) | no spikes: 99 OFF lines at 100 GΩ leak as much as the one ON line. With OFF at 1 TΩ (1000× ratio): fires (27 spikes, then silent). |
| 30 mismatched neurons, 10 active | all fire; start 3,033/s (2,500-3,400), end 2,563/s (1,900-3,150); all stop when input stops; all recover fully. |
| 30 mismatched neurons, 100 active | all fire; 7,747/s → 7,537/s; all stop (one fired a single last spike at the stop); all recover fully. |
| Current | 10 active: 5.9 nA from the senders + 0.3 nA supply. 100 active: 45 nA + 0.7 nA. Idle: ~0. |

Measured behaviour of this circuit at 1.8 V (not added, not fixed):
- Adaptation here is a fixed current taken off the membrane (max ~1 nA at these biases). So it
  slows weak inputs a lot (7 of 10 active: 19 spikes, then silent while the input stays on) and
  strong inputs only a little. Bias sweep (Vthrahp 0.15 / 0.20 / 0.25 V): 7-of-10 keeps firing
  at 800 / 650 / 0 per s at the end, 10-of-10 adapts 0% / 2% / 15%.
- Near threshold, /REQ sits one transistor-drop below 1.8 V, so the adaptation keeps charging
  a little between spikes. That is what holds a weak input silent once adapted.

# Capacitor switch cell, as specified (`cell/`, 2026-12-12 ~18:00)
Each line's fixed resistance replaced by: line nFET (gate = memory cap 100 fF), feed gate (between a
shared current-limited feed and the cap, gate = the same cap), growth drip (input line -> cap, opened
by the neuron's spike). Parts tested one at a time before building 100 of them.

| Test | Result |
|---|---|
| Line nFET (gate 1.8 V), active line, n1 at 1.0 V | 35 nA (L 10 µm), 19 nA (L 20), 9.7 nA (L 40); matching 0.9 nA needs L ≈ 400 µm |
| Same, n1 at 1.25 V | ~0.02 nA: the line shuts itself off once n1 passes ~1.1 V |
| Quiet ON line (sender 0 V), n1 at 1.0 V | pulls out 5,550 nA (L 10): 150× more than an active line gives (resistors: equal) |
| Feed gate nFET (gate = own cap), 2 caps full + 2 empty, 10 s | no latch: full caps sit near the feed voltage (1.52-1.72 V), empty caps creep up 0 → 0.52 V |
| Feed gate pFET | no latch: empty caps fill (0 → 1.58 V in 0.2 s) |
| Feed budget | an ON switch draws no current (its load is a transistor gate), so a weaker feed lowers ALL full caps together (1.79 → 1.52 V); none drops off |
| Drip pFET, gate /REQ, L 4 µm | active + spike: full in 1 spike; active, no spike: 0.08 V/20 ms (junction leak); /REQ idling near threshold (1.26 V): fills in 20 ms with no spike; quiet + spike: full cap drained to ~1.1 V |
| Drip nFET, gate VR (refractory node) | active + spike: stalls at 0.29 V (can't get above VR − threshold); quiet + spike: full cap emptied in 1 spike |

# Switch cell with latch, feed budget and drip (`cell/`, 2026-12-12 ~19:10-21:30)
Schematic: `results/switch_cell.png`. Builder `cell/cell.py`; tests `cell/q1_hold.py`, `q2_budget.py`,
`q3_drip.py`, `q4_pattern.py`, line check `cell/line_in_neuron.py`. Outputs `results/cell_q*_output.txt`.

Polarity is MIRRORED from the brief: the line transistor is a pFET (ON = memory node at the feed
level ~1.06 V, OFF = memory node at 1.8 V). Measured reason (`line_in_neuron.py`): with an nFET line a
quiet ON line pulls 2,000-10,000 nA out of the neuron, so it fires only if every ON line is active
(10 ON: 3 or 7 active = 0 spikes, 10 active = 2,180/s). pFET line: 0.9-1.06 nA per active line at gate
1.05-1.06 V (flat vs n1), quiet lines give and take nothing (10 ON: 3 / 7 / 10 active = 1,180 / 2,060 /
2,580 spikes/s at gate 1.1 V). So quiet ON lines are no longer the leak; the neuron's own leak is.

Parts per cell (7 transistors + 1 cap): line pFET (W 0.42 L 4); latch = inverter (2, ADDED) + feed gate
nFET (L 1); standing draw pFET (1, ADDED, L 4, gate vlkf 1.3 V = 5 pA per ON cell); drip = 2 nFETs in
series (W 0.42, L 1 and 20; gate 1 = input line, gate 2 = spike pulse; 1 ADDED because with pFET
polarity the input line can't supply the charge, it gates it instead); Cm 50 fF. Per neuron: feed nFET
(W 0.42 L 4, from F down to rail von 1.06 V, gate vfb = current limit); spike inverter (2, ADDED) turns
/REQ into a clean 0 / 1.8 V pulse.

| Test | Result |
|---|---|
| Q1 hold, 5 ON + 5 OFF, 10 s | ON stay at 1.060 V, OFF stay at 1.800 V, no creep; feed current 25 pA (5 pA per ON cell) |
| Q2 20 cells start ON, sweep feed limit (vfb 1.55 / 1.57 / 1.58 / 1.59 / 1.595 / 1.60 / 1.65 V) | 0 / 3 / 5 / 0 / 17 / 20 / 20 stay ON. Feed level rises with load (1.06 -> 1.17 V = all lines weaker). Drop-off is a cascade, not a smooth cap |
| Q3 input active + spike | flips ON at the 3rd spike (1 ms apart) |
| Q3 input only / spike only / near threshold, no spike | stays OFF (1.800 / 1.755 / 1.800 V) |
| Q3 cell ON + spike, input quiet or active | stays ON (not drained) |
| Q4 run 1 (drip into feed line, Ld 6) | 300 ms: pattern lines ON 3/10 (start), nothing grew |
| Q4 run 2 (same, Ld 5) | pattern 3/10, background 3 -> 9 grew |
| Q4 run 3 (drip into fixed rail von, Ld 20) | all 100 cells ON by 60 ms |

Why Q4 fails (measured): the drip must dump its charge somewhere. Into the shared feed line (runs 1-2),
the 7 pattern cells dripping at once push the current-limited feed up (to 1.21 V) and choke each other,
while lone background cells get through. Into a fixed rail (run 3), every ON cell with an active input
also leaks to that rail during spikes, which holds the feed down so the budget never bites.
A first try at blocking the drip on ON cells (extra pFET gated by Mb) stalls the flip at 1.54 V.

## Run 4: growth blocked on ON switches (leo OK'd 1 transistor + 1 wire, 2026-12-12 ~21:10)
Names (leo): feed line = input budget line; memory capacitor; latch; standing draw; growth drip; spike cleaner.
Added: blocker nFET (gate = memory capacitor) at the end of the growth drip, draining to a new 0.8 V
growth drip wire (one per neuron). Drip order changed: spike transistor (W 0.42 L 2) at the memory
capacitor end, input transistor next, blocker last (stops a spike alone from pumping charge in).
- Drip table (`results/cell_q3_output.txt`): input + spike: ON at the 1st spike; input only / spike only /
  near threshold: stays OFF; ON switch with input + spike: ~2 fC per 20 spikes (was ~640). Could not get
  growth to need ~3 spikes: the blocker stops the pull at a fixed level within one spike, so it either
  flips at once (wire <= 0.85 V) or stalls just above the flip point (wire >= 0.87 V).
- Q1 re-check: holds 10 s (1.060 / 1.800 V). Q2 re-check (vfb 1.55-1.65): 0 / 2 / 0 / 12 / 16 / 20 / 20 stay ON.
- Q4 (`results/cell_q4_run4_output.txt`, 300 ms): 60 ms: all 10 pattern + 17 background ON; 120 ms: ALL
  dropped (0 ON, budget line 1.37 V); 180 ms: 1 pattern + 17 background; 240 ms: 0; 300 ms: 1 + 19.
  Boom-bust: one-spike growth lets background in freely, and the budget drops everything at once instead
  of the weakest few.

## Switch built from published circuits (syn/, 2026-12-12/13)

Parts: Indiveri/Chicca 2014 neuron (unchanged) + per line a Fusi/Indiveri bistable synapse
(memory capacitor 50 fF, 5-transistor latch, strengthen and weaken paths), mirrored so ON = low
memory voltage (pFET line transistor). Input budget = Mitra 2009 stop-learning (calcium
integrator of the neuron's spikes + comparators -> shared UP / DN enables).
Adaptations leo OK'd: updates run while the input line is active; 2-transistor inverter per
line; comparators ideal in sim. Added since (my fixes, flagged): enable switch wired at the
supply end of each path (order=1), comparators with a 2 mV edge (a perfect step chattered and
stalled ngspice).

Single switch (q13_single.py, order 1): OFF holds 1.83 -> 1.80 V, ON 1.14 -> 1.06 V over 10 s.
OFF + active + strengthen flips at 14.9 ms; ON + active + weaken flips at 16.4 ms; every other
row of the AND table: no change.

Edge check (q_edge.py, enables toggling ~3,000/s with input active): enable next to the memory
capacitor (order 0) dragged an OFF switch 1.76 -> 1.05 V (flips ON with weaken enabled!);
enable at supply end (order 1) behaves correctly in all 4 cases.

Pattern test (q4_pattern.py, 300 ms, lines 0-9 active every other 10 ms slot, other 90 lines
10% random; start ON 0,1,2,50,60,70; th1 0.05, th2 0.45, th3 0.27, vmth 0.5):
| run | change | pattern ON | background ON at 300 ms | spikes pattern / background-only slots |
|---|---|---|---|---|
| 1 | th3 0.45 (above calcium ceiling 0.296 V) | 10/10 by 50 ms | 84/90 | - |
| 2 | th3 0.27 | 10/10 by 50 ms | 62/90 | 350 / 102 |
| 3 | th3 0.27 + order 1 + 2 mV comparators | 10/10 by 50 ms | 6/90 (3 were ON at start) | 442 / 8 |
Run 3: calcium hovers 0.245-0.28 V around the growth stop (0.27 V); growth enabled 13-27% of
the time after 100 ms. Start background switches 50, 60, 70 were never weakened (active only
10% of slots). Calcium rises ~16 V/s while firing and saturates at 0.296 V (Python thread), so it
mostly signals "firing or not", weakly the rate.

### Run 4: Python thread's settings (2026-12-13, leo OK'd)
Half-size jumps vp 1.427, vd 1.374 (q_jump.py: flips 15.0 -> 30.4 ms strengthen, 16.5 -> 34.2 ms weaken).
Slow calcium vcatau 0.13, vcaw 1.36 (q_calcium.py, 10 lines nonstop: 0.10 V at 50 ms, 0.21 V at 150 ms,
fade ~70 ms; same curve at 1,790 / 3,620 / 5,930 spikes/s, so calcium still tracks "firing or not", not rate).
Stops th1 0.02, th3 0.12, th2 0.45. Run 3 wiring kept. 400 ms:
pattern 10/10 by 67 ms; background 6 at 67 ms, 18 at 133 ms, 16 at 400 ms (run 3: 6);
spikes pattern 356 / background-only slots 77 (run 3: 442 / 8). Calcium kept climbing to 0.228 V
while firing fell, so growth was off from ~150 ms on; background grown before that was only slowly weakened.
