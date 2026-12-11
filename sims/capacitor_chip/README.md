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
It's plain Python with no extra installs. **All physical numbers are made up** but in a plausible
range. They're in "weight units", like the weights in the lesson files, not real volts.

## The files

| File | What it shows |
|---|---|
| `chip_parts.py` | The parts of one synapse: flash cells (with wear), cap, charge pump, comparator, leak, refresh, and healing with a rotating spare. All the chip settings are at the top. Nothing runs on its own. |
| `weather_neuron.py` | Lesson 1 beach neuron trained in perfect digital math and on the chip, side by side. |
| `xor_network.py` | Lesson 2 XOR network (A, B, output), digital and on the chip. |
| `sweep.py` | Experiments: changes one chip setting at a time and counts how often XOR gets learned, plus flash wear. Takes about 3 minutes. |
| `wear_and_healing.py` | A long "keep learning" run where the beach rule keeps changing, with and without healing. |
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
   ```
5. When you're done, go back to your own branch with `cd ../..` and then `git checkout main`.

To try your own experiment, change a number at the top of `chip_parts.py` (for example
`leak_per_step = 0.01`) and run `xor_network.py` again.

## What came out (results from the runs)

**Beach neuron:** the chip learned it perfectly, 8 of 8 days, same as digital. Weights ended close
to digital (sunny 11.1 vs 11.3, raining -11.4 vs -11.7). Each weight took about 130 flash pulses,
which is about 1.4% of a flash cell's lifetime (~10,000 writes).

**XOR (seed 3):** the chip got 4 of 4, same as digital. About 80 flash pulses per weight.

**The sweep (XOR, 20 random starts each).** Perfect digital math solves 14 of 20 at the normal setting.
The sweep only *counts* wear. Worn cells don't get worse there (see the wear section below).

1. **Nudge size matters most for wear.** With your lesson's learning rate of 0.5, one nudge is
   bigger than the overflow level, so almost every step fires a pulse: up, down, up, down
   ("ping-pong"). That's about 1,550 pulses per weight. At 0.2, one cell hit 10,477 writes, which is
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
  round 8, then drops to 4 to 6 of 8 days from round 9 on and never recovers. Stuck cells also make things worse: the comparator
  keeps firing pulses that do nothing, so writes balloon to about 73,000.
- **Healing:** 8 of 8 in every round. The worst cell never passes about 5% wear. It took 160 heals
  (one cell every 2,000 steps), and about 10,000 writes in total, including the copies into spares.
- Even healing one cell every 8,000 steps (40 heals in all) kept it at 8 of 8.

So a single spare per group, healed slowly in rotation, is enough to keep learning going forever in
this sim. The copy step is the only cost: it adds one write and a little copy error each time.

**Attention:** fresh caps pick "cat" at 90% (digital: 86%), and the same grid picks "mat" for
"...it was flat". As the caps leak, the pick blurs: 85% after 100 microseconds, 60% after 500,
33% after 1000, and a coin flip by 3000. A sentence takes far less than 100 microseconds to
process, so leak is harmless there, and after about 10 ms the grid has cleared itself for free.

## What this sim does NOT model (yet)

- Real circuit physics (voltages, transistor curves, temperature). Everything is in weight units.
- How the chip computes the backward blame for hidden neurons. It's assumed to exist.
- Heat from healing one cell disturbing its neighbors, or how long a heal takes.
- Speed and energy. A next step could add time per step and energy per pulse.
