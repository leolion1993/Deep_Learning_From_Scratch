# Stack D v5: tiled 10M-switch chip, locked spec (DRAFT for leo's sign-off, 2026-12-12)

> **LOCKED RULE (leo, 2026-12-12): never more than 1 switch ON + 1 switch OFF per neuron per event,
> anywhere on the chip (features, answers, no-go, drain balance).** Code default: `max_flip=1`, `ng_step=1`.

Every line is marked **[leo]** (your spec or your decision) or **[my choice: needs OK]**.
Numbers are exactly what `stack_d6.py` does now. Nothing runs until you sign off, and every later
run is checked against this page.

## 1. Parts and sizes
- Neuron = charge capacitor + short-term threshold capacitor + 100 switches. **[leo]**
- 1 switch per input, so every neuron hears exactly 100 inputs. Weight = which switches are on. **[leo]**
- Tile = 100 neurons + one drain group. 1,000 tiles = 10M switches. **[leo]**
- At start, 25 of each neuron's 100 switches are on, picked at random. **[my choice: needs OK]**

## 2. Tile counts and wiring (1,000 tiles)
| Tiles | Count | Wiring | |
|---|---|---|---|
| Feature | 99 | each tile sits on a random 10x10 patch of the picture; all its neurons hear those 100 pixels | count **[leo]**, random patch spot **[my choice: needs OK]** |
| Answer | 10 | 10 neurons per digit per tile (100 per digit). Each digit's 100 answer neurons together hear every feature output exactly once (random split) | **[leo]** |
| No-go | 10 | one no-go neuron per answer neuron, hearing the same 100 inputs as its answer neuron | **[leo]** |
| Spare | 881 | **not simulated yet** (routing not built) | **[leo]** |

## 3. Timing
- 4 time steps per picture. Brighter pixels spike earlier. Each pixel spikes once. A black pixel "spikes" at the
  end-of-picture reset, so it always counts as "after". Leak 0.95 per step. **[leo / stage 1-3]**

## 4. Threshold
- Base threshold: features 4.0, answers 2.0, no-go 4.0 (in switches-on worth of charge). **[my choice: needs OK]**
- Short-term threshold capacitor: +0.3 each time the neuron fires, keeps 80% per picture. No long-term store. **[leo]**

## 5. Drain group (one per tile)
- The first 10 of 100 neurons to fire win. Then the drain bursts and the tile is done for the picture. **[leo]**
- Onset drain at the start of each picture = the neuron's balance switches (start 13, range 0-100)
  x 0.1 (features) or x 0.05 (answers). **[stage 3 numbers: needs OK]**
- Balance learning (Vogels): neuron fired → coin 0.3 adds one balance switch; neuron did not fire →
  coin 0.033 removes one (target about 10% firing). **[leo, numbers my choice]**

## 6. Rule 1 (switch learning), features and answers
- When a neuron fires, it flips ONE coin (floor 0.3, x1.5 boost, see 7). **[leo]**
- If heads: inputs that spiked before it (or up to 2 steps after) are "before"; all others are "after".
- If heads: **1** random "before" input that is off turns ON and **1** random "after" input that is on turns OFF. **[leo, locked]**
- (Stage 4 and the first stage 5 runs broke this rule: up to 25 on + 25 off per event. Those numbers are off-spec.)

## 7. Coin boosts (dopamine)
- Features: coin x1.5 when the chip's answer was right. **[leo]**
- Answer neurons: coin x1.5 when that neuron's own digit is the right one. **[my choice: needs OK]**
  (With 10 winners per tile, many digits fire per picture, so "chip right" doesn't tell a neuron much.)
- No-go: coin x1.5 when the chip's answer was wrong. **[leo]**

## 8. No-go drain (one per answer neuron)
- No-go charge reaches 4.0 → it fires and blocks its answer neuron for the rest of the picture. **[leo; number my choice]**
- Switches start all OFF. **[stage 3]**
- Who learns: the answer neurons of the digit the chip answered, if they fired. **[stage 3]**
- Wrong answer: coin 0.3 x1.5. If heads, **1** "before" input's no-go switch turns on.
  Right answer: coin 0.3. If heads, **1** turns off. **[leo, locked rule]** (Earlier today it turned on all of them: off-spec.)

## 9. Answer readout
- The chip's answer = the digit with the most answer-tile winners (ties go to the earlier ones). **[my choice: needs OK]**

## 10. Routing (only part of it built)
- Built: every 2,000 pictures, a feature tile whose neurons won less than 5% of the time goes idle with coin 0.3,
  and is re-placed next to the busiest feature tile's patch. **[leo rule, numbers my choice]**
- Not built: widen (busy layer gets a spare), deepen (spare on top of repeating winners, trial then commit),
  answer/no-go tiles taking spares. **[leo]**

## 11. Simulation-only details (not chip parts)
- 16 pictures are run side by side and learning is applied after each group of 16. **[my choice: needs OK]**
- A tiny random tie-break when two neurons cross threshold in the same step. **[my choice: needs OK]**

## Removed
- Teacher line (it drained wrong-digit answer neurons during training). Not in your spec. **Off.**
- "Reverse rule 1 on wrong winners" and "learn only on mistakes": experiments, not in spec. **Off.**
