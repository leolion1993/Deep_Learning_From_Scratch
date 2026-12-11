# wear_and_healing.py
#
# What happens to the chip after a LONG life of learning, and does healing
# worn flash cells with heat (using rotating spare cells) keep it alive?
#
# The test: "keep learning forever". Your beach neuron (Lesson 1) has to
# learn a rule, then the rule CHANGES, then changes again, round after round:
#     round 1: beach if sunny and not raining
#     round 2: beach if raining (a storm-watcher now)
#     round 3: beach if warm and not raining
#     round 4: beach if not sunny
#     round 5: back to the first rule, and so on
# Every change makes the weights swing a long way, which costs lots of
# flash pulses. One neuron can always learn each of these rules (each is one
# straight line), so if it FAILS, the only reason is worn-out flash.
#
# Same chip, same start, run twice:
#   1. NO HEALING
#   2. HEALING: the neuron's 8 flash cells (4 weights x plus/minus) share
#      1 spare cell. Every heal_every training steps, the next cell in turn
#      is healed: copy into the spare -> swap -> heat the old one.
#      See heal_next() in chip_parts.py.
#
# PART 2 adds HEAT DRIFT: the heater also warms the cells next door, so
# they lose a little of their stored value (see heat_neighbors() in
# chip_parts.py). Can training clean that up?
#
# Run it with:   python wear_and_healing.py      (takes about 20 seconds)
#
# MADE-UP NUMBERS: real flash lasts roughly 10,000 to 100,000 writes. Here
# the endurance is scaled down to 1,000 so the cells wear out within a
# short run. The story is the same, just faster.

import random
import chip_parts as chip

chip.wear_on = True              # worn cells now really get worse
chip.flash_endurance = 1000      # scaled down (see above)

rounds = 20
epochs_per_round = 2000
learning_rate = 0.1     # small nudges, so the cap soaks up wiggles (see sweep.py)
heal_every = 2000       # training steps between heals
seed = 1

# The 8 kinds of day: [sunny, warm, raining]
weather = [
    [1, 1, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1],
    [0, 0, 0], [0, 1, 1], [1, 0, 1], [0, 0, 1],
]
rule_names = ["sunny and not raining", "raining", "warm and not raining", "not sunny"]


def target(rule, day):
    # 1 = go to the beach, 0 = stay home, under the given rule
    sunny = day[0]
    warm = day[1]
    raining = day[2]
    if rule == 0:
        return int(sunny == 1 and raining == 0)
    if rule == 1:
        return raining
    if rule == 2:
        return int(warm == 1 and raining == 0)
    return 1 - sunny
    # int(True) is 1 and int(False) is 0


def worst_wear(cells):
    # The most worn cell, as a percent of its endurance
    return round(100 * max(chip.wear(c) for c in cells), 1)


def run(healing, heal_when="training"):
    # heal_when = "training": heal one cell every heal_every steps, while learning
    # heal_when = "idle":     heal the same number of cells, but all at the END
    #                         of each round, when the chip isn't learning
    random.seed(seed)
    synapses = [chip.new_synapse(0.0) for i in range(4)]   # sunny, warm, raining, bias
    group = chip.new_heal_group(synapses)
    step = 0
    results = []
    for r in range(rounds):
        rule = r % 4             # 0, 1, 2, 3, 0, 1, 2, 3, ...
        for epoch in range(epochs_per_round):
            for day in weather:
                output = chip.neuron_output(synapses, day)
                error = output - target(rule, day)
                for i in range(3):
                    chip.charge_pump(synapses[i], -learning_rate * error * day[i])
                chip.charge_pump(synapses[3], -learning_rate * error)
                for s in synapses:
                    chip.leak(s)
                step = step + 1
                if healing and heal_when == "training" and step % heal_every == 0:
                    chip.heal_next(group)
        if healing and heal_when == "idle":
            heals_per_round = epochs_per_round * len(weather) // heal_every
            for h in range(heals_per_round):
                chip.heal_next(group)
        # Test: how many of the 8 days does it get right under this rule?
        right = 0
        for day in weather:
            if round(chip.neuron_output(synapses, day)) == target(rule, day):
                right = right + 1
        in_use = []
        for s in synapses:
            in_use.append(s["plus"])
            in_use.append(s["minus"])
        results.append([right, worst_wear(in_use)])
    all_cells = in_use + [group["spare"]]
    total_writes = sum(c["lifetime"] for c in all_cells)
    total_heals = sum(c["heals"] for c in all_cells)
    return results, total_writes, total_heals


print("Keep-learning test: the beach rule changes every round.")
print("Endurance scaled down to", chip.flash_endurance, "writes per cell.")
print()
plain, plain_writes, plain_heals = run(healing=False)
healed, healed_writes, healed_heals = run(healing=True)

print("                                    --- NO HEALING ---    ---- HEALING ----")
print("round  rule                         correct  worst wear   correct  worst wear")
for r in range(rounds):
    print(" ", str(r + 1).rjust(2), "  ", rule_names[r % 4].ljust(24), "  ",
          plain[r][0], "of 8   ", (str(plain[r][1]) + "%").rjust(6), "   ",
          healed[r][0], "of 8   ", (str(healed[r][1]) + "%").rjust(6))

print()
print("Total flash writes:  no healing", plain_writes, "   healing", healed_writes)
print("  (healing costs extra writes: every copy into a spare is a write)")
print("Total heals:         no healing", plain_heals, "   healing", healed_heals)


# ---------------------------------------------------------------------------
# PART 2: heat drift on the neighbors
# ---------------------------------------------------------------------------
def summary(results):
    # average days right over all rounds, and the worst round
    scores = [r[0] for r in results]
    return str(round(sum(scores) / len(scores), 2)) + " of 8 (worst round " + str(min(scores)) + ")"


print()
print("PART 2: each heal also makes the 2 neighboring cells lose some charge,")
print("and their capacitors leak extra. Average days right over all 20 rounds:")
print()
print("  neighbor drift   heal DURING training           heal while IDLE (end of round)")
for drift in [0.0, 0.02, 0.05, 0.1, 0.2, 0.4]:
    chip.heal_drift = drift
    chip.heal_cap_leak = 2 * drift
    during, w1, h1 = run(healing=True, heal_when="training")
    idle, w2, h2 = run(healing=True, heal_when="idle")
    print("   ", (str(int(drift * 100)) + "%").rjust(4), "         ", summary(during).ljust(28),
          "  ", summary(idle))
chip.heal_drift = 0.0
chip.heal_cap_leak = 0.0
