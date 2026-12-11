# mnist_smart_healing.py
#
# Which cells should get healed? Two ways, on the digit network:
#
#   ROTATE:  every group of 16 cells heals its next cell in turn, healthy or
#            not. Simple, but most heals are wasted on cells that are fine.
#   FLAGGED: no counters at all. The write-and-check comparator that every
#            cell already has compares the cell's current before and after
#            each training pulse. If a pulse barely moved the cell (less than
#            flag_level of a normal step), the pulse "didn't take", which is
#            what a worn cell does. That cell gets flagged, and only flagged
#            cells get healed, one per group every heal_every batches.
#
#   IN PLACE: no spares at all. A flagged cell is heated right where it
#            is. Its wear is gone, but so is its stored value, so the weight
#            it belonged to jumps. Training then learns that weight back.
#            Healing only happens while the chip is learning, so there is
#            always training around to fix it.
#
# Every group has the SAME single spare in the spare versions. A multipurpose chip
# can't know ahead of time which cells will be busy, so it doesn't guess:
# the comparator finds the worn cells wherever they are.
#
# Setup: wear on, endurance scaled down to 1,000 writes, heat drift of 5%
# on the neighbors of every heal (their caps lose 10%), healing during
# training, 3 passes over the pictures.
#
# First run:   python get_mnist.py
# Then:        python mnist_smart_healing.py      (about 12 minutes)

import chip_grid as chip
import mnist_chip as digits

chip.wear_on = True
chip.flash_endurance = 1000
chip.heal_drift = 0.05
chip.heal_cap_leak = 0.1

runs = [
    ["no healing", False, "rotate", 0.25],
    ["rotate (every cell in turn)", True, "rotate", 0.25],
    ["flagged, flag below 25% step", True, "flagged", 0.25],
    ["flagged, flag below 35% step", True, "flagged", 0.35],
    ["in place (no spares), 25%", True, "in_place", 0.25],
    ["in place (no spares), 35%", True, "in_place", 0.35],
]

results = []
for label, heal_on, mode, level in runs:
    chip.heal_on = heal_on
    chip.heal_mode = mode
    chip.flag_level = level
    print(label)
    acc, grids = digits.train(True, "chip   ")
    digits.wear_report(grids)
    heals = sum(g["heals"] for g in grids)
    worn = sum(int((g["writes"] >= chip.flash_endurance).sum()) for g in grids)
    writes = sum(float(g["lifetime"].sum()) for g in grids)
    results.append([label, acc, heals, worn, writes])
    print()

print("SUMMARY (3 passes, 159,020 flash cells)")
print("  ", "how cells are healed".ljust(30), "accuracy     heals   total writes   worn out at end")
for label, acc, heals, worn, writes in results:
    print("  ", label.ljust(30), (str(round(acc, 2)) + "%").ljust(10), str(heals).rjust(8),
          str(int(writes)).rjust(13), "   ", worn)
