# mnist_uneven_pumps.py
#
# What if the charge pumps are UNEVEN? Each pump pushes charge up with one
# transistor and down with another, and no two transistors are identical.
# So an "up" packet can be a bit bigger than a "down" packet.
#
# Why that's dangerous: during training a weight gets lots of up and down
# nudges that mostly cancel out. If "up" is 5% stronger, they no longer
# cancel, and every busy weight slowly creeps upward even when it should
# stay still. The busier the weight, the faster it creeps.
#
# Two kinds of unevenness, swept together:
#   - chip-wide: every pump's up is stronger by the same amount
#   - per pump: each pump also gets its own random extra (same size)
#
# THE FIX we try: calibration. At power-on (and now and then), each synapse
# pumps the same number of packets up and down, and its comparator checks
# whether the cap came back to the middle. A trim stored in one more flash
# cell adjusts the down-pump until it does. A small leftover error remains
# (0.5% here).
#
# Everything uses THE WHOLE DESIGN (like part 4 of mnist_no_converters.py):
# flash + capacitor weights, no converters, cap filter, wear on, comparator-
# flagged healing with spares, 5% heat drift, 2 hidden layers, 2 passes.
#
# First run:   python get_mnist.py
# Then:        python mnist_uneven_pumps.py      (about 12 minutes)

import time
import chip_grid as chip
import mnist_no_converters as noconv

chip.wear_on = True
chip.flash_endurance = 1000
chip.heal_on = True
chip.heal_mode = "flagged"
chip.flag_level = 0.35
chip.heal_drift = 0.05
chip.heal_cap_leak = 0.1

start = time.time()
results = []
for uneven in [0.0, 0.02, 0.05, 0.1, 0.2]:
    for fix in [None, 0.005]:
        if uneven == 0.0 and fix is not None:
            continue
        if fix is not None and uneven < 0.1:
            continue                # only try the fix where it's needed
        chip.pump_up_bias = uneven
        chip.pump_up_spread = uneven
        chip.pump_trim_error = fix
        acc = noconv.train(2, "analog", "analog", K=16, chip_weights=True)
        if fix is None:
            label = "up " + str(int(uneven * 100)) + "% stronger"
        else:
            label = "up " + str(int(uneven * 100)) + "% stronger, calibrated"
        heals = sum(g["heals"] for g in noconv.last_grids)
        results.append([label, acc, heals])
        print("  ", label.ljust(32), str(round(acc, 2)) + "%", "  heals", heals,
              "  (", round(time.time() - start), "s )")

print()
print("SUMMARY: test accuracy with uneven pumps")
for label, acc, heals in results:
    print("  ", label.ljust(32), str(round(acc, 2)) + "%")
