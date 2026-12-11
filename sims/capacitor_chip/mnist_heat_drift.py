# mnist_heat_drift.py
#
# Does heat from healing hurt the digit network?
#
# Each heal warms the 2 cells next to the healed one: they lose some of
# their stored charge (their weight drifts toward 0), and their capacitors
# leak extra. We try no drift, 5% and 20%, and two times to heal:
#   DURING training: one heal step every 100 batches, while learning goes on,
#                    so training gets a chance to fix the drift.
#   while IDLE:      the same number of heals, all at the end of each pass,
#                    right before the test. Nothing fixes the drift until the
#                    next pass.
#
# Same setup as part 3 of mnist_chip.py: wear on, endurance scaled down to
# 1,000 writes, 2 passes over the pictures to save time.
#
# First run:   python get_mnist.py
# Then:        python mnist_heat_drift.py      (about 7 minutes)

import chip_grid as chip
import mnist_chip as digits

digits.epochs = 2
chip.wear_on = True
chip.flash_endurance = 1000
chip.heal_on = True

results = []
for drift in [0.0, 0.05, 0.2]:
    for when in ["training", "idle"]:
        if drift == 0.0 and when == "idle":
            continue           # with no drift, when you heal makes no difference
        chip.heal_drift = drift
        chip.heal_cap_leak = 2 * drift
        digits.heal_when = when
        label = "drift " + str(int(drift * 100)) + "%, heal " + when
        print(label)
        acc, grids = digits.train(True, "chip   ")
        results.append([label, acc])
        print()

print("Test pictures read correctly after 2 passes:")
for label, acc in results:
    print("  ", label.ljust(28), round(acc, 2), "%")
