# sweep.py
#
# Experiments: change ONE chip setting at a time, train the XOR network
# on the chip with 20 different random starts (seeds), and count:
#   - solved: how many of the 20 runs got all 4 XOR days right
#   - pulses: flash pulses per weight, on average
#   - worst cell: the most writes any single flash cell took
#
# XOR sometimes gets stuck even in perfect digital math (you saw this with
# seeds that fail). So we compare the chip against digital on the SAME seeds.
#
# Run it with:   python sweep.py        (takes about 3 minutes)

import chip_parts as chip
import xor_network as xor

seeds = range(1, 21)     # seeds 1 to 20


def try_settings(label, changes):
    # changes is a dict like {"leak_per_step": 0.01}.
    # setattr(chip, "leak_per_step", 0.01) is the same as typing
    # chip.leak_per_step = 0.01, but lets us pick the name from a variable.
    saved = {}
    for name in changes:
        saved[name] = getattr(chip, name)       # remember the old value
        setattr(chip, name, changes[name])

    solved = 0
    total_pulses = 0
    worst_cell = 0
    for seed in seeds:
        net = xor.train_chip(seed)
        if xor.count_right(xor.test_chip(net)) == 4:
            solved = solved + 1
        a, b, out = net
        for s in a + b + out:
            total_pulses = total_pulses + s["pulses"]
            worst_cell = max(worst_cell, s["plus"]["lifetime"], s["minus"]["lifetime"])

    for name in saved:                          # put the old values back
        setattr(chip, name, saved[name])

    print("  ", label.ljust(34), "solved", str(solved).rjust(2), "of", len(seeds),
          "  pulses/weight", str(round(total_pulses / (9 * len(seeds)))).rjust(5),
          "  worst cell", str(worst_cell).rjust(5))


def digital_baseline():
    solved = 0
    for seed in seeds:
        if xor.count_right(xor.test_digital(xor.train_digital(seed))) == 4:
            solved = solved + 1
    print("  ", "DIGITAL (perfect math)".ljust(34), "solved", str(solved).rjust(2), "of", len(seeds))


# ---------------------------------------------------------------------------
print("EXPERIMENT 1: nudge size (learning rate)")
print("  Big nudges overflow the cap in one step -> ping-pong -> flash wear.")
for lr, epochs in [[0.5, 4000], [0.2, 10000], [0.1, 20000]]:
    xor.learning_rate = lr
    xor.epochs = epochs                 # smaller steps need more epochs
    print(" learning rate", lr, "for", epochs, "epochs:")
    digital_baseline()
    try_settings("CHIP", {})
xor.learning_rate = 0.1                 # back to the normal setting
xor.epochs = 20000

print()
print("Normal setting from here on: learning rate 0.1, 20000 epochs.")
digital_baseline()

print()
print("EXPERIMENT 2: charge pump packet size")
print("  A nudge smaller than half a packet rounds to zero and is lost.")
for packet in [0.0001, 0.0005, 0.002, 0.005]:
    try_settings("packet " + str(packet), {"pump_packet": packet})

print()
print("EXPERIMENT 3: capacitor leak")
print("  Fraction of the cap's charge lost every time step.")
for leak in [0.0, 0.001, 0.01, 0.05]:
    try_settings("leak " + str(leak), {"leak_per_step": leak})

print()
print("EXPERIMENT 4: overflow level (= size of one flash step)")
print("  Small level: flash follows every wiggle. Big level: coarse weights.")
for level in [0.02, 0.05, 0.1, 0.3]:
    try_settings("overflow " + str(level),
                 {"overflow_level": level, "flash_step": level, "cap_rail": 3 * level})

print()
print("EXPERIMENT 5: flash pulse sloppiness")
print("  How far off each programming pulse is from its intended size.")
for noise in [0.0, 0.2, 0.5]:
    try_settings("pulse noise " + str(int(noise * 100)) + "%", {"flash_step_noise": noise})
