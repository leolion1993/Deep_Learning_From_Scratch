# weather_neuron.py
#
# Your Lesson 1 beach neuron, trained two ways side by side:
#   1. DIGITAL: exactly like your learn_many / neuronlearning.py file
#   2. CHIP:    on the capacitor + flash synapses from chip_parts.py
#
# Run it with:   python weather_neuron.py

import random
import chip_parts as chip      # "as chip" lets us type chip.something for short

random.seed(1)                 # same random numbers every run

# Each day is a list: [sunny, warm, raining, target]   (rule: sunny AND not raining)
days = [
    [1, 1, 0, 1],
    [1, 0, 0, 1],
    [0, 1, 0, 0],
    [1, 1, 1, 0],
    [0, 0, 0, 0],
    [0, 1, 1, 0],
    [1, 0, 1, 0],
    [0, 0, 1, 0],
]
learning_rate = 0.5
epochs = 1000

# ---------------------------------------------------------------------------
# 1. DIGITAL (perfect math, like your lesson file but with lists of weights)
# ---------------------------------------------------------------------------
# weights[0]=sunny, weights[1]=warm, weights[2]=raining, weights[3]=bias
weights = [0.0, 0.0, 0.0, 0.0]

for epoch in range(epochs):
    for day in days:
        inputs = [day[0], day[1], day[2], 1]       # the 1 is the bias input
        target = day[3]
        total = 0.0
        for i in range(4):
            total = total + inputs[i] * weights[i]
        output = chip.sigmoid(total)
        error = output - target
        for i in range(4):
            weights[i] = weights[i] - learning_rate * error * inputs[i]

# ---------------------------------------------------------------------------
# 2. CHIP (capacitor + flash)
# ---------------------------------------------------------------------------
# Four synapses, all starting at weight 0 (both flash cells empty-ish).
synapses = [chip.new_synapse(0.0) for i in range(4)]
# ^ this one-line loop means: make a list by calling new_synapse 4 times.

for epoch in range(epochs):
    for day in days:
        inputs = [day[0], day[1], day[2]]
        target = day[3]

        # The chip answers (reads flash + cap for every weight)
        output = chip.neuron_output(synapses, inputs)
        error = output - target          # the error circuit

        # The error is broadcast. Each synapse whose input was on
        # gets its charge pump run up or down.
        for i in range(3):
            chip.charge_pump(synapses[i], -learning_rate * error * inputs[i])
        chip.charge_pump(synapses[3], -learning_rate * error * 1)   # bias

        # Time passes: every cap leaks a little
        for s in synapses:
            chip.leak(s)

# Training is over: flip the learning switch off. Caps go to the middle,
# and from now on flash alone sets the weights.
chip.learning_switch_off(synapses)

# ---------------------------------------------------------------------------
# RESULTS
# ---------------------------------------------------------------------------
names = ["sunny", "warm", "raining", "bias"]
print("WEIGHTS            digital     chip (flash only)")
for i in range(4):
    print(" ", names[i].ljust(10), "  ", str(round(weights[i], 2)).rjust(7),
          "   ", str(round(chip.read_weight(synapses[i]), 2)).rjust(7))
# .ljust(10) / .rjust(7) just pad the text with spaces so columns line up

print()
print("ANSWERS   day            target   digital   chip")
digital_right = 0
chip_right = 0
for day in days:
    inputs = [day[0], day[1], day[2]]
    total = day[0] * weights[0] + day[1] * weights[1] + day[2] * weights[2] + weights[3]
    digital_out = chip.sigmoid(total)
    chip_out = chip.neuron_output(synapses, inputs)
    print("  ", day[0:3], "     ", day[3], "      ",
          str(round(digital_out, 3)).ljust(7), "  ", round(chip_out, 3))
    # "right" = on the correct side of 0.5
    if round(digital_out) == day[3]:
        digital_right = digital_right + 1
    if round(chip_out) == day[3]:
        chip_right = chip_right + 1

print()
print("Correct days:  digital", digital_right, "of 8,   chip", chip_right, "of 8")
print()
print("FLASH WEAR on the chip:")
chip.wear_report(synapses)
