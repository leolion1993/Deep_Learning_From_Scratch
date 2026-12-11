# xor_network.py
#
# Your Lesson 2 network (2 hidden neurons A and B + 1 output neuron),
# learning "sunny or warm but not both" (XOR), trained two ways:
#   1. DIGITAL: exactly the math in your Two_neurons_Learning.py
#   2. CHIP:    every one of the 9 weights is a capacitor + flash synapse
#
# Run it with:   python xor_network.py
#
# sweep.py also uses the functions in this file to run many experiments.

import random
import chip_parts as chip

# The 4 days: [sunny, warm, target]
days = [
    [0, 0, 0],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 0],
]
# NOTE: your lesson used learning_rate 0.5 and 5000 epochs. On the chip that
# causes "ping-pong": one single nudge can be bigger than the overflow level,
# so almost every step fires a flash pulse, first up, then down, then up...
# That wears the flash out fast. (sweep.py experiment 1 shows this.)
# Smaller nudges + more epochs lets the capacitor do its job: collect many
# small nudges, and only send the NET change to flash.
learning_rate = 0.1
epochs = 20000


# ---------------------------------------------------------------------------
# 1. DIGITAL
# ---------------------------------------------------------------------------
def train_digital(seed):
    random.seed(seed)
    # Each neuron's weights in one list: [weight_1, weight_2, bias]
    a = [random.uniform(-1, 1) for i in range(3)]
    b = [random.uniform(-1, 1) for i in range(3)]
    out = [random.uniform(-1, 1) for i in range(3)]

    for epoch in range(epochs):
        for day in days:
            sunny = day[0]
            warm = day[1]
            target = day[2]
            # FORWARD
            a_out = chip.sigmoid(sunny * a[0] + warm * a[1] + a[2])
            b_out = chip.sigmoid(sunny * b[0] + warm * b[1] + b[2])
            output = chip.sigmoid(a_out * out[0] + b_out * out[1] + out[2])
            # BACKWARD
            error = output - target
            error_a = error * out[0] * a_out * (1 - a_out)
            error_b = error * out[1] * b_out * (1 - b_out)
            # NUDGE
            out[0] = out[0] - learning_rate * error * a_out
            out[1] = out[1] - learning_rate * error * b_out
            out[2] = out[2] - learning_rate * error
            a[0] = a[0] - learning_rate * error_a * sunny
            a[1] = a[1] - learning_rate * error_a * warm
            a[2] = a[2] - learning_rate * error_a
            b[0] = b[0] - learning_rate * error_b * sunny
            b[1] = b[1] - learning_rate * error_b * warm
            b[2] = b[2] - learning_rate * error_b
    return [a, b, out]


def test_digital(net):
    a, b, out = net        # unpack the list of 3 into 3 names
    answers = []
    for day in days:
        a_out = chip.sigmoid(day[0] * a[0] + day[1] * a[1] + a[2])
        b_out = chip.sigmoid(day[0] * b[0] + day[1] * b[1] + b[2])
        answers.append(chip.sigmoid(a_out * out[0] + b_out * out[1] + out[2]))
    return answers


# ---------------------------------------------------------------------------
# 2. CHIP
# ---------------------------------------------------------------------------
def new_chip_net(seed):
    random.seed(seed)
    # Same starting weights as the digital version (same seed, same order),
    # but programmed into flash, so a little program_noise is added.
    a = [chip.new_synapse(random.uniform(-1, 1)) for i in range(3)]
    b = [chip.new_synapse(random.uniform(-1, 1)) for i in range(3)]
    out = [chip.new_synapse(random.uniform(-1, 1)) for i in range(3)]
    return [a, b, out]


def chip_step(net, day):
    # ONE training step on the chip, for one day.
    a, b, out = net
    sunny = day[0]
    warm = day[1]
    target = day[2]
    # FORWARD: currents flow through the grids
    a_out = chip.neuron_output(a, [sunny, warm])
    b_out = chip.neuron_output(b, [sunny, warm])
    output = chip.neuron_output(out, [a_out, b_out])
    # BACKWARD: the error circuit (we assume the chip has one that
    # can send the blame back through the output weights)
    error = output - target
    error_a = error * chip.read_weight(out[0]) * a_out * (1 - a_out)
    error_b = error * chip.read_weight(out[1]) * b_out * (1 - b_out)
    # NUDGE: run each charge pump up or down
    chip.charge_pump(out[0], -learning_rate * error * a_out)
    chip.charge_pump(out[1], -learning_rate * error * b_out)
    chip.charge_pump(out[2], -learning_rate * error)
    chip.charge_pump(a[0], -learning_rate * error_a * sunny)
    chip.charge_pump(a[1], -learning_rate * error_a * warm)
    chip.charge_pump(a[2], -learning_rate * error_a)
    chip.charge_pump(b[0], -learning_rate * error_b * sunny)
    chip.charge_pump(b[1], -learning_rate * error_b * warm)
    chip.charge_pump(b[2], -learning_rate * error_b)
    # Time passes: every cap leaks
    for s in a + b + out:          # + on lists glues them into one list of 9
        chip.leak(s)


def train_chip(seed):
    net = new_chip_net(seed)
    for epoch in range(epochs):
        for day in days:
            chip_step(net, day)
    a, b, out = net
    chip.learning_switch_off(a + b + out)
    return net


def test_chip(net, which_days=days):
    # which_days=days means: use the XOR days unless told otherwise
    a, b, out = net
    answers = []
    for day in which_days:
        a_out = chip.neuron_output(a, [day[0], day[1]])
        b_out = chip.neuron_output(b, [day[0], day[1]])
        answers.append(chip.neuron_output(out, [a_out, b_out]))
    return answers


def count_right(answers, which_days=days):
    right = 0
    for i in range(4):
        if round(answers[i]) == which_days[i][2]:
            right = right + 1
    return right


# ---------------------------------------------------------------------------
# Only runs when you start THIS file (python xor_network.py),
# not when sweep.py imports it.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    seed = 3                  # the seed that worked in your lesson
    digital_net = train_digital(seed)
    chip_net = train_chip(seed)
    digital_answers = test_digital(digital_net)
    chip_answers = test_chip(chip_net)

    print("XOR (seed", seed, ")")
    print("  day       target   digital   chip")
    for i in range(4):
        print("  ", days[i][0:2], "   ", days[i][2], "     ",
              str(round(digital_answers[i], 3)).ljust(7), "  ", round(chip_answers[i], 3))
    print()
    print("Correct: digital", count_right(digital_answers), "of 4,   chip",
          count_right(chip_answers), "of 4")
    print()
    print("FLASH WEAR on the chip (9 weights,", epochs, "epochs):")
    a, b, out = chip_net
    chip.wear_report(a + b + out)
