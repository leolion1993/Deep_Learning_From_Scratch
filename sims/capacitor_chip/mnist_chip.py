# mnist_chip.py
#
# The big test: read handwritten digits on the simulated chip.
#
# Network: 784 inputs (one per pixel of a 28 x 28 picture)
#          -> 100 hidden neurons (sigmoid, like your lessons)
#          -> 10 output neurons (one per digit 0-9)
# That's 785 x 100 + 101 x 10 = 79,510 weights (bias rows included).
#
# Trained two ways from the same random start:
#   1. DIGITAL: perfect math
#   2. CHIP: every weight is flash pair + capacitor (chip_grid.py)
#
# First run:   python get_mnist.py        (downloads the pictures once)
# Then:        python mnist_chip.py       (about 6 minutes)
#
# NEW IDEA: SOFTMAX at the output. The 10 output neurons give 10 scores.
# Softmax turns them into 10 shares that add up to 1, like "7: 92%,
# 1: 5%, ...". (Same as the "pick" step in attention_demo.py.) The nice
# part: the error is still just  output - target,  like in your lessons.
#
# NEW IDEA: MINI-BATCHES. Instead of nudging after every single picture,
# we show 10 pictures, add up their 10 nudges, and send the total to the
# charge pumps. On the chip that's the same as pumping 10 times in a row,
# except tiny nudges are rounded to packets once per batch instead of once
# per picture (so slightly fewer are lost). It makes the sim 10x faster.

import os
import sys
import time
import numpy as np
import chip_grid as chip

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
epochs = 3
batch_size = 10
learning_rate = 0.05      # per picture
hidden = 100
seed = 1

# ---------------------------------------------------------------------------
# LOAD THE PICTURES
# ---------------------------------------------------------------------------
here = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(here, "data", "mnist.npz")
if not os.path.exists(path):
    print("No pictures yet. Run this first:   python get_mnist.py")
    sys.exit()

data = np.load(path)
# Each picture is 28 x 28 numbers from 0 (white) to 255 (black).
# Flatten to one row of 784 and squeeze into 0..1.
train_x = data["x_train"].reshape(60000, 784) / 255.0
train_y = data["y_train"]                 # the right digit for each picture
test_x = data["x_test"].reshape(10000, 784) / 255.0
test_y = data["y_test"]


def add_bias_input(x):
    # Stick a column of 1s on the right: the bias "input" that's always on
    ones = np.ones((x.shape[0], 1))
    return np.concatenate([x, ones], axis=1)


def sigmoid(total):
    return 1 / (1 + np.exp(-total))


def softmax(scores):
    # e^score for each, then divide by the total so they add to 1.
    # (Subtracting the biggest first stops e^score from overflowing.)
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def forward(W1, W2, x):
    # x: a batch of pictures, one per row, bias column included
    h = sigmoid(x @ W1)                   # hidden layer: one line for 100 neurons
    h1 = add_bias_input(h)
    out = softmax(h1 @ W2)                # output layer
    return h, h1, out


def changes(W1, W2, x, y):
    # Backprop, the same steps as your learn_network.py, but for whole
    # grids at once. Returns how much every weight should change.
    h, h1, out = forward(W1, W2, x)
    target = np.zeros(out.shape)
    target[np.arange(len(y)), y] = 1      # a 1 in the right digit's column
    error = out - target                              # output error
    error_h = (error @ W2[:-1].T) * h * (1 - h)       # blame for hidden neurons
    change_W2 = -learning_rate * (h1.T @ error)       # input x error, summed over batch
    change_W1 = -learning_rate * (x.T @ error_h)
    return change_W1, change_W2


def accuracy(W1, W2, x, y):
    h, h1, out = forward(W1, W2, add_bias_input(x))
    guesses = out.argmax(axis=1)          # the digit with the biggest share
    return 100 * (guesses == y).mean()


def starting_weights():
    rng = np.random.default_rng(seed)
    W1 = rng.uniform(-0.1, 0.1, (785, hidden))
    W2 = rng.uniform(-0.3, 0.3, (hidden + 1, 10))
    return W1, W2


# ---------------------------------------------------------------------------
# TRAINING
# ---------------------------------------------------------------------------
def train(on_chip, label):
    W1, W2 = starting_weights()
    if on_chip:
        grid1 = chip.new_grid(W1)
        grid2 = chip.new_grid(W2)
    order_maker = np.random.default_rng(seed)
    step = 0
    start = time.time()
    for epoch in range(epochs):
        order = order_maker.permutation(60000)    # shuffle the pictures
        for b in range(0, 60000, batch_size):
            pick = order[b:b + batch_size]
            x = add_bias_input(train_x[pick])
            y = train_y[pick]
            if on_chip:
                # The chip computes with flash + caps, then pumps the caps
                c1, c2 = changes(chip.read_weights(grid1), chip.read_weights(grid2), x, y)
                chip.charge_pump(grid1, c1, batch_size)
                chip.charge_pump(grid2, c2, batch_size)
                step = step + 1
                if chip.heal_on and heal_when == "training" and step % heal_every == 0:
                    chip.heal_next(grid1)
                    chip.heal_next(grid2)
            else:
                c1, c2 = changes(W1, W2, x, y)
                W1 = W1 + c1
                W2 = W2 + c2
        if on_chip and chip.heal_on and heal_when == "idle":
            # Heal the same number of cells, but all at once at the end of
            # the pass, while the chip isn't learning
            for h in range(60000 // batch_size // heal_every):
                chip.heal_next(grid1)
                chip.heal_next(grid2)
        if on_chip:
            # Test with the learning switch OFF: flash only, caps ignored
            acc = accuracy(chip.flash_weights(grid1), chip.flash_weights(grid2), test_x, test_y)
        else:
            acc = accuracy(W1, W2, test_x, test_y)
        print("  ", label, "epoch", epoch + 1, ": test accuracy", round(acc, 2), "%",
              "  (", round(time.time() - start), "seconds so far )")
    if on_chip:
        return acc, [grid1, grid2]
    return acc, None


def wear_report(grids):
    pulses = sum(g["pulses"] for g in grids)
    weights = sum(g["cap"].size for g in grids)
    lifetime = np.concatenate([g["lifetime"].reshape(-1) for g in grids])
    print("     flash pulses per weight (average):", round(pulses / weights, 1))
    print("     writes per flash cell: average", round(lifetime.mean(), 1),
          "  busiest cell", int(lifetime.max()),
          "  (endurance about", chip.flash_endurance, ")")
    print("     busiest cell in the hidden layer grid(s):",
          int(max(g["lifetime"].max() for g in grids[:-1])),
          "  in the output layer grid:", int(grids[-1]["lifetime"].max()))
    print("     full rewrites (refreshes):", sum(g["refreshes"] for g in grids))
    worn = np.concatenate([(g["writes"] >= chip.flash_endurance).reshape(-1) for g in grids])
    if chip.wear_on:
        print("     cells worn out right now:", int(worn.sum()), "of", worn.size)
    if chip.heal_on:
        heals = sum(g["heals"] for g in grids)
        print("     heals:", heals)
        if heals > 0 and chip.wear_on:
            print("     average wear of a cell when it got healed:",
                  round(100 * sum(g["wear_at_heal"] for g in grids) / heals), "%")


heal_every = 100        # batches between heals (used when chip.heal_on = True)
heal_when = "training"  # "training": heal as you go. "idle": heal at the end of each pass

if __name__ == "__main__":
    print("Reading handwritten digits: 784 -> 100 -> 10,", epochs, "passes over 60,000 pictures")
    print()
    print("1. DIGITAL (perfect math)")
    digital_acc, nothing = train(False, "digital")
    print()
    print("2. CHIP (flash + capacitor, no wear effects, writes only counted)")
    chip_acc, grids = train(True, "chip   ")
    wear_report(grids)
    print()
    print("3. LONG LIFE: worn cells now really get worse, and endurance is scaled")
    print("   down to 1,000 writes so wear shows up within 3 passes.")
    chip.wear_on = True
    chip.flash_endurance = 1000
    print(" a) no healing")
    worn_acc, grids = train(True, "chip   ")
    wear_report(grids)
    print(" b) healing: every", heal_every, "batches, each group of", chip.heal_group_size,
          "cells heals its next cell")
    chip.heal_on = True
    healed_acc, grids = train(True, "chip   ")
    wear_report(grids)
    print()
    print("Test pictures read correctly:")
    print("   digital                 ", round(digital_acc, 2), "%")
    print("   chip                    ", round(chip_acc, 2), "%")
    print("   chip, wear, no healing  ", round(worn_acc, 2), "%")
    print("   chip, wear, healing     ", round(healed_acc, 2), "%")
