"""
Lesson 1, part 1: what a neuron computes.

A neuron does three things:
  1. Multiply each input by its weight   (how much does this input matter?)
  2. Add them all up, plus a bias        (how easily does the neuron "fire"?)
  3. Pass the total through an activation function (squash it into a useful range)

Run it:  python3 part1_neuron.py
"""
import math


def sigmoid(z):
    """Squashes any number into the range 0..1.
    Big positive z -> close to 1.  Big negative z -> close to 0.  z = 0 -> 0.5"""
    return 1 / (1 + math.exp(-z))


def neuron(inputs, weights, bias):
    # Steps 1 and 2: the "weighted sum" (also called z, or the pre-activation)
    z = bias
    for x, w in zip(inputs, weights):
        z += x * w
    # Step 3: activation
    return sigmoid(z)


# --- A toy example: "Should I go to the beach?" ---------------------------
# Inputs are 1 (yes) or 0 (no):  [is_sunny, is_warm, is_raining]
# Weights say how much each one matters. Rain gets a NEGATIVE weight:
# it pushes the answer toward "no".
weights = [2.0, 1.5, -3.0]
bias = -2.0   # a bit reluctant by default: needs some good reasons to go

days = {
    "sunny, warm, dry":     [1, 1, 0],
    "sunny, cold, dry":     [1, 0, 0],
    "cloudy, warm, dry":    [0, 1, 0],
    "sunny, warm, raining": [1, 1, 1],
}

for name, inputs in days.items():
    out = neuron(inputs, weights, bias)
    print(f"{name:22s} -> {out:.2f}  ({'go!' if out > 0.5 else 'stay home'})")

# Try it yourself: change a weight or the bias above and run again.
# What happens if you make the bias +2.0?  What if rain's weight is -0.5?
