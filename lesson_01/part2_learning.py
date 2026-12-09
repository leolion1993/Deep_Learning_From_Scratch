"""
Lesson 1, part 2: how a neuron LEARNS (gradient descent).

In part 1 we picked the weights by hand. Real networks learn them from examples.
Here a single neuron learns to convert Celsius to Fahrenheit, without being
told the formula (F = 1.8 * C + 32). It only sees example pairs.

The neuron here has no activation function (it is "linear"):  prediction = w * c + b
We want it to discover w = 1.8 and b = 32.

The learning loop:
  1. Predict          prediction = w * c + b
  2. Measure error    loss = (prediction - target) ** 2      (squared error: always >= 0)
  3. Find the slope   how would the loss change if we nudged w or b a tiny bit?
                      d_loss/d_w = 2 * (prediction - target) * c
                      d_loss/d_b = 2 * (prediction - target)
  4. Step downhill    w -= learning_rate * d_loss/d_w   (same for b)
Repeat many times. That's gradient descent.

Run it:  python3 part2_learning.py
"""
import random

random.seed(0)

# Training examples: (celsius, fahrenheit). Celsius is divided by 100 so the
# numbers stay small, which keeps learning stable (more on "scaling" later).
examples = [(c / 100, 1.8 * c + 32) for c in [-40, -10, 0, 10, 20, 37, 50, 100]]

w = random.uniform(-1, 1)   # start with a random guess
b = 0.0
learning_rate = 0.05        # how big each downhill step is

for epoch in range(501):   # an "epoch" = one pass over all the examples
    total_loss = 0.0
    for c, target in examples:
        prediction = w * c + b                  # 1. predict
        error = prediction - target
        total_loss += error ** 2                # 2. measure
        grad_w = 2 * error * c                  # 3. slopes
        grad_b = 2 * error
        w -= learning_rate * grad_w             # 4. step downhill
        b -= learning_rate * grad_b
    if epoch in (0, 1, 2, 5, 10, 25, 50, 100, 250, 500):
        print(f"epoch {epoch:4d}  avg loss {total_loss / len(examples):10.4f}  "
              f"w = {w / 100:.4f}  b = {b:.4f}")

# We divided c by 100, so the learned weight per degree is w / 100.
print(f"\nLearned:  F = {w / 100:.3f} * C + {b:.3f}")
print("Truth:    F = 1.800 * C + 32.000")
print(f"Check: 25 C -> {w * 0.25 + b:.1f} F  (true answer 77.0 F)")

# Try it yourself: set learning_rate to 1.0 and run again. What goes wrong?
# Then try 0.001. What's different?
