import math
import random

def sigmoid(total):
    return 1 / (1 + math.exp(-total))

# The 4 days: [sunny, warm, target]
days = [
    [0, 0, 0],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 0],
]

# Start with small random weights
random.seed(3)
a_weight_sunny = random.uniform(-1, 1)
a_weight_warm = random.uniform(-1, 1)
a_bias = random.uniform(-1, 1)

b_weight_sunny = random.uniform(-1, 1)
b_weight_warm = random.uniform(-1, 1)
b_bias = random.uniform(-1, 1)

out_weight_a = random.uniform(-1, 1)
out_weight_b = random.uniform(-1, 1)
out_bias = random.uniform(-1, 1)

learning_rate = 0.5

for epoch in range(5000):
    for day in days:
        sunny = day[0]
        warm = day[1]
        target = day[2]

        # FORWARD: run the network
        a = sigmoid(sunny * a_weight_sunny + warm * a_weight_warm + a_bias)
        b = sigmoid(sunny * b_weight_sunny + warm * b_weight_warm + b_bias)
        output = sigmoid(a * out_weight_a + b * out_weight_b + out_bias)

        # BACKWARD: work out each neuron's error
        error = output - target
        error_a = error * out_weight_a * a * (1 - a)
        error_b = error * out_weight_b * b * (1 - b)

        # NUDGE: the lesson 1 rule, for every weight
        out_weight_a = out_weight_a - learning_rate * error * a
        out_weight_b = out_weight_b - learning_rate * error * b
        out_bias = out_bias - learning_rate * error

        a_weight_sunny = a_weight_sunny - learning_rate * error_a * sunny
        a_weight_warm = a_weight_warm - learning_rate * error_a * warm
        a_bias = a_bias - learning_rate * error_a

        b_weight_sunny = b_weight_sunny - learning_rate * error_b * sunny
        b_weight_warm = b_weight_warm - learning_rate * error_b * warm
        b_bias = b_bias - learning_rate * error_b

# Test the trained network
for day in days:
    a = sigmoid(day[0] * a_weight_sunny + day[1] * a_weight_warm + a_bias)
    b = sigmoid(day[0] * b_weight_sunny + day[1] * b_weight_warm + b_bias)
    output = sigmoid(a * out_weight_a + b * out_weight_b + out_bias)
    print(day, "A:", round(a, 3), "B:", round(b, 3), "->", round(output, 3))