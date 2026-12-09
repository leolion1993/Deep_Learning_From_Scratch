# My first neuron, "Should I Go To The Beach?"

import math

#Inputs
sunny = 1
warm = 1
raining = 1

#weights:
weight_sunny = 2.0
weight_warm = 1.5
weight_raining = -3.0

bias = -2.0

total = sunny * weight_sunny + warm * weight_warm + raining * weight_raining + bias

# activation (sigmoid) = 1 / (1 + e^(−total))

output = 1 / (1 + math.exp(-total))

# Learn: repeat the nudge 10 times
target = 1
learning_rate = 0.05

for step in range(100):
    total = sunny * weight_sunny + warm * weight_warm + raining * weight_raining + bias
    output = 1 / (1 + math.exp(-total))
    error = output - target
    weight_sunny = weight_sunny - learning_rate * error * sunny
    weight_warm = weight_warm - learning_rate * error * warm
    weight_raining = weight_raining - learning_rate * error * raining
    bias = bias - learning_rate * error
    print("step", step, "output:", output)

