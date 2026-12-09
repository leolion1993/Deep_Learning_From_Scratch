import math

# Each day is a list: [sunny, warm, raining, target]
# target: 1 = go to the beach, 0 = stay home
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

# Start knowing nothing: every weight is 0
weight_sunny = 0.0
weight_warm = 0.0
weight_raining = 0.0
bias = 0.0
learning_rate = 0.5

# Training: go through all 8 days, 1000 times
for epoch in range(1000):
    for day in days:
        sunny = day[0]
        warm = day[1]
        raining = day[2]
        target = day[3]

        total = sunny * weight_sunny + warm * weight_warm + raining * weight_raining + bias
        output = 1 / (1 + math.exp(-total))
        error = output - target

        weight_sunny = weight_sunny - learning_rate * error * sunny
        weight_warm = weight_warm - learning_rate * error * warm
        weight_raining = weight_raining - learning_rate * error * raining
        bias = bias - learning_rate * error

print("weight_sunny:", weight_sunny)
print("weight_warm:", weight_warm)
print("weight_raining:", weight_raining)
print("bias:", bias)

# Test: what does the trained neuron say for each day?
for day in days:
    total = day[0] * weight_sunny + day[1] * weight_warm + day[2] * weight_raining + bias
    output = 1 / (1 + math.exp(-total))
    print(day, "->", round(output, 3))