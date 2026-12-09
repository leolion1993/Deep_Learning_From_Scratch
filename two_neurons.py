import math

def sigmoid(total):
    return 1 / (1 + math.exp(-total))

# The 4 days: [sunny, warm, target]
days = [
    [0, 0, 0],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 0],
]

for day in days:
    sunny = day[0]
    warm = day[1]
    target = day[2]

    # Hidden neuron A, "at least one?": needs just one input to beat the bias
    a = sigmoid(sunny * 10 + warm * 10 - 5)

    # Hidden neuron B, "both?": needs both inputs to beat its bigger bias
    b = sigmoid(sunny * 10 + warm * 10 - 15)

    # Output neuron: yes if A is on, but B pushes it back down
    output = sigmoid(a * 10 + b * -10 - 5)

    print(day, "A:", round(a, 3), "B:", round(b, 3), "->", round(output, 3))