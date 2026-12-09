"""
Lesson 1, part 3: a neuron learns a yes/no decision.

Now we bring back the sigmoid activation from part 1 and let the neuron learn
the AND rule: output 1 only when BOTH inputs are 1.

    x1 x2 | target
     0  0 |  0
     0  1 |  0
     1  0 |  0
     1  1 |  1

Same 4-step loop as part 2. The only new piece is in step 3: the sigmoid sits
between the weighted sum z and the output, so the slope passes through it.
The slope of sigmoid at z is  out * (1 - out)  (a handy fact; we'll derive it later).
This "multiply the slopes along the path" idea is the CHAIN RULE, and it is
the heart of backpropagation, which trains every deep network.

Run it:  python3 part3_and_gate.py
"""
import math
import random

random.seed(1)


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


data = [([0, 0], 0), ([0, 1], 0), ([1, 0], 0), ([1, 1], 1)]

weights = [random.uniform(-1, 1), random.uniform(-1, 1)]
bias = 0.0
learning_rate = 1.0

for epoch in range(5001):
    total_loss = 0.0
    for inputs, target in data:
        # 1. predict
        z = bias + sum(x * w for x, w in zip(inputs, weights))
        out = sigmoid(z)
        # 2. measure
        error = out - target
        total_loss += error ** 2
        # 3. slopes, via the chain rule:
        #    d_loss/d_out = 2 * error
        #    d_out/d_z    = out * (1 - out)
        #    d_z/d_w_i    = x_i ,   d_z/d_bias = 1
        d_z = 2 * error * out * (1 - out)
        # 4. step downhill
        for i in range(len(weights)):
            weights[i] -= learning_rate * d_z * inputs[i]
        bias -= learning_rate * d_z
    if epoch % 1000 == 0:
        print(f"epoch {epoch:4d}  loss {total_loss:.4f}")

print(f"\nLearned weights {weights[0]:.2f}, {weights[1]:.2f}   bias {bias:.2f}")
for inputs, target in data:
    out = sigmoid(bias + sum(x * w for x, w in zip(inputs, weights)))
    print(f"{inputs} -> {out:.3f}   (target {target})")

# Try it yourself: change the targets to learn OR instead (0,1,1,1). Does it work?
# Then try XOR (0,1,1,0). It won't! Why one neuron can't do XOR is lesson 2,
# and it's the reason we need networks of many neurons.
