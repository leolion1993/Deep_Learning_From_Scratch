# Lesson 1: a single neuron, from scratch

Goal: understand exactly what one artificial neuron computes, and how it can
*learn* its own settings from examples. Everything is plain Python, no libraries.

## The files (run them in order)

| File | What you learn |
|---|---|
| `part1_neuron.py` | Inputs, weights, bias, activation: what a neuron computes |
| `part2_learning.py` | Loss and gradient descent: how a neuron learns (Celsius to Fahrenheit) |
| `part3_and_gate.py` | Learning a yes/no rule, and a first taste of the chain rule |

Run one with `python3 part1_neuron.py`. Each file ends with a "Try it yourself"
experiment. Do them: breaking things is the fastest way to learn.

## Key ideas

**Neuron.** Takes some numbers in, gives one number out:

```
z   = x1*w1 + x2*w2 + ... + bias     (weighted sum)
out = activation(z)
```

- **Inputs (x)**: the facts the neuron sees.
- **Weights (w)**: how much each input matters. Positive pushes toward "yes",
  negative toward "no", near zero means "ignore this".
- **Bias (b)**: the neuron's default leaning, before it sees any input.
- **Activation**: a function applied to `z`. We use *sigmoid*, which squashes
  any number into 0..1 so the output reads like a probability. Without an
  activation, stacking neurons would collapse into one big straight-line
  formula; activations are what let networks learn curvy, complex patterns.

**Loss.** One number that says how wrong the neuron is. We use squared error,
`(prediction - target)²`: zero when perfect, big when far off.

**Gradient.** The slope of the loss with respect to each weight: "if I nudge
this weight up a tiny bit, does the loss go up or down, and how fast?"

**Gradient descent.** Repeatedly nudge every weight a small step *against* its
gradient (downhill). The step size is the **learning rate**: too small and
learning crawls, too big and it overshoots and explodes (part 2 shows both).

**Chain rule.** When there are several steps between a weight and the loss
(weight → z → sigmoid → loss), the slope is the product of the slopes of each
step. Part 3 does this by hand. Doing it automatically across many layers is
called **backpropagation**, and it's how every deep network is trained.

## Connection to analog hardware (Mythic)

Look at the weighted sum again: multiply each input by a weight, then add them
up. A big network does billions of these. On a normal chip (CPU/GPU) every
weight is fetched from memory and multiplied digitally, and moving all that
data around costs most of the energy.

Analog in-memory compute does the math with physics instead:

- Each **weight** is stored as the **conductance** of a memory cell (how easily
  current flows through it). Mythic uses flash memory cells for this.
- Each **input** is applied as a **voltage**.
- Ohm's law gives current = voltage × conductance: that's the **multiply**.
- Wires joining many cells add their currents together (Kirchhoff's current law):
  that's the **sum**.

So a whole weighted sum happens in one step, right where the weights live.
The catch: analog values are noisy and limited in precision (roughly 8 bits),
so models must be trained to tolerate that. We'll come back to this once we
have real networks to put on such a chip.

## Check yourself

1. In part 1, why does "sunny, cold, dry" land at exactly 0.50?
2. In part 2, what happens with `learning_rate = 1.0`, and why?
3. Why can't one neuron learn XOR? (Hint: try it in part 3. Answer in lesson 2.)
