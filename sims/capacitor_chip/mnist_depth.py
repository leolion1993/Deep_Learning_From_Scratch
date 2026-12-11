# mnist_depth.py
#
# How DEEP can a converter-free chip go?
#
# Earlier, 8 layers failed even in perfect math. That was the training
# recipe, not the chip. Two standard tricks fix it:
#
# 1. BETTER STARTING WEIGHTS ("He initialization"): each layer's random
#    starting weights are scaled to its number of inputs (bigger layers get
#    smaller weights), so signals don't fade out or blow up layer by layer.
#
# 2. SKIP CONNECTIONS: each hidden layer ADDS its result to its input
#    instead of replacing it:     next = input + clampedReLU(input x weights)
#    Signals and blame get a straight shortcut through the whole stack, so
#    nothing fades. On the chip this is almost free: adding is just joining
#    two currents on one wire (Kirchhoff). For backprop the blame simply
#    flows through the shortcut too (blame on the input = blame on the
#    output + blame through the layer).
#    The added-up signal is limited to the supply rails (here -4 to 4).
#
# Layout: 784 pixels -> 100 (first layer) -> (depth - 1) skip layers of
# 100 -> 10 outputs. Clamped ReLU squash. 2 passes of training.
#
# Three versions per depth:
#   PERFECT MATH:     digital, no noise
#   CONVERTER-FREE:   noise, fixed offsets and the cap filter (K=16) from
#                     mnist_no_converters.py, plain-number weights, trained
#                     on the chip
#   WHOLE CHIP:       the same, plus flash + capacitor weights and the full
#                     standard design (chip_grid.use_standard_design():
#                     wear, flagged healing with spares, heat drift, uneven
#                     pumps with trim-cell calibration)
#
# First run:   python get_mnist.py
# Then:        python mnist_depth.py      (about 16 minutes)

import time
import numpy as np
import chip_grid as chip
import mnist_chip as digits
import mnist_no_converters as noconv     # noise settings and helpers

epochs = 2
batch_size = 10
learning_rate = 0.01
width = 100
skip_branch_scale = 0.3   # skip layers start with smaller weights, so each
                          # one starts as a small correction on top
rail = 4.0                # the summed signal can't go past the supply rails
K = 16                    # cap filter: average 16 readings


def starting_weights(depth, rng):
    sizes = [784] + [width] * depth + [10]
    Ws = []
    for i in range(len(sizes) - 1):
        # He initialization: random spread = square root of (2 / inputs)
        W = rng.normal(0, np.sqrt(2 / sizes[i]), (sizes[i] + 1, sizes[i + 1]))
        W[-1] = 0                                # biases start at 0
        if 0 < i < len(sizes) - 2:
            W = W * skip_branch_scale            # skip layers
        if i == len(sizes) - 2:
            W = W * 0.5                          # output layer
        Ws.append(W)
    return Ws, sizes


def forward(Ws, x, mode, amps, rng):
    # mode: "ideal" or "analog". Returns layer inputs, slopes and output shares.
    acts = [x]
    slopes = []
    a = x
    h = None
    for layer, W in enumerate(Ws):
        total = a @ W
        if mode == "analog":
            total = total + rng.normal(0, noconv.grid_noise / np.sqrt(K), total.shape)
            offset, gain = amps[layer]
            total = (total + offset * noconv.offset_spread) * (1 + gain * noconv.gain_spread)
        if layer == len(Ws) - 1:
            return acts, slopes, digits.softmax(total)
        branch = np.clip(total, 0, 1)                         # clamped ReLU
        slopes.append(((total > 0) & (total < 1)).astype(float))
        if layer == 0:
            h = branch
        else:
            h = np.clip(h + branch, -rail, rail)              # SKIP: add currents
        if mode == "analog":
            h = h + rng.normal(0, noconv.line_noise / np.sqrt(K), h.shape)
        a = digits.add_bias_input(h)
        acts.append(a)


def train(depth, mode, chip_weights=False, seed=1):
    rng = np.random.default_rng(seed)
    Ws, sizes = starting_weights(depth, rng)
    amps = noconv.make_amps(sizes[1:], seed)
    if chip_weights:
        grids = [chip.new_grid(W) for W in Ws]
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(60000)
        for b in range(0, 60000, batch_size):
            pick = order[b:b + batch_size]
            x = digits.add_bias_input(digits.train_x[pick])
            if chip_weights:
                Ws = [chip.read_weights(g) for g in grids]
            acts, slopes, out = forward(Ws, x, mode, amps, rng)
            target = np.zeros(out.shape)
            target[np.arange(len(pick)), digits.train_y[pick]] = 1
            # BACKPROP with skip connections
            last = len(Ws) - 1
            changes = [None] * len(Ws)
            error = out - target
            changes[last] = -learning_rate * (acts[last].T @ error)
            blame = error @ Ws[last][:-1].T             # blame on the last hidden signal
            for layer in range(last - 1, -1, -1):        # count down
                blame_in = blame * slopes[layer]          # through the ReLU switch
                changes[layer] = -learning_rate * (acts[layer].T @ blame_in)
                if layer > 0:
                    # shortcut blame + blame back through this layer's weights
                    blame = blame + blame_in @ Ws[layer][:-1].T
            for layer in range(len(Ws)):
                if chip_weights:
                    chip.charge_pump(grids[layer], changes[layer], batch_size)
                else:
                    Ws[layer] = Ws[layer] + changes[layer]
            step = step + 1
            if chip_weights and chip.heal_on and step % digits.heal_every == 0:
                for g in grids:
                    chip.heal_next(g)
    if chip_weights:
        Ws = [chip.flash_weights(g) for g in grids]
        global last_grids
        last_grids = grids
    acts, slopes, out = forward(Ws, digits.add_bias_input(digits.test_x), mode, amps, rng)
    return 100 * (out.argmax(axis=1) == digits.test_y).mean()


if __name__ == "__main__":
    start = time.time()
    chip.use_standard_design()
    print("Depth test: He starting weights + skip connections, clamped ReLU, 2 passes")
    print()
    print("  hidden layers   perfect math   converter-free   whole chip")
    for depth in [4, 8, 12, 16]:
        ideal = train(depth, "ideal")
        analog = train(depth, "analog")
        whole = train(depth, "analog", chip_weights=True)
        worn = sum(int((g["writes"] >= chip.flash_endurance).sum()) for g in last_grids)
        print("   ", str(depth).rjust(2), "          ", noconv.cell(ideal), "     ",
              noconv.cell(analog), "    ", noconv.cell(whole),
              "   (worn-out cells:", worn, ",", round(time.time() - start), "s )")
