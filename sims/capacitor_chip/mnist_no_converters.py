# mnist_no_converters.py
#
# Can the chip pass signals from layer to layer WITHOUT converters?
#
# WITH CONVERTERS (like Mythic): after each layer, an ADC turns the analog
# outputs into digital numbers (8 bits here), the squash (sigmoid) is done
# exactly in digital, and a DAC turns them back into clean voltages for the
# next layer. Clean, but the converters cost a lot of energy and space.
#
# NO CONVERTERS: each layer's summing wire goes into an analog squash amp,
# and its output voltage drives the next layer's rows directly. Cheaper, but
# nothing ever cleans the signal up, so imperfections can pile up:
#   - FIXED OFFSETS: every squash amp is slightly off-center and has a
#     slightly different gain (transistors are never identical). These are
#     the same every time, so training on the chip can learn around them.
#   - RANDOM NOISE: every reading wobbles a little (heat noise). This is
#     different every time, so training can't learn it away.
#   - CAPACITOR FILTER (option): let a capacitor average each signal for a
#     while before passing it on. Averaging K readings shrinks random noise
#     by the square root of K (K = 16 -> noise 4x smaller), but each layer
#     is K times slower. It does nothing for fixed offsets.
#
# Both versions still have noise inside the grids (the column sums), and
# both need ONE reader at the very end to pick the answer.
#
# TRAINED ON THE CHIP vs TRAINED DIGITAL: we also try training a perfect
# digital network and then copying it onto the noisy chip (what most analog
# chips do today), versus training directly on the noisy chip so training
# "sees" the offsets and learns around them.
#
# To keep this fast, the weights here are plain numbers (no flash/cap model):
# this file is about the SIGNAL between layers. The last part runs the best
# version again with the full flash + capacitor weights from chip_grid.py.
#
# ALL NOISE NUMBERS ARE MADE-UP PLACEHOLDERS.
#
# First run:   python get_mnist.py
# Then:        python mnist_no_converters.py      (about 15 minutes)

import time
import numpy as np
import chip_grid as chip
import mnist_chip as digits    # reuses the pictures and helper functions

# ---------------------------------------------------------------------------
# NOISE SETTINGS (placeholders), in the same units as the network's numbers
# ---------------------------------------------------------------------------
offset_spread = 0.3    # each squash amp is off-center by about this much
gain_spread = 0.1      # ...and its gain is off by about 10%
grid_noise = 0.1       # random wobble on every column sum (both versions)
line_noise = 0.05      # random wobble on each analog output voltage (no converters)
adc_bits = 8           # converter resolution (with converters)

squash = "sigmoid"     # "sigmoid" or "relu" (clamped ReLU, see squash_fn)

epochs = 2
batch_size = 10
learning_rate = 0.05
width = 100            # neurons per hidden layer


def make_amps(sizes, seed):
    # Fixed imperfections, one set per squash amp. Chosen once, like a
    # real chip coming out of the factory.
    rng = np.random.default_rng(seed + 100)
    amps = []
    for n in sizes:
        amps.append([rng.normal(0, 1, n), rng.normal(0, 1, n)])   # [offset, gain]
    return amps


def squash_fn(total):
    # Returns the squashed signal AND its slope (needed for backprop's blame).
    if squash == "relu":
        # CLAMPED ReLU: 0 below 0, straight line from 0 to 1, flat at 1.
        # On a chip: a current mirror passes current only one way (that's
        # the "0 below 0"), and runs out of supply current at the top (the
        # clamp). Its slope is just 1 or 0, so backprop only needs a switch:
        # "was this neuron in its straight part?"
        h = np.clip(total, 0, 1)
        slope = ((total > 0) & (total < 1)).astype(float)
    else:
        h = digits.sigmoid(total)
        slope = h * (1 - h)
    return h, slope


def quantize(v):
    # What an ADC with adc_bits bits does to a number between 0 and 1
    levels = 2 ** adc_bits - 1
    return np.round(np.clip(v, 0, 1) * levels) / levels


def forward(Ws, x, path, amps, scale, K, rng):
    # Run the network. Returns the list of every layer's inputs (bias column
    # included) and the output shares.
    #   path:  "ideal", "converters" or "analog"
    #   scale: multiplies every noise number (1 = the settings above)
    #   K:     how many readings the capacitor filter averages (1 = no filter)
    acts = [x]
    slopes = []
    a = x
    for layer, W in enumerate(Ws):
        total = a @ W
        last = layer == len(Ws) - 1
        if path != "ideal":
            # noise inside the grid, averaged by the cap filter if K > 1
            total = total + rng.normal(0, grid_noise * scale / np.sqrt(K), total.shape)
        if path == "analog":
            offset, gain = amps[layer]
            total = (total + offset * offset_spread * scale) * (1 + gain * gain_spread * scale)
        if last:
            break
        h, slope = squash_fn(total)
        slopes.append(slope)
        if path == "converters":
            h = quantize(h)                                  # ADC, digital squash, DAC
        if path == "analog":
            h = h + rng.normal(0, line_noise * scale / np.sqrt(K), h.shape)
        a = digits.add_bias_input(h)
        acts.append(a)
    return acts, slopes, digits.softmax(total)


def train(depth, path, train_path, scale=1.0, K=1, seed=1, chip_weights=False):
    # train_path: how the network runs WHILE training ("ideal" = train
    # digital first). path: how it runs when TESTED.
    rng = np.random.default_rng(seed)
    sizes = [784] + [width] * depth + [10]
    Ws = []
    for i in range(len(sizes) - 1):
        limit = 1 / np.sqrt(sizes[i])
        Ws.append(rng.uniform(-limit, limit, (sizes[i] + 1, sizes[i + 1])))
    amps = make_amps(sizes[1:], seed)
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
            acts, slopes, out = forward(Ws, x, train_path, amps, scale, K, rng)
            target = np.zeros(out.shape)
            target[np.arange(len(pick)), digits.train_y[pick]] = 1
            error = out - target
            # Backprop, layer by layer from the end (same rule as always).
            # The blame uses the ACTUAL signals the chip produced.
            changes = [None] * len(Ws)
            for layer in range(len(Ws) - 1, -1, -1):        # counts down
                changes[layer] = -learning_rate * (acts[layer].T @ error)
                if layer > 0:
                    error = (error @ Ws[layer][:-1].T) * slopes[layer - 1]
            for layer in range(len(Ws)):
                if chip_weights:
                    chip.charge_pump(grids[layer], changes[layer], batch_size)
                else:
                    Ws[layer] = Ws[layer] + changes[layer]
            step = step + 1
            if chip_weights and chip.heal_on and step % digits.heal_every == 0:
                for g in grids:
                    chip.heal_next(g)        # heal flagged cells, during training
    if chip_weights:
        Ws = [chip.flash_weights(g) for g in grids]
        global last_grids
        last_grids = grids                   # so we can report wear afterwards
    # Test on the 10,000 test pictures, running the way the chip runs
    acts, slopes, out = forward(Ws, digits.add_bias_input(digits.test_x), path, amps, scale, K, rng)
    return 100 * (out.argmax(axis=1) == digits.test_y).mean()


def cell(value):
    return (str(round(value, 1)) + "%").rjust(9)


def main():
    start = time.time()
    print("Test accuracy on 10,000 digit pictures (", epochs, "passes of training )")
    print()
    print("PART 1: how many hidden layers can the signal pass through?")
    print("  depth  ideal   converters  NO conv,      NO conv,     NO conv, trained on chip")
    print("                 (on chip)   trained       trained      + cap filter (K=16,")
    print("                             digital       on chip      16x slower)")
    for depth in [1, 2, 3, 4]:
        print("   ", depth,
              cell(train(depth, "ideal", "ideal")),
              cell(train(depth, "converters", "converters")),
              "   ", cell(train(depth, "analog", "ideal")),
              "   ", cell(train(depth, "analog", "analog")),
              "   ", cell(train(depth, "analog", "analog", K=16)),
              "   (", round(time.time() - start), "s )")

    print()
    print("PART 2: 3 hidden layers, turning ALL the noise and offsets up or down")
    print("  noise x  converters  NO conv,trained digital  NO conv,trained on chip  + cap filter")
    for scale in [0.5, 1, 2, 4]:
        print("   ", str(scale).ljust(4),
              cell(train(3, "converters", "converters", scale)),
              "      ", cell(train(3, "analog", "ideal", scale)),
              "              ", cell(train(3, "analog", "analog", scale)),
              "       ", cell(train(3, "analog", "analog", scale, K=16)),
              "   (", round(time.time() - start), "s )")

    print()
    print("PART 3: CLAMPED ReLU squash instead of sigmoid, going deeper")
    print("        (ReLU needs smaller nudges: learning rate 0.01)")
    global squash, learning_rate
    squash = "relu"
    learning_rate = 0.01
    print("  depth  ideal   converters  NO conv,trained on chip  + cap filter")
    for depth in [2, 4, 6, 8]:
        print("   ", depth,
              cell(train(depth, "ideal", "ideal")),
              cell(train(depth, "converters", "converters")),
              "       ", cell(train(depth, "analog", "analog")),
              "        ", cell(train(depth, "analog", "analog", K=16)),
              "   (", round(time.time() - start), "s )")
    squash = "sigmoid"
    learning_rate = 0.05

    print()
    print("PART 4: THE WHOLE DESIGN. Flash + capacitor weights, no converters,")
    print("        2 hidden layers, trained on chip, cap filter K=16, flash wear on")
    print("        (endurance scaled to 1,000), comparator-flagged healing with")
    print("        1 spare per 16 cells, 5% heat drift on neighbors.")
    chip.wear_on = True
    chip.flash_endurance = 1000
    chip.heal_on = True
    chip.heal_mode = "flagged"
    chip.flag_level = 0.35
    chip.heal_drift = 0.05
    chip.heal_cap_leak = 0.1
    acc = train(2, "analog", "analog", K=16, chip_weights=True)
    print("   test accuracy:", round(acc, 2), "%   (", round(time.time() - start), "s )")
    digits.wear_report(last_grids)


if __name__ == "__main__":
    main()
