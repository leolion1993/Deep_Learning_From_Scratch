# mnist_grow_prune.py
#
# A chip that REWIRES ITSELF: it starts with too few neurons, grows new ones
# when it's struggling, and switches off connections that do nothing.
#
# THE CONTROLLER (two levels, both digital, both tiny):
#   - Each tile has a little STATE MACHINE (a few dozen logic gates) for
#     routine local jobs. In this sim that's the heal swap (chip_grid.heal_next).
#   - One small CHIP-LEVEL PROCESSOR (a microcontroller, like a small RISC-V
#     core) for big, rare decisions: the routing table (which columns are
#     wired in), power-on calibration, heal scheduling, the learn switch,
#     and the grow and prune rules below.
#   The controller NEVER sees the data (weights and signals stay analog).
#   It only gets yes/no FLAGS from comparators the chip already has, and it
#   sends back settings like "connect column 37". Mostly it's asleep.
#
# FLAGS the controller listens to (all from existing comparators):
#   - "wrong": the error circuit says the right answer's share was under 50%
#   - "pinned": a neuron's output sat at its clamp (maxed out)
#   - "at limit": a weight's flash cell is near its top with the other empty
#   - "near zero": during a calibration check, a weight's plus and minus
#     cells are almost equal (the weight is about 0)
#
# GROW RULE: every check, if the wrong-rate is still above 10% and hasn't
#   improved by at least 0.5 points since the last check (a plateau), or
#   lots of neurons are pinned, or lots of weights are at their limit:
#   wire in 5 more neurons from the pool of spare columns. Their input
#   weights start small and random, their OUTGOING weights start at 0, so
#   at first they change nothing and nothing that works gets disturbed.
# PRUNE RULE: a weight that is near zero at 3 checks in a row gets switched
#   off (its pump disconnected, its cells freed). Brand-new neurons get a
#   grace period, since their outgoing weights start at 0 on purpose.
#
# Uses the WHOLE standard design (chip_grid.use_standard_design()), no
# converters with the cap filter, clamped ReLU, 1 hidden layer, 3 passes.
# Three runs:
#   FIXED 100:       100 hidden neurons from the start
#   FIXED 10:        stuck with 10 neurons
#   GROW + PRUNE:    starts with 10, pool of 90 spare columns
#
# First run:   python get_mnist.py
# Then:        python mnist_grow_prune.py      (about 7 minutes)

import time
import numpy as np
import chip_grid as chip
import mnist_chip as digits
import mnist_depth as deep            # forward pass with noise, offsets, filter

epochs = 3
batch_size = 10
learning_rate = 0.01
pool_size = 100           # physical columns built into the hidden layer
check_every = 500         # batches between controller checks (5,000 pictures)
grow_step = 5             # neurons wired in per grow event
target_wrong = 10.0       # % wrong (in training) the controller is happy with
plateau = 0.5             # less improvement than this (points) = stuck
prune_level = 0.5 * chip.flash_step   # "near zero"
prune_checks = 3          # near zero this many checks in a row -> prune
grace_checks = 3          # new neurons can't be pruned for this many checks


def train(start_neurons, grow, prune, seed=1):
    rng = np.random.default_rng(seed)
    Ws, sizes = deep.starting_weights(1, rng)       # 784 -> 100 -> 10
    amps = deep.noconv.make_amps(sizes[1:], seed)
    grids = [chip.new_grid(W) for W in Ws]

    # ---- the controller's ROUTING TABLE ----
    active = np.zeros(pool_size, dtype=bool)        # which columns are wired in
    active[:start_neurons] = True
    connected = [np.ones(W.shape, dtype=bool) for W in Ws]   # pruned = False
    near_zero_count = [np.zeros(W.shape) for W in Ws]
    age = np.full(pool_size, 99)                    # checks since wired in
    # Unused columns: zero their outgoing weights so they're truly silent
    for g in [grids[1]]:
        g["g"][:, :-1][:, ~active] = 0
    events = {"grow": 0, "prune": 0, "settings sent": 0}
    history = []

    step = 0
    wrong = 0
    seen = 0
    pinned = np.zeros(pool_size)
    last_wrong_rate = 100.0
    for epoch in range(epochs):
        order = rng.permutation(60000)
        for b in range(0, 60000, batch_size):
            pick = order[b:b + batch_size]
            x = digits.add_bias_input(digits.train_x[pick])
            # The routing table decides what's wired: unwired or pruned
            # weights simply aren't connected to the summing wires.
            col_mask = np.append(active, True)           # hidden cols (+bias row)
            masks = [connected[0] * active[None, :],
                     connected[1] * col_mask[:, None]]
            Ws = [chip.read_weights(g) * m for g, m in zip(grids, masks)]
            acts, slopes, out = deep.forward(Ws, x, "analog", amps, rng)
            target = np.zeros(out.shape)
            target[np.arange(len(pick)), digits.train_y[pick]] = 1
            # FLAGS for the controller (just counted, yes/no each)
            wrong += int((out[np.arange(len(pick)), digits.train_y[pick]] < 0.5).sum())
            seen += len(pick)
            pinned += (acts[1][:, :-1] >= 0.99).sum(axis=0)
            # Backprop (1 hidden layer)
            error = out - target
            change_1 = -learning_rate * (acts[1].T @ error)
            blame = (error @ Ws[1][:-1].T) * slopes[0]
            change_0 = -learning_rate * (acts[0].T @ blame)
            chip.charge_pump(grids[0], change_0 * masks[0], batch_size)
            chip.charge_pump(grids[1], change_1 * masks[1], batch_size)
            step = step + 1
            if chip.heal_on and step % digits.heal_every == 0:
                for g in grids:
                    chip.heal_next(g)           # per-tile state machines

            # ---- CONTROLLER CHECK ----
            if step % check_every == 0:
                wrong_rate = 100 * wrong / seen
                n_active = int(active.sum())
                pinned_frac = (pinned[active] / seen > 0.5).mean()
                limit_frac = 0.0
                for g in grids:
                    top = chip.refresh_level * chip.flash_max
                    at_limit = (g["g"] > top).any(axis=0)
                    limit_frac = max(limit_frac, float(at_limit.mean()))
                stuck = (wrong_rate > target_wrong and
                         last_wrong_rate - wrong_rate < plateau)
                if grow and (stuck or pinned_frac > 0.5 or limit_frac > 0.01) \
                        and n_active < pool_size:
                    new = np.where(~active)[0][:grow_step]
                    active[new] = True
                    age[new] = 0
                    # input weights: fresh small random (He); outgoing: 0
                    W0 = rng.normal(0, np.sqrt(2 / 784), (785, len(new))) * 1.0
                    W0[-1] = 0
                    for i, col in enumerate(new):
                        fresh = chip.new_grid(W0[:, i:i + 1])
                        grids[0]["g"][:, :, col] = fresh["g"][:, :, 0]
                        grids[0]["cap"][:, col] = 0
                        grids[1]["g"][:, col, :] = 0
                        grids[1]["cap"][col, :] = 0
                    events["grow"] += 1
                    events["settings sent"] += len(new)
                if prune:
                    for layer in [0, 1]:
                        w = chip.flash_weights(grids[layer])
                        near = np.abs(w) < prune_level
                        near_zero_count[layer] = np.where(near, near_zero_count[layer] + 1, 0)
                        old_enough = age >= grace_checks
                        if layer == 0:
                            ok = np.ones(w.shape, bool) * old_enough[None, :]
                        else:
                            ok = np.append(old_enough, True)[:, None] * np.ones(w.shape, bool)
                        cut = (near_zero_count[layer] >= prune_checks) & connected[layer] & ok
                        cut = cut & (masks[layer] > 0)
                        connected[layer][cut] = False
                        n_cut = int(cut.sum())
                        if n_cut:
                            events["prune"] += n_cut
                            events["settings sent"] += 1
                age += 1
                history.append([step * batch_size, int(active.sum()), round(wrong_rate, 1)])
                last_wrong_rate = wrong_rate
                wrong = 0
                seen = 0
                pinned[:] = 0

    # Test: learn switch off, flash only, routing table as it ended
    col_mask = np.append(active, True)
    masks = [connected[0] * active[None, :], connected[1] * col_mask[:, None]]
    Ws = [chip.flash_weights(g) * m for g, m in zip(grids, masks)]
    acts, slopes, out = deep.forward(Ws, digits.add_bias_input(digits.test_x), "analog", amps, rng)
    acc = 100 * (out.argmax(axis=1) == digits.test_y).mean()
    in_use = sum(int(m.sum()) for m in masks)
    return acc, int(active.sum()), in_use, events, history


if __name__ == "__main__":
    start = time.time()
    chip.use_standard_design()
    results = []
    for label, n, grow, prune in [["FIXED 100 neurons", 100, False, False],
                                  ["FIXED 10 neurons", 10, False, False],
                                  ["GROW + PRUNE (start 10)", 10, True, True]]:
        acc, neurons, weights, events, history = train(n, grow, prune)
        results.append([label, acc, neurons, weights, events])
        print(label, ":", round(acc, 2), "%  (", round(time.time() - start), "s )")
        if grow:
            print("   how it grew  (pictures seen, neurons, % wrong in training):")
            for h in history:
                print("     ", h)

    print()
    print("SUMMARY")
    print("  ", "network".ljust(26), "accuracy   neurons   weights in use   grow events   pruned")
    for label, acc, neurons, weights, events in results:
        print("  ", label.ljust(26), (str(round(acc, 2)) + "%").ljust(10), str(neurons).rjust(6),
              str(weights).rjust(14), str(events["grow"]).rjust(12), str(events["prune"]).rjust(10))
