# chip_grid.py
#
# The SAME chip as chip_parts.py (flash pair + capacitor per weight, charge
# pump, comparator overflow, plus/minus trick, refresh, wear, healing with a
# rotating spare), but for a whole GRID of weights at once, using numpy.
#
# WHY: the digit network has about 80,000 weights. chip_parts.py handles one
# weight at a time with Python loops, which would take hours. numpy does the
# same math on a whole table of numbers in one go, about 100x faster.
#
# ---------------------------------------------------------------------------
# NUMPY IN 2 MINUTES
# ---------------------------------------------------------------------------
#   import numpy as np          numpy is an add-on; "np" is its short name
#   a = np.zeros((3, 4))        a table (an "array") of 3 rows x 4 columns, all 0
#   a + 1, a * 2                math on EVERY number in the table at once
#   a[1, 2]                     row 1, column 2
#   a[0]                        all of row 0
#   x @ W                       "matrix multiply": inputs x go in on the rows of
#                               the weight grid W, every column adds up
#                               input x weight. That's Ohm + Kirchhoff, for a
#                               whole layer in one line.
#   mask = a > 0.5              a table of True/False, one per number
#   a[mask] = 0                 change only the numbers where mask is True
#   np.where(mask, b, c)        pick from b where True, from c where False
#   rng.normal(0, 1, shape)     a table of random numbers (bell curve)
# ---------------------------------------------------------------------------
#
# A grid is a dict holding tables. For a layer with n_in inputs and n_out
# neurons, the weights are a table of (n_in + 1) rows x n_out columns.
# The extra last row is the bias (its input is always 1).
#
# Flash cells are stored as ONE table of shape (2, rows, columns):
#   g[0] = all the PLUS cells, g[1] = all the MINUS cells.
#
# ALL PHYSICAL NUMBERS ARE MADE UP. These are scaled for the digit network,
# whose weights are small (mostly between -1 and 1), so the flash step is
# 0.01 instead of the 0.1 used for the beach neuron. That's about 200
# flash steps across the weight range, roughly an 8-bit weight.

import numpy as np

rng = np.random.default_rng(1)     # numpy's random number maker, seeded

# ---- chip settings (mnist_chip.py changes some of these) ----
flash_step = 0.01
flash_step_noise = 0.2
flash_max = 2.0
refresh_level = 0.9
program_noise = 0.002

overflow_level = 0.01
cap_rail = 0.03
pump_packet = 0.00005        # 200 packets per overflow, like before
pump_mismatch = 0.1
leak_per_step = 0.0001
pump_up_bias = 0.0           # UNEVEN PUMPS: every pump's "up" packets are this
                             # much stronger than its "down" packets (0.05 = 5%)
pump_up_spread = 0.0         # ...plus a random extra for each pump (its own mismatch)
pump_trim_error = None       # CALIBRATION FIX: None = no fix. A number = after
                             # calibration, the up/down difference left over
                             # (random, about this size, e.g. 0.005 = 0.5%)

flash_endurance = 10000
wear_on = False

heal_on = False
heal_group_size = 16         # 16 flash cells share 1 spare cell
heal_mode = "rotate"         # "rotate": every cell in turn, on a schedule
                             # "flagged": only cells the comparator flagged,
                             #            using the group's spare
                             # "in_place": only flagged cells, NO spares: heat the
                             #            cell where it is, lose its value, and let
                             #            training learn the weight back
                             # Every group gets the same 1 spare either way: on a
                             # multipurpose chip we can't know ahead which cells
                             # will be busy, so the comparator decides.
anneal_leftover = 0.2        # after heating, a cell holds a random leftover
                             # between 0 and this (mostly erased)
flag_level = 0.25            # a pulse that moved the cell less than a quarter
                             # of a normal step "didn't take": flag that cell
heal_drift = 0.0             # each heal makes the 2 neighbor cells lose this
                             # fraction of their stored charge (heat)
heal_cap_leak = 0.0          # ...and their capacitors lose this fraction


def new_grid(start_weights):
    rows, cols = start_weights.shape
    grid = {}
    g = np.zeros((2, rows, cols))
    positive = start_weights >= 0
    g[0] = np.where(positive, start_weights, 0.0)       # plus cells
    g[1] = np.where(positive, 0.0, -start_weights)      # minus cells
    g = g + np.abs(rng.normal(0, program_noise, g.shape)) * (g > 0)
    grid["g"] = g
    grid["cap"] = np.zeros((rows, cols))
    grid["pump"] = 1 + rng.normal(0, pump_mismatch, (rows, cols))
    # How much stronger each pump's "up" is than its "down"
    unevenness = pump_up_bias + rng.normal(0, 1, (rows, cols)) * pump_up_spread
    if pump_trim_error is not None:
        # CALIBRATION: at power-on, each synapse pumps N packets up and N down
        # and its comparator checks whether the cap came back to the middle.
        # A trim (stored in one more flash cell, so it's analog too) adjusts
        # the down-pump until it does. Only a small leftover error remains.
        unevenness = rng.normal(0, pump_trim_error, (rows, cols))
    grid["pump_up"] = grid["pump"] * (1 + unevenness / 2)
    grid["pump_down"] = grid["pump"] * (1 - unevenness / 2)
    grid["writes"] = np.ones((2, rows, cols))     # writes since last heal
    grid["lifetime"] = np.ones((2, rows, cols))   # all writes ever
    grid["pulses"] = 0
    grid["refreshes"] = 0
    # Healing: one spare per group of heal_group_size cells
    n_cells = 2 * rows * cols
    n_groups = -(-n_cells // heal_group_size)     # divide, rounding UP
    grid["spare_writes"] = np.zeros(n_groups)
    grid["spare_lifetime"] = np.zeros(n_groups)
    grid["heal_next"] = 0                         # whose turn, inside each group
    grid["heals"] = 0
    grid["flagged"] = np.zeros((2, rows, cols), dtype=bool)   # True = needs healing
    grid["flags"] = 0                             # how many times a cell got flagged
    grid["wear_at_heal"] = 0.0                    # adds up wear of cells when healed
    return grid


def flash_weights(grid):
    return grid["g"][0] - grid["g"][1]


def read_weights(grid):
    # What the summing wires see: flash plus the capacitor offsets
    return flash_weights(grid) + grid["cap"]


def wear(grid):
    if not wear_on:
        return np.zeros(grid["writes"].shape)
    return np.minimum(grid["writes"] / flash_endurance, 1.0)


def charge_pump(grid, change, steps):
    # change: a table, the change asked for every weight.
    # Whole packets only: tiny changes round to 0 and are lost.
    packets = np.round(change / pump_packet)
    # Up packets and down packets come from different transistors, so they
    # are not exactly the same size.
    strength = np.where(packets > 0, grid["pump_up"], grid["pump_down"])
    grid["cap"] = grid["cap"] + packets * pump_packet * strength
    grid["cap"] = np.clip(grid["cap"], -cap_rail, cap_rail)   # supply rails
    # Leak: "steps" training examples' worth of time went by
    grid["cap"] = grid["cap"] * (1 - leak_per_step) ** steps
    comparator(grid)


def comparator(grid):
    up = grid["cap"] >= overflow_level
    down = grid["cap"] <= -overflow_level
    # "up" pulses the plus cell, "down" pulses the minus cell
    pulse(grid, 0, up)
    pulse(grid, 1, down)
    grid["cap"][up | down] = 0.0          # | means "or": reset those caps
    grid["pulses"] = grid["pulses"] + int(up.sum() + down.sum())
    refresh_full_cells(grid)


def pulse(grid, side, mask):
    w = wear(grid)[side]
    noise = rng.normal(0, 1, mask.shape) * flash_step_noise * (1 + 3 * w)
    step = np.maximum(flash_step * (1 - w) * (1 + noise), 0)
    top = flash_max * (1 - 0.5 * w)
    cells = grid["g"][side]
    before = cells.copy()
    cells[mask] = np.minimum(cells[mask] + step[mask], top[mask])
    grid["writes"][side][mask] += 1
    grid["lifetime"][side][mask] += 1
    # THE COMPARATOR CHECK: the write-and-check comparator already compares
    # the cell's current before and after. If the pulse barely moved it, the
    # cell is probably worn: flag it. (Skip cells already near their top,
    # where a small move is normal.)
    moved = cells - before
    room = before < top - flash_step
    weak = mask & room & (moved < flag_level * flash_step)
    new_flags = weak & ~grid["flagged"][side]       # ~ means "not"
    grid["flags"] = grid["flags"] + int(new_flags.sum())
    grid["flagged"][side] |= weak


def refresh_full_cells(grid):
    w = wear(grid)
    top = flash_max * (1 - 0.5 * w)
    nearly_full = (grid["g"][0] > refresh_level * top[0]) | (grid["g"][1] > refresh_level * top[1])
    # Only worth rewriting if BOTH cells hold something (that's the wasted
    # part that cancels out). If one cell is empty, the weight itself is at
    # the top of its range, and a rewrite would change nothing.
    both_used = np.minimum(grid["g"][0], grid["g"][1]) > flash_step
    full = nearly_full & both_used
    if not full.any():
        return
    weight = flash_weights(grid)[full]
    positive = weight >= 0
    noise = rng.normal(0, program_noise, weight.shape)
    grid["g"][0][full] = np.where(positive, weight + noise, 0.0)
    grid["g"][1][full] = np.where(positive, 0.0, -weight + noise)
    for side in [0, 1]:
        grid["writes"][side][full] += 1
        grid["lifetime"][side][full] += 1
    grid["refreshes"] = grid["refreshes"] + int(full.sum())


def heal_next(grid):
    # Called every heal_every batches. Which cells get healed depends on heal_mode.
    n_groups = len(grid["spare_writes"])
    size = grid["g"].size
    if heal_mode == "rotate":
        # Every group heals its next cell in turn, healthy or not.
        groups = np.arange(n_groups)
        cells = groups * heal_group_size + grid["heal_next"]
        ok = cells < size                      # the last group may be short
        heal_cells(grid, cells[ok], groups[ok])
        grid["heal_next"] = (grid["heal_next"] + 1) % heal_group_size
    else:
        # "flagged": each group with a flagged cell heals ONE of them
        # (it only has one spare). Groups with no flags do nothing.
        flags = grid["flagged"].reshape(-1)
        padded = np.zeros(n_groups * heal_group_size, dtype=bool)
        padded[:size] = flags
        table = padded.reshape(n_groups, heal_group_size)   # one row per group
        has_flag = table.any(axis=1)
        first = table.argmax(axis=1)            # position of the first flagged cell
        groups = np.arange(n_groups)[has_flag]
        cells = groups * heal_group_size + first[has_flag]
        if heal_mode == "in_place":
            heal_in_place(grid, cells)
        else:
            heal_cells(grid, cells, groups)


def heal_in_place(grid, cells):
    # No spare, no copy: just heat the worn cell where it is. Its wear goes
    # to 0, but its stored value is (mostly) erased. The weight it belonged
    # to jumps, and training has to learn it back.
    flat_g = grid["g"].reshape(-1)
    flat_writes = grid["writes"].reshape(-1)
    flat_flag = grid["flagged"].reshape(-1)
    if wear_on:
        wear_now = np.minimum(flat_writes[cells] / flash_endurance, 1.0)
        grid["wear_at_heal"] = grid["wear_at_heal"] + float(wear_now.sum())
    grid["value_lost"] = grid.get("value_lost", 0.0) + float(np.abs(flat_g[cells]).sum())
    flat_g[cells] = rng.uniform(0, anneal_leftover, cells.shape)
    flat_writes[cells] = 0
    flat_flag[cells] = False
    if heal_drift > 0:
        heat_neighbors(grid, cells)
    grid["heals"] = grid["heals"] + len(cells)


def heal_cells(grid, cells, groups):
    # For each cell: copy its value into its group's spare (program and
    # verify), the spare takes its place, and the old cell is heated. The old
    # cell's wear goes to 0 and it becomes the group's new spare.
    if len(cells) == 0:
        return
    flat_g = grid["g"].reshape(-1)            # view all cells as one long row
    flat_writes = grid["writes"].reshape(-1)
    flat_life = grid["lifetime"].reshape(-1)
    flat_flag = grid["flagged"].reshape(-1)
    if wear_on:
        wear_now = np.minimum(flat_writes[cells] / flash_endurance, 1.0)
        grid["wear_at_heal"] = grid["wear_at_heal"] + float(wear_now.sum())
    spare_w = grid["spare_writes"][groups]
    spare_l = grid["spare_lifetime"][groups]
    # The copy lands a bit off; more off if the spare is worn
    if wear_on:
        spare_wear = np.minimum(spare_w / flash_endurance, 1.0)
    else:
        spare_wear = 0.0
    flat_g[cells] = flat_g[cells] + rng.normal(0, program_noise, cells.shape) * (1 + 3 * spare_wear)
    old_l = flat_life[cells].copy()
    flat_writes[cells] = spare_w + 1          # the spare is now in this slot
    flat_life[cells] = spare_l + 1
    flat_flag[cells] = False                  # the fresh cell isn't flagged
    grid["spare_writes"][groups] = 0          # healed old cell = new spare
    grid["spare_lifetime"][groups] = old_l
    if heal_drift > 0:
        heat_neighbors(grid, cells)
    grid["heals"] = grid["heals"] + len(cells)


def heat_neighbors(grid, healed):
    # The cells right before and after each healed cell (in the long row of
    # cells) get warm: they lose some stored charge, and the capacitor of the
    # weight they belong to leaks extra.
    flat_g = grid["g"].reshape(-1)
    flat_cap = grid["cap"].reshape(-1)
    for offset in [-1, 1]:
        n = healed + offset
        n = n[(n >= 0) & (n < flat_g.size)]      # stay inside the grid
        loss = flat_g[n] * heal_drift * (1 + rng.normal(0, 0.5, n.shape))
        flat_g[n] = np.maximum(flat_g[n] - np.maximum(loss, 0), 0)
        weight_index = n % flat_cap.size          # which weight this cell is part of
        flat_cap[weight_index] = flat_cap[weight_index] * (1 - heal_cap_leak)


def use_standard_design():
    # THE STANDARD DESIGN, as decided so far, all in one place.
    # "global" lets this function change the settings at the top of the file.
    global wear_on, flash_endurance, heal_on, heal_mode, flag_level
    global heal_drift, heal_cap_leak, pump_up_bias, pump_up_spread, pump_trim_error
    wear_on = True              # flash wears out with writes...
    flash_endurance = 1000      # ...scaled down so it shows up in short runs
    heal_on = True              # heal during training only,
    heal_mode = "flagged"       # only cells the comparator flags,
    flag_level = 0.35           # (a pulse that moved less than 35% of a step)
                                # using 1 spare per 16 cells
    heal_drift = 0.05           # each heal drifts its 2 neighbors by ~5%
    heal_cap_leak = 0.1         # and their caps leak 10%
    pump_up_bias = 0.05         # pumps are uneven: up ~5% stronger chip-wide
    pump_up_spread = 0.05       # plus ~5% random per pump...
    pump_trim_error = 0.005     # ...but every synapse has a trim cell, and
                                # power-on calibration leaves only ~0.5% error
