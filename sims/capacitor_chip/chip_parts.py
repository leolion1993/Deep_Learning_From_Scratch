# chip_parts.py
#
# The building blocks of leo's "capacitor + flash" learning chip,
# written as plain Python so we can test the idea before building it.
#
# Nothing here is run on its own. The other files in this folder
# do "import chip_parts" and use the pieces.
#
# ONE SYNAPSE (one weight) is made of:
#   - two flash cells, "plus" and "minus". Weight from flash = plus - minus.
#     Flash keeps its value with no power and no leak.
#   - one capacitor. It holds a small signed offset ("cap"). 0 = the middle
#     level = "add nothing". Positive adds, negative subtracts.
#   - The read wire adds both currents, so:
#         weight = plus - minus + cap
#   - a charge pump that drips fixed-size packets of charge into the cap
#   - a comparator that fires ONE flash pulse when the cap passes a level,
#     then resets the cap to the middle.
#
# NEW PYTHON THING: the dictionary ("dict")
#   A dict is like a list, but each slot has a NAME instead of a number.
#       s = {"cap": 0.0, "pulses": 0}
#       s["cap"]            -> reads the slot named "cap"
#       s["cap"] = 0.05     -> changes it
#   We use one dict per synapse so all its parts stay together.
#
# ALL THE PHYSICAL NUMBERS BELOW ARE MADE UP but in a plausible range.
# They are in "weight units" (the same units as the weights in your
# lesson files), not in real volts or microsiemens.

import math
import random

# ---------------------------------------------------------------------------
# CHIP SETTINGS (other files change these to run experiments)
# ---------------------------------------------------------------------------

flash_step = 0.1          # how much one programming pulse moves a flash cell
flash_step_noise = 0.2    # each pulse is off by about 20% (flash is imprecise)
flash_max = 16.0          # a flash cell can't hold more than this
refresh_level = 0.9       # when a cell reaches 90% of max, rewrite the pair fresh
program_noise = 0.02      # error left after a careful "program and verify" write

overflow_level = 0.1      # comparator trips when |cap| reaches this
cap_rail = 0.3            # the cap can't charge past this (power supply limit)
pump_packet = 0.0005      # one charge packet from the pump (200 packets = one overflow)
pump_mismatch = 0.1       # each synapse's pump is about 10% stronger/weaker
leak_per_step = 0.001     # fraction of the cap's charge lost each time step

read_noise = 0.0          # random wobble added every time a weight is read

flash_endurance = 10000   # a flash cell wears out after roughly this many writes
wear_on = False           # False: only COUNT writes. True: worn cells get worse
                          # (wear_and_healing.py turns this on)

heal_drift = 0.0          # heat from healing one cell makes its NEIGHBORS lose
                          # about this fraction of their stored charge (0.05 = 5%)
heal_cap_leak = 0.0       # ...and the neighbors' capacitors lose this fraction


# ---------------------------------------------------------------------------
# ONE FLASH CELL
# ---------------------------------------------------------------------------
# Each flash cell is its own little dict:
#   "g"        what it stores (its conductance, in weight units)
#   "writes"   writes since it was last healed (this is what wears it)
#   "lifetime" every write it has ever had
#   "heals"    how many times it has been healed with heat
#
# WEAR (only when wear_on = True): every write traps a few electrons in the
# cell's insulating layer. As "writes" gets close to flash_endurance:
#   - pulses get SMALLER (trapped charge pushes back)
#   - pulses get SLOPPIER (more random)
#   - the cell can't hold as much (its top end shrinks)
# At the endurance limit a pulse does nothing at all: the cell is stuck.

def new_cell(value):
    return {"g": value, "writes": 0, "lifetime": 0, "heals": 0}


def wear(cell):
    # 0.0 = brand new, 1.0 = worn out
    if not wear_on:
        return 0.0
    return min(cell["writes"] / flash_endurance, 1.0)


def cell_max(cell):
    return flash_max * (1 - 0.5 * wear(cell))


def count_write(cell):
    cell["writes"] = cell["writes"] + 1
    cell["lifetime"] = cell["lifetime"] + 1


def pulse_cell(cell):
    # One programming pulse pushes the cell UP a bit.
    w = wear(cell)
    step = flash_step * (1 - w) * (1 + random.gauss(0, flash_step_noise * (1 + 3 * w)))
    if step < 0:
        step = 0.0
    cell["g"] = min(cell["g"] + step, cell_max(cell))
    count_write(cell)


def program_cell(cell, value):
    # Erase the cell, then "program and verify": pulse, compare its current
    # to the target with a comparator, pulse again... until close enough.
    # A worn cell lands less accurately.
    w = wear(cell)
    if w >= 1.0:
        count_write(cell)       # a dead cell won't take the new value
        return
    cell["g"] = min(value + random.gauss(0, program_noise * (1 + 3 * w)), cell_max(cell))
    if cell["g"] < 0:
        cell["g"] = 0.0
    count_write(cell)


# ---------------------------------------------------------------------------
# MAKING A SYNAPSE
# ---------------------------------------------------------------------------

def new_synapse(start_weight):
    s = {}
    # Program the flash pair to the starting weight.
    # A positive weight goes in the plus cell, a negative one in the minus cell.
    s["plus"] = new_cell(0.0)
    s["minus"] = new_cell(0.0)
    if start_weight >= 0:
        program_cell(s["plus"], start_weight)
        count_write(s["minus"])
    else:
        count_write(s["plus"])
        program_cell(s["minus"], -start_weight)
    s["cap"] = 0.0                                   # capacitor starts at the middle
    s["pump_strength"] = 1 + random.gauss(0, pump_mismatch)   # this synapse's pump
    s["pulses"] = 0                                  # flash pulses from overflow
    s["refreshes"] = 0                               # full rewrites of the pair
    return s


# ---------------------------------------------------------------------------
# READING THE WEIGHT (what the summing wire "sees")
# ---------------------------------------------------------------------------

def flash_weight(s):
    return s["plus"]["g"] - s["minus"]["g"]


def read_weight(s):
    weight = flash_weight(s) + s["cap"]
    if read_noise > 0:
        weight = weight + random.gauss(0, read_noise)
    return weight


# ---------------------------------------------------------------------------
# TRAINING: charge pump -> comparator -> flash pulse
# ---------------------------------------------------------------------------

def charge_pump(s, change):
    # The training rule asks for "change". The pump can only deliver whole
    # packets, so round to the nearest whole number of packets.
    # A change smaller than half a packet gets rounded to 0 and is LOST.
    packets = round(change / pump_packet)
    s["cap"] = s["cap"] + packets * pump_packet * s["pump_strength"]
    # The cap can't go past the supply rails.
    if s["cap"] > cap_rail:
        s["cap"] = cap_rail
    if s["cap"] < -cap_rail:
        s["cap"] = -cap_rail
    comparator(s)


def comparator(s):
    # If the cap has drifted far enough, move that change into flash.
    if s["cap"] >= overflow_level:
        flash_pulse(s, "up")
        s["cap"] = 0.0          # reset to the middle
    elif s["cap"] <= -overflow_level:
        flash_pulse(s, "down")
        s["cap"] = 0.0


def flash_pulse(s, direction):
    s["pulses"] = s["pulses"] + 1
    if direction == "up":
        # Flash is easy to push UP, so "up" means: push the plus cell up.
        pulse_cell(s["plus"])
    else:
        # Pushing a cell DOWN needs a block erase, so instead
        # "down" means: push the MINUS cell up.
        pulse_cell(s["minus"])
    # If either cell is getting full, rewrite the pair from scratch.
    # (Only if BOTH cells hold something: if one is empty, the weight is just
    # at the top of its range and a rewrite would change nothing.)
    nearly_full = (s["plus"]["g"] > refresh_level * cell_max(s["plus"])
                   or s["minus"]["g"] > refresh_level * cell_max(s["minus"]))
    both_used = min(s["plus"]["g"], s["minus"]["g"]) > flash_step
    if nearly_full and both_used:
        refresh(s)


def refresh(s):
    # Erase both cells and program the same weight back in, small.
    # Example: plus=14.5, minus=13.0 (weight 1.5) becomes plus=1.5, minus=0.
    weight = flash_weight(s)
    if weight >= 0:
        program_cell(s["plus"], weight)
        program_cell(s["minus"], 0.0)
    else:
        program_cell(s["plus"], 0.0)
        program_cell(s["minus"], -weight)
    s["refreshes"] = s["refreshes"] + 1


# ---------------------------------------------------------------------------
# HEALING: copy -> heat -> swap, with one rotating spare cell per group
# ---------------------------------------------------------------------------
# Heating a flash cell ("thermal annealing") frees the trapped electrons, so
# the wear goes away. But the same heat lets the STORED electrons escape too,
# so the cell's value is scrambled. So we never heat a cell that's in use:
#   1. COPY its value into the group's spare flash cell (program and verify,
#      comparing currents, so it stays analog). A capacitor can't be the
#      backup: it would leak away during the milliseconds of heating.
#   2. SWAP: the spare takes the cell's place in the synapse.
#   3. HEAT the old cell. It's healed, its value is garbage, and it becomes
#      the group's new spare.
# The chip keeps running the whole time, and each cell gets healed in turn.

def new_heal_group(synapses):
    # A group = some synapses + ONE spare cell + a pointer saying whose turn it is.
    slots = []
    for s in synapses:
        slots.append([s, "plus"])        # [which synapse, which side]
        slots.append([s, "minus"])
    return {"slots": slots, "spare": new_cell(0.0), "next": 0}


def heal_next(group):
    s, side = group["slots"][group["next"]]   # whose turn it is
    old = s[side]
    spare = group["spare"]
    program_cell(spare, old["g"])     # 1. copy into the spare
    s[side] = spare                   # 2. swap it in
    old["writes"] = 0                 # 3. heat: wear is gone...
    old["g"] = random.uniform(0, flash_max)   # ...but so is its value
    old["heals"] = old["heals"] + 1
    group["spare"] = old              # healed cell waits as the new spare
    heat_neighbors(group, group["next"])
    group["next"] = (group["next"] + 1) % len(group["slots"])
    # ^ % means "remainder": it wraps the pointer back to 0 after the last slot


def heat_neighbors(group, healed):
    # The heater warms the cells right next door too (the slot before and the
    # slot after the healed one, in the group's row of cells).
    # Warm flash lets some stored electrons escape, so the neighbor's value
    # sinks toward 0 by roughly heal_drift (a bit more or less each time).
    # Warm capacitors leak faster, so the neighbor's cap loses heal_cap_leak.
    for n in [healed - 1, healed + 1]:
        if n < 0 or n >= len(group["slots"]):
            continue                  # no neighbor past the edge of the group
        s, side = group["slots"][n]
        cell = s[side]
        loss = cell["g"] * heal_drift * (1 + random.gauss(0, 0.5))
        cell["g"] = max(cell["g"] - max(loss, 0.0), 0.0)
        s["cap"] = s["cap"] * (1 - heal_cap_leak)


def leak(s):
    # Every time step the cap loses a little charge toward the middle.
    s["cap"] = s["cap"] - s["cap"] * leak_per_step


def learning_switch_off(synapses):
    # Flip the chip to "running" mode: caps go back to the middle.
    # Whatever change was still sitting in a cap (below the overflow level)
    # is thrown away. Only flash is left.
    for s in synapses:
        s["cap"] = 0.0


# ---------------------------------------------------------------------------
# A NEURON
# ---------------------------------------------------------------------------

def sigmoid(total):
    # The same squash as in your lessons. (On the chip this is the
    # differential-pair "squash amp". Its natural curve is tanh, which is
    # just a stretched and shifted sigmoid, so the idea is the same.)
    return 1 / (1 + math.exp(-total))


def neuron_output(synapses, inputs):
    # synapses: a list of synapse dicts, ONE MORE than inputs.
    # The last synapse is the bias: its input is always 1.
    total = 0.0
    for i in range(len(inputs)):
        total = total + inputs[i] * read_weight(synapses[i])
    total = total + 1 * read_weight(synapses[-1])     # [-1] means "the last one"
    return sigmoid(total)


# ---------------------------------------------------------------------------
# REPORTS
# ---------------------------------------------------------------------------

def wear_report(synapses):
    # How hard did training use the flash?
    total_pulses = 0
    total_refreshes = 0
    most_writes = 0
    for s in synapses:
        total_pulses = total_pulses + s["pulses"]
        total_refreshes = total_refreshes + s["refreshes"]
        most_writes = max(most_writes, s["plus"]["lifetime"], s["minus"]["lifetime"])
    print("  flash pulses per weight (average):", round(total_pulses / len(synapses), 1))
    print("  full rewrites (refreshes), all weights:", total_refreshes)
    print("  most writes on any one flash cell:", most_writes,
          "(endurance about", flash_endurance, "->",
          round(100 * most_writes / flash_endurance, 2), "% used)")
