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


# ---------------------------------------------------------------------------
# MAKING A SYNAPSE
# ---------------------------------------------------------------------------

def new_synapse(start_weight):
    s = {}
    # Program the flash pair to the starting weight.
    # A positive weight goes in the plus cell, a negative one in the minus cell.
    if start_weight >= 0:
        s["plus"] = start_weight + random.gauss(0, program_noise)
        s["minus"] = 0.0
    else:
        s["plus"] = 0.0
        s["minus"] = -start_weight + random.gauss(0, program_noise)
    s["cap"] = 0.0                                   # capacitor starts at the middle
    s["pump_strength"] = 1 + random.gauss(0, pump_mismatch)   # this synapse's pump
    s["plus_writes"] = 1                             # count the first programming
    s["minus_writes"] = 1
    s["pulses"] = 0                                  # flash pulses from overflow
    s["refreshes"] = 0                               # full rewrites of the pair
    return s


# ---------------------------------------------------------------------------
# READING THE WEIGHT (what the summing wire "sees")
# ---------------------------------------------------------------------------

def read_weight(s):
    weight = s["plus"] - s["minus"] + s["cap"]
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
    # One programming pulse. Its size is random-ish (flash_step_noise).
    step = flash_step * (1 + random.gauss(0, flash_step_noise))
    if step < 0:
        step = 0.0
    s["pulses"] = s["pulses"] + 1
    if direction == "up":
        # Flash is easy to push UP, so "up" means: push the plus cell up.
        s["plus"] = min(s["plus"] + step, flash_max)
        s["plus_writes"] = s["plus_writes"] + 1
    else:
        # Pushing a cell DOWN needs a block erase, so instead
        # "down" means: push the MINUS cell up.
        s["minus"] = min(s["minus"] + step, flash_max)
        s["minus_writes"] = s["minus_writes"] + 1
    # If either cell is getting full, rewrite the pair from scratch.
    if s["plus"] > refresh_level * flash_max or s["minus"] > refresh_level * flash_max:
        refresh(s)


def refresh(s):
    # Erase both cells and program the same weight back in, small.
    # Example: plus=14.5, minus=13.0 (weight 1.5) becomes plus=1.5, minus=0.
    weight = s["plus"] - s["minus"]
    if weight >= 0:
        s["plus"] = weight + random.gauss(0, program_noise)
        s["minus"] = 0.0
    else:
        s["plus"] = 0.0
        s["minus"] = -weight + random.gauss(0, program_noise)
    s["plus_writes"] = s["plus_writes"] + 1
    s["minus_writes"] = s["minus_writes"] + 1
    s["refreshes"] = s["refreshes"] + 1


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
        most_writes = max(most_writes, s["plus_writes"], s["minus_writes"])
    print("  flash pulses per weight (average):", round(total_pulses / len(synapses), 1))
    print("  full rewrites (refreshes), all weights:", total_refreshes)
    print("  most writes on any one flash cell:", most_writes,
          "(endurance about", flash_endurance, "->",
          round(100 * most_writes / flash_endurance, 2), "% used)")
