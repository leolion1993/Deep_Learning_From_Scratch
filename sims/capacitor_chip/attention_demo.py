# attention_demo.py
#
# Part 2 of leo's chip: ATTENTION with capacitor grids.
#
# Sentence: "the cat sat on the mat because it was tired"
# Question: which word does "it" mean?
#
# The steps (same as in our chat):
#   1. Make label + content for every word using FIXED flash grids.
#   2. Store them as charges in capacitor grids (fast, cheap, temporary).
#   3. Compare: the question goes in as voltages, each column's current
#      = question x that word's label (Ohm + Kirchhoff). All words at once.
#   4. Pick: a softmax circuit turns scores into shares that add to 1.
#   5. Blend: shares drive the content grid -> "it" gets cat's meaning.
#   6. Clear: just let the capacitors leak.
#
# Run it with:   python attention_demo.py
#
# ALL PHYSICAL NUMBERS ARE MADE UP but plausible.

import math
import random

random.seed(1)

# ---------------------------------------------------------------------------
# THE WORDS
# ---------------------------------------------------------------------------
# Each word gets 4 hand-picked numbers ("features"):
#     [alive, place/thing, action, little-word]
# A real model learns hundreds of these. 4 is enough to see the idea.
words = ["the", "cat", "sat", "on", "the", "mat", "because", "it", "was", "tired"]
features = [
    [0, 0, 0, 1],   # the
    [1, 0, 0, 0],   # cat
    [0, 0, 1, 0],   # sat
    [0, 0, 0, 1],   # on
    [0, 0, 0, 1],   # the
    [0, 1, 0, 0],   # mat
    [0, 0, 0, 1],   # because
    [0, 0, 0, 1],   # it
    [0, 0, 1, 0],   # was
    [0, 0, 1, 0],   # tired
]

# The question "it" asks. In a real model, earlier layers would already have
# mixed "tired" into "it" and a LEARNED question grid would turn that into
# "I'm looking for something ALIVE". Here we just hand-pick that question:
question_alive = [4, 0, 0, 0]
# And a second sentence ending "...because it was flat" would ask for a THING:
question_thing = [0, 4, 0, 0]

# ---------------------------------------------------------------------------
# CHIP SETTINGS (made up)
# ---------------------------------------------------------------------------
flash_program_noise = 0.02   # fixed flash grids: small programming error
cap_write_noise = 0.03       # writing a charge into a cap is ~3% off
cap_leak_time = 1000.0       # microseconds for a cap to lose ~63% of its charge
cap_leak_mismatch = 0.3      # each cap leaks ~30% faster or slower than average
read_noise = 0.05            # wobble on each column current
softmax_mismatch = 0.05      # the softmax transistors aren't perfectly matched


# ---------------------------------------------------------------------------
# STEP 1: fixed flash grids (label grid, content grid)
# ---------------------------------------------------------------------------
def make_flash_grid(perfect_grid):
    # Program each number into flash. Flash keeps it, but it's a bit off.
    grid = []
    for row in perfect_grid:
        new_row = []
        for value in row:
            new_row.append(value + random.gauss(0, flash_program_noise))
        grid.append(new_row)
    return grid


def grid_multiply(grid, vector):
    # The analog multiply: voltages "vector" go in on the rows, each output
    # wire adds up voltage x conductance (Ohm + Kirchhoff).
    # Plain-math name: matrix times vector.
    result = []
    for row in grid:
        total = 0.0
        for i in range(len(vector)):
            total = total + row[i] * vector[i]
        result.append(total)
    return result


# A real model LEARNS these grids. Here they just copy the features
# (a grid with 1s on the diagonal passes each number straight through).
identity = [[1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]]
label_flash = make_flash_grid(identity)
content_flash = make_flash_grid(identity)


# ---------------------------------------------------------------------------
# STEP 2: write labels and contents into CAPACITOR grids
# ---------------------------------------------------------------------------
def write_caps(vectors):
    # One column per word. Each cell = one capacitor, written with a bit of
    # noise, and given its own leak speed (no two caps are identical).
    caps = []
    for vector in vectors:
        column = []
        for value in vector:
            charge = value * (1 + random.gauss(0, cap_write_noise))
            my_leak_time = cap_leak_time * (1 + random.gauss(0, cap_leak_mismatch))
            column.append([charge, my_leak_time])     # [what it holds, how fast it leaks]
        caps.append(column)
    return caps


def read_caps(caps, microseconds):
    # What the caps hold after some time has passed.
    # Charge leaks away like  charge x e^(-time / leak_time)
    vectors = []
    for column in caps:
        values = []
        for cell in column:
            charge = cell[0]
            my_leak_time = cell[1]
            values.append(charge * math.exp(-microseconds / my_leak_time))
        vectors.append(values)
    return vectors


# ---------------------------------------------------------------------------
# STEPS 3-5: compare, pick, blend
# ---------------------------------------------------------------------------
def softmax_circuit(scores, analog):
    # Transistors run "below threshold" give a current that grows like e^voltage.
    # All of them share ONE fixed supply current, so the shares must add to 1.
    # That's exactly softmax, built from physics.
    currents = []
    for score in scores:
        current = math.exp(score)
        if analog:
            current = current * (1 + random.gauss(0, softmax_mismatch))
        currents.append(current)
    total = sum(currents)
    return [c / total for c in currents]


def attend(question, labels, contents, analog):
    # 3. Compare: one score per word = question . label
    scores = []
    for label in labels:
        score = 0.0
        for i in range(len(question)):
            score = score + question[i] * label[i]
        if analog:
            score = score + random.gauss(0, read_noise)
        scores.append(score)
    # 4. Pick
    shares = softmax_circuit(scores, analog)
    # 5. Blend: add up every word's content, weighted by its share
    blended = [0.0, 0.0, 0.0, 0.0]
    for w in range(len(words)):
        for i in range(4):
            blended[i] = blended[i] + shares[w] * contents[w][i]
    return shares, blended


def show(title, shares, blended):
    # Print the shares as percentages, biggest first.
    order = sorted(range(len(words)), key=lambda w: -shares[w])
    # ^ sorts the word positions so the biggest share comes first
    top = ""
    for w in order[0:3]:
        top = top + words[w] + " " + str(round(100 * shares[w])) + "%   "
    print("  ", title.ljust(26), top)
    print("  ", "".ljust(26), "blended meaning [alive, thing, action, little]:",
          [round(x, 2) for x in blended])


# ---------------------------------------------------------------------------
# RUN IT
# ---------------------------------------------------------------------------
# Step 1: every word passes through the fixed flash grids
labels = [grid_multiply(label_flash, f) for f in features]
contents = [grid_multiply(content_flash, f) for f in features]

# Step 2: store in capacitor grids
label_caps = write_caps(labels)
content_caps = write_caps(contents)

print('"the cat sat on the mat because it was tired" -- who is "it"?')
print()
shares, blended = attend(question_alive, features, features, analog=False)
show("DIGITAL (perfect)", shares, blended)

for t in [0, 100, 500, 1000, 3000, 10000]:
    labels_now = read_caps(label_caps, t)
    contents_now = read_caps(content_caps, t)
    shares, blended = attend(question_alive, labels_now, contents_now, analog=True)
    show("CHIP after " + str(t) + " us", shares, blended)

print()
print('Same caps, other question: "...because it was flat" -- looking for a thing')
shares, blended = attend(question_thing, features, features, analog=False)
show("DIGITAL (perfect)", shares, blended)
shares, blended = attend(question_thing, read_caps(label_caps, 0),
                         read_caps(content_caps, 0), analog=True)
show("CHIP after 0 us", shares, blended)

print()
print("Step 6, CLEAR: after 10000 us the caps hold almost nothing,")
print("so the grid is ready for the next sentence with no erase step.")
leftover = read_caps(label_caps, 10000)
biggest = max(max(abs(v) for v in column) for column in leftover)
print("  biggest charge left in the label grid:", round(biggest, 4), "(it started at about 1)")
