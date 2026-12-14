# Red-seeking neuron: one neuron that learns to "look for" red.
#
# Same 27 color photodiodes as color_photodiode_neuron.py (blue, green, red at each
# of 9 grid spots), all feeding one tiny capacitor that fires when it passes the threshold.
#
# New parts:
# 1. A gate on each color channel (a weight). It sets how much of that color's current
#    gets into the capacitor. A negative weight means that color drains the capacitor instead.
# 2. A rate tracker: a leaky circuit that every spike bumps up and that slowly leaks
#    away, so its level follows the fire rate.
# 3. The rule: the target rate is the rate red light produces. If the tracker says
#    the neuron fires faster than the red it is seeing, the gates on the colors that
#    were active get closed a little. If slower, they open a little.
#    Blue and green light don't count toward the target, so their gates keep
#    closing until they stop making the neuron fire.

import math
import random
import matplotlib.pyplot as plt

random.seed(1)

# Photodiodes (same as color_photodiode_neuron.py)
peak_current = 30e-12              # amps
color_peaks = [450, 540, 600]      # nm: blue, green, red diodes
color_names = ["blue", "green", "red"]
color_width = 50                   # nm
spots = 9                          # 3x3 grid, every spot sees the same light here

# Light colors we shine on it
light_colors = [450, 540, 650]     # nm: blue, green, red light

# Capacitor
capacitance = 30e-15               # 30 femtofarads
threshold = 0.5                    # volts

# Time
dt = 5e-7                          # 0.5 microsecond per step
trial_steps = 4000                 # 2 milliseconds per trial

# Rate tracker: leaks with a 0.5 ms time constant, reads in spikes per second
tracker_time = 0.5e-3

# Gates (weights), start fully open
weights = [1.0, 1.0, 1.0]
learning_rate = 0.1

def diode_current(peak, wavelength):
    distance = (wavelength - peak) / color_width
    return peak_current * math.exp(-0.5 * distance * distance)

def channel_currents(light):
    # light = [blue amount, green amount, red amount], each 0 to 1
    # returns the current from each color channel (all 9 spots added up)
    currents = []
    for peak in color_peaks:
        current = 0.0
        for amount, wavelength in zip(light, light_colors):
            current = current + amount * diode_current(peak, wavelength)
        currents.append(current * spots)
    return currents

def run_neuron(light):
    # Shine the light for one trial; return the fire rate the tracker reads
    currents = channel_currents(light)
    total = 0.0
    for w, c in zip(weights, currents):
        total = total + w * c
    voltage = 0.0
    tracker = 0.0
    for step in range(trial_steps):
        voltage = voltage + total / capacitance * dt
        if voltage < 0.0:
            voltage = 0.0          # can't drain below ground
        tracker = tracker - tracker / tracker_time * dt
        if voltage >= threshold:
            voltage = 0.0
            tracker = tracker + 1.0 / tracker_time
    return tracker, currents

# The target: the fire rate pure red light gives with all gates open
red_rate = run_neuron([0.0, 0.0, 1.0])[0]
print("red target rate:", round(red_rate), "spikes per second")

tests = {"blue": [1, 0, 0], "green": [0, 1, 0], "red": [0, 0, 1], "red+blue": [1, 0, 1]}

before = {}
for name in tests:
    before[name] = run_neuron(tests[name])[0]

# Training: random mixes of blue, green and red light
weight_history = [list(weights)]
for trial in range(2000):
    light = [random.random(), random.random(), random.random()]
    rate, currents = run_neuron(light)
    target = light[2] * red_rate             # the rate the red in this light makes
    error = (rate - target) / red_rate       # + means firing too fast
    for i in range(3):
        activity = currents[i] / (peak_current * spots)
        weights[i] = weights[i] - learning_rate * error * activity
        weights[i] = max(-1.0, min(1.0, weights[i]))
    weight_history.append(list(weights))

after = {}
for name in tests:
    after[name] = run_neuron(tests[name])[0]

print("gates after training:", [round(w, 2) for w in weights], "(blue, green, red)")
print("fire rate (spikes per second), before -> after:")
for name in tests:
    print("  ", name, round(before[name]), "->", round(after[name]))

# Plot: gates during training, and fire rates before and after
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))

for i, line_color in enumerate(["tab:blue", "tab:green", "tab:red"]):
    left.plot([w[i] for w in weight_history], color=line_color, label=color_names[i] + " gate")
left.axhline(0, color="gray", linewidth=0.5)
left.set_xlabel("training trial")
left.set_ylabel("gate (weight)")
left.set_title("Gates while learning to look for red")
left.legend()

names = list(tests)
x = range(len(names))
right.bar([i - 0.2 for i in x], [before[n] / 1000 for n in names], width=0.4, color="lightgray", label="before")
right.bar([i + 0.2 for i in x], [after[n] / 1000 for n in names], width=0.4, color="tab:red", label="after")
right.set_xticks(list(x))
right.set_xticklabels([n + " light" for n in names])
right.set_ylabel("fire rate (thousand spikes per second)")
right.set_title("Fire rate for each light")
right.legend()

plt.tight_layout()
plt.savefig("red_seeking_neuron.png")
plt.show()
