# Neuron array: 9 diode-capacitor stacks in a 3x3 grid.
# Each spot is its own neuron: its blue, green and red photodiodes charge its OWN
# tiny capacitor, and it fires on its own output. 9 spots = 9 outputs, so the
# array can see where each color is, not just the total.

import math
import matplotlib.pyplot as plt

# Photodiodes (same as color_photodiode_neuron.py)
peak_current = 30e-12              # amps
color_peaks = [450, 540, 600]      # nm: blue, green, red diodes
color_width = 50                   # nm

# Each stack's capacitor: 5 femtofarads (3 tiny diodes and a short wire)
capacitance = 5e-15
threshold = 0.5                    # volts

# Time
dt = 1e-7                          # 0.1 microsecond per step
steps = 10000                      # 1 millisecond per pattern

wavelength_of = {"R": 650, "G": 540, "B": 450}

# Each spot gets one color of light: R = red, G = green, B = blue, . = dark
patterns = {
    "red left, green right": ["RRG",
                              "RRG",
                              "RRG"],
    "red/green checker":     ["RGR",
                              "GRG",
                              "RGR"],
    "red/green scattered":   ["GRR",
                              "RGR",
                              "RRG"],
    "all 3 in stripes":      ["RGB",
                              "RGB",
                              "RGB"],
    "all 3 scattered":       ["RGB",
                              "BRG",
                              "GBR"],
    "red cross on dark":     [".R.",
                              "RRR",
                              ".R."],
}

def diode_current(peak, wavelength):
    distance = (wavelength - peak) / color_width
    return peak_current * math.exp(-0.5 * distance * distance)

def stack_rate(letter):
    # One stack: add its 3 diodes' current, charge its capacitor, count spikes
    current = 0.0
    if letter != ".":
        for peak in color_peaks:
            current = current + diode_current(peak, wavelength_of[letter])
    voltage = 0.0
    spikes = 0
    for step in range(steps):
        voltage = voltage + current / capacitance * dt
        if voltage >= threshold:
            spikes = spikes + 1
            voltage = 0.0
    return spikes / (steps * dt)

# Run every pattern through the 9 stacks
maps = {}
for name, grid in patterns.items():
    rate_map = []
    for row in grid:
        rate_map.append([stack_rate(letter) for letter in row])
    maps[name] = rate_map
    print(name)
    for light_row, rate_row in zip(grid, rate_map):
        print("  ", light_row, "  ", "  ".join(str(round(r / 1000)).rjust(3) for r in rate_row), "thousand spikes/s")

# Plot: the light pattern and the 9 fire rates for each pattern
swatch = {"R": "red", "G": "green", "B": "blue", ".": "black"}
fig, axes = plt.subplots(2, len(patterns), figsize=(3 * len(patterns), 6))
for col, name in enumerate(patterns):
    light_ax = axes[0][col]
    rate_ax = axes[1][col]
    grid = patterns[name]
    for r in range(3):
        for c in range(3):
            light_ax.add_patch(plt.Rectangle((c, 2 - r), 1, 1, color=swatch[grid[r][c]]))
    light_ax.set_xlim(0, 3)
    light_ax.set_ylim(0, 3)
    light_ax.set_xticks([])
    light_ax.set_yticks([])
    light_ax.set_title(name, fontsize=10)

    rate_map = maps[name]
    rate_ax.imshow([[x / 1000 for x in row] for row in rate_map], cmap="gray", vmin=0, vmax=25)
    for r in range(3):
        for c in range(3):
            rate_ax.text(c, r, str(round(rate_map[r][c] / 1000)), ha="center", va="center", color="tab:orange", fontsize=12)
    rate_ax.set_xticks([])
    rate_ax.set_yticks([])

axes[0][0].set_ylabel("light")
axes[1][0].set_ylabel("fire rate\n(thousand / s)")
plt.tight_layout()
plt.savefig("neuron_array.png")
plt.show()
