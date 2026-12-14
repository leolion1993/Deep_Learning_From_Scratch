# Neuron array: a 3x3 square grid of 9 color neurons.
# Each neuron is a full copy of color_photodiode_neuron.py: 27 photodiodes
# (3x3 spots, a blue, green and red diode at each spot) charging its own
# 30 fF capacitor, firing on its own output.
# Together they cover a 9x9 image (243 diodes, 9 capacitors). Each neuron sees
# its own 3x3 patch of the image, so the array can see where the light is.

import math
import matplotlib.pyplot as plt

# Photodiodes (same as color_photodiode_neuron.py)
peak_current = 30e-12              # amps
color_peaks = [450, 540, 600]      # nm: blue, green, red diodes
color_width = 50                   # nm

# Each neuron's capacitor (same as color_photodiode_neuron.py)
capacitance = 30e-15               # 30 femtofarads
threshold = 0.5                    # volts

# Time
dt = 1e-7                          # 0.1 microsecond per step
steps = 10000                      # 1 millisecond per pattern

wavelength_of = {"R": 650, "G": 540, "B": 450}

# 9x9 images. Each spot gets one color of light: R = red, G = green, B = blue, . = dark
patterns = {
    "red left, green right": ["RRRRRRGGG",
                              "RRRRRRGGG",
                              "RRRRRRGGG",
                              "RRRRRRGGG",
                              "RRRRRRGGG",
                              "RRRRRRGGG",
                              "RRRRRRGGG",
                              "RRRRRRGGG",
                              "RRRRRRGGG"],
    "big red/green checker": ["RRRGGGRRR",
                              "RRRGGGRRR",
                              "RRRGGGRRR",
                              "GGGRRRGGG",
                              "GGGRRRGGG",
                              "GGGRRRGGG",
                              "RRRGGGRRR",
                              "RRRGGGRRR",
                              "RRRGGGRRR"],
    "fine red/green checker": ["RGRGRGRGR",
                               "GRGRGRGRG",
                               "RGRGRGRGR",
                               "GRGRGRGRG",
                               "RGRGRGRGR",
                               "GRGRGRGRG",
                               "RGRGRGRGR",
                               "GRGRGRGRG",
                               "RGRGRGRGR"],
    "red cross on dark":     ["...RRR...",
                              "...RRR...",
                              "...RRR...",
                              "RRRRRRRRR",
                              "RRRRRRRRR",
                              "RRRRRRRRR",
                              "...RRR...",
                              "...RRR...",
                              "...RRR..."],
    "small red dot":         [".........",
                              ".........",
                              ".........",
                              ".........",
                              "....R....",
                              ".........",
                              ".........",
                              ".........",
                              "........."],
    "blue diagonal on green": ["BGGGGGGGG",
                               "GBGGGGGGG",
                               "GGBGGGGGG",
                               "GGGBGGGGG",
                               "GGGGBGGGG",
                               "GGGGGBGGG",
                               "GGGGGGBGG",
                               "GGGGGGGBG",
                               "GGGGGGGGB"],
}

def diode_current(peak, wavelength):
    distance = (wavelength - peak) / color_width
    return peak_current * math.exp(-0.5 * distance * distance)

def neuron_rate(image, top, left):
    # One neuron: add the current from its 27 diodes (the 3x3 patch at top, left),
    # charge its capacitor, and count spikes
    current = 0.0
    for r in range(top, top + 3):
        for c in range(left, left + 3):
            letter = image[r][c]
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

# Run every pattern through the 9 neurons
maps = {}
for name, image in patterns.items():
    rate_map = []
    for top in [0, 3, 6]:
        rate_map.append([neuron_rate(image, top, left) for left in [0, 3, 6]])
    maps[name] = rate_map
    print(name, "(thousand spikes per second)")
    for row in rate_map:
        print("   ", "  ".join(str(round(r / 1000)).rjust(3) for r in row))

# Plot: the light image and the 9 fire rates for each pattern
swatch = {"R": "red", "G": "green", "B": "blue", ".": "black"}
fig, axes = plt.subplots(2, len(patterns), figsize=(3 * len(patterns), 6))
for col, name in enumerate(patterns):
    light_ax = axes[0][col]
    rate_ax = axes[1][col]
    image = patterns[name]
    for r in range(9):
        for c in range(9):
            light_ax.add_patch(plt.Rectangle((c, 8 - r), 1, 1, color=swatch[image[r][c]]))
    for line in [3, 6]:
        light_ax.axhline(line, color="white", linewidth=1)
        light_ax.axvline(line, color="white", linewidth=1)
    light_ax.set_xlim(0, 9)
    light_ax.set_ylim(0, 9)
    light_ax.set_xticks([])
    light_ax.set_yticks([])
    light_ax.set_title(name, fontsize=10)

    rate_map = maps[name]
    rate_ax.imshow([[x / 1000 for x in row] for row in rate_map], cmap="gray", vmin=0, vmax=40)
    for r in range(3):
        for c in range(3):
            rate_ax.text(c, r, str(round(rate_map[r][c] / 1000)), ha="center", va="center", color="tab:orange", fontsize=12)
    rate_ax.set_xticks([])
    rate_ax.set_yticks([])

axes[0][0].set_ylabel("light (white lines: each neuron's patch)")
axes[1][0].set_ylabel("fire rate\n(thousand / s)")
plt.tight_layout()
plt.savefig("neuron_array.png")
plt.show()
