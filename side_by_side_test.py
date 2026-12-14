# Side-by-side color test: instead of blending colors, put different colors on
# different spots of the 3x3 grid and see how fast the 27-diode neuron fires.
# Each spot gets one color of light at full brightness: R = red, G = green, B = blue,
# . = dark. Then compare with the same amount of light blended evenly over all spots.

import math
import matplotlib.pyplot as plt

# Photodiodes (same as color_photodiode_neuron.py)
peak_current = 30e-12              # amps
color_peaks = [450, 540, 600]      # nm: blue, green, red diodes
color_width = 50                   # nm

# Capacitor
capacitance = 30e-15               # 30 femtofarads
threshold = 0.5                    # volts

# Time
dt = 1e-7                          # 0.1 microsecond per step
steps = 10000                      # 1 millisecond per pattern

wavelength_of = {"R": 650, "G": 540, "B": 450}

patterns = {
    "red left, green right": ["RRG",
                            "RRG",
                            "RRG"],
    "red/green checker":   ["RGR",
                            "GRG",
                            "RGR"],
    "red/green scattered": ["GRR",
                            "RGR",
                            "RRG"],
    "red left, blue right":  ["RRB",
                            "RRB",
                            "RRB"],
    "red/blue checker":    ["RBR",
                            "BRB",
                            "RBR"],
    "all 3 in stripes":    ["RGB",
                            "RGB",
                            "RGB"],
    "all 3 scattered":     ["RGB",
                            "BRG",
                            "GBR"],
}

def diode_current(peak, wavelength):
    distance = (wavelength - peak) / color_width
    return peak_current * math.exp(-0.5 * distance * distance)

def spot_current(colors):
    # colors = {"R": amount, ...} of light on one spot; returns current from its 3 diodes
    current = 0.0
    for letter, amount in colors.items():
        for peak in color_peaks:
            current = current + amount * diode_current(peak, wavelength_of[letter])
    return current

def fire_rate(current):
    voltage = 0.0
    spikes = 0
    for step in range(steps):
        voltage = voltage + current / capacitance * dt
        if voltage >= threshold:
            spikes = spikes + 1
            voltage = 0.0
    return spikes / (steps * dt)

side_rates = []
blend_rates = []
print("pattern               side by side   blended")
for name, grid in patterns.items():
    # Side by side: each spot has its own color
    side_current = 0.0
    counts = {"R": 0, "G": 0, "B": 0}
    for row in grid:
        for letter in row:
            if letter != ".":
                side_current = side_current + spot_current({letter: 1.0})
                counts[letter] = counts[letter] + 1

    # Blended: the same light mixed evenly, so every spot gets 1/9 of each color's total
    blend = {}
    for letter in counts:
        blend[letter] = counts[letter] / 9
    blend_current = 9 * spot_current(blend)

    side_rates.append(fire_rate(side_current))
    blend_rates.append(fire_rate(blend_current))
    print(name.ljust(22), round(side_rates[-1]), "      ", round(blend_rates[-1]))

# Plot: side by side vs blended for each pattern
names = list(patterns)
x = range(len(names))
plt.figure(figsize=(10, 4))
plt.bar([i - 0.2 for i in x], [r / 1000 for r in side_rates], width=0.4, label="side by side")
plt.bar([i + 0.2 for i in x], [r / 1000 for r in blend_rates], width=0.4, label="blended")
plt.xticks(list(x), names, rotation=20)
plt.ylabel("fire rate (thousand spikes per second)")
plt.title("Same light, side by side vs blended")
plt.legend()
plt.tight_layout()
plt.savefig("side_by_side_test.png")
plt.show()
