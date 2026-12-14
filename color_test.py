# Color test: shine the primary and secondary colors of light on the 27-diode
# color neuron (no valve) and see how fast it fires for each.
# Light colors add: yellow = red + green light, cyan = green + blue, magenta = red + blue,
# white = all three. Each red, green or blue part is at full brightness.

import math
import matplotlib.pyplot as plt

# Photodiodes (same as color_photodiode_neuron.py)
peak_current = 30e-12              # amps
color_peaks = [450, 540, 600]      # nm: blue, green, red diodes
color_width = 50                   # nm
spots = 9                          # 3x3 grid, every spot sees the same light

# Capacitor
capacitance = 30e-15               # 30 femtofarads
threshold = 0.5                    # volts

# Time
dt = 1e-7                          # 0.1 microsecond per step
steps = 10000                      # 1 millisecond per color

# Light sources: red 650 nm, green 540 nm, blue 450 nm
red = 650
green = 540
blue = 450

colors = {
    "red":     [red],
    "green":   [green],
    "blue":    [blue],
    "yellow":  [red, green],
    "cyan":    [green, blue],
    "magenta": [red, blue],
    "white":   [red, green, blue],
}

def diode_current(peak, wavelength):
    distance = (wavelength - peak) / color_width
    return peak_current * math.exp(-0.5 * distance * distance)

rates = {}
for name, wavelengths in colors.items():
    # Add up the current from all 27 diodes for this light
    current = 0.0
    for wavelength in wavelengths:
        for peak in color_peaks:
            current = current + diode_current(peak, wavelength) * spots

    # Run the neuron for 1 millisecond and count spikes
    voltage = 0.0
    spikes = 0
    for step in range(steps):
        voltage = voltage + current / capacitance * dt
        if voltage >= threshold:
            spikes = spikes + 1
            voltage = 0.0

    rates[name] = spikes / (steps * dt)
    print(name.ljust(8), round(current * 1e12), "pA  ", round(rates[name]), "spikes per second")

# Plot: a bar for each color
bar_colors = ["red", "green", "blue", "gold", "cyan", "magenta", "lightgray"]
plt.figure(figsize=(8, 4))
plt.bar(list(rates), [r / 1000 for r in rates.values()], color=bar_colors, edgecolor="black")
plt.ylabel("fire rate (thousand spikes per second)")
plt.title("Color neuron: fire rate for each color of light")
plt.tight_layout()
plt.savefig("color_test.png")
plt.show()
