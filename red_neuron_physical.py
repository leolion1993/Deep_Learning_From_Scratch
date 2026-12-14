# Red neuron (physical): one neuron with 27 photodiodes behind a lens, looking at
# printed cards in daylight, with the same flaws as physical_neuron_array.py.
#
# The idea: the neuron sees all three colors, but only red adds charge.
# - Red diodes charge the capacitor (+).
# - Green and blue diodes are wired the other way round, so their current
#   drains the capacitor (-). Green drains harder than blue, because green
#   light overlaps red the most. On a chip the strength is set by diode size:
#   green diodes 1.5 times bigger, blue diodes half size.
# Anything with a lot of green or blue in it (white, gray, yellow, cyan...)
# drains as fast as it charges, so it stays quiet. Only red wins.

import math
import random
import matplotlib.pyplot as plt

random.seed(1)

# ---------------- Light ----------------
wavelengths = list(range(400, 701, 10))   # nm (the lens's IR-cut filter stops the rest)

def daylight(wavelength):
    # Sunlight is close to the glow of a 5500 K hot body (Planck's law, relative units)
    meters = wavelength * 1e-9
    return 1.0 / (meters ** 5 * (math.exp(1.4388e-2 / (meters * 5500)) - 1))

sun = [daylight(w) for w in wavelengths]

# ---------------- Printed cards ----------------
paper_white = 0.85
ink_black = 0.05

def step_up(wavelength, edge):
    # Smooth step from 0 to 1 around the edge wavelength
    return 1.0 / (1.0 + math.exp(-(wavelength - edge) / 12))

def reflect(ink, w):
    if ink == "white":
        amount = 1.0
    elif ink == "gray":
        amount = 0.4
    elif ink == "red":
        amount = step_up(w, 590)
    elif ink == "orange":
        amount = step_up(w, 560)
    elif ink == "yellow":
        amount = step_up(w, 500)
    elif ink == "green":
        amount = step_up(w, 490) * (1 - step_up(w, 580))
    elif ink == "cyan":
        amount = 1 - step_up(w, 585)
    elif ink == "blue":
        amount = 1 - step_up(w, 510)
    elif ink == "magenta":
        amount = 1 - step_up(w, 490) * (1 - step_up(w, 590))
    return ink_black + (paper_white - ink_black) * amount

# ---------------- Photodiodes ----------------
peak_current = 30e-12          # amps, a white card on a green diode
color_peaks = [450, 540, 600]  # nm: blue, green, red diode filters (same as before)
color_width = 50               # nm
wiring = [-0.5, -1.5, +1.0]    # blue drains (half size), green drains (1.5x size), red charges
dark_current = 1e-15           # amps per diode
mismatch = 0.05                # each diode up to about 5% off

def diode_filter(peak, w):
    distance = (w - peak) / color_width
    return math.exp(-0.5 * distance * distance)

scale = peak_current / sum(s * paper_white * diode_filter(540, w) for s, w in zip(sun, wavelengths))

def ink_currents(ink):
    # Current from one full-size diode of each color (blue, green, red) looking at this ink
    return [scale * sum(s * reflect(ink, w) * diode_filter(p, w) for s, w in zip(sun, wavelengths))
            for p in color_peaks]

# ---------------- Lens ----------------
# The card fills the view, focused onto the 3x3 spots (a blue, green and red diode each).
# Blur doesn't change a solid card, so only the corner dimming matters here.
corner_dimming = 0.15

def spot_brightness(sx, sy):
    r2 = ((sx - 1) ** 2 + (sy - 1) ** 2) / 2
    return 1 - corner_dimming * r2

# ---------------- The neuron ----------------
capacitance = 30e-15           # farads
threshold = 0.5                # volts
leak_time = 2e-3               # seconds: charge slowly leaks off the capacitor
reset_time = 1e-6              # seconds: held empty after each spike
electron = 1.602e-19           # coulombs

dt = 1e-7                      # 0.1 microsecond per step
steps = 50000                  # 5 milliseconds per card

# Fixed flaws, made once like on a real chip
diode_gain = [[[1 + random.gauss(0, mismatch) for color in range(3)] for sx in range(3)] for sy in range(3)]
my_threshold = threshold * (1 + random.gauss(0, 0.02))

def look_at(ink):
    per_diode = ink_currents(ink)
    charge_current = 0.0       # from the red diodes, into the capacitor
    drain_current = 0.0        # from the green and blue diodes, out of the capacitor
    for sy in range(3):
        for sx in range(3):
            for i in range(3):
                current = per_diode[i] * spot_brightness(sx, sy) * diode_gain[sy][sx][i]
                current = (current + dark_current) * abs(wiring[i])
                if wiring[i] > 0:
                    charge_current = charge_current + current
                else:
                    drain_current = drain_current + current

    charge_electrons = charge_current * dt / electron
    drain_electrons = drain_current * dt / electron
    voltage = 0.0
    hold = 0
    spikes = 0
    for step in range(steps):
        if hold > 0:
            hold = hold - 1
            continue
        # Photon noise on both the charging and the draining current
        electrons_in = random.gauss(charge_electrons, math.sqrt(charge_electrons))
        electrons_out = random.gauss(drain_electrons, math.sqrt(drain_electrons))
        voltage = voltage + (electrons_in - electrons_out) * electron / capacitance
        voltage = voltage - voltage / leak_time * dt
        if voltage < 0.0:
            voltage = 0.0      # the capacitor can't be drained below empty
        if voltage >= my_threshold:
            spikes = spikes + 1
            voltage = 0.0
            hold = int(reset_time / dt)
    return spikes / (steps * dt), charge_current, drain_current

cards = ["red", "orange", "yellow", "green", "cyan", "blue", "magenta", "white", "gray"]
rates = []
print("card      charging   draining   fire rate")
for ink in cards:
    rate, charge, drain = look_at(ink)
    rates.append(rate)
    print(ink.ljust(9), str(round(charge * 1e12)).rjust(5), "pA", str(round(drain * 1e12)).rjust(6), "pA",
          str(round(rate)).rjust(8), "spikes per second")

# Plot: fire rate for each card, bars in the card's color
swatch = {"red": "#d62728", "orange": "#ff8c1a", "yellow": "#f2d21b", "green": "#2ca02c",
          "cyan": "#17becf", "blue": "#1f5fd6", "magenta": "#d61fd6", "white": "#f4f4f4", "gray": "#999999"}
plt.figure(figsize=(9, 4))
plt.bar(cards, [r / 1000 for r in rates], color=[swatch[c] for c in cards], edgecolor="black")
plt.ylabel("fire rate (thousand spikes per second)")
plt.title("Red neuron: red diodes charge, green and blue diodes drain")
plt.tight_layout()
plt.savefig("red_neuron_physical.png")
plt.show()
