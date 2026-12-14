# Single-valve neuron: the 27 color photodiodes add their current together, and that
# total goes through ONE valve into the capacitor. A fire-rate tracker controls the valve:
# if the neuron fires faster than the rate red light gives, the valve closes a little;
# if slower, it opens a little (never past fully open).

import math
import matplotlib.pyplot as plt

# Photodiodes (same as color_photodiode_neuron.py)
peak_current = 30e-12              # amps
color_peaks = [450, 540, 600]      # nm: blue, green, red diodes
color_width = 50                   # nm
spots = 9                          # 3x3 grid, every spot sees the same light here

# Capacitor
capacitance = 30e-15               # 30 femtofarads
threshold = 0.5                    # volts
voltage = 0.0

# Rate tracker: leaks with a 0.5 ms time constant, reads in spikes per second
tracker_time = 0.5e-3
tracker = 0.0

# The valve: 1 = fully open, 0 = shut
valve = 1.0
valve_speed = 1000.0               # how fast the valve moves (per second)

# Time
dt = 5e-7                          # 0.5 microsecond per step
phase_steps = 10000                # 5 milliseconds per light

def diode_current(peak, wavelength):
    distance = (wavelength - peak) / color_width
    return peak_current * math.exp(-0.5 * distance * distance)

def total_current(wavelength, brightness):
    current = 0.0
    for peak in color_peaks:
        current = current + brightness * diode_current(peak, wavelength)
    return current * spots

# The target: the fire rate full red light gives with the valve open
red_current = total_current(650, 1.0)
red_rate = red_current / capacitance / threshold
print("red target rate:", round(red_rate), "spikes per second")

# Lights to shine, one after another: (name, wavelength nm, brightness 0 to 1)
lights = [("red", 650, 1.0), ("blue", 450, 1.0), ("green", 540, 1.0),
          ("red dim", 650, 0.3), ("blue dim", 450, 0.3), ("green dim", 540, 0.3),
          ("green very dim", 540, 0.1)]

times = []
rates = []
valves = []

print("light            rate with valve open -> rate at end  (valve at end)")
for name, wavelength, brightness in lights:
    current = total_current(wavelength, brightness)
    open_rate = current / capacitance / threshold
    for step in range(phase_steps):
        # Current through the valve fills the capacitor
        voltage = voltage + valve * current / capacitance * dt
        tracker = tracker - tracker / tracker_time * dt
        if voltage >= threshold:
            voltage = 0.0
            tracker = tracker + 1.0 / tracker_time

        # The tracker moves the valve
        error = (tracker - red_rate) / red_rate
        valve = valve - valve_speed * error * dt
        valve = max(0.0, min(1.0, valve))

        times.append(len(times) * dt * 1000)
        rates.append(tracker / 1000)
        valves.append(valve)
    print(" ", name.ljust(15), round(open_rate), "->", round(tracker), " (", round(valve, 2), ")")

# Plot: the fire rate and the valve over time
fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(10, 5))

top.plot(times, rates)
top.axhline(red_rate / 1000, color="red", linestyle="--", label="red target rate")
top.set_ylabel("fire rate (thousand / s)")
top.legend(loc="upper right")
top.set_title(" | ".join(name for name, w, b in lights))

bottom.plot(times, valves, color="black")
bottom.set_ylim(0, 1.05)
bottom.set_ylabel("valve (1 = open)")
bottom.set_xlabel("time (ms)")

for i in range(1, len(lights)):
    top.axvline(i * phase_steps * dt * 1000, color="gray", linewidth=0.5)
    bottom.axvline(i * phase_steps * dt * 1000, color="gray", linewidth=0.5)

plt.tight_layout()
plt.savefig("single_valve_neuron.png")
plt.show()
