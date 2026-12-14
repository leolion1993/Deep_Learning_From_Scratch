# Color photodiode neuron: 27 photodiodes (a 3x3 grid, 3 diodes per spot) all wired
# to one tiny capacitor. The 3 diodes at each spot are tuned to different colors:
# blue, green and red. Their color ranges overlap, like the cones in an eye, so
# together they cover the visible range. All 27 currents charge the same capacitor.
# When its voltage passes the threshold, it dumps its charge through the output (a spike).

import math
import matplotlib.pyplot as plt

# Photodiodes: 10 x 10 microns, about 30 picoamps at their best color in room light
peak_current = 30e-12      # amps
color_peaks = [450, 540, 600]  # nanometers: blue, green, red diodes
color_width = 50           # nanometers: how wide each diode's color range is

# Capacitor: 30 femtofarads, about what the 27 tiny diodes and their wiring
# already have. 3 times more diodes means about 3 times more capacitance.
capacitance = 30e-15       # 30 femtofarads
threshold = 0.5            # volts
voltage = 0.0

# Time
dt = 1e-7                  # 0.1 microsecond per step
steps = 50000              # 5 milliseconds

def diode_current(peak, wavelength):
    # How strongly a diode responds to light of this color (a bell curve)
    if wavelength == 0:
        return 0.0
    distance = (wavelength - peak) / color_width
    return peak_current * math.exp(-0.5 * distance * distance)

# Light on the 3x3 grid: the color (wavelength in nm) at each spot, 0 = dark.
# One pattern per millisecond.
blue = [[450, 450, 450],
        [450, 450, 450],
        [450, 450, 450]]

green = [[540, 540, 540],
         [540, 540, 540],
         [540, 540, 540]]

red = [[650, 650, 650],
       [650, 650, 650],
       [650, 650, 650]]

infrared = [[750, 750, 750],
            [750, 750, 750],
            [750, 750, 750]]

dark = [[0, 0, 0],
        [0, 0, 0],
        [0, 0, 0]]

times = []
voltages = []
spike_times = []

for step in range(steps):
    t = step * dt

    if t < 0.001:
        pattern = blue
    elif t < 0.002:
        pattern = green
    elif t < 0.003:
        pattern = red
    elif t < 0.004:
        pattern = infrared
    else:
        pattern = dark

    # Add up the current from all 27 photodiodes (3 colors at each of 9 spots)
    current = 0.0
    for row in pattern:
        for wavelength in row:
            for peak in color_peaks:
                current = current + diode_current(peak, wavelength)

    # The total current fills the capacitor: dV = I / C * dt
    voltage = voltage + current / capacitance * dt

    # Past the threshold: discharge through the output
    if voltage >= threshold:
        print("t", round(t * 1e6, 1), "us  FIRE!")
        spike_times.append(t)
        voltage = 0.0

    times.append(t * 1000)   # in milliseconds for the plot
    voltages.append(voltage)

# Energy: each spike dumps the capacitor's stored energy, 1/2 * C * V^2
energy_per_spike = 0.5 * capacitance * threshold ** 2
seconds = steps * dt
average_power = energy_per_spike * len(spike_times) / seconds

print("total spikes:", len(spike_times))
print("energy per spike:", energy_per_spike * 1e15, "femtojoules")
print("average power:", round(average_power * 1e12, 1), "picowatts")

# Plot: the diodes' color ranges, then the capacitor voltage and output spikes
fig, (colors, top, bottom) = plt.subplots(3, 1, figsize=(9, 8))

wavelengths = list(range(380, 781))
for peak, name, line_color in zip(color_peaks, ["blue", "green", "red"], ["tab:blue", "tab:green", "tab:red"]):
    response = [diode_current(peak, w) * 1e12 for w in wavelengths]
    colors.plot(wavelengths, response, color=line_color, label=name + " diode")
colors.set_xlabel("light color (wavelength, nm)")
colors.set_ylabel("current (pA)")
colors.set_title("Each diode's color range (they overlap)")
colors.legend(loc="upper right")

top.plot(times, voltages)
top.axhline(threshold, color="red", linestyle="--", label="threshold")
top.set_ylabel("capacitor voltage (V)")
top.legend(loc="lower right")
top.set_title("blue 450 nm | green 540 nm | red 650 nm | infrared 750 nm | dark")

bottom.vlines([t * 1000 for t in spike_times], 0, 1)
bottom.set_xlim(top.get_xlim())
bottom.set_ylim(0, 1.2)
bottom.set_yticks([])
bottom.set_ylabel("output spikes")
bottom.set_xlabel("time (ms)")

plt.tight_layout()
plt.savefig("color_photodiode_neuron.png")
plt.show()
