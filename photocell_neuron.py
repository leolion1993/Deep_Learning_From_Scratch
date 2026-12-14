# Photocell neuron: light fills a capacitor until it fires.
# The photocell lets current through in proportion to the light on it.
# That current charges a capacitor. When the capacitor voltage passes
# the threshold, it dumps its charge through the output (a spike) and starts over.

import matplotlib.pyplot as plt

# Photocell: amps of current per unit of light
photocell_gain = 5.0e-6

# Capacitor
capacitance = 100e-6   # 100 microfarads
threshold = 1.0        # volts
voltage = 0.0

# Time
dt = 0.001             # 1 millisecond per step
steps = 3000           # 3 seconds

times = []
voltages = []
spike_times = []

for step in range(steps):
    t = step * dt

    # Light: dim for the first second, bright for the second, dark for the last
    if t < 1.0:
        light = 50
    elif t < 2.0:
        light = 200
    else:
        light = 0

    # Photocell current fills the capacitor: dV = I / C * dt
    current = photocell_gain * light
    voltage = voltage + current / capacitance * dt

    # Past the threshold: discharge through the output
    if voltage >= threshold:
        print("t", round(t, 3), "s  FIRE!")
        spike_times.append(t)
        voltage = 0.0

    times.append(t)
    voltages.append(voltage)

print("total spikes:", len(spike_times))

# Plot the capacitor voltage and the output spikes
fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(9, 5))

top.plot(times, voltages)
top.axhline(threshold, color="red", linestyle="--", label="threshold")
top.set_ylabel("capacitor voltage (V)")
top.legend(loc="upper right")
top.set_title("dim light | bright light | dark")

bottom.vlines(spike_times, 0, 1)
bottom.set_ylim(0, 1.2)
bottom.set_yticks([])
bottom.set_ylabel("output spikes")
bottom.set_xlabel("time (s)")

plt.tight_layout()
plt.savefig("photocell_neuron.png")
plt.show()
