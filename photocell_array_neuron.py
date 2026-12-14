# Photocell array neuron: 9 photocells (a 3x3 grid) all wired to one capacitor.
# Each photocell lets current through in proportion to the light on it.
# All 9 currents add up and charge the same capacitor. When the capacitor
# voltage passes the threshold, it dumps its charge through the output (a spike).

import matplotlib.pyplot as plt

# Photocell: amps of current per unit of light (same for all 9 cells)
photocell_gain = 1.5e-6

# Capacitor
capacitance = 100e-6   # 100 microfarads
threshold = 1.0        # volts
voltage = 0.0

# Time
dt = 0.001             # 1 millisecond per step
steps = 4000           # 4 seconds

# Light patterns on the 3x3 grid (1 = lit, 0 = dark), one per second
one_cell = [[0, 0, 0],
            [0, 1, 0],
            [0, 0, 0]]

x_shape = [[1, 0, 1],
           [0, 1, 0],
           [1, 0, 1]]

all_cells = [[1, 1, 1],
             [1, 1, 1],
             [1, 1, 1]]

dark = [[0, 0, 0],
        [0, 0, 0],
        [0, 0, 0]]

brightness = 100       # light on a lit cell

times = []
voltages = []
spike_times = []

for step in range(steps):
    t = step * dt

    if t < 1.0:
        pattern = one_cell
    elif t < 2.0:
        pattern = x_shape
    elif t < 3.0:
        pattern = all_cells
    else:
        pattern = dark

    # Add up the current from all 9 photocells
    current = 0.0
    for row in pattern:
        for cell in row:
            light = cell * brightness
            current = current + photocell_gain * light

    # The total current fills the capacitor: dV = I / C * dt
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
top.legend(loc="lower right")
top.set_title("1 cell lit | X shape (5 lit) | all 9 lit | dark")

bottom.vlines(spike_times, 0, 1)
bottom.set_ylim(0, 1.2)
bottom.set_yticks([])
bottom.set_ylabel("output spikes")
bottom.set_xlabel("time (s)")

plt.tight_layout()
plt.savefig("photocell_array_neuron.png")
plt.show()
