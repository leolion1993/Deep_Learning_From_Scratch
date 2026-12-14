# Photocell array neuron: 9 photocells (a 3x3 grid) all wired to one capacitor.
# Each photocell lets current through in proportion to the light on it.
# All 9 currents add up and charge the same capacitor. When the capacitor
# voltage passes the threshold, it dumps its charge through the output (a spike).

import matplotlib.pyplot as plt

# Tuned for very low power and very fast: a tiny capacitor and tiny currents.
# A smaller capacitor fills faster (faster spikes) and holds less energy per spike.

# Photodiode: a 10 x 10 micron silicon photodiode gives about 30 picoamps in room light
cell_current = 30e-12  # amps

# Capacitor: 10 femtofarads, about what the 9 tiny photodiodes and the wire
# connecting them already have, so no separate capacitor is needed on a chip
capacitance = 10e-15   # 10 femtofarads
threshold = 0.5        # volts
voltage = 0.0

# Time
dt = 1e-7              # 0.1 microsecond per step
steps = 40000          # 4 milliseconds

# Light patterns on the 3x3 grid (1 = lit, 0 = dark), one per millisecond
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


times = []
voltages = []
spike_times = []

for step in range(steps):
    t = step * dt

    if t < 0.001:
        pattern = one_cell
    elif t < 0.002:
        pattern = x_shape
    elif t < 0.003:
        pattern = all_cells
    else:
        pattern = dark

    # Add up the current from all 9 photocells
    current = 0.0
    for row in pattern:
        for cell in row:
            current = current + cell * cell_current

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

# Plot the capacitor voltage and the output spikes
fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(9, 5))

top.plot(times, voltages)
top.axhline(threshold, color="red", linestyle="--", label="threshold")
top.set_ylabel("capacitor voltage (V)")
top.legend(loc="lower right")
top.set_title("10 fF capacitor:  1 cell lit | X shape (5 lit) | all 9 lit | dark")

bottom.vlines([t * 1000 for t in spike_times], 0, 1)
bottom.set_ylim(0, 1.2)
bottom.set_yticks([])
bottom.set_ylabel("output spikes")
bottom.set_xlabel("time (ms)")

plt.tight_layout()
plt.savefig("photocell_array_neuron.png")
plt.show()
