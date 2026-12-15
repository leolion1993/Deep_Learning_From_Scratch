# Runs one red neuron (27 photodiodes + axon-hillock spike circuit) in ngspice
# with the open SkyWater SKY130 transistor and diode models, and compares it with
# the Python model in color_neurons_physical.py.
#
# Needs: ngspice (e.g. "apt install ngspice"), git, numpy, matplotlib.
# The first run downloads the SKY130 model files (~5 MB) into spice/sky130_models/.

import math
import os
import subprocess
import numpy as np
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
models = os.path.join(here, "sky130_models")
work = os.path.join(here, "work")
os.makedirs(work, exist_ok=True)

# ---------------- Get the SKY130 models (once) ----------------
pdk_commit = "f62031a1be9aefe902d6d54cddd6f59b57627436"
if not os.path.isdir(models):
    url = "https://github.com/google/skywater-pdk-libs-sky130_fd_pr.git"
    subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--sparse", url, models], check=True)
    subprocess.run(["git", "-C", models, "checkout", "-q", pdk_commit], check=True)
    subprocess.run(["git", "-C", models, "sparse-checkout", "set", "models", "cells/nfet_01v8",
                    "cells/pfet_01v8"], check=True)

lib = os.path.join(work, "sky130_min.lib")
with open(lib, "w") as f:
    f.write("* Just the SKY130 typical-corner parts this neuron uses\n")
    f.write(".param mc_mm_switch=0 mc_pr_switch=0\n.option scale=1.0u\n")
    for part in ["models/parameters/lod.spice",
                 "models/corners/tt/nonfet.spice",
                 "cells/nfet_01v8/sky130_fd_pr__nfet_01v8__tt.corner.spice",
                 "cells/pfet_01v8/sky130_fd_pr__pfet_01v8__tt.corner.spice",
                 "cells/nfet_01v8/sky130_fd_pr__nfet_01v8__mismatch.corner.spice",
                 "cells/pfet_01v8/sky130_fd_pr__pfet_01v8__mismatch.corner.spice",
                 "models/parasitics/sky130_fd_pr__model__parasitic__diode_ps2nw.model.spice",
                 "models/parasitics/sky130_fd_pr__model__parasitic__diode_pw2dn.model.spice"]:
        f.write('.include "' + os.path.join(models, part) + '"\n')
with open(os.path.join(work, ".spiceinit"), "w") as f:
    f.write("set ngbehavior=hsa\nset ng_nomodcheck\n")

# ---------------- The neuron (same numbers as color_neurons_physical.py) ----------------
vdd = 1.2                 # volts: makes inverter 1 flip near 0.5 V, like the Python threshold
cfb = 150e-15             # farads: feedback cap, picked so mem resets to about 0 V like Python
# Current from one full 10 um diode looking at the RED card in room light (from the Python model)
diode_current = {"red": 16.60e-12, "grn": 6.68e-12, "blu": 1.61e-12}
# Red neuron wiring: how big each color's diodes are (red and blue charge, green drains)
strength = {"red": 1.0, "grn": 0.69, "blu": 0.18}
net_current = 9 * (diode_current["red"] * 1.0 + diode_current["blu"] * 0.18 - diode_current["grn"] * 0.69)

# The Python model's own numbers, for comparison
py_cap, py_threshold, py_leak_time, py_reset_time = 30e-15, 0.5, 2e-3, 1e-6


def python_rate(current):
    # Same physics as color_neurons_physical.py without the noise: charge, leak, reset
    top = current * py_leak_time / py_cap
    if top <= py_threshold:
        return 0.0
    return 1.0 / (py_reset_time - py_leak_time * math.log(1 - py_threshold / top))


# Note: this first check lets the simulator take long time steps (tstop / 2000). That is fine
# in room light and brighter, but in dim light it overstates the energy per spike (by about
# 1.5x at 1/1000 room light). try_fixes.py caps the step at 10 us and has the corrected numbers.
def simulate(light, tstop, name="run", currents=diode_current):
    p = {"lib": lib, "vdd": vdd, "cfb": cfb, "tstop": tstop, "tstep": tstop / 20000,
         "tmax": tstop / 2000, "out": os.path.join(work, name + ".txt")}
    for c in diode_current:
        area = 100 * strength[c]                       # um^2
        p["a_" + c] = area
        p["p_" + c] = 4 * math.sqrt(area)              # um, square diode
        p["i_" + c] = 9 * strength[c] * currents[c] * light
    netlist = open(os.path.join(here, "neuron_axon_hillock.cir")).read()
    for k, v in p.items():
        netlist = netlist.replace("{" + k + "}", str(v))
    cir = os.path.join(work, name + ".cir")
    open(cir, "w").write(netlist)
    subprocess.run(["ngspice", "-b", cir], capture_output=True, cwd=work, check=True)
    d = np.loadtxt(p["out"])
    return d[:, 0], d[:, 1], d[:, 3], -d[:, 5], -d[:, 7], d[:, 9]


def measure(light):
    # Simulate long enough for about 12 spikes (guessing ~0.8 pF), at least 50 us
    guess_period = 0.8e-12 * 0.5 / (net_current * light)
    t, mem, out, i_vdd, i_vpd, i_reset = simulate(light, max(12 * guess_period, 50e-6))
    up = np.where((out[:-1] < vdd / 2) & (out[1:] >= vdd / 2))[0]
    down = np.where((out[:-1] >= vdd / 2) & (out[1:] < vdd / 2))[0]
    r = {"light": light, "spikes": len(up)}
    if len(up) < 3:
        r["rate"] = 0.0
        return r
    a, b = up[1], up[-1]                      # skip the first spike (start-up from 0 V)
    n = len(up) - 2
    r["rate"] = n / (t[b] - t[a])
    r["energy_logic"] = vdd * np.trapezoid(i_vdd[a:b], t[a:b]) / n     # inverters + feedback cap
    r["energy_light"] = vdd * np.trapezoid(i_vpd[a:b], t[a:b]) / n     # photocurrent drawn from the supply
    r["reset_charge"] = np.trapezoid(i_reset[a:b], t[a:b]) / n
    r["mem_peak"] = mem[a:b].max()
    r["mem_low"] = mem[a:b].min()
    widths = [t[d] - t[u] for u in up[1:-1] for d in down if d > u][:1]
    r["width"] = widths[0] if widths else float("nan")
    # Energy burned in the last 10 us before a spike vs the slow creep before that
    T = t[up[-1]]
    m = (t > T - 1e-5) & (t <= t[b])
    r["energy_spike_part"] = vdd * np.trapezoid(i_vdd[m], t[m])
    return r


lights = [0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000]
results = []
print("light = 1 is the red card in room light (net photocurrent %.0f pA)" % (net_current * 1e12))
print(" light   SPICE rate   Python rate   energy/spike(logic)  energy/spike(photo)  mem low")
for L in lights:
    r = measure(L)
    results.append(r)
    if r["rate"] > 0:
        print("%7g %10.4g /s %10.4g /s %14.3g J %18.3g J %9.3f V" % (
            L, r["rate"], python_rate(net_current * L), r["energy_logic"], r["energy_light"], r["mem_low"]))
    else:
        print("%7g    no spikes %10.4g /s" % (L, python_rate(net_current * L)))

# Effective capacitance on mem, from the room-light run: C = I / (rate * voltage swing)
room = [r for r in results if r["light"] == 1][0]
swing = room["mem_peak"] - room["mem_low"]
c_eff = net_current / (room["rate"] * (0.475 - room["mem_low"]))
print()
print("room light: rate %.0f /s, spike width %.0f ns, mem resets to %.3f V" % (
    room["rate"], room["width"] * 1e9, room["mem_low"]))
print("effective capacitance on mem (diodes + gate + feedback cap): %.0f fF" % (c_eff * 1e15))
print("energy per spike: %.2f pJ from the inverters, of which %.2f pJ in the last 10 us before the spike" % (
    room["energy_logic"] * 1e12, room["energy_spike_part"] * 1e12))
print("photocurrent energy per spike (drawn from the diode supply): %.2f pJ" % (room["energy_light"] * 1e12))
print("charge the reset removes per spike: %.0f fC" % (room["reset_charge"] * 1e15))
print("Python: %.2f fJ per spike (1/2 C V^2 with 30 fF, 0.5 V)" % (0.5 * py_cap * py_threshold ** 2 * 1e15))

# Green card: the red neuron's drains (116 pA) beat its charging diodes (114 pA).
# Python clamps the capacitor at 0 V. Here mem can go below 0 until a diode turns on.
green_card = {"red": 11.25e-12, "grn": 18.70e-12, "blu": 7.82e-12}
t, mem, out, i_vdd, i_vpd, i_reset = simulate(1, 2.0, "green", green_card)
print("green card (drain wins): mem settles at %.3f V, %d spikes in 2 s (Python: clamped at 0 V, no spikes)" % (
    mem[-1], int(np.sum((out[:-1] < vdd / 2) & (out[1:] >= vdd / 2)))))

# ---------------- Plots ----------------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
t, mem, out, i_vdd, i_vpd, i_reset = simulate(1, 0.012, "wave")
ax[0].plot(t * 1e3, mem, label="mem (capacitor node)")
ax[0].plot(t * 1e3, out, label="spike output", alpha=0.7)
ax[0].set_xlabel("time (ms)")
ax[0].set_ylabel("volts")
ax[0].set_title("Red card, room light")
ax[0].legend()

fired = [r for r in results if r["rate"] > 0]
x = [r["light"] for r in fired]
ax[1].loglog(x, [r["rate"] for r in fired], "o-", label="SPICE (SKY130)")
xs = np.logspace(-5, 5, 400)
ax[1].loglog(xs, [python_rate(net_current * L) or np.nan for L in xs], "--", label="Python model")
ax[1].set_xlabel("light (1 = room light on a red card)")
ax[1].set_ylabel("fire rate (spikes per second)")
ax[1].set_title("Fire rate vs light")
ax[1].legend()

ax[2].loglog(x, [r["energy_logic"] for r in fired], "o-", label="SPICE: inverters + feedback cap")
ax[2].loglog(x, [r["energy_light"] for r in fired], "s-", label="SPICE: photocurrent from supply")
ax[2].axhline(0.5 * py_cap * py_threshold ** 2, color="k", ls="--", label="Python: 1/2 C V^2")
ax[2].set_xlabel("light (1 = room light on a red card)")
ax[2].set_ylabel("energy per spike (joules)")
ax[2].set_title("Energy per spike")
ax[2].legend()
plt.tight_layout()
plt.savefig(os.path.join(here, "neuron_spice.png"), dpi=120)
