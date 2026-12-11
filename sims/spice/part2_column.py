# part2_column.py : ONE NEURON = a column of synapses + the neuron circuit.
#
#   16 (then 64) rows. Each row wire carries one input as a voltage:
#       row voltage = 0.5 V + 0.1 V x input       (input 0..1)
#   Each row crosses two columns: PLUS and MINUS. Where they cross sits a
#   flash cell (programmed conductance). Ohm: cell current = conductance x
#   (row voltage - 0.5 V). Kirchhoff: the column wire adds all those currents.
#   colreg holds each column at exactly 0.5 V and copies its total current.
#   neuron: (plus - minus), ReLU, clamp at 1, turn into a voltage
#       out = 0.5 V + 0.1 V x activation    (same format as the inputs!)
#   so it can drive the next layer directly. No converters.
#
# Measured here: accuracy vs perfect math, the ReLU curve, how long it takes
# to settle, random noise, energy per multiply-add, and how much two
# "identical" neurons differ (mismatch).
#
# Run:  python part2_column.py     (about 3 minutes)

import numpy as np
import spice
from chip import *      # the shared pieces: cell table, neuron_lines, ...

rng = np.random.default_rng(7)

print("=" * 72)
print("PART 2: ONE NEURON COLUMN")
print("=" * 72)

print(INFO)

# ---------------------------------------------------------------------------
# A) ACCURACY: 16 inputs, random weights, 30 random input patterns
# ---------------------------------------------------------------------------
def accuracy_test(n_rows, n_patterns, mm=None, w=None, xs=None):
    w = rng.uniform(-1, 1, n_rows) / np.sqrt(n_rows) * 2 if w is None else w
    xs = rng.uniform(0, 1, (n_patterns, n_rows)) if xs is None else xs
    got, want = [], []
    rows = ["row%d" % r for r in range(n_rows)]
    for x in xs:
        body = bias_lines() + row_sources(x) + neuron_lines("A", rows, w, "out", mm)
        d = spice.run("part2_accuracy", body, "op\nwrdata OUT v(out)")
        got.append((d["v(out)"][0] - VREF) / VSCALE)
        want.append(ideal(w, x))
    return np.array(got), np.array(want), w, xs

print("\nA) ACCURACY (16 inputs, random weights, 30 random inputs, perfect transistors)")
got, want, w16, xs16 = accuracy_test(16, 30)
err = got - want
inside = (want > 0.05) & (want < 0.95)
print("   error vs perfect math: %.3f average, %.3f typical (in activation units, 0..1)"
      % (err.mean(), err.std()))
if inside.sum() > 3:
    gain, off = np.polyfit(want[inside], got[inside], 1)
    print("   in the straight part of the ReLU: output = %.3f x ideal %+.3f" % (gain, off))

# ---------------------------------------------------------------------------
# B) THE ReLU CURVE: sweep one strong input from 0 to 1, with a fixed
# negative push from the other rows, so the total goes from -0.5 to +1.5
# ---------------------------------------------------------------------------
print("\nB) ReLU CURVE")
w = np.array([2.0, -1.0] + [0.0] * 14)
body = bias_lines() + row_sources([0, 0.5] + [0] * 14) + neuron_lines("B", ["row%d" % r for r in range(16)], w, "out")
d = spice.run("part2_relu", body, "dc Vin0 %g %g 0.005\nwrdata OUT v(out)" % (VREF, VREF + VSCALE))
x0 = (d["v-sweep"] - VREF) / VSCALE
total = 2.0 * x0 - 0.5
act = (d["v(out)"] - VREF) / VSCALE
for t in [-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]:
    print("   sum %+5.2f -> output %.3f   (ideal %.2f)" % (t, np.interp(t, total, act), np.clip(t, 0, 1)))
relu_curve = (total, act)

# ---------------------------------------------------------------------------
# C) MISMATCH: 12 neurons, same weights, same inputs, different random
# transistors. How far off is each one? (Python: offset_spread, gain_spread)
# ---------------------------------------------------------------------------
print("\nC) MISMATCH: 12 copies of the same neuron (real random transistor differences)")
xs = rng.uniform(0, 1, (8, 16))
offs, gains = [], []
for k in range(12):
    mm = random_mismatch()
    g, wt, _, _ = accuracy_test(16, 8, mm=mm, w=w16, xs=xs)
    ok = (wt > 0.05) & (wt < 0.95)
    if ok.sum() >= 3:
        a, b = np.polyfit(wt[ok], g[ok], 1)
        gains.append(a - 1)
        offs.append(b)
offs, gains = np.array(offs), np.array(gains)
print("   offset: %.3f typical (Python: offset_spread = 0.3)" % offs.std())
print("   gain:   %.1f%% typical (Python: gain_spread = 10%%)" % (100 * gains.std()))
print("   (on-chip learning sees and corrects these, like in the Python runs)")

# ---------------------------------------------------------------------------
# D) SETTLING TIME and ENERGY: inputs jump from all-0 to a pattern
# ---------------------------------------------------------------------------
def settle_and_energy(n_rows, cf):
    while True:          # pick a pattern whose answer is in the middle (0.3..0.8)
        w = rng.uniform(-1, 1, n_rows) / np.sqrt(n_rows) * 2
        x = rng.uniform(0, 1, n_rows)
        if 0.3 < ideal(w, x) < 0.8:
            break
    rows = ["row%d" % r for r in range(n_rows)]
    src = "".join(f"Vin{r} row{r} 0 PWL(0 {VREF} 100n {VREF} 101n {VREF + VSCALE * xr})\n"
                  for r, xr in enumerate(x))
    body = bias_lines() + src + neuron_lines("D", rows, w, "out", cf=cf)
    isrc = " ".join("i(Vin%d)" % r for r in range(n_rows))
    d = spice.run("part2_settle", body, "tran 1n 5u\nwrdata OUT v(out) i(Vdd) %s" % isrc)
    t, v = d["time"], d["v(out)"]
    final = v[-1]
    step = final - v[np.argmin(abs(t - 99e-9))]
    bad = np.where(abs(v - final) > 0.01 * VSCALE)[0]       # outside 1% of full scale
    t_settle = t[bad[-1]] - 100e-9
    # energy: everything drawn from the 1.8 V supply + what the rows deliver
    # (row drivers run from 1.8 V too, so count their current x 1.8 V)
    i_rows = sum(abs(d["i(vin%d)" % r]) for r in range(n_rows))
    p = VDD * (abs(d["i(vdd)"]) + i_rows)
    p_avg = np.mean(p[t > 2e-6])
    return t_settle, p_avg, (t, v)

print("\nD) SETTLING TIME and ENERGY (inputs jump at t = 100 ns)")
energy = {}
for n_rows in [16, 64]:
    for cf in [10e-15, 160e-15]:
        ts, p, wave = settle_and_energy(n_rows, cf)
        t_read = max(ts, 20e-9)
        e_mac = p * t_read / n_rows
        energy[(n_rows, cf)] = (ts, p, e_mac)
        print("   %2d rows, filter cap %3.0f fF: settles in %5.0f ns, power %.1f uW, energy %.0f fJ per multiply-add"
              % (n_rows, cf * 1e15, ts * 1e9, p * 1e6, e_mac * 1e15))
        if n_rows == 16 and cf == 10e-15:
            settle_wave = wave

# ---------------------------------------------------------------------------
# E) NOISE: ngspice's noise analysis adds up the thermal and flicker noise
# of every transistor and resistor (from the SkyWater models)
# ---------------------------------------------------------------------------
print("\nE) RANDOM NOISE at the output (thermal + flicker, from the models)")
print("   counting wobbles faster than 100 kHz. Slower wobbles look like a slowly")
print("   drifting offset, which on-chip learning tracks and corrects.")
noise = {}
x = xs16[0]
for cf in [10e-15, 160e-15]:
    body = bias_lines() + row_sources(x) + neuron_lines("E", ["row%d" % r for r in range(16)], w16, "out", cf=cf)
    body = body.replace(f"Vin0 row0 0 {VREF + VSCALE * x[0]}", f"Vin0 row0 0 DC {VREF + VSCALE * x[0]} AC 1")
    d = spice.run("part2_noise", body, "noise v(out) Vin0 dec 20 100k 10G\nsetplot noise1\nwrdata OUT onoise_spectrum")
    f, dens = d["frequency"], d["onoise_spectrum"]          # noise per sqrt(Hz), at each frequency
    ok = np.isfinite(dens)
    vn = float(np.sqrt(np.trapezoid(dens[ok] ** 2, f[ok])))  # add up all frequencies
    noise[cf] = vn
    print("   filter cap %3.0f fF: %.2f mV = %.4f activation units (Python: line_noise = 0.05)"
          % (cf * 1e15, vn * 1e3, vn / VSCALE))
print("   16x the filter cap -> noise %.1fx smaller (averaging theory says 4x)" % (noise[10e-15] / noise[160e-15]))
print("   Why so little: most of the noise comes from the output BUFFER, which sits")
print("   after the filter. Fix: filter after the buffer (on the next layer's row),")
print("   or give the buffer more current.")

np.savez("results/part2_numbers.npz", err=err, offs=offs, gains=gains,
         noise=np.array([noise[10e-15], noise[160e-15]]), I_UNIT=I_UNIT, R_OUT=R_OUT)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].plot(want, got, "o")
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].set_xlabel("perfect math")
    ax[0].set_ylabel("circuit")
    ax[0].set_title("A) accuracy, 16 inputs")
    ax[1].plot(relu_curve[0], relu_curve[1])
    ax[1].plot(relu_curve[0], np.clip(relu_curve[0], 0, 1), "k--", lw=1)
    ax[1].set_xlabel("weighted sum")
    ax[1].set_ylabel("output")
    ax[1].set_title("B) clamped ReLU")
    ax[2].plot(settle_wave[0] * 1e9, (settle_wave[1] - VREF) / VSCALE)
    ax[2].set_xlim(0, 2000)
    ax[2].set_xlabel("time (ns)")
    ax[2].set_ylabel("output")
    ax[2].set_title("D) settling after inputs change")
    fig.tight_layout()
    fig.savefig("results/part2_column.png", dpi=110)
    print("\nSaved results/part2_column.png")
except ImportError:
    pass
