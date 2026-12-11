# part3_network.py : a tiny 2-layer network, all analog, NO converters.
#
#   task: is a point (x1, x2) inside a circle?  (like Lesson 2's XOR picture:
#         one straight line can't do it, a hidden layer can)
#   network: 3 inputs (x1, x2, and a constant 1 for the bias)
#            -> 8 hidden neurons (clamped ReLU)
#            -> 1 output neuron (clamped ReLU; above 0.5 means "inside")
#
# 1. Train it in perfect math (numpy), with the same clamped ReLU and the
#    same weight range the chip has (-2..2).
# 2. Write the weights into a SPICE netlist: 2 x 9 neurons' worth of flash
#    cells + column regulators + neurons. The hidden neurons' output
#    voltages are wired STRAIGHT into the output neuron's rows.
# 3. Run 60 test points through the circuit. Compare with perfect math.
#    Measure settling time, energy per answer, and noise.
# 4. Same again with real random transistor mismatch in every neuron.
#
# Run:  python part3_network.py     (about 5 minutes)

import numpy as np
import spice
from chip import *

rng = np.random.default_rng(3)
N_HID = 8

print("=" * 72)
print("PART 3: A TINY 2-LAYER NETWORK, CONVERTER-FREE")
print("=" * 72)

# ---------------------------------------------------------------------------
# 1) Train in perfect math
# ---------------------------------------------------------------------------
def make_points(n):
    x = rng.uniform(0, 1, (n, 2))
    y = (np.sum((x - 0.5) ** 2, axis=1) < 0.35 ** 2).astype(float)
    return x, y

def with_bias(x):
    return np.hstack([x, np.ones((len(x), 1))])

def forward(W1, W2, x):
    h = np.clip(with_bias(x) @ W1, 0, 1)                 # hidden: clamped ReLU
    o = np.clip(with_bias(h) @ W2, 0, 1)                 # output: clamped ReLU
    return h, o[:, 0]

x_train, y_train = make_points(2000)
target = 0.2 + 0.6 * y_train                             # aim for 0.8 inside, 0.2 outside
init = np.random.default_rng(0)
W1 = init.uniform(-2, 2, (3, N_HID))
W1[2] = init.uniform(-0.5, 1.5, N_HID)                    # bias weights: start mostly "on"
W2 = init.normal(0, 0.5, (N_HID + 1, 1))
lr = 0.2
for epoch in range(200):
    for i in range(0, 2000, 20):
        xb, tb = x_train[i:i + 20], target[i:i + 20]
        a1 = with_bias(xb) @ W1
        h = np.clip(a1, 0, 1)
        a2 = with_bias(h) @ W2
        o = np.clip(a2, 0, 1)
        # blame passes where the clamped ReLU is in its straight part (with a
        # little margin, so neurons sitting exactly at 0 can still recover)
        err = (o[:, 0] - tb)[:, None] * ((a2 > -0.05) & (a2 < 1.05))
        dh = (err @ W2[:-1].T) * ((a1 > -0.05) & (a1 < 1.05))
        W2 -= lr * with_bias(h).T @ err / 20
        W1 -= lr * with_bias(xb).T @ dh / 20
        W1 = np.clip(W1, -2, 2)        # the flash cells can only hold -2..2
        W2 = np.clip(W2, -2, 2)
x_test, y_test = make_points(60)
_, o_ideal = forward(W1, W2, x_test)
acc_ideal = np.mean((o_ideal > 0.5) == y_test)
print("Perfect math: %.0f%% of 60 test points right" % (100 * acc_ideal))

# ---------------------------------------------------------------------------
# 2) The circuit
# ---------------------------------------------------------------------------
def network_netlist(x, mms=None, cf=10e-15):
    mms = mms or [None] * (N_HID + 1)
    body = bias_lines()
    # input rows (from outside the chip) + the bias row (always "1")
    body += f"Vin0 in0 0 {VREF + VSCALE * x[0]}\nVin1 in1 0 {VREF + VSCALE * x[1]}\nVone one 0 {VREF + VSCALE}\n"
    rows1 = ["in0", "in1", "one"]
    for j in range(N_HID):
        body += neuron_lines("h%d" % j, rows1, W1[:, j], "hid%d" % j, mms[j], cf=cf)
    rows2 = ["hid%d" % j for j in range(N_HID)] + ["one"]     # straight from the hidden neurons!
    body += neuron_lines("o", rows2, W2[:, 0], "out", mms[N_HID], cf=cf)
    return body

def run_points(xs, mms=None):
    outs, hids = [], []
    for x in xs:
        d = spice.run("part3_network", network_netlist(x, mms),
                      "op\nwrdata OUT v(out) " + " ".join("v(hid%d)" % j for j in range(N_HID)))
        outs.append((d["v(out)"][0] - VREF) / VSCALE)
        hids.append([(d["v(hid%d)" % j][0] - VREF) / VSCALE for j in range(N_HID)])
    return np.array(outs), np.array(hids)

print("\n3) 60 test points through the circuit (perfect transistors)")
o_circ, h_circ = run_points(x_test)
h_ideal, _ = forward(W1, W2, x_test)
acc_circ = np.mean((o_circ > 0.5) == y_test)
print("   circuit: %.0f%% right (perfect math: %.0f%%)" % (100 * acc_circ, 100 * acc_ideal))
print("   hidden layer error vs perfect math: %.3f typical" % np.std(h_circ - h_ideal))
print("   output error vs perfect math:       %.3f typical, %+.3f average"
      % (np.std(o_circ - o_ideal), np.mean(o_circ - o_ideal)))

print("\n4) Same, with real random mismatch in every transistor of every neuron")
mms = [random_mismatch() for _ in range(N_HID + 1)]
o_mm, h_mm = run_points(x_test, mms)
acc_mm = np.mean((o_mm > 0.5) == y_test)
print("   circuit with mismatch: %.0f%% right" % (100 * acc_mm))
print("   output error vs perfect math: %.3f typical" % np.std(o_mm - o_ideal))
print("   This is what training in perfect math and then copying the weights onto")
print("   the chip gets you. On-chip learning would train THROUGH these errors.")

# ---------------------------------------------------------------------------
# 5) Settling time and energy for one answer
# ---------------------------------------------------------------------------
print("\n5) SPEED and ENERGY for one answer (inputs jump at t = 100 ns)")
x0, x1 = x_test[0], x_test[1]
body = network_netlist(x1)
for k in [0, 1]:
    body = body.replace(f"Vin{k} in{k} 0 {VREF + VSCALE * x1[k]}",
                        f"Vin{k} in{k} 0 PWL(0 {VREF + VSCALE * x0[k]} 100n {VREF + VSCALE * x0[k]} 101n {VREF + VSCALE * x1[k]})")
d = spice.run("part3_settle", body, "tran 1n 4u\nwrdata OUT v(out) v(hid0) i(Vdd) i(Vin0) i(Vin1) i(Vone)")
t, v = d["time"], d["v(out)"]
hid0_wave = d["v(hid0)"]
final = v[-1]
bad = np.where(abs(v - final) > 0.01 * VSCALE)[0]
t_settle = max(t[bad[-1]] - 100e-9, 0) if len(bad) else 0.0
p = VDD * (abs(d["i(vdd)"]) + abs(d["i(vin0)"]) + abs(d["i(vin1)"]) + abs(d["i(vone)"]))
p_avg = np.mean(p[t > 3e-6])
n_mac = 3 * N_HID + (N_HID + 1)
t_ans = max(t_settle, 100e-9)
print("   output settles (within 1%%) %.0f ns after the inputs change" % (t_settle * 1e9))
print("   power %.0f uW for the whole network (%d neurons)" % (p_avg * 1e6, N_HID + 1))
print("   energy per answer: %.1f pJ = %.0f fJ per multiply-add (%d multiply-adds)"
      % (p_avg * t_ans * 1e12, p_avg * t_ans / n_mac * 1e15, n_mac))
print("   Most of it is the neurons' fixed bias currents, not the flash cells. With")
print("   only 3 or 9 rows per neuron, that cost is shared by very few multiply-adds;")
print("   a real layer has 100s of rows, which divides it down (see part 2: 64 rows).")

# ---------------------------------------------------------------------------
# 6) Noise at the output
# ---------------------------------------------------------------------------
body = network_netlist(x_test[0])
body = body.replace(f"Vin0 in0 0 {VREF + VSCALE * x_test[0][0]}", f"Vin0 in0 0 DC {VREF + VSCALE * x_test[0][0]} AC 1")
d = spice.run("part3_noise", body, "noise v(out) Vin0 dec 20 100k 10G\nsetplot noise1\nwrdata OUT onoise_spectrum")
ok = np.isfinite(d["onoise_spectrum"])
vn = float(np.sqrt(np.trapezoid(d["onoise_spectrum"][ok] ** 2, d["frequency"][ok])))
print("\n6) NOISE at the final output: %.2f mV = %.3f activation units" % (vn * 1e3, vn / VSCALE))

np.savez("results/part3_numbers.npz", o_ideal=o_ideal, o_circ=o_circ, o_mm=o_mm, y=y_test,
         t_settle=t_settle, p_avg=p_avg, vn=vn)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(o_ideal, o_circ, "o", label="perfect transistors")
    ax[0].plot(o_ideal, o_mm, "x", label="with mismatch")
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].set_xlabel("perfect math output")
    ax[0].set_ylabel("circuit output")
    ax[0].legend()
    ax[0].set_title("2-layer network, 60 test points")
    ax[1].plot(t * 1e9, (v - VREF) / VSCALE, label="output")
    ax[1].plot(t * 1e9, (hid0_wave - VREF) / VSCALE, label="hidden neuron 0")
    ax[1].legend()
    ax[1].set_xlabel("time (ns)")
    ax[1].set_ylabel("output")
    ax[1].set_title("settling after the inputs change")
    fig.tight_layout()
    fig.savefig("results/part3_network.png", dpi=110)
    print("\nSaved results/part3_network.png")
except ImportError:
    pass
