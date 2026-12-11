# part1_synapse.py : ONE synapse (one weight) at the transistor level.
#
# What's simulated with real SkyWater 130 nm transistors:
#   - the capacitor (50 fF) that holds the recent change ("the cap")
#   - the two charge pumps (up and down) that drip packets into it
#   - the trim (one flash-type transistor in the down pump) + calibration
#   - the comparator that notices when the cap overflows
#   - leakage: how fast the cap loses its charge
#   - the "cap read" transistor that adds the cap's part of the weight
# What's NOT transistor-level (open process kits have no flash cells):
#   - the flash cell's stored charge. It's modeled as a shift in a normal
#     transistor's switch-on voltage, which is what a floating gate does.
#   - the little digital controller (reset the cap, fire one flash pulse).
#     That's plain logic, so Python plays its part.
#
# Run:  python part1_synapse.py      (about 1 minute)
# It prints the measurements and saves plots in results/.

import numpy as np
import spice

VDD = 1.8
VMID = 1.4          # the cap's "middle" = "add nothing"
WINDOW = 0.1        # comparator trips at VMID +- 0.1 V (overflow)
C_CAP = 100e-15     # the cap: 100 femtofarads
I_PUMP = 5e-9       # pump current while a pulse is on: 5 nA
PULSE = 40e-9       # pulse length: 40 ns -> packet = 5 nA x 40 ns = 200 aC = 2 mV
SLOT = 100e-9       # one pulse every 100 ns at most
N_SYN = 16          # 16 synapses (one comparator group), each with its own random mismatch

print("=" * 72)
print("PART 1: ONE SYNAPSE")
print("=" * 72)
ideal_packet = I_PUMP * PULSE / C_CAP
print("Design: cap %.0f fF, pump %.0f nA for %.0f ns -> ideal packet %.2f mV, "
      "so %d packets per overflow" % (C_CAP * 1e15, I_PUMP * 1e9, PULSE * 1e9,
                                       ideal_packet * 1e3, round(WINDOW / ideal_packet)))

# ---------------------------------------------------------------------------
# The netlist for N_SYN synapses that share one set of pulse wires and bias.
# Each synapse k has its own cap, own pumps, own random mismatch.
# ---------------------------------------------------------------------------
def bias_lines():
    # Bias generator: one ideal reference current per type, copied by
    # every pump (a real chip makes this current once and shares it).
    return f"""
Vdd vdd 0 {VDD}
Vdump dump 0 {VMID}
Ipb vpb 0 {I_PUMP}
Xpb vpb vpb vdd vdd pmos W=0.42 L=4
Inb vdd vnb {I_PUMP}
Xnb vnb vnb 0 0 nmos W=0.42 L=4
Ibo vdd vbo 1u
Xbo vbo vbo 0 0 nmos W=1 L=2
"""

def make_mismatch(n):
    # random threshold shifts for each pump transistor of each synapse
    m = []
    for k in range(n):
        m.append(dict(cu=spice.mismatch("p", 0.42, 4), cd=spice.mismatch("n", 0.42, 4),
                      s1=spice.mismatch("p", 0.42, 0.15), s2=spice.mismatch("p", 0.42, 0.15),
                      s3=spice.mismatch("n", 0.42, 0.15), s4=spice.mismatch("n", 0.42, 0.15),
                      comp=[spice.mismatch("n", 1, 0.5), spice.mismatch("n", 1, 0.5),
                            spice.mismatch("p", 2, 2), spice.mismatch("p", 2, 2), 0]))
    return m

def synapse_lines(k, mm, trim, ic):
    # One synapse's pumps, written out transistor by transistor (current steering:
    # the current sources never switch off, the switches just steer their
    # current either into the cap or into the "dump" wire held at VMID).
    return f"""
* ---- synapse {k} ----
Xcu{k} su{k} vpb vdd vdd pmos W=0.42 L=4 dvt={mm['cu']}
Xs1{k} cap{k} up_b su{k} vdd pmos W=0.42 L=0.15 dvt={mm['s1']}
Xs2{k} dump up su{k} vdd pmos W=0.42 L=0.15 dvt={mm['s2']}
Xcd{k} sd{k} vnb 0 0 nmos W=0.42 L=4 dvt={mm['cd'] + trim}
Xs3{k} cap{k} dn sd{k} 0 nmos W=0.42 L=0.15 dvt={mm['s3']}
Xs4{k} dump dn_b sd{k} 0 nmos W=0.42 L=0.15 dvt={mm['s4']}
C{k} cap{k} 0 {C_CAP}
.ic v(cap{k})={ic}
"""

def pulses(up_times, dn_times):
    # Pulse wires: a list of start times for "up" pulses and for "down" pulses.
    def pwl(times):
        pts = ["0 0"]
        for t in times:
            pts += ["%g 0" % t, "%g %g" % (t + 0.1e-9, VDD),
                    "%g %g" % (t + 0.1e-9 + PULSE, VDD), "%g 0" % (t + 0.2e-9 + PULSE)]
        return "PWL(" + " ".join(pts) + ")"
    return f"""
Vup up 0 {pwl(up_times)}
Eupb up_b 0 vdd up 1
Vdn dn 0 {pwl(dn_times)}
Ednb dn_b 0 vdd dn 1
"""

mm = make_mismatch(N_SYN)

# ---------------------------------------------------------------------------
# A) PACKET SIZES: 20 up pulses then 20 down pulses, on 16 random synapses
# ---------------------------------------------------------------------------
def measure_packets(trims):
    period = SLOT
    n = 20
    ups = [10e-9 + i * period for i in range(n)]
    dns = [ups[-1] + period + i * period for i in range(n)]
    body = bias_lines() + pulses(ups, dns)
    for k in range(N_SYN):
        body += synapse_lines(k, mm[k], trims[k], VMID)
    t_mid = ups[-1] + period * 0.9
    t_end = dns[-1] + period * 0.9
    vecs = " ".join("v(cap%d)" % k for k in range(N_SYN))
    d = spice.run("part1_packets", body, "tran 1n %g\nwrdata OUT %s" % (t_end, vecs))
    t = d["time"]
    up, dn = [], []
    for k in range(N_SYN):
        v = d["v(cap%d)" % k]
        v0, v1, v2 = np.interp([5e-9, t_mid, t_end], t, v)
        up.append((v1 - v0) / n)
        dn.append((v1 - v2) / n)
    return np.array(up), np.array(dn), d

up, dn, d = measure_packets([0.0] * N_SYN)
size = (up + dn) / 2
uneven = (up - dn) / size
print("\nA) PACKET SIZES (16 synapses, real transistor mismatch, NO calibration)")
print("   up packet:   %.3f mV average, spread %.1f%%" % (up.mean() * 1e3, 100 * up.std() / up.mean()))
print("   down packet: %.3f mV average, spread %.1f%%" % (dn.mean() * 1e3, 100 * dn.std() / dn.mean()))
print("   -> packet size spread between synapses (Python: pump_mismatch): %.1f%%" % (100 * size.std() / size.mean()))
print("   up minus down while the cap climbs: %+.1f%% average, %.1f%% random" % (100 * uneven.mean(), 100 * uneven.std()))
print("   (climbing exaggerates it, see A2; B measures it at the middle, which is")
print("    the number to use for Python's pump_up_bias and pump_up_spread)")

# Energy per packet: extra supply energy while pulsing, per packet.
# (The pump currents flow all the time while learning is on; the switches
# only steer them. So energy is really "power while learning".)
p_learn = 2 * I_PUMP * VDD
print("   pump power while learning is ON: %.0f nW per synapse (2 x %.0f nA x 1.8 V)"
      % (p_learn * 1e9, I_PUMP * 1e9))
print("   = %.1f fJ per 100 ns packet slot, used or not" % (p_learn * SLOT * 1e15))

# ---------------------------------------------------------------------------
# A2) DOES THE PACKET SIZE DEPEND ON WHERE THE CAP IS?
# Each pump has a tiny wire between its current source and its two switches.
# That wire sits at the dump voltage (VMID) between pulses, and gets pulled to
# the cap voltage during a pulse. Moving its tiny charge steals a bit from
# every packet when the cap is far from the middle. Measure it.
# ---------------------------------------------------------------------------
print("\nA2) PACKET SIZE vs WHERE THE CAP IS (synapse 0)")
pull = []
for v0 in [VMID - WINDOW, VMID, VMID + WINDOW]:
    ups = [10e-9 + i * SLOT for i in range(3)]
    dns = [ups[-1] + SLOT * (2 + i) for i in range(3)]
    body = bias_lines() + pulses(ups, dns) + synapse_lines(0, mm[0], 0.0, v0)
    d = spice.run("part1_packet_vs_v", body, "tran 1n %g\nwrdata OUT v(cap0)" % (dns[-1] + SLOT))
    a, b, c = np.interp([5e-9, ups[-1] + 0.9 * SLOT, dns[-1] + 0.9 * SLOT], d["time"], d["v(cap0)"])
    pu, pd = (b - a) / 3, (b - c) / 3
    pull.append((v0, pu, pd))
    print("   cap at %.1f V: up packet %.2f mV, down packet %.2f mV" % (v0, pu * 1e3, pd * 1e3))
p_lo, p_hi = pull[0], pull[2]
print("   -> both pumps push the cap back toward the middle a little on every pulse:")
print("      a pull of about %.0f%% of a packet at the window edge. It acts like an extra" %
      (100 * ((p_lo[1] - p_hi[1]) + (p_hi[2] - p_lo[2])) / 4 / ideal_packet))
print("      leak toward the middle that only happens while learning.")

# ---------------------------------------------------------------------------
# B) CALIBRATION with the trim cell
# Power-on: reset the cap to VMID, pump up, down, up, down... N times, then
# ask the comparator "is the cap above VMID?". If yes, down is too weak:
# make the trim stronger. Binary search, 10 rounds. Each comparator has its
# own random offset, which is what limits how good the result can be.
# ---------------------------------------------------------------------------
def run_pairs(trims, n_pairs):
    # Start every cap at the middle, then up, down, up, down... n_pairs times.
    # Returns where each cap ended up, and each comparator's answer
    # ("is my cap above the middle?").
    period = 2 * SLOT
    ups = [10e-9 + i * period for i in range(n_pairs)]
    dns = [t + SLOT for t in ups]
    t_end = ups[-1] + 2e-6        # give the comparator 2 us to decide
    body = bias_lines() + pulses(ups, dns)
    for k in range(N_SYN):
        body += synapse_lines(k, mm[k], trims[k], VMID)
        c = mm[k]["comp"]
        body += f"Xcmp{k} cap{k} dump yes{k} vdd 0 vbo comparator_n d1={c[0]} d2={c[1]} d3={c[2]} d4={c[3]}\n"
    vecs = " ".join("v(cap%d) v(yes%d)" % (k, k) for k in range(N_SYN))
    dd = spice.run("part1_calibrate", body, "tran 1n %g\nwrdata OUT %s" % (t_end, vecs))
    v_end = np.array([dd["v(cap%d)" % k][-1] for k in range(N_SYN)])
    above = np.array([dd["v(yes%d)" % k][-1] > VDD / 2 for k in range(N_SYN)])
    return v_end, above

def unevenness(trims, n_pairs=100):
    # (up - down) / packet, measured right around the middle
    v_end, _ = run_pairs(trims, n_pairs)
    return (v_end - VMID) / n_pairs / ideal_packet

def calibrate(n_pairs):
    lo = np.full(N_SYN, -0.06)    # trim range: -60 mV .. +60 mV of threshold shift
    hi = np.full(N_SYN, 0.06)
    for rnd in range(10):         # 10 rounds of "binary search"
        trims = (lo + hi) / 2
        _, above = run_pairs(trims, n_pairs)
        # above -> down too weak -> trim more negative (stronger N transistor)
        hi = np.where(above, trims, hi)
        lo = np.where(above, lo, trims)
    return (lo + hi) / 2

print("\nB) POWER-ON CALIBRATION (trim cell, comparator with its own random offset)")
un0 = unevenness(np.zeros(N_SYN))
print("   before:  up minus down = %+.1f%% average, %.1f%% spread (measured near the middle)"
      % (100 * un0.mean(), 100 * un0.std()))
results_cal = {}
for n_pairs in [10, 100]:
    trims = calibrate(n_pairs)
    un2 = unevenness(trims)
    results_cal[n_pairs] = un2
    print("   after, %3d up/down pairs per test: %+.2f%% average, %.2f%% spread"
          % (n_pairs, 100 * un2.mean(), 100 * un2.std()))
print("   -> Python's pump_trim_error = 0.5%. More pairs per test = better, because the")
print("      comparator's own offset gets divided by the number of pairs.")

# ---------------------------------------------------------------------------
# C) OVERFLOW: pump up only, and see when the comparator (threshold VMID + 0.1 V) trips
# ---------------------------------------------------------------------------
n = 80
ups = [10e-9 + i * SLOT for i in range(n)]
body = bias_lines() + pulses(ups, []) + "Vtop top 0 %g\n" % (VMID + WINDOW)
body += synapse_lines(0, mm[0], 0.0, VMID)
c = mm[0]["comp"]
body += f"Xcmp cap0 top yes vdd 0 vbo comparator_n d1={c[0]} d2={c[1]} d3={c[2]} d4={c[3]}\n"
d = spice.run("part1_overflow", body, "tran 1n %g\nwrdata OUT v(cap0) v(yes)" % (ups[-1] + SLOT))
d_over = d
t, v, yes = d["time"], d["v(cap0)"], d["v(yes)"]
t_trip = t[np.argmax(yes > VDD / 2)]
v_trip = np.interp(t_trip, t, v)
packets = int(np.sum(np.array(ups) + PULSE < t_trip))
print("\nC) OVERFLOW")
print("   comparator tripped after %d packets (design: %d)" % (packets, round(WINDOW / ideal_packet)))
print("   (more than 50 because up packets shrink as the cap rises, see A2)")
print("   it tripped with the cap at %.4f V, line at %.4f V: the comparator's own" % (v_trip, VMID + WINDOW))
print("   random offset is %+.1f mV" % ((v_trip - VMID - WINDOW) * 1e3))
print("   comparator power: 1 uA x 1.8 V = 1.8 uW, shared by 16 synapses (~0.11 uW each)")
print("   Then the controller (logic, not simulated) resets the cap to the middle and")
print("   fires one flash pulse. Flash pulses take microseconds and real high voltage,")
print("   which the open kit can't model.")

# ---------------------------------------------------------------------------
# D) LEAK: learning paused, all switches steering to the dump wire.
# Start the cap at the window edge and watch it for 10 ms.
# ---------------------------------------------------------------------------
print("\nD) LEAK (cap left alone for 10 ms)")
leak = {}
for temp in [27, 85]:
    for start in [VMID + WINDOW, VMID - WINDOW]:
        body = bias_lines() + pulses([], []) + synapse_lines(0, mm[0], 0.0, start)
        body += ".temp %d\n" % temp
        d = spice.run("part1_leak", body, "tran 10u 10m\nwrdata OUT v(cap0)")
        drop = d["v(cap0)"][-1] - start
        leak[(temp, start)] = drop
        print("   %2d C, start %.1f V: moved %+.3f mV in 10 ms (%+.1f mV per second)"
              % (temp, start, drop * 1e3, drop * 100 * 1e3))
worst = max(abs(x) for x in leak.values()) / 10e-3     # volts per second
tau = WINDOW / worst
print("   worst case: the cap's full swing (0.1 V) would take about %.1f s to leak away" % tau)
print("   -> Python's leak_per_step = 0.0001 means one training step = %.0f us of real time" % (tau * 1e-4 * 1e6))
print("      (at room temperature it's slower still). If a step is faster than that, the")
print("      real leak is SMALLER than the Python placeholder.")

# ---------------------------------------------------------------------------
# E) THE CAP'S SHARE OF THE WEIGHT
# A "cap read" transistor (gate = cap) sits next to the flash cell and adds
# its current to the column. Its twin on the minus side has its gate at VMID,
# so at the middle the two cancel. How much current does +-0.1 V make?
# ---------------------------------------------------------------------------
print("\nE) CAP READ TRANSISTOR (row 0.6 V, column 0.5 V, i.e. input = full scale)")
# Xk = cap read (gate = cap, swept), Xr = its twin on the minus side (gate = VMID),
# Xf = a flash cell at its strongest (weight 2, read voltage 1.5 V, see part 2)
body = f"""
Vr row 0 0.6
Vc col 0 0.5
Vg g 0 {VMID}
Vm m 0 {VMID}
Vc2 col2 0 0.5
Vc3 col3 0 0.5
Vrd rd 0 1.5
Xk col g row 0 nmos W=0.42 L=40
Xr col2 m row 0 nmos W=0.42 L=40
Xf col3 rd row 0 nmos W=0.42 L=4
"""
d = spice.run("part1_capread", body, "dc Vg %g %g 0.01\nwrdata OUT i(Vc) i(Vc2) i(Vc3)" % (VMID - 0.2, VMID + 0.2))
vg, i_k, i_ref = d["v-sweep"], abs(d["i(vc)"]), abs(d["i(vc2)"])
di = i_k - i_ref
plus = np.interp(VMID + WINDOW, vg, di)
minus = np.interp(VMID - WINDOW, vg, di)
flash_step_current = abs(d["i(vc3)"][0]) / 2 * 0.01     # Python: flash_step = 0.01 weight units
print("   cap at +0.1 V adds %+.1f nA, cap at -0.1 V adds %+.1f nA (W=0.42 um, L=40 um)"
      % (plus * 1e9, minus * 1e9))
print("   Nearly symmetric, because the middle (%.1f V) keeps it well switched on." % VMID)
print("   One flash step (0.01 weight units) is %.1f nA. So a full cap window is worth" % (flash_step_current * 1e9))
print("   about %.0f flash steps, not 1. Fixes: feed the cap read transistor from a row" % (plus / flash_step_current))
print("   wire at 1/%.0f of the input voltage (one divider per row, shared), or make" % (plus / flash_step_current))
print("   it even longer (L = %.0f um, too big), or make flash steps coarser." % (40 * plus / flash_step_current))

print("\nAREA: see area.py")

np.savez("results/part1_numbers.npz", up=up, dn=dn, uneven=uneven,
         cal10=results_cal[10], cal100=results_cal[100], tau=tau, packets=packets)

# A picture of the overflow run
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = d_over
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    ax[0].plot(d["time"] * 1e6, d["v(cap0)"])
    ax[0].axhline(VMID + WINDOW, color="r", ls="--", label="overflow line")
    ax[0].set_ylabel("cap voltage (V)")
    ax[0].legend()
    ax[1].plot(d["time"] * 1e6, d["v(yes)"], color="g")
    ax[1].set_ylabel("comparator says")
    ax[1].set_xlabel("time (microseconds)")
    fig.suptitle("Part 1: up packets fill the cap until the comparator trips")
    fig.tight_layout()
    fig.savefig("results/part1_overflow.png", dpi=110)
    print("\nSaved results/part1_overflow.png")
except ImportError:
    pass
