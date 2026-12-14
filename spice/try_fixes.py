# Tries the two fixes for the SPICE red neuron (see run_neuron_spice.py) and
# compares them with the original circuit, all on the red card:
#   Fix 1: smaller junctions.
#     1a: every diode shrunk (half the width: 1/4 the area, so 1/4 the light current too)
#     1b: a small 2 um x 2 um junction sitting in the same 10 um x 10 um light area,
#         collecting the light from around it (how pixel photodiodes in cameras keep
#         their capacitance low). ASSUMPTION: it still collects all the light; SPICE
#         can't check that, a real one would collect somewhat less.
#   Leak fix: inverter 2 built from longer (1 um) transistors, on the small-junction version.
#   Fix 2: current-limited first inverter: an extra p-transistor on top, biased so
#     inverter 1 can never draw more than about 1 nA. Its pull-down transistor is made
#     longer (weaker) so the neuron still fires at about 0.4 V instead of dropping lower.
# Inverter 2 gets its own supply in these runs so we can see where the energy goes.
# Run run_neuron_spice.py once first (it downloads the SKY130 models).

import math
import os
import subprocess
import numpy as np
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
work = os.path.join(here, "work")
lib = os.path.join(work, "sky130_min.lib")
if not os.path.exists(lib):
    raise SystemExit("Run run_neuron_spice.py first: it fetches the SKY130 models.")

vdd = 1.2
diode_current = {"red": 16.60e-12, "grn": 6.68e-12, "blu": 1.61e-12}   # per full 10 um diode, red card, room light
strength = {"red": 1.0, "grn": 0.69, "blu": 0.18}
net_current = 9 * (diode_current["red"] * 1.0 + diode_current["blu"] * 0.18 - diode_current["grn"] * 0.69)

# Current-limited inverter 1: the top transistor's gate bias lets it pass about 1 nA.
# On a real chip this bias comes from one small circuit shared by many neurons.
vbp = 0.55
starved_inverter = """VBP vbp 0 {vbp}
XP1H h1 vbp vdd vdd sky130_fd_pr__pfet_01v8 w=0.42 l=1
XP1 n1 mem h1 vdd sky130_fd_pr__pfet_01v8 w=0.42 l=0.5
XN1 n1 mem 0 0   sky130_fd_pr__nfet_01v8 w=0.42 l=4""".format(vbp=vbp)

designs = {
    "original":             {"junction": 10, "light_side": 10, "starved": False},
    "1a: smaller diodes":   {"junction": 5,  "light_side": 5,  "starved": False},
    "1b: small junctions":  {"junction": 2,  "light_side": 10, "starved": False},
    "2: current-limited inverter 1":  {"junction": 10, "light_side": 10, "starved": True},
    "1b + 2 together":      {"junction": 2,  "light_side": 10, "starved": True},
    # Leak fix: inverter 2 made of longer (1 um) transistors, which leak far less when off
    "1b + leak fix":        {"junction": 2,  "light_side": 10, "starved": False, "inv2_l": 1.0},
    # Snap: a p-transistor that pushes current into mem as soon as inverter 1's output
    # starts to fall, so mem races through the region where inverter 1 wastes current.
    "1b + leak fix + snap": {"junction": 2,  "light_side": 10, "starved": False, "inv2_l": 1.0, "snap": True},
    # The snap only pays off once inverter 1 is also current-limited (fix 2). Its feedback
    # current is limited to about 1 nA too, so it can't fight the reset. Feedback cap 3 fF.
    # KNOWN PROBLEM: in dim light (0.1x room light and below) this one gets stuck half-way
    # through a spike, with the feedback and a half-on reset balancing each other. It then
    # stops firing and draws about 6 nA. The snap-only version has the same problem below 0.1x.
    "1b + leak fix + snap + fix 2": {"junction": 2, "light_side": 10, "starved": True, "inv2_l": 1.0,
                                     "snap": "limited", "cfb": 3e-15},
}


def simulate(design, light, cfb, tstop, name="fix"):
    p = {"lib": lib, "vdd": vdd, "cfb": cfb, "tstop": tstop, "tstep": tstop / 20000,
         "tmax": tstop / 2000, "out": os.path.join(work, name + ".txt")}
    for c in diode_current:
        side = design["junction"] * math.sqrt(strength[c])             # um, square junction
        p["a_" + c] = side * side
        p["p_" + c] = 4 * side
        light_area = (design["light_side"] / 10) ** 2                  # vs a full 10 um diode
        p["i_" + c] = 9 * strength[c] * diode_current[c] * light_area * light
    netlist = open(os.path.join(here, "neuron_axon_hillock.cir")).read()
    if design["starved"]:
        old = netlist[netlist.index("XP1 "):netlist.index("* Inverter 2")]
        netlist = netlist.replace(old, starved_inverter + "\n")
    if design.get("inv2_l"):
        netlist = netlist.replace("XP2 out n1 vdd vdd sky130_fd_pr__pfet_01v8 w=0.84 l=0.15",
                                  "XP2 out n1 vdd vdd sky130_fd_pr__pfet_01v8 w=0.84 l=%g" % design["inv2_l"])
        netlist = netlist.replace("XN2 out n1 0   0   sky130_fd_pr__nfet_01v8 w=0.42 l=0.15",
                                  "XN2 out n1 0   0   sky130_fd_pr__nfet_01v8 w=0.42 l=%g" % design["inv2_l"])
    if design.get("snap") == "limited":
        netlist = netlist.replace("* Inverter 2", "XFBH fh vbp vdd vdd sky130_fd_pr__pfet_01v8 w=0.42 l=1\n"
                                  "XFB mem n1 fh vdd sky130_fd_pr__pfet_01v8 w=0.42 l=1   $ snap (positive feedback)\n* Inverter 2")
    elif design.get("snap"):
        netlist = netlist.replace("* Inverter 2", "XFB mem n1 vdd vdd sky130_fd_pr__pfet_01v8 w=0.42 l=1   $ snap (positive feedback)\n* Inverter 2")
    # inverter 2 on its own (same voltage) supply, so its energy can be counted apart
    netlist = netlist.replace("XP2 out n1 vdd vdd", "XP2 out n1 vdd2 vdd2")
    netlist = netlist.replace("VDD  vdd 0 {vdd}", "VDD  vdd 0 {vdd}\nVDD2 vdd2 0 {vdd}")
    netlist = netlist.replace("i(VDD) i(VPD) i(VRS)", "i(VDD) i(VPD) i(VDD2)")
    for k, v in p.items():
        netlist = netlist.replace("{" + k + "}", str(v))
    cir = os.path.join(work, name + ".cir")
    open(cir, "w").write(netlist)
    subprocess.run(["ngspice", "-b", cir], capture_output=True, cwd=work, check=True)
    d = np.loadtxt(p["out"])
    return d[:, 0], d[:, 1], d[:, 3], -d[:, 5], -d[:, 7], -d[:, 9]


def measure(design, light, cfb, cap_guess):
    current = net_current * (design["light_side"] / 10) ** 2 * light
    period = cap_guess * 0.5 / current
    t, mem, out, i_vdd, i_vpd, i_vdd2 = simulate(design, light, cfb, max(12 * period, 50e-6))
    up = np.where((out[:-1] < vdd / 2) & (out[1:] >= vdd / 2))[0]
    starts = np.where((out[:-1] < 0.05) & (out[1:] >= 0.05))[0]
    r = {"light": light, "rate": 0.0}
    if len(up) < 3:
        return r
    a, b = up[1], up[-1]
    n = len(up) - 2
    r["rate"] = n / (t[b] - t[a])
    r["energy_inv1"] = vdd * np.trapezoid(i_vdd[a:b], t[a:b]) / n
    r["energy_inv2"] = vdd * np.trapezoid(i_vdd2[a:b], t[a:b]) / n
    r["energy"] = r["energy_inv1"] + r["energy_inv2"]
    # inverter 2's leakage while the neuron just sits there (measured mid-way between spikes)
    middle = np.argmin(abs(t - (t[up[-2]] + t[up[-1]]) / 2))
    r["energy_leak"] = vdd * i_vdd2[middle] / r["rate"]
    r["leak_current"] = i_vdd2[middle]
    up_edges = np.where((out[:-1] < vdd / 2) & (out[1:] >= vdd / 2))[0]
    down_edges = np.where((out[:-1] >= vdd / 2) & (out[1:] < vdd / 2))[0]
    later = [d for d in down_edges if d > up[-2]]
    r["width"] = t[later[0]] - t[up[-2]] if later else float("nan")
    r["energy_light"] = vdd * np.trapezoid(i_vpd[a:b], t[a:b]) / n
    r["mem_low"] = mem[a:b].min()
    r["threshold"] = mem[starts[-1]] if len(starts) else float("nan")
    r["cap"] = current / (r["rate"] * (r["threshold"] - r["mem_low"]))
    return r


def tune_cfb(design, cap_guess):
    # Pick the feedback cap so mem resets to about 0 V (like the Python model), at room light
    c1, c2 = 0.1 * cap_guess, 0.3 * cap_guess
    m1 = measure(design, 1, c1, cap_guess)["mem_low"]
    m2 = measure(design, 1, c2, cap_guess)["mem_low"]
    for _ in range(4):
        c3 = max(c2 - m2 * (c2 - c1) / (m2 - m1), 2e-15)
        m3 = measure(design, 1, c3, cap_guess)["mem_low"]
        c1, m1, c2, m2 = c2, m2, c3, m3
        if abs(m3) < 0.01:
            break
    return c2


lights = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000]
all_results = {}
for name, design in designs.items():
    # rough capacitance guess from the junction size, just to pick simulation length
    cap_guess = 0.8e-12 * (design["junction"] / 10) ** 1.5 + 0.03e-12
    if "cfb" in design:
        cfb = design["cfb"]
    elif design["starved"]:
        # With the current-limited inverter the reset stays on until mem is already at 0 V,
        # so the feedback cap's kick always lands below 0. Keep it small: about 10% of the node.
        cfb = 0.1 * cap_guess
    else:
        cfb = tune_cfb(design, cap_guess)
    rows = [measure(design, L, cfb, cap_guess) for L in lights]
    all_results[name] = rows
    room = rows[lights.index(1)]
    print("\n%s  (feedback cap %.0f fF)" % (name, cfb * 1e15))
    print("  at room light: node capacitance %.0f fF, fires at %.3f V, resets to %.3f V" % (
        room["cap"] * 1e15, room["threshold"], room["mem_low"]))
    print("  inverter 2 resting leak %.3g A, spike width %.0f ns" % (room["leak_current"], room["width"] * 1e9))
    print("   light    rate/s   energy/spike  = inverter 1 + inverter 2 (of which resting leak)   photocurrent/spike   circuit power")
    for r in rows:
        if r["rate"] > 0:
            print("  %6g  %9.4g   %9.3g J  = %9.3g J + %9.3g J (%9.3g J)   %14.3g J   %12.3g W" % (
                r["light"], r["rate"], r["energy"], r["energy_inv1"], r["energy_inv2"], r["energy_leak"],
                r["energy_light"], r["energy"] * r["rate"]))
        else:
            print("  %6g  no spikes" % r["light"])

# ---------------- Plots ----------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
for name, rows in all_results.items():
    fired = [r for r in rows if r["rate"] > 0]
    x = [r["light"] for r in fired]
    ax[0].loglog(x, [r["rate"] for r in fired], "o-", label=name)
    ax[1].loglog(x, [r["energy"] for r in fired], "o-", label=name)
ax[0].set_xlabel("light (1 = room light on a red card)")
ax[0].set_ylabel("fire rate (spikes per second)")
ax[0].set_title("Fire rate vs light")
ax[1].axhline(3.75e-15, color="k", ls="--", label="Python claim (3.75 fJ)")
ax[1].set_xlabel("light (1 = room light on a red card)")
ax[1].set_ylabel("circuit energy per spike (joules)")
ax[1].set_title("Energy per spike (inverters + feedback cap)")
ax[0].legend()
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(here, "neuron_spice_fixes.png"), dpi=120)
