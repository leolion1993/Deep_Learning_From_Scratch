# rline_test.py : leo's idea - input line = 1 switch transistor (fully on)
# in series with a resistor, straight from the input wire into the core.
#
#   input wire --[RESISTOR R]--[SWITCH: N transistor, gate 1.8 V = ON]--> core (100 fF)
#
# R is chosen so a full 1.8 V, 100 ns spike adds ~16 mV (like the 4-transistor
# line): R = 1.8 V / 16 nA = 112 Mohm. sky130's highest-value resistor material
# is 2000 ohm per square, 0.35 um wide (sky130_fd_pr__res_xhigh_po models).
# The resistor here is an ideal resistor of that value (the sky130 model files
# have no random mismatch for it, so line-to-line resistor spread is not tested).
# Run: python rline_test.py     (about 1 minute)

import numpy as np
import build as b
import spice

R = 112e6
C = 100e-15
rng = np.random.default_rng(41)
out = []


def say(s):
    print(s)
    out.append(s)


def line(tag, wire, core0, d=0.0):
    return (f"R{tag} {wire} m{tag} {R:.4g}\n"
            f"X{tag} m{tag} vdd c{tag} 0 nmos W=0.42 L=0.15 dvt={d:.5g}\n"
            f"C{tag} c{tag} 0 {C}\n.ic v(c{tag})={core0}\n")


def spike(name, vs, width=100e-9):
    return f"V{name} {name} 0 PWL(0 0 100n 0 102n {vs} {100e-9+width:.4g} {vs} {102e-9+width:.4g} 0)\n"


# ---- 1) spike height, 2) core level, 3) back-flow, 4) switch mismatch
heights = [0.45, 0.9, 1.35, 1.8]
levels = [0.0, 0.05, 0.1, 0.2, 0.4]
body = "Vdd vdd 0 1.8\n"
for i, h in enumerate(heights):
    body += spike(f"h{i}", h) + line(f"H{i}", f"h{i}", 0.0)
body += spike("full", 1.8)
for i, lv in enumerate(levels):
    body += line(f"L{i}", "full", lv)
# back-flow: input wire held at 0 V the whole tick, core starts charged
body += "Vzero zero 0 0\n"
for i, lv in enumerate(levels[1:]):
    body += line(f"B{i}", "zero", lv)
# switch mismatch: 30 lines, same spike
for m in range(30):
    body += line(f"M{m}", "full", 0.0, rng.normal(0, b.sigma("n", 0.42, 0.15)))
names = [f"v(cH{i})" for i in range(len(heights))] + [f"v(cL{i})" for i in range(len(levels))] \
    + [f"v(cB{i})" for i in range(len(levels) - 1)] + [f"v(cM{m})" for m in range(30)]
r = spice.run("rline", body, "tran 1n 1u\nwrdata OUT " + " ".join(names))
end = lambda n: r[n.lower()][-1] * 1e3
q = end("v(cH3)")
say(f"Resistor {R/1e6:.0f} Mohm: one full spike (1.8 V, 100 ns) adds {q:.2f} mV to an empty core")
say("1) spike height (want: proportional)")
for i, h in enumerate(heights):
    say(f"   {h:.2f} V spike -> {end(f'v(cH{i})'):6.2f} mV  ({end(f'v(cH{i})')/q*100:5.1f}% of full; ideal {h/1.8*100:.0f}%)")
say("2) core already holding charge, full spike (net over the whole tick, incl. back-flow)")
for i, lv in enumerate(levels):
    add = end(f"v(cL{i})") - lv * 1e3
    say(f"   core at {lv*1e3:4.0f} mV -> spike adds {add:6.2f} mV ({add/q*100:5.1f}%)")
say("3) back-flow: input wire at 0 V for one tick (1 us), core starts charged")
for i, lv in enumerate(levels[1:]):
    left = end(f"v(cB{i})")
    say(f"   core {lv*1e3:4.0f} mV -> {left:6.2f} mV after 1 tick: keeps {left/(lv*1e3):.3f}"
        f"  (lost {(lv*1e3-left)/q:.2f} line-charges)")
ms = np.array([end(f"v(cM{m})") for m in range(30)])
say(f"4) switch mismatch only, 30 lines: spread {ms.std()/ms.mean()*100:.2f}% (resistor spread not modeled)")

# ---- 5) continuous sensor-style input: wire held at 0.30 V, one line, 10 ticks
body = "Vdd vdd 0 1.8\nVs s 0 0.30\n" + line("S", "s", 0.0)
r = spice.run("rline_sensor", body, "tran 5n 10u\nwrdata OUT v(cS)")
t = np.arange(1, 11) * 1e-6
v = np.interp(t, r["time"], r["v(cs)"]) * 1e3
say("5) continuous sensor input: wire held at 0.30 V, one line, no other leak")
say("   core after each tick (mV): " + " ".join(f"{x:.0f}" for x in v))
say("   -> the core creeps up toward the sensor voltage and stops there; it never passes it")

# ---- area
sq = R / 2000.0
length = sq * 0.35
say(f"Size: {R/1e6:.0f} Mohm = {sq:,.0f} squares of the 2000 ohm/sq poly = {length/1000:.1f} mm of 0.35 um strip,"
    f" roughly {length*0.35*3:,.0f} um^2 with spacing")
say("   (4-transistor line: ~15-20 um^2)")
with open("results/rline_output.txt", "w") as f:
    f.write("\n".join(out) + "\n")
