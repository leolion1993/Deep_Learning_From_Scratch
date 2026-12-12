# line1_test.py : leo's question - can an input line be ONE transistor?
# The incoming spike goes straight through the line's switch transistor
# into the core. No current source, no steering pair.
#
# Two ways to build that one transistor:
#   A) plain switch: N transistor, gate = 1.8 V when the switch is ON.
#      (exactly "if there is current there is current")
#   B) "narrow" switch: P transistor whose gate sits at a shared 0.87 V
#      when ON (1.8 V when OFF), so it only lets a trickle through
#      (~16 nA). Same single transistor; only the ON gate voltage differs.
# Measured for each (30 copies with random mismatch):
#   - charge per spike when the core already holds 0, 50, 100, 200, 400 mV
#   - change when the spike is 5% lower or 10% longer
#   - neuron-to-neuron spread
#   - charge drawn from the sender's wire per neuron
# The 4-transistor line (part1) gives 16.25 mV per spike, 3% spread, and
# stays within 3% up to ~20 lines' worth of charge on the core.
# Run: python line1_test.py     (about 1 minute)

import numpy as np
import build as b
import spice

rng = np.random.default_rng(31)
LEVELS = [0.0, 0.05, 0.10, 0.20, 0.40]
NM = 30
out = []


def say(s):
    print(s)
    out.append(s)


def run(kind, vs=1.8, width=100e-9):
    body = f"Vdd vdd 0 1.8\nVsp sp 0 PWL(0 0 100n 0 102n {vs} {100e-9+width:.4g} {vs} {102e-9+width:.4g} 0)\n"
    for li, lv in enumerate(LEVELS):
        for m in range(NM):
            tag = f"{li}_{m}"
            if kind == "A":
                d = rng.normal(0, b.sigma("n", 0.42, 0.15))
                body += f"X{tag} sp vdd c{tag} 0 nmos W=0.42 L=0.15 dvt={d:.5g}\n"
            else:
                d = rng.normal(0, b.sigma("p", 2, 4))
                body += f"X{tag} c{tag} g sp vdd pmos W=2 L=4 dvt={d:.5g}\n"
            body += f"C{tag} c{tag} 0 100f\n.ic v(c{tag})={lv}\n"
    body += "Vg g 0 0.87\n"
    names = " ".join(f"v(c{li}_{m})" for li in range(len(LEVELS)) for m in range(NM))
    r = spice.run(f"line1_{kind}", body, f"tran 1n 400n\nwrdata OUT {names} i(Vsp)")
    res = np.zeros((len(LEVELS), NM))
    for li, lv in enumerate(LEVELS):
        for m in range(NM):
            res[li, m] = (r[f"v(c{li}_{m})"][-1] - lv) * 1e3
    tdraw = -np.trapezoid(r["i(vsp)"], r["time"]) / (len(LEVELS) * NM) * 1e15   # fC per copy
    return res, tdraw


if __name__ == "__main__":
    for kind, name in [("A", "A) plain N switch, gate 1.8 V"), ("B", "B) P switch, gate at 0.87 V (narrow)")]:
        res, draw = run(kind)
        say(name)
        base = res[0].mean()
        for li, lv in enumerate(LEVELS):
            say(f"   core at {lv*1e3:4.0f} mV before the spike -> {lv*1e3+res[li].mean():7.2f} mV after"
                f"  (added {res[li].mean():6.2f} mV, spread {res[li].std():.2f} mV)")
        if kind == "A":
            say("   -> the spike's charge flows back out when the spike ends (the switch")
            say("      works both ways), and it also drains what the core already held.")
            say("")
            continue
        for vs in [1.782, 1.764]:
            lo, _ = run(kind, vs=vs)
            say(f"   spike {(1-vs/1.8)*100:.0f}% lower ({vs} V): {(lo[0].mean()/base-1)*100:+.1f}% charge")
        lo, _ = run(kind, vs=1.71)
        wd, _ = run(kind, width=110e-9)
        say(f"   spike 5% lower (1.71 V): {(lo[0].mean()/base-1)*100:+.1f}% charge;"
            f"  spike 10% longer: {(wd[0].mean()/base-1)*100:+.1f}% charge")
        say(f"   charge pulled from the sender's wire: {draw:.1f} fC per neuron per spike")
        say("")
    with open("results/line1_output.txt", "w") as f:
        f.write("\n".join(out) + "\n")
