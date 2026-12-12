# part1_parts.py : measure each part of the neuron on its own.
#   1a  charge per line (and its spread from line to line)
#   1b  does a line with its switch OFF add anything?
#   1c  charge per line when the core is already high (does it shrink?)
#   1d  core leak: bucket leak vs a leak transistor
#   1e  comparator offset (how far off its yes/no point is, chip to chip)
#   1f  noise (random wiggle, different every time)
# Run:  python part1_parts.py      (about 10 minutes)

import numpy as np
import build as b
import spice

rng = np.random.default_rng(7)
p = dict(b.DEFAULT)
out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)


# ---------------------------------------------------------------- 1a + 1b
# Neuron A: all 100 switches ON, real mismatch. Line i gets a signal in tick i
#           only, so the core's jump in tick i = line i's charge.
# Neuron B: all 100 switches OFF, same signals. Its core should not move.
# The core is emptied at the start of every tick (test helper) and the
# threshold is held at 1.7 V so nothing fires.
N = 100
sig = [[1 if t == i else 0 for t in range(N)] for i in range(N)]
reset = [1] * N
mmA = b.random_mismatch(rng, N, p)
body = b.globals_(p, N)
body += b.neuron("A", p, mmA, [True] * N, sig, force_reset=reset, th_fixed=1.7)
body += b.neuron("B", p, b.no_mismatch(N), [False] * N, sig, force_reset=reset, th_fixed=1.7)
r = spice.run("p1_lines", body, f"tran 2n {N*b.T}\nwrdata OUT v(coreA) v(coreB)")
t = b.sample_times(N)
qA = (b.at(r, "v(corea)", t["after"]) - b.at(r, "v(corea)", t["before"])) * 1e3
qB = (b.at(r, "v(coreb)", t["after"]) - b.at(r, "v(coreb)", t["before"])) * 1e3
q = qA.mean()
say("1a  charge per line (switch ON + signal), 100 lines with real mismatch:")
say(f"    average {q:.2f} mV on the 100 fF core  (= {q*0.1:.2f} fC)")
say(f"    spread line to line: {qA.std():.2f} mV = {qA.std()/q*100:.1f}% of a line"
    f"  (min {qA.min():.2f}, max {qA.max():.2f})")
say("1b  line with switch OFF + signal:")
say(f"    core moves {qB.mean()*1e3:.0f} uV on average = {qB.mean()/q*100:.2f}% of a line")
np.save("results/q_per_line.npy", qA)

# ---------------------------------------------------------------- 1c
# Many lines in ONE tick: 1, 2, 5, 10, 20, 40, 60, 80, 100 lines at once.
# If charge per line stayed the same, the jump would be (number x q).
counts = [1, 2, 5, 10, 20, 40, 60, 80, 100]
nt = len(counts)
sig = [[1 if i < c else 0 for c in counts] for i in range(N)]
body = b.globals_(p, nt)
body += b.neuron("C", p, b.no_mismatch(N), [True] * N, sig, force_reset=[1] * nt, th_fixed=1.79)
r = spice.run("p1_many", body, f"tran 2n {nt*b.T}\nwrdata OUT v(coreC)")
t = b.sample_times(nt)
jump = (b.at(r, "v(corec)", t["after"]) - b.at(r, "v(corec)", t["before"])) * 1e3
say("1c  many lines in one tick (no mismatch):")
for c, j in zip(counts, jump):
    say(f"    {c:3d} lines -> core {j:7.1f} mV = {j/q:6.2f} line-charges  (ideal {c})")

# ---------------------------------------------------------------- 1d
# Core leak. Fill the core with 1, 4 or 10 lines, then watch it for 8 quiet ticks.
say("1d  core leak, kept per tick (Python uses 0.9):")
for leak in ["bucket", "transistor"]:
    pp = dict(p, leak=leak, vlk=0.0 if leak == "bucket" else 0.43)
    nt = 10
    body = b.globals_(pp, nt)
    for tag, n_on in [("D1", 1), ("D4", 4), ("D10", 10)]:
        sig = [[1 if (i < n_on and tk == 0) else 0 for tk in range(nt)] for i in range(N)]
        body += b.neuron(tag, pp, b.no_mismatch(N), [True] * N, sig, th_fixed=1.79)
    r = spice.run("p1_leak_" + leak, body,
                  f"tran 2n {nt*b.T}\nwrdata OUT v(coreD1) v(coreD4) v(coreD10)")
    t = b.sample_times(nt)
    for tag in ["d1", "d4", "d10"]:
        v = b.at(r, f"v(core{tag})", t["after"])
        keep = v[2:] / v[1:-1]
        say(f"    {leak:10s} start {v[0]*1e3:6.1f} mV: kept per tick "
            + " ".join(f"{k:.3f}" for k in keep[:7]))

# ---------------------------------------------------------------- 1e
# Comparator offset: 40 comparators with real mismatch, threshold side fixed
# at 100 mV, core side stepped up 0.25 mV per tick from 85 to 115 mV.
# The tick where each one first says "yes" tells its offset.
nc, nt = 40, 121
vin = 0.085 + 0.00025 * np.arange(nt)
pts = ["0 0.085"]
for k, v in enumerate(vin):
    pts += [f"{k*b.T+1e-9:.4g} {v:.6f}", f"{(k+1)*b.T:.4g} {v:.6f}"]
body = b.globals_(p, nt) + f"Vin vin 0 PWL({' '.join(pts)})\nVref vref 0 0.1\n"
for i in range(nc):
    mm = b.random_mismatch(rng, 1, p)
    body += (f"Xk{i} vin vref y{i} vdd 0 vbcg comparator d1={mm['d1']:.6g} d2={mm['d2']:.6g} "
             f"d3={mm['d3']:.6g} d4={mm['d4']:.6g}\n")
r = spice.run("p1_comp", body, f"tran 2n {nt*b.T}\nwrdata OUT " + " ".join(f"v(y{i})" for i in range(nc)))
t = b.sample_times(nt)
offs = []
for i in range(nc):
    yes = b.at(r, f"v(y{i})", t["check"] + 40e-9) > 0.9
    k = np.argmax(yes) if yes.any() else nt - 1
    offs.append((vin[k] - 0.1) * 1e3)
offs = np.array(offs)
say("1e  comparator offset, 40 comparators with real mismatch:")
say(f"    average {offs.mean():+.2f} mV, spread {offs.std():.2f} mV = {offs.std()/q:.2f} line-charges")
np.save("results/comp_offset.npy", offs)

# ---------------------------------------------------------------- 1f
# Noise. (1) The comparator's own noise: ngspice noise analysis of the same
# amplifier wired as a follower, all noise added up from 1 kHz to 10 GHz.
# (2) kT/C noise: every time a switch lets go of a cap, it freezes a random
# sqrt(kT/C) volts on it (k = Boltzmann's constant, T = temperature in kelvin).
# (3) shot noise of a line's 2 fC packet: electrons arrive one by one.
# the comparator's amplifier, wired as a follower (output o back to its minus input)
body = b.globals_(p, 1) + """
Vin vin 0 DC 0.1 AC 1
Xtail t vbc vdd vdd pmos W=2 L=2
XM1 x vin t vdd pmos W=4 L=1
XM2 o o t vdd pmos W=4 L=1
XM3 x x 0 0 nmos W=1 L=2
XM4 o x 0 0 nmos W=1 L=2
"""
r = spice.run("p1_noise", body, "noise v(o) Vin dec 20 1k 10g\nsetplot noise2\nwrdata OUT onoise_total")
cmp_noise = float(np.ravel(list(r.values())[-1])[0]) * 1e3
kB, Tk = 1.380649e-23, 300.0
ktc = lambda C: np.sqrt(kB * Tk / C) * 1e3
say("1f  noise (random, different every tick), in mV:")
say(f"    comparator's own noise (1 kHz-10 GHz):           {cmp_noise:.2f} mV")
say(f"    kT/C on 100 fF core (each reset / bucket step): {ktc(100e-15):.2f} mV")
say(f"    kT/C on 100 fF threshold cap:                   {ktc(100e-15):.2f} mV")
ne = 2e-15 / 1.602e-19
say(f"    shot noise of one line's packet ({ne:.0f} electrons): {q/np.sqrt(ne):.3f} mV")

with open("results/part1_output.txt", "w") as f:
    f.write("\n".join(out) + "\n")
