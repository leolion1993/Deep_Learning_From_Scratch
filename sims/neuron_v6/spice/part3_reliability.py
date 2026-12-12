# part3_reliability.py : how small can the base threshold be?
#
# Two different things make a real neuron fire at a slightly different
# charge than the base threshold says:
#   (a) FIXED differences: each neuron is built a little differently (part
#       variation). Neuron 7 might always fire at 3.2 line-charges, neuron 8
#       at 2.9. Same every time, so learning can absorb it later.
#   (b) RANDOM noise: the same neuron, same input, can answer differently
#       when the input is very close to its own threshold.
#
# (a) SPICE: 30 neurons with random mismatch. Base set to k line-charges.
#     Each tick: core emptied, then k-1 real lines plus a finely stepped
#     extra charge (ideal test current, 0 to 2 line-charges in 0.05 steps).
#     The first tick that fires gives that neuron's own threshold, finely.
# (b) noise from part1 (comparator ~1.2 mV + kT/C), in line-charges.
# Run:  python part3_reliability.py      (about 4 minutes)

import numpy as np
import build as b
import spice

Q = 16.25        # mV per line (part1 1a)
NOISE_MV = np.sqrt(1.16**2 + 0.20**2 + 0.20**2)   # part1 1f, per decision
out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)


rng = np.random.default_rng(21)
NN = 30
steps = np.arange(0, 2.0001, 0.05)          # extra charge, line-charges
nt = len(steps)
say(f"(a) FIXED neuron-to-neuron differences. 30 SPICE neurons, base = k line-charges")
say(f"    k   average fires at   spread (1 sigma)   spread as % of k")
for k in [1, 3, 5, 10, 15, 20]:
    p = dict(b.DEFAULT, vbase=k * Q * 1e-3)
    nl = max(k - 1, 1)
    sig = [[1 if k > 1 else 0] * nt for i in range(nl)]
    extra = list(steps * Q)
    body = b.globals_(p, nt)
    for n in range(NN):
        body += b.neuron(f"N{n}", p, b.random_mismatch(rng, nl, p), [True] * nl, sig,
                         force_reset=[1] * nt, extra=extra)
    r = spice.run(f"p3_k{k}", body, f"tran 2n {nt*b.T}\nwrdata OUT "
                  + " ".join(f"v(fireN{n})" for n in range(NN)))
    t = b.sample_times(nt)
    thr = []
    for n in range(NN):
        fired = b.at(r, f"v(firen{n})", t["end"] - 240e-9) > 0.9
        if fired.any():
            thr.append((k - 1 if k > 1 else 0) + steps[np.argmax(fired)] - 0.025)
    thr = np.array(thr)
    say(f"   {k:2d}       {thr.mean():6.2f}            {thr.std():.2f}              {thr.std()/k*100:5.1f}%"
        + ("" if len(thr) == NN else f"   ({NN-len(thr)} never fired)"))
    np.save(f"results/thr_k{k}.npy", thr)

say("")
nz = NOISE_MV / Q
say(f"(b) RANDOM noise per decision: {NOISE_MV:.2f} mV = {nz:.3f} line-charges, same for every k.")
say(f"    An input within +-{2*nz:.2f} line-charges of a neuron's own threshold is a toss-up;")
say(f"    further away the neuron answers the same way every time.")
say(f"    k   toss-up zone as % of k")
for k in [1, 3, 5, 10, 15, 20]:
    say(f"   {k:2d}      +-{2*nz/k*100:4.1f}%")

with open("results/part3_output.txt", "w") as f:
    f.write("\n".join(out) + "\n")
