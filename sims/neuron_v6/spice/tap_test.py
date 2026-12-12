# tap_test.py : leo's idea - the threshold step "sipped" from the neuron's own
# output pulse through a tiny cap and two one-way valves (no pump).
# 20 neurons with real mismatch; no threshold leak, so every change of the
# threshold wire is a step. 8 lines/tick -> fires every tick until the
# threshold climbs past the core's charge.
# Run: python tap_test.py     (about 4 minutes)
import numpy as np
import build as b
import spice

rng = np.random.default_rng(12)
NN, NL, NT = 20, 8, 12
out = []
for ctap in [1e-15, 2.3e-15, 4e-15]:
    p = dict(b.DEFAULT, step_pump="tap", Ctap=ctap, th_keep=1.0, Cth=100e-15)
    body = b.globals_(p, NT)
    sig = [[1] * NT for i in range(NL)]
    for n in range(NN):
        body += b.neuron(f"N{n}", p, b.random_mismatch(rng, NL, p), [True] * NL, sig)
    r = spice.run("tap", body, f"tran 2n {NT*b.T}\nwrdata OUT "
                  + " ".join(f"v(thN{n}) v(fireN{n})" for n in range(NN)))
    t = b.sample_times(NT)
    first, later, levels = [], [], []
    for n in range(NN):
        th = b.at(r, f"v(thn{n})", np.r_[0.0, t["end"]]) * 1e3
        fired = b.at(r, f"v(firen{n})", t["end"] - 240e-9) > 0.9
        d = np.diff(th)[fired]
        lv = th[:-1][fired]
        first.append(d[0]); later += list(zip(lv[1:], d[1:]))
    first = np.array(first)
    lat = np.array(later)
    s = (f"Ctap {ctap*1e15:.1f} fF: first step {first.mean():.2f} mV, spread {first.std():.2f} mV "
         f"({first.std()/first.mean()*100:.1f}%)")
    hi = lat[lat[:, 0] > lat[:, 0].max() - 20]
    s += f"; when threshold is ~{hi[:,0].mean():.0f} mV the step is {hi[:,1].mean():.2f} mV"
    print(s); out.append(s)
open("results/tap_output.txt", "w").write("\n".join(out) + "\n")
