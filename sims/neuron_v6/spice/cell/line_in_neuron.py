# Line transistor alone inside the real neuron: nFET (drain = sender, source = n1,
# gate = memory node held at the feed voltage VF by an ideal source here).
# 10 lines ON, k of them active, 90 OFF (gate 0 V). Rate over 0-50 ms.
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "indiveri"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import indiveri as I, spice, numpy as np
from multiprocessing import Pool
P = dict(I.DEF)
def run(a):
    kind, VF, k, Wl, Ll = a
    body = [I.globals_(P), "Vact sact 0 PWL(0 0 10u 0 20u 1.8)", f"Vf vf 0 {VF}", I.neuron("A", P)]
    for i in range(100):
        s = "sact" if i < k else "0"
        g = "vf" if i < 10 else ("0" if kind == "n" else "vdd")
        if kind == "n":
            body.append(f"Xl{i} {s} {g} n1A 0 nmos W={Wl} L={Ll}")
        else:
            body.append(f"Xl{i} n1A {g} {s} vdd pmos W={Wl} L={Ll}")
    r = spice.run(f"cell_line_{kind}_{VF}_{k}_{Ll}", "\n".join(body), "tran 2u 50m 0 1u\nwrdata OUT v(reqbA) v(n1A) i(Vact)")
    t = r["time"]; s = I.spikes(t, r["v(reqba)"])
    return a, len(s) / 0.05, r["v(n1a)"][np.searchsorted(t, 25e-3)], -r["i(vact)"][t > 5e-3].mean() / max(k, 1)
jobs = [(kind, VF, k, 0.42, L) for kind, VF, L in [("n", 1.4, 4), ("n", 1.8, 4), ("p", 1.3, 4), ("p", 1.1, 4)] for k in [3, 7, 10]]
with Pool(4) as p:
    for a, rate, n1, iline in p.imap(run, jobs):
        print(f"{a[0]}FET line, gate {a[1]} V, L {a[4]}: 10 ON, {a[2]} active -> {rate:.0f} spikes/s, n1 {n1:.2f} V, per active line {iline*1e9:.2f} nA", flush=True)
