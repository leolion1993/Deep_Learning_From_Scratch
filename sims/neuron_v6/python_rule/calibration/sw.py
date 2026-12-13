# Switch memory-node rates vs memory voltage w, from the PR 7 SPICE switch (syn.py), op analysis.
import sys, numpy as np
sys.path.insert(0, "/home/user/pr7/sims/neuron_v6/spice/syn"); sys.path.insert(0, "/home/user/pr7/sims/neuron_v6/spice")
import syn as S, spice
p = dict(S.SDEF)
ws = np.round(np.arange(1.06, 1.81, 0.02), 3)
for name, s, up, dnb in [("latch only, input active", 1.8, 0, 1.8), ("latch only, input quiet", 0, 0, 1.8),
                         ("strengthen on, input active", 1.8, 1.8, 1.8), ("weaken on, input active", 1.8, 0, 0)]:
    out = []
    for w in ws:
        body = ["Vdd vdd 0 1.8", S.biases(p), "Vn1 n1 0 0.5", f"Vin in 0 {s}", f"VUP UP 0 {up}", f"VDNB DNB 0 {dnb}",
                S.synapse("0", "in", "n1", p).replace("Cm0 w0 0", "*Cm0 w0 0"), f"Vw w0 0 {w}"]
        r = spice.run("cal_sw", "\n".join(body), "op\nwrdata OUT i(Vw)")
        out.append(r["i(vw)"][0] / p["Cm"])   # V/s, + = memory voltage rising (toward OFF)
    print(name); print(" ".join(f"{w:.2f}:{v:+.1f}" for w, v in zip(ws, out)))
