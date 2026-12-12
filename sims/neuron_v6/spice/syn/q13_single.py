# Q1 + Q3 on one switch (n1 held at 1.0 V). UP / DNB driven directly here
# (in the neuron they come from stop-learning).
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import syn as S, spice, numpy as np
p = dict(S.SDEF)
for a in sys.argv[1:]:
    k, v = a.split("="); p[k] = float(v)
def run(name, vin, up, dn, start_on, T):
    body = ["Vdd vdd 0 1.8", S.biases(p), "Vn1 n1 0 1.0", f"Vin in 0 PWL(0 0 10u 0 20u {vin})",
            f"VUP UP 0 {1.8 if up else 0}", f"VDNB DNB 0 {0 if dn else 1.8}", S.synapse("0", "in", "n1", p),
            f".ic v(w0)={p['von'] if start_on else 1.8}"]
    r = spice.run("syn_q13", "\n".join(body), f"tran {T/2000} {T} 0 {T/500} uic\nwrdata OUT v(w0) i(Vin)")
    t, w = r["time"], r["v(w0)"]
    cross = np.where((w < p["vwth"]) != (w[0] < p["vwth"]))[0]
    tc = f"{t[cross[0]]*1e3:.1f} ms" if len(cross) else "never"
    print(f"{name}: w {w[0]:.3f} -> {w[-1]:.3f} V after {T*1e3:.0f} ms; crosses threshold at {tc}")
print("Q1 hold, no input, 10 s")
run("  OFF", 0, False, False, False, 10); run("  ON ", 0, False, False, True, 10)
print("Q3 (100 ms each)")
run("  OFF, input active + strengthen enabled", 1.8, True, False, False, 0.1)
run("  OFF, input quiet  + strengthen enabled", 0, True, False, False, 0.1)
run("  OFF, input active, nothing enabled   ", 1.8, False, False, False, 0.1)
run("  ON,  input active + weaken enabled   ", 1.8, False, True, True, 0.1)
run("  ON,  input quiet  + weaken enabled   ", 0, False, True, True, 0.1)
run("  ON,  input active, nothing enabled   ", 1.8, False, False, True, 0.1)
