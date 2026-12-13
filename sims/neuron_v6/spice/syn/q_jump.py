# Flip times of one switch (input active, n1 held 1.0 V) for given strengthen / weaken biases.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import syn as S, spice, numpy as np
p = dict(S.SDEF); p["order"] = 1
for a in sys.argv[1:]:
    k, v = a.split("="); p[k] = float(v)
def flip(up, start_on, T=0.12):
    body = ["Vdd vdd 0 1.8", S.biases(p), "Vn1 n1 0 1.0", "Vin in 0 PWL(0 0 10u 0 20u 1.8)",
            f"VUP UP 0 {1.8 if up else 0}", f"VDNB DNB 0 {1.8 if up else 0}", S.synapse("0", "in", "n1", p),
            f".ic v(w0)={p['von'] if start_on else 1.8}"]
    r = spice.run("syn_jump", "\n".join(body), f"tran {T/2000} {T} 0 {T/500} uic\nwrdata OUT v(w0)")
    t, w = r["time"], r["v(w0)"]
    c = np.where((w < p["vwth"]) != (w[0] < p["vwth"]))[0]
    return t[c[0]] * 1e3 if len(c) else float("nan")
print(f"vp {p['vp']} vd {p['vd']}: OFF->ON (strengthen) {flip(True, False):.1f} ms, ON->OFF (weaken) {flip(False, True):.1f} ms")
