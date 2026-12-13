# Edge check: an OFF switch with its input active while the weaken/strengthen enables
# toggle on every neuron spike (as in the full run). Measures how far the memory
# capacitor moves per toggle. Enables are switched with 1 ns edges.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import syn as S, spice, numpy as np
p = dict(S.SDEF)
for a in sys.argv[1:]:
    k, v = a.split("="); p[k] = float(v)
T, PER = 20e-3, 0.32e-3   # ~3,000 toggles/s, like the neuron in the run
for order in (0, 1):
    p["order"] = order
    for which in ("DN", "UP"):
        for start_on in (False, True):
            dn = f"PULSE(1.8 0 1m 1n 1n 0.1m {PER})" if which == "DN" else "1.8"
            up = f"PULSE(0 1.8 1m 1n 1n 0.1m {PER})" if which == "UP" else "0"
            # in the run, UP edges only matter when calcium is low; here: strengthen toggling on an ON switch,
            # weaken toggling on an OFF switch = edges that should change nothing
            body = ["Vdd vdd 0 1.8", S.biases(p), "Vn1 n1 0 0.5", "Vin in 0 PWL(0 0 10u 0 20u 1.8)",
                    f"VUP UP 0 {up}", f"VDNB DNB 0 {dn}", S.synapse("0", "in", "n1", p),
                    f".ic v(w0)={p['von'] if start_on else 1.8}"]
            r = spice.run("syn_edge", "\n".join(body), f"tran 1u {T} 0 0.5u uic\nwrdata OUT v(w0)")
            t, w = r["time"], r["v(w0)"]
            print(f"order {order} ({'enable next to memory cap' if order == 0 else 'enable at rail end'}), {which} toggling, "
                  f"{'ON ' if start_on else 'OFF'} switch: w {w[np.searchsorted(t, 0.9e-3)]:.3f} -> {w[-1]:.3f} V over {(T-1e-3)/PER:.0f} toggles")
