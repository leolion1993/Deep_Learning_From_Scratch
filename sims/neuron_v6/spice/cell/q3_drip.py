# Q3: drip truth table on ONE cell (n1 held 1.0 V), sharing its feed with 9 other ON cells.
# Spike pulse = neuron /REQ (1.8 V idle, 0.26 V for 2 us every 1 ms) through the
# per-neuron inverter -> spk. "Near threshold" = /REQ idling at 1.26 V (measured).
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import cell as C, spice, numpy as np
p = dict(C.CDEF)
for a in sys.argv[1:]:
    k, v = a.split("="); p[k] = float(v)
SP = "PULSE(1.8 0.26 0.5m 50n 50n 2u 1m)"
cases = [("input active + spike", 1.8, SP, False), ("input only (no spike)", 1.8, "DC 1.8", False),
         ("spike only (input quiet)", 0, SP, False), ("input active + neuron near threshold, no spike", 1.8, "DC 1.26", False),
         ("spike only, cell starts ON (must not drain)", 0, SP, True), ("input active + spike, cell starts ON", 1.8, SP, True)]
for name, vin, req, on in cases:
    L = ["Vdd vdd 0 1.8", C.globals_(p), "Vn1 n1 0 1.0", f"Vin in 0 PWL(0 0 10u 0 20u {vin})", f"Vrq reqb 0 {req}",
         C.spike_inv("reqb", "spk"), C.feed("", "F", p), C.cell("0", "in", "n1", "F", "spk", p)]
    # 9 more cells ON on the same feed (senders quiet), as in a working neuron
    L += [C.cell(f"o{k}", "0", "n1", "F", "spk", p) for k in range(9)]
    L.append(".ic " + C.ic("0", on, p) + " " + " ".join(C.ic(f"o{k}", True, p) for k in range(9)) + f" v(F)={p['von']}")
    r = spice.run("cell_q3", "\n".join(L), "tran 1u 20.5m 0 0.5u uic\nwrdata OUT v(m0) v(spk) i(Vvdrip)")
    t, m = r["time"], r["v(m0)"]
    at = lambda n: m[np.searchsorted(t, 0.5e-3 + (n - 1) * 1e-3 + 0.5e-3)]   # just before the next spike
    flip = np.where(m < 1.45)[0]
    first = None
    if not on and len(flip):
        first = int(np.floor((t[flip[0]] - 0.5e-3) / 1e-3)) + 1
    print(f"{name}: M after 1/3/10/20 pulses = " + " / ".join(f"{at(n):.3f}" for n in [1, 3, 10, 20]) +
          (f"  -> flips ON at pulse {first}" if first else ("  (stays ON)" if on and m[-1] < 1.45 else ("  -> DRAINED OFF" if on else "  (stays OFF)"))) +
          f"   drip charge out over 20 pulses {abs(np.trapezoid(r['i(vvdrip)'], t))*1e15:.2f} fC")
