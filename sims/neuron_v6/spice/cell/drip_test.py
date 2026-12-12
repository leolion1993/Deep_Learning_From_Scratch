# Q3: growth drip alone. pFET between input line and memory cap, gate = the
# neuron's /REQ (low during a spike, so no extra part is needed).
# 4 cases: input active/quiet x spiking/not. Cap starts empty (or full for the quiet+spike case).
# Spikes: /REQ low (0.26 V, as measured) for 2 us every 1 ms; idle /REQ 1.8 V.
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import spice, numpy as np
W, Ld, C = 0.42, float(sys.argv[1]) if len(sys.argv) > 1 else 4, 100e-15
SP = "PULSE(1.8 0.26 0.5m 50n 50n 2u 1m)"
cases = [("input active + spiking", 1.8, SP, 0), ("input active, no spike", 1.8, "DC 1.8", 0),
         ("input quiet + spiking", 0, SP, 0), ("input quiet + spiking, cap starts FULL", 0, SP, 1.8),
         ("input active, /REQ idling near threshold (1.26 V)", 1.8, "DC 1.26", 0)]
for name, vin, req, ic in cases:
    body = f"""Vdd vdd 0 1.8
Vin in 0 {vin}
Vrq rq 0 {req}
Xd m rq in vdd pmos W={W} L={Ld}
Cm m 0 {C}
.ic v(m)={ic}"""
    r = spice.run("cell_drip", body, "tran 1u 20m 0 0.2u uic\nwrdata OUT v(m)")
    t, m = r["time"], r["v(m)"]
    pts = [m[np.searchsorted(t, x)] for x in [1.6e-3, 5.6e-3, 19.9e-3]]
    print(f"{name}: cap after 1 / 5 / 19 spikes-time: " + " / ".join(f"{v:.3f} V" for v in pts))
