# Q3 variant: drip = nFET between input line and memory cap, gate = the neuron's
# refractory node VR (0 V idle, ~0.5 V during a spike + refractory: existing node, no new part).
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import spice, numpy as np
W, Ld, C = 0.42, float(sys.argv[1]), 100e-15
SP = "PULSE(0 0.5 0.5m 50n 100u 50u 1m)"
cases = [("active + spiking", 1.8, SP, 0), ("active, no spike", 1.8, "DC 0", 0),
         ("quiet + spiking", 0, SP, 0), ("quiet + spiking, cap starts full", 0, SP, 1.8),
         ("quiet, no spike, cap starts full", 0, "DC 0", 1.8)]
for name, vin, vr, ic in cases:
    body = f"""Vin in 0 {vin}
Vvr vr 0 {vr}
Xd in vr m 0 nmos W={W} L={Ld}
Cm m 0 {C}
.ic v(m)={ic}"""
    r = spice.run("cell_dripvr", body, "tran 1u 20m 0 0.5u uic\nwrdata OUT v(m)")
    t, m = r["time"], r["v(m)"]
    pts = [m[np.searchsorted(t, x)] for x in [0.45e-3, 1.4e-3, 5.4e-3, 19.9e-3]]
    print(f"L={Ld} {name}: cap at start / after 1 / 5 / 19 spikes: " + " / ".join(f"{v:.3f}" for v in pts))
