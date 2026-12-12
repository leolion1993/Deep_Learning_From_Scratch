import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import spice
for v in [1.3, 1.35, 1.4, 1.45, 1.5]:
    r = spice.run("sc1", f"Vg g 0 {v}\nVon on 0 1.06\nVw w 0 1.6\nX1 w g on 0 nmos W=0.42 L=4", "op\nwrdata OUT i(Vw)")
    print(f"strengthen nFET gate {v}: {abs(r['i(vw)'][0])*1e12:.2f} pA")
for v in [1.35, 1.4, 1.45, 1.5]:
    r = spice.run("sc2", f"Vdd vdd 0 1.8\nVg g 0 {v}\nVw w 0 1.3\nX1 w g vdd vdd pmos W=0.42 L=4", "op\nwrdata OUT i(Vw)")
    print(f"weaken pFET gate {v}: {abs(r['i(vw)'][0])*1e12:.2f} pA")
