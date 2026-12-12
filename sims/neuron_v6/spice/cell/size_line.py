# DC: line nFET current, gate (memory cap) at 1.8 V, for several lengths.
# active: sender 1.8 V -> n1 at 1.0 / 1.25 V.  quiet: sender 0 V, n1 at 1.0 V.
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import spice
for L in [10, 20, 40]:
    body = f"""Vg g 0 1.8
Va sa 0 1.8
Vn1 n1 0 1.0
Vn2 n2 0 1.25
Vq sq 0 0
Vn3 n3 0 1.0
X1 sa g n1 0 nmos W=0.42 L={L}
X2 sa g n2 0 nmos W=0.42 L={L}
X3 n3 g sq 0 nmos W=0.42 L={L}
"""
    r = spice.run(f"cell_size_{L}", body, "op\nwrdata OUT i(Vn1) i(Vn2) i(Vn3)")
    print(f"L={L} um: active into n1@1.0V {-r['i(vn1)'][0]*1e9:.2f} nA, @1.25V {-r['i(vn2)'][0]*1e9:.2f} nA; quiet line out of n1@1.0V {r['i(vn3)'][0]*1e9:.2f} nA")
