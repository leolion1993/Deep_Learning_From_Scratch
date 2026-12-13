# line transistor current into n1 for ON (memory 1.06 V) and OFF (1.8 V), sender active 1.8 V / quiet 0 V
from common import *
for w in (1.06, 1.8):
    for s in (1.8, 0.0):
        row = []
        for n1 in (0.3, 0.5, 0.7, 0.9, 1.1):
            body = ["Vdd vdd 0 1.8", f"Vw w 0 {w}", f"Vs s 0 {s}", f"Vn n1 0 {n1}",
                    f"X1 n1 w s vdd pmos W={p['Wl']} L={p['Ll']}"]
            r = spice.run("cal_line", "\n".join(body), "op\nwrdata OUT i(Vn)")
            row.append(f"n1 {n1}: {-r['i(vn)'][0]*1e12:8.3f} pA")
        print(f"memory {w} V, sender {s} V:", " | ".join(row))
