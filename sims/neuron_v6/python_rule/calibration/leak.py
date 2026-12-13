# memory capacitor node leak with the latch removed (b1-b5 deleted), enables off, input quiet / active
from common import *
ws = [1.06, 1.2, 1.3, 1.45, 1.6, 1.8]
for temp in (27, 60):
  for s in (0.0, 1.8):
    out = []
    for w in ws:
        cell = "\n".join(l for l in S.synapse("0", "in", "n1", p).split("\n") if not l.startswith(("Xb", "Cm0")))
        body = [f".temp {temp}", "Vdd vdd 0 1.8", S.biases(p), "Vn1 n1 0 0.5", f"Vin in 0 {s}", "VUP UP 0 0", "VDNB DNB 0 1.8", cell, f"Vw w0 0 {w}"]
        r = spice.run("cal_leak", "\n".join(body), "op\nwrdata OUT i(Vw)")
        out.append(r["i(vw)"][0] / p["Cm"])
    print(f"T {temp} C, input {'active' if s else 'quiet '}:", " ".join(f"w {w}: {v*1e3:+.3f} mV/s" for w, v in zip(ws, out)))
