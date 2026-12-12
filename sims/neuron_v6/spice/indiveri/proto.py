# quick check: published form (ideal Iin current source) - does it spike + adapt?
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import indiveri as I, spice
import numpy as np
p = dict(I.DEF)
for k, v in [a.split("=") for a in sys.argv[2:]]:
    p[k] = float(v)
iin = float(sys.argv[1])
T = 0.2
body = I.globals_(p) + "\n" + I.neuron("A", p) + f"\nIin vdd n1A PWL(0 0 1u 0 1.01u {iin} 100m {iin} 100.01m 0)\n"
ctrl = "tran 1u 200m 0 0.5u\nwrdata OUT v(vmemA) v(reqbA) v(vpA) v(vrA) v(n1A) i(Vdd)"
r = spice.run("indiveri_proto", body, ctrl)
t = r["time"]; s = I.spikes(t, r["v(reqba)"])
isi = np.diff(s)*1e3
print("min reqb", r["v(reqba)"].min()); print("spikes", len(s), "ISIs ms first", np.round(isi[:6], 2), "last", np.round(isi[-3:], 2), "after 100ms:", (s>0.1).sum())
for tt in [5e-3, 50e-3, 99e-3, 110e-3, 150e-3, 199e-3]:
    i = np.searchsorted(t, tt); print(f"t={tt*1e3:.0f}ms vmem={r['v(vmema)'][i]:.3f} vp={r['v(vpa)'][i]:.3f} vr={r['v(vra)'][i]:.3f}")
idd = -r["i(vdd)"]; print("mean supply current nA, firing:", idd[(t>0.05)&(t<0.1)].mean()*1e9, " idle:", idd[t>0.15].mean()*1e9)
