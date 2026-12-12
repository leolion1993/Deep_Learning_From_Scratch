# Q1: 5 cells ON + 5 OFF on one feed, senders quiet, no spikes, 10 s. Also the standing draw.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import cell as C, spice, numpy as np
p = dict(C.CDEF)
for a in sys.argv[1:]:
    k, v = a.split("="); p[k] = float(v)
rng = np.random.default_rng(5)
L = ["Vdd vdd 0 1.8", C.globals_(p), "Vn1 n1 0 1.0", "Vspk spk 0 0", C.feed("", "F", p)]
ics = []
for i in range(10):
    L.append(C.cell(str(i), "0", "n1", "F", "spk", p, rng)); ics.append(C.ic(str(i), i < 5, p))
L.append(".ic " + " ".join(ics) + f" v(F)={p['von']}")
T = float(os.environ.get("T", 10))
r = spice.run("cell_q1", "\n".join(L), f"tran 1m {T} 0 5m uic\nwrdata OUT " + " ".join(f"v(m{i})" for i in range(10)) + " v(F) i(Vvon)")
t = r["time"]
for tt in [0.01, 1, 5, 9.99]:
    i = np.searchsorted(t, tt)
    print(f"t={tt:5.2f}s  ON cells M: " + " ".join(f"{r[f'v(m{k})'][i]:.3f}" for k in range(5)) +
          "   OFF cells M: " + " ".join(f"{r[f'v(m{k})'][i]:.3f}" for k in range(5, 10)) + f"   F={r['v(f)'][i]:.3f}  feed current {r['i(vvon)'][i]*1e12:.1f} pA")
