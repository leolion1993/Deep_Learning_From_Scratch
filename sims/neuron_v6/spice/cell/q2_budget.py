# Q2: 20 cells all start ON on one feed (transistor mismatch on), senders quiet.
# Sweep the feed's current limit (gate vfb). Count cells still ON after 3 s, and F.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import cell as C, spice, numpy as np
from multiprocessing import Pool
N = 20
def job(vfb):
    p = dict(C.CDEF); p["vfb"] = vfb
    rng = np.random.default_rng(7)
    L = ["Vdd vdd 0 1.8", C.globals_(p), "Vn1 n1 0 1.0", "Vspk spk 0 0", C.feed("", "F", p)]
    ics = []
    for i in range(N):
        L.append(C.cell(str(i), "0", "n1", "F", "spk", p, rng)); ics.append(C.ic(str(i), True, p))
    L.append(".ic " + " ".join(ics) + f" v(F)={p['von']}")
    r = spice.run(f"cell_q2_{vfb}", "\n".join(L), "tran 1m 3 0 5m uic\nwrdata OUT " + " ".join(f"v(m{i})" for i in range(N)) + " v(F) i(Vvon)")
    m = np.array([r[f"v(m{i})"][-1] for i in range(N)])
    return vfb, (m < 1.45).sum(), r["v(f)"][-1], r["i(vvon)"][-1], np.round(m[m < 1.45].mean(), 3) if (m < 1.45).any() else None
with Pool(4) as p:
    for vfb, n_on, F, I, mon in p.imap(job, [float(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1.45, 1.5, 1.55, 1.6, 1.62, 1.65, 1.7]):
        print(f"feed gate {vfb} V: {n_on}/{N} cells stay ON, feed line {F:.3f} V (ON level), feed current {I*1e12:.1f} pA", flush=True)
