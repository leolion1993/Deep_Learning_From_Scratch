# Q1 as specified: memory caps on a shared current-limited feed, each through a
# feed gate whose control input is its own memory cap. Start: caps 1,2 full (1.8 V),
# caps 3,4 empty (0 V). Does full stay full and empty stay empty?
# Feed = pFET current source from Vdd (bias vfb) into feed line F.
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import spice, numpy as np
T = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
for kind in sys.argv[1].split(","):
    for vfb in [float(x) for x in sys.argv[2].split(",")]:
        L = ["Vdd vdd 0 1.8", f"Vfb vfb 0 {vfb}", "Xfeed F vfb vdd vdd pmos W=0.42 L=4"]
        ic = []
        for i in range(4):
            m = f"m{i}"
            if kind == "n":
                L.append(f"Xfg{i} F {m} {m} 0 nmos W=0.42 L=1")     # drain=feed, gate=source=cap
            else:
                L.append(f"Xfg{i} {m} {m} F vdd pmos W=0.42 L=1")   # source=feed, gate=drain=cap
            L.append(f"C{i} {m} 0 100f")
            ic.append(f"v({m})={1.8 if i < 2 else 0}")
        L.append(".ic " + " ".join(ic) + " v(F)=1.8")
        r = spice.run(f"cell_hold_{kind}_{vfb}", "\n".join(L), f"tran 1m {T} uic\nwrdata OUT v(m0) v(m1) v(m2) v(m3) v(F) i(Vdd)")
        t = r["time"]
        out = []
        for tt in [T*0.01, T*0.1, T*0.5, T*0.99]:
            i = np.searchsorted(t, tt)
            out.append(f"{tt:.2f}s: " + " ".join(f"{r[f'v(m{k})'][i]:.2f}" for k in range(4)) + f" F={r['v(f)'][i]:.2f}")
        print(f"{kind}FET feed gate, feed bias {vfb} V (caps 1,2 start full; 3,4 empty):", " | ".join(out))
