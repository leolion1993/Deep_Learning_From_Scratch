# line current vs memory voltage for a longer line transistor (weaker line -> slower firing)
from common import *
import sys
L = float(sys.argv[1]); ws = np.round(np.arange(1.06, 1.81, 0.02), 3); out = []
for w in ws:
    body = ["Vdd vdd 0 1.8", f"Vw w 0 {w}", "Vs s 0 1.8", "Vn n1 0 1.2", f"X1 n1 w s vdd pmos W={p['Wl']} L={L}"]
    out.append(spice.run("cal_linewL", "\n".join(body), "op\nwrdata OUT i(Vn)")["i(vn)"][0])
np.save(f"/home/user/deep_learning_from_scratch/sims/neuron_v6/python_rule/spice_tables/linew_L{int(L)}.npy", np.array([ws, out]))
print(L, out[0])
