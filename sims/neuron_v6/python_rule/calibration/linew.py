from common import *
ws = np.round(np.arange(1.06, 1.81, 0.02), 3); out = []
for w in ws:
    body = ["Vdd vdd 0 1.8", f"Vw w 0 {w}", "Vs s 0 1.8", "Vn n1 0 1.2", f"X1 n1 w s vdd pmos W={p['Wl']} L={p['Ll']}"]
    out.append(spice.run("cal_linew", "\n".join(body), "op\nwrdata OUT i(Vn)")["i(vn)"][0])
np.save("/home/user/cal/linew.npy", np.array([ws, out]))
print(" ".join(f"{w:.2f}:{o*1e9:.3f}" for w, o in zip(ws, out)))
