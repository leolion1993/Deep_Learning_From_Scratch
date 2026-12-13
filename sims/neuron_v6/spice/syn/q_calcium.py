# Calcium check: neuron + stop-learning + N ON switches whose inputs are all active for 150 ms,
# then quiet for 150 ms. Learning disabled (th1 = 5 V). Reports firing rate and calcium level.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "indiveri"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import syn as S, indiveri as I, spice, numpy as np
p = dict(S.SDEF); p["order"] = 1; N = 10
for a in sys.argv[1:]:
    k, v = a.split("=")
    if k == "N": N = int(v)
    else: p[k] = float(v)
p["th1"] = 5.0
NAME = "syn_ca_" + "_".join(a.replace("=", "") for a in sys.argv[1:])
body = ["Vdd2 vdd 0 1.8", I.globals_(I.DEF).replace("Vdd vdd 0 1.8\n", ""), S.biases(p),
        I.neuron("A", I.DEF, rng=np.random.default_rng(3)), S.stop_learning("reqbA", "vmemA", p),
        "Vs s 0 PWL(0 0 1u 1.8 150m 1.8 150.001m 0)"]
srng = np.random.default_rng(5)
body += [S.synapse(str(i), "s", "n1A", p, srng) for i in range(N)]
body.append(".ic " + " ".join(f"v(w{i})={p['von']}" for i in range(N)))
body.append(".save v(reqbA) v(vca)")
r = spice.run(NAME, "\n".join(body), "tran 2u 0.3 0 2u uic\nwrdata OUT v(reqbA) v(vca)")
t, ca = r["time"], r["v(vca)"]; spk = I.spikes(t, r["v(reqba)"])
def at(x): return ca[np.searchsorted(t, x)]
rate = ((spk > 0.05) & (spk < 0.15)).sum() / 0.1
peak = at(0.1499)
# time to fall to 1/e of the way toward its rest after input stops
rest = at(0.299); tgt = rest + (peak - rest) / np.e
idx = np.where((t > 0.15) & (ca < tgt))[0]
fade = (t[idx[0]] - 0.15) * 1e3 if len(idx) else float("nan")
rise = np.where(ca > 0.632 * peak)[0]
print(f"{' '.join(sys.argv[1:])}: rate {rate:.0f}/s, calcium at 10/25/50/100/150 ms "
      + "/".join(f"{at(x):.3f}" for x in (0.01, 0.025, 0.05, 0.1, 0.1499))
      + f" V, rise to 63% {t[rise[0]]*1e3:.0f} ms, after stop 20/60/150 ms {at(0.17):.3f}/{at(0.21):.3f}/{rest:.3f} V, fade (1/e) {fade:.0f} ms")
