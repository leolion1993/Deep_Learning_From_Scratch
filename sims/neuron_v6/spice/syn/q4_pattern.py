# Q4 (and Q2 via stop-learning): Indiveri neuron + 100 published-style switches.
# 10 ms slots; even slots: lines 0-9 active (pattern); every slot: lines 10-99 active with chance 0.1.
# Start ON: 0, 1, 2, 50, 60, 70.
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "indiveri"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import syn as S, indiveri as I, spice, numpy as np
p = dict(S.SDEF)
T = float(os.environ.get("T", 0.3)); NAME = os.environ.get("NAME", "syn_q4")
for a in sys.argv[1:]:
    k, v = a.split("="); p[k] = float(v)
SLOT, PB = 10e-3, 0.1
START_ON = [0, 1, 2, 50, 60, 70]
rng = np.random.default_rng(11)
nslot = int(round(T / SLOT))
act = np.zeros((100, nslot), bool)
act[:10, ::2] = True
act[10:, :] = rng.random((90, nslot)) < PB
body = ["Vdd2 vdd 0 1.8", I.globals_(I.DEF).replace("Vdd vdd 0 1.8\n", ""), S.biases(p),
        I.neuron("A", I.DEF, rng=np.random.default_rng(3)), S.stop_learning("reqbA", "vmemA", p)]
srng = np.random.default_rng(5)
ics = []
for i in range(100):
    pts = ["0 0"]
    for s in range(nslot):
        v = 1.8 if act[i, s] else 0
        pts += [f"{s*SLOT + 1e-6:.7g} {v}", f"{(s+1)*SLOT:.7g} {v}"]
    body.append(f"Vs{i} s{i} 0 PWL({' '.join(pts)})")
    body.append(S.synapse(str(i), f"s{i}", "n1A", p, srng))
    ics.append(f"v(w{i})={p['von'] if i in START_ON else 1.8}")
body.append(".ic " + " ".join(ics))
vecs = " ".join(f"v(w{i})" for i in range(100)) + " v(reqbA) v(vca) v(vmemA) v(UP) v(DNB)"
body.append(".save " + vecs)  # keep only these in memory (300 ms of all nodes ran out of memory)
t0 = time.time()
r = spice.run(NAME, "\n".join(body), f"tran 2u {T} 0 1u uic\nwrdata OUT {vecs}")
t = r["time"]; spk = I.spikes(t, r["v(reqba)"])
print(f"sim {time.time()-t0:.0f} s for {T*1e3:.0f} ms; values {p}")
for tt in np.linspace(T / 6, T * 0.999, 6):
    i = np.searchsorted(t, tt)
    on = [k for k in range(100) if r[f"v(w{k})"][i] < p["vwth"]]
    m = (t > tt - T / 6) & (t <= tt)
    print(f"t={tt*1e3:5.0f} ms: ON {on} (pattern {sum(k < 10 for k in on)}/10, background {sum(k >= 10 for k in on)}); "
          f"spikes {((spk > tt - T/6) & (spk <= tt)).sum()} in last {T/6*1e3:.0f} ms; calcium {r['v(vca)'][i]:.3f} V "
          f"(range {r['v(vca)'][m].min():.3f}-{r['v(vca)'][m].max():.3f}); UP on {np.mean(r['v(up)'][m] > 0.9)*100:.0f}% DN on {np.mean(r['v(dnb)'][m] < 0.9)*100:.0f}% of time")
slot_of = (spk / SLOT).astype(int)
pat = np.isin(slot_of, np.arange(0, nslot, 2)).sum()
print(f"spikes in pattern slots {pat}, background-only slots {len(spk) - pat}")
