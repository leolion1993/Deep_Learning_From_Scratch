# Q4: Indiveri neuron (exactly as in indiveri/) + 100 switch cells. Repeating pattern:
# 10 ms slots; every other slot lines 0-9 are active together (the pattern). In every
# slot, each of lines 10-99 is active with chance 0.1 (random background).
# Start: 6 cells ON (3 pattern lines 0,1,2 + 3 background lines 50,60,70).
# Report which cells are ON over time.
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "indiveri"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import cell as C, indiveri as I, spice, numpy as np
p = dict(C.CDEF)
T = float(os.environ.get("T", 0.2))
for a in sys.argv[1:]:
    k, v = a.split("="); p[k] = float(v)
SLOT, PB = 10e-3, 0.1
START_ON = [0, 1, 2, 50, 60, 70]
rng = np.random.default_rng(11)
nslot = int(round(T / SLOT))
act = np.zeros((100, nslot), bool)
act[:10, ::2] = True
act[10:, :] = rng.random((90, nslot)) < PB
body = ["", I.globals_(I.DEF), C.globals_(p), I.neuron("A", I.DEF, rng=np.random.default_rng(3)),
        C.spike_inv("reqbA", "spk"), C.feed("", "F", p)]
crng = np.random.default_rng(5)
ics = []
for i in range(100):
    pts = ["0 0"]
    for s in range(nslot):
        v = 1.8 if act[i, s] else 0
        pts += [f"{s*SLOT + 1e-6:.7g} {v}", f"{(s+1)*SLOT:.7g} {v}"]
    body.append(f"Vs{i} s{i} 0 PWL({' '.join(pts)})")
    body.append(C.cell(str(i), f"s{i}", "n1A", "F", "spk", p, crng))
    ics.append(C.ic(str(i), i in START_ON, p))
body.append(".ic " + " ".join(ics) + f" v(F)={p['von']}")
vecs = " ".join(f"v(m{i})" for i in range(100)) + " v(reqbA) v(F) i(Vdd) i(Vvon)"
t0 = time.time()
r = spice.run("cell_q4", "\n".join(body), f"tran 2u {T} 0 1u uic\nwrdata OUT {vecs}")
t = r["time"]
spk = I.spikes(t, r["v(reqba)"])
print(f"sim {time.time()-t0:.0f} s for {T*1e3:.0f} ms; values {p}")
for tt in np.linspace(T / 5, T * 0.999, 5):
    i = np.searchsorted(t, tt)
    on = [k for k in range(100) if r[f"v(m{k})"][i] < 1.45]
    pat_slots = (spk < tt)
    print(f"t={tt*1e3:5.0f} ms: ON cells {on}  (pattern lines ON: {sum(k < 10 for k in on)}/10, background ON: {sum(k >= 10 for k in on)}); "
          f"spikes so far {pat_slots.sum()}, F {r['v(f)'][i]:.3f} V")
# spikes in pattern vs background slots
slot_of = (spk / SLOT).astype(int)
pat = np.isin(slot_of, np.arange(0, nslot, 2)).sum()
print(f"spikes in pattern slots {pat}, in background-only slots {len(spk) - pat}")
