# wta.py : 5 neurons (leo 2026-12-13): 4 learning neurons + 1 inhibitor.
# Learners = the same SPICE-valued neuron + 100 switch lines as switch_rule_spice.py, with the fix-1
# settings (slow calcium, strengthen/weaken jumps x0.5). Each starts with 5 random switches ON.
# Inhibitor = the same neuron body, no switches: each FIRING learner feeds it like one ON line (0.887 nA).
# While the inhibitor fires it pushes down every learner's core: it removes INH from each learner's
# input current (INH = 3 ON lines' worth = 2.66 nA; a learner keeps firing only if its active ON lines
# give more than that). This is the only addition, and it is leo's.
# Run: python3 wta.py interleaved   |   python3 wta.py sequential
import sys, numpy as np
import switch_rule_spice as M
from scipy.interpolate import RegularGridInterpolator

import os as _os
M.set_calcium(_os.environ.get("CALC", "slow")); JUMP = 0.5
NL, SLOT, DT = 4, 10e-3, 2e-6
I_LINE_ON = 0.887e-9
INH = float(sys.argv[3]) * I_LINE_ON if len(sys.argv) > 3 else 3 * I_LINE_ON

# firing check: smallest input current that keeps the core firing, per adaptation level (from the SPICE core table)
VP_FINE = np.linspace(0, 0.32, 65)
I_FINE = np.concatenate([[0], np.geomspace(1e-11, 9e-8, 400)])
IMIN = np.array([next((i for i in I_FINE if M.fires(v, i)), 1.0) for v in VP_FINE])
def fires(vp, iin):
    return iin > np.interp(vp, VP_FINE, IMIN)

def core(vp, iin, vm):
    return M.core_current(np.column_stack([vp, iin, vm]))

# ---------- patterns ----------
rng = np.random.default_rng(7)
starters = [sorted(rng.choice(100, 5, replace=False).tolist()) for _ in range(NL)]
used = set(sum(starters, []))
free = [l for l in rng.permutation(100).tolist()]
pats, taken = {}, set()
# A, B, C: 10 random lines each; D: 10 lines that are no neuron's starter
for name in "ABC":
    p = [l for l in free if l not in taken][:10]; pats[name] = sorted(p); taken |= set(p)
pats["D"] = sorted([l for l in free if l not in taken and l not in used][:10]); taken |= set(pats["D"])

mode = sys.argv[1] if len(sys.argv) > 1 else "interleaved"
START = sys.argv[4] if len(sys.argv) > 4 else "random"
if START == "pattern":   # neurons 1-3: 3 lines of A / B / C; neuron 4 starts with none; D has no starters
    starters = [pats["A"][:3], pats["B"][:3], pats["C"][:3], []]
if START == "compete":   # neurons 1 and 2 both start on pattern A (different lines), 3 on B, 4 on C
    starters = [pats["A"][:3], pats["A"][3:6], pats["B"][:3], pats["C"][:3]]
GATE = _os.environ.get("GATE", "0") == "1"
order = []
if mode == "interleaved":       # A, gap, B, gap, C, gap, D, gap ... for 2.4 s
    order = [("ABCD"[(s // 2) % 4] if s % 2 == 0 else None) for s in range(240)]
else:                           # A every other slot for 600 ms, then B, then C, then D
    order = [(("ABCD"[s // 60]) if s % 2 == 0 else None) for s in range(240)]
nslot = len(order)
act = rng.random((100, nslot)) < 0.1                      # 10% background noise
for s, name in enumerate(order):
    for p in pats.values():
        act[p, s] = False
    if name:
        act[pats[name], s] = True

# ---------- leak variant (env LEAKV = none | a | b) ----------
import os
LEAKV = os.environ.get("LEAKV", "none")
if LEAKV != "none":
    M.set_leak(float(os.environ.get("LEAKMED", 0.5)), 0.5, 0.25 if LEAKV == "a" else 0.0)
LEAK_W = np.stack([M.set_leak(float(os.environ.get("LEAKMED", 0.5)), 0.5, M.LATCH_SCALE, seed=10 + k) for k in range(NL)]) if LEAKV != "none" else 0.0

# ---------- state ----------
w = np.full((NL, 100), M.W_OFF)
for k in range(NL):
    w[k, starters[k]] = M.W_ON
vm, vp, ca, firing = np.zeros(NL + 1), np.zeros(NL + 1), np.zeros(NL), np.zeros(NL + 1, bool)
fire_in_slot = np.zeros((NL + 1, nslot))
snaps = []
nsteps = int(round(nslot * SLOT / DT))
T_LIMIT = float(sys.argv[2]) if len(sys.argv) > 2 else None
if T_LIMIT: nsteps = int(T_LIMIT / DT)
for step in range(nsteps):
    t = step * DT; s = min(int(t / SLOT), nslot - 1)
    a = act[:, s]
    iexc = np.interp(w, M.LINE_W, M.LINE_I) @ a
    iin = np.empty(NL + 1)
    # GATE (leo 2026-12-13, 1 transistor per neuron): inhibition does not reach a neuron while it is firing
    gate_open = ~firing[:NL] if GATE else np.ones(NL, bool)
    iin[:NL] = np.maximum(iexc - (INH if firing[NL] else 0.0) * gate_open, 0.0)
    iin[NL] = firing[:NL].sum() * I_LINE_ON
    stop = firing & ~fires(vp, iin)
    firing[stop] = False; vm[stop] = 0.0
    q = ~firing
    if q.any():
        vm[q] = np.maximum(vm[q] + DT * core(vp[q], iin[q], vm[q]) / M.CMEM, 0.0)
        firing[q & (vm >= M.SPIKE_AT)] = True
    fire_in_slot[:, s] += firing * DT
    vp += DT * np.where(firing, np.interp(vp, M.CA_LEVEL, M.CA_FIRING), np.interp(vp, M.CA_LEVEL, M.CA_QUIET))
    vp = np.maximum(vp, 0)
    # learners: calcium + learning (same rule as before)
    f = firing[:NL]
    high = np.where(f, np.interp(iin[:NL], M.HIGH_IIN, M.HIGH_FRAC), (vm[:NL] > M.VMTH).astype(float))
    charge = np.where(f, np.interp(iin[:NL], M.LOW_IIN, M.LOW_FRAC) / 0.52 * M.SLOW_FULL / M.SLOW_TAU, 0.0)
    ca += DT * (charge - ca / M.SLOW_TAU)
    up = high * ((M.TH1 < ca) & (ca < M.TH3))
    dn = (1 - high) * ((M.TH1 < ca) & (ca < M.TH2))
    lat_a = np.interp(w, M.W_GRID, M.LATCH_ACT)
    rate = M.LATCH_SCALE * np.where(a, lat_a, np.interp(w, M.W_GRID, M.LATCH)) + LEAK_W
    if up.any():
        rate += JUMP * a * up[:, None] * (np.interp(w, M.W_GRID, M.STRENGTH) - lat_a)
    if dn.any():
        rate += JUMP * M.WEAKEN_RATIO * a * dn[:, None] * (np.interp(w, M.W_GRID, M.WEAKEN) - lat_a)
    w = np.clip(w + DT * rate, M.W_ON, M.W_OFF)
    if (step + 1) % int(round(0.4 / DT)) == 0:
        snaps.append((t + DT, w < M.W_TH))

# ---------- report ----------
print(f"mode {mode}; inhibition {INH*1e9:.2f} nA ({INH/I_LINE_ON:g} ON lines); jumps x{JUMP}; calcium {M.CALCIUM}; weaken ratio {M.WEAKEN_RATIO}")
for k in range(NL):
    print(f"neuron {k+1} starters {starters[k]}  (in A {len(set(starters[k]) & set(pats['A']))}, B {len(set(starters[k]) & set(pats['B']))}, "
          f"C {len(set(starters[k]) & set(pats['C']))}, D {len(set(starters[k]) & set(pats['D']))})")
print("patterns:", pats)
allp = set(sum(pats.values(), []))
for tt, on in snaps:
    row = []
    for k in range(NL):
        o = set(np.flatnonzero(on[k]).tolist())
        row.append(f"n{k+1}: " + " ".join(f"{n}{len(o & set(p))}" for n, p in pats.items()) + f" bg{len(o - allp)}")
    print(f"t={tt*1e3:5.0f} ms  " + " | ".join(row))
# who fires during each pattern, last 600 ms
last = range(nslot - 60, nslot)
print("firing share during each pattern's slots, last 600 ms (neuron 1-4, inhibitor):")
for n in "ABCD":
    sl = [s for s in last if order[s] == n]
    if sl:
        print(f"  {n}: " + "  ".join(f"{fire_in_slot[k, sl].sum() / (len(sl) * SLOT) * 100:3.0f}%" for k in range(NL + 1)))
sl = [s for s in last if order[s] is None]
print(f"  gaps: " + "  ".join(f"{fire_in_slot[k, sl].sum() / (len(sl) * SLOT) * 100:3.0f}%" for k in range(NL + 1)))
