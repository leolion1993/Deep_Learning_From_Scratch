# cell5.py : 5-neuron cell (4 learners + 1 shared inhibitor), every spike modelled.
# Closest published design: hard winner-take-all with one shared inhibitor
# (Oster & Liu, NeurIPS 2005 "Spiking inputs to a winner-take-all network"; Oster, Douglas & Liu 2009):
# every spike of a learner triggers the inhibitor; the inhibitor knocks every OTHER learner's core down;
# the winner is not hit by its own spike (there: self-excitation; here: leo's gate, 1 transistor per neuron).
# Ties are broken by mismatch between parts (there: ~10% compensated mismatch).
#
# Differences from wta.py (the averaged model):
#   * each learner's spikes are followed one by one, using SPICE-measured timing:
#     RISE   core charges from 0 to 0.57 V (SPICE core table)
#     HOLD   core stays high, spike line not yet low       (SPICE: ~90 us at 10 lines)
#     SPIKE  spike line low (gate shut, calcium/adaptation charge, inhibitor fed), then core reset to 0
#     Hold+spike length and the spike share come from the SPICE runs at 3 / 10 / 30 lines (calibration/tran.py).
#   * switch ON current spread 10% per switch (the spread the SPICE neuron runs used, rspread 0.10).
# Settings kept from the latest runs: slow calcium, jumps x0.5, weaken 1x, slow leak (0.0143 V/s, log-normal),
# latch cut (variant b) unless LEAKV=a.
import sys, os, numpy as np
import switch_rule_spice as M

M.set_calcium(os.environ.get("CALC", "slow")); JUMP = float(os.environ.get("JUMP", 0.5))
NL, SLOT, DT = 4, 10e-3, 1e-6
I_LINE_ON = 0.887e-9
INH = float(os.environ.get("INH", 30)) * 1e-9     # inhibitor's pull on another learner's core, while it spikes
I_FEED = float(os.environ.get("FEED", 10)) * I_LINE_ON   # in units of the 4 um line's ON current   # each spiking learner -> inhibitor input
GATE = os.environ.get("GATE", "1") == "1"
# gate stays shut this long after the neuron's own spike (refractory node still high; SPICE: vr > 0.4 V ~90 us)
GATE_HOLD = float(os.environ.get("GATE_HOLD", 40)) * 1e-6
SPREAD = float(os.environ.get("SPREAD", 0.10))
LEAKV = os.environ.get("LEAKV", "b")
M.set_leak(float(os.environ.get("LEAKMED", 0.0143)), 0.5, 0.25 if LEAKV == "a" else 0.0)
SEED = int(os.environ.get("SEED", 7))
# learning levels (settings of the existing comparators): core-high level and calcium lower stop
M.VMTH = float(os.environ.get("VMTH", 0.25))
M.TH1 = float(os.environ.get("TH1", 0.005))
M.TH2 = float(os.environ.get("TH2", M.TH2))   # weakening stops above this calcium level
M.TH3 = float(os.environ.get("TH3", M.TH3))   # strengthening stops above this calcium level

# --- SPICE spike timing (calibration/tran_i.py, input current into the neuron, 2026-12-13):
#     hold = core above 0.57 V but spike line not yet low; spike = spike line low. At adaptation ~0 and ~0.25.
T_IIN = np.array([0.1, 0.2, 0.4, 0.9, 2.66, 8.87]) * 1e-9
T_HOLD0 = np.array([414, 374, 316, 246, 158, 78]) * 1e-6
T_SPIKE0 = np.array([524, 476, 414, 326, 226, 152]) * 1e-6
T_VP1 = np.array([0.20, 0.233, 0.257, 0.283, 0.247, 0.255])
T_HOLD1 = np.array([462, 488, 494, 458, 168, 78]) * 1e-6
T_SPIKE1 = np.array([624, 740, 892, 972, 250, 162]) * 1e-6
def lens(iin, vp):
    li = np.log(np.clip(iin, T_IIN[0], T_IIN[-1] * 3))
    x = lambda arr: np.interp(li, np.log(T_IIN), arr)
    f = np.clip(vp / x(T_VP1), 0, 1.2)
    return x(T_HOLD0) + f * (x(T_HOLD1) - x(T_HOLD0)), x(T_SPIKE0) + f * (x(T_SPIKE1) - x(T_SPIKE0))

# line transistor length (design setting): 4 um = SPICE PR 7 cell (0.887 nA ON); longer = weaker line, slower firing
LINE_L = int(os.environ.get("LINE_L", 4))
ISCALE = float(os.environ.get("ISCALE", 0.08))   # scales every line's current (stand-in for a weaker input setting)
if LINE_L != 4:
    _lw = np.load(os.path.join(M.TAB, f"linew_L{LINE_L}.npy")); M.LINE_W, M.LINE_I = _lw[0], _lw[1]

# --- homeostasis (Bartolozzi & Indiveri 2006: slow capacitor per neuron scales its input current) ---
# HOMEO=1 turns it on. Homeostasis capacitor charges slowly (constant small current) while the neuron is quiet
# and is drained while its spike line is low. Its voltage sets the input gain of the neuron (DPI gain bias,
# subthreshold: gain = exp((v - H_REF) / 40 mV)): a quiet neuron's inputs count more, a busy neuron's less.
HOMEO = os.environ.get("HOMEO", "0") == "1"
H_UP = float(os.environ.get("H_UP", 0.1))        # V/s charge while quiet
H_DN = float(os.environ.get("H_DN", 5.0))        # V/s drain while spike line low (target share = H_UP/H_DN)
H_REF, H_VE = 0.3, 0.040                          # start level (gain 1), slope
H_LO = float(os.environ.get("H_LO", 0.245))       # bottom: a busy neuron is turned down at most to x0.25
H_HI = float(os.environ.get("H_HI", 0.328))       # top: a quiet neuron is turned up at most to x2

# --- switch budget (leo 2026-12-13, = leo's input budget line; published: synaptic normalization, Diehl & Cook 2015) ---
# A neuron with BUDGET or more ON switches cannot turn any further switch on (current-limited budget line);
# switches already on are not touched. BUDGET=0 turns it off.
BUDGET = int(os.environ.get("BUDGET", 12))

def core(vp, iin, vm):
    """current into each core: SPICE table for the positive input, plus any net pull-down"""
    pos = np.maximum(iin, 0.0)
    return M.core_current(np.column_stack([vp, pos, vm])) + np.minimum(iin, 0.0)

# --- patterns (same as wta.py) ---
rng = np.random.default_rng(7)
_ = [rng.choice(100, 5, replace=False) for _ in range(NL)]
free = rng.permutation(100).tolist()
pats, taken = {}, set()
for name in "ABC":
    p = [l for l in free if l not in taken][:10]; pats[name] = sorted(p); taken |= set(p)
mode = sys.argv[1] if len(sys.argv) > 1 else "interleaved"
START = sys.argv[2] if len(sys.argv) > 2 else "compete"
TT = float(sys.argv[3]) if len(sys.argv) > 3 else 2.4
if START == "pattern":
    starters = [pats["A"][:3], pats["B"][:3], pats["C"][:3], []]
elif START.startswith("random"):   # leo 2026-12-13: N of 100 switches on per neuron, scattered at random (random12 = budget)
    srng = np.random.default_rng(100 + int(os.environ.get("SEED", 7)))
    starters = [sorted(srng.choice(100, int(START[6:]), replace=False).tolist()) for _ in range(NL)]
else:   # compete: neurons 1 and 2 both start on pattern A (different lines), 3 on B, 4 on C
    starters = [pats["A"][:3], pats["A"][3:6], pats["B"][:3], pats["C"][:3]]
used = set(sum(starters, [])) if not START.startswith("random") else set()
pats["D"] = sorted([l for l in free if l not in taken and l not in used][:10])
nslot = int(round(TT / SLOT))
if mode == "interleaved":
    order = [("ABCD"[(s // 2) % 4] if s % 2 == 0 else None) for s in range(nslot)]
else:
    per = nslot // 4
    order = [(("ABCD"[min(s // per, 3)]) if s % 2 == 0 else None) for s in range(nslot)]
act = rng.random((100, nslot)) < 0.1
for s, name in enumerate(order):
    for p in pats.values():
        act[p, s] = False
    if name:
        act[pats[name], s] = True

# --- per-switch ON-current spread (realistic mismatch) ---
mrng = np.random.default_rng(SEED)
gain = np.clip(1 + SPREAD * mrng.standard_normal((NL, 100)), 0.5, 1.5)
leak_w = np.stack([M.set_leak(float(os.environ.get("LEAKMED", 0.0143)), 0.5, M.LATCH_SCALE, seed=10 + k) for k in range(NL)])

# --- state: index NL = inhibitor ---
N = NL + 1
w = np.full((NL, 100), M.W_OFF)
for k in range(NL):
    w[k, starters[k]] = M.W_ON
vm, vp = np.zeros(N), np.zeros(N)
ca = np.zeros(NL)
vh = np.full(NL, H_REF)                  # homeostasis capacitor voltage per learner
vh_log = []
state = np.zeros(N, int)            # 0 RISE, 1 HOLD, 2 SPIKE
tleft = np.zeros(N)
immune_until = np.zeros(NL)
spk_count = np.zeros((N, nslot))
snaps = []
DEBUG = float(os.environ.get('DEBUG', 0)); EV = []
nsteps = int(round(TT / DT))
Q = M.CA_FIRING - M.CA_QUIET        # charge part of the SPICE adaptation/calcium curve (per firing time)
for step in range(nsteps):
    t = step * DT; s = min(int(t / SLOT), nslot - 1)
    a = act[:, s]
    iexc = (np.interp(w, M.LINE_W, M.LINE_I) * gain * ISCALE) @ a
    spiking = state == 2
    inh_on = spiking[NL]
    hit = np.zeros(NL, bool)
    if inh_on:
        hit = ~(spiking[:NL] | (t < immune_until)) if GATE else np.ones(NL, bool)
    iin = np.empty(N)
    if HOMEO:
        iexc = iexc * np.exp((vh - H_REF) / H_VE)
    iin[:NL] = iexc - INH * hit
    iin[NL] = spiking[:NL].sum() * I_FEED
    # HOLD: an inhibitor hit that wins against the input drops the neuron back to RISE (spike aborted)
    abort = (state == 1) & (iin < 0)
    state[abort] = 0
    # RISE
    r = state == 0
    if r.any():
        vm[r] = np.clip(vm[r] + DT * core(vp[r], iin[r], vm[r]) / M.CMEM, 0.0, 0.8)
        up = r & (vm >= M.SPIKE_AT)
        if up.any():
            h, sp = lens(np.maximum(iin[up], 1e-12), vp[up])
            state[up] = 1; tleft[up] = h
    # HOLD -> SPIKE -> reset
    tleft -= DT
    hs = (state == 1) & (tleft <= 0)
    if hs.any():
        h, sp = lens(np.maximum(iin[hs], 1e-12), vp[hs])
        state[hs] = 2; tleft[hs] = sp
        spk_count[hs, s] += 1
    if DEBUG and t < DEBUG:
        for k in np.flatnonzero(hs): EV.append((round(t*1e6), k, 'spike', round(iin[k]*1e9,2), round(vp[k],3)))
        for k in np.flatnonzero(abort): EV.append((round(t*1e6), k, 'abort'))
    se = (state == 2) & (tleft <= 0)
    immune_until[se[:NL]] = t + GATE_HOLD
    state[se] = 0; vm[se] = 0.0
    spiking = state == 2
    # adaptation: charges while the spike line is low (same SPICE curve, spread over the spike share 0.52)
    vp = np.maximum(vp + DT * (np.interp(vp, M.CA_LEVEL, M.CA_QUIET) + spiking * np.interp(vp, M.CA_LEVEL, Q) / 0.52), 0)
    if HOMEO:
        vh = np.clip(vh + DT * np.where(spiking[:NL], -H_DN, H_UP), H_LO, H_HI)
    # calcium (slow): charges while spike line low
    ca += DT * (spiking[:NL] * M.SLOW_FULL / M.SLOW_TAU / 0.52 - ca / M.SLOW_TAU)
    # learning on active lines: core high -> strengthen, core low -> weaken (calcium windows)
    high = (vm[:NL] > M.VMTH) | (state[:NL] > 0)
    upw = high & (M.TH1 < ca) & (ca < M.TH3)
    dnw = ~high & (M.TH1 < ca) & (ca < M.TH2)
    lat_a = np.interp(w, M.W_GRID, M.LATCH_ACT)
    rate = M.LATCH_SCALE * np.where(a, lat_a, np.interp(w, M.W_GRID, M.LATCH)) + leak_w
    if BUDGET:
        full = (w < M.W_TH).sum(1) >= BUDGET
        grow_ok = ~(full[:, None] & (w >= M.W_TH))
    else:
        grow_ok = True
    if upw.any():
        rate += JUMP * a * grow_ok * upw[:, None] * (np.interp(w, M.W_GRID, M.STRENGTH) - lat_a)
    if dnw.any():
        rate += JUMP * M.WEAKEN_RATIO * a * dnw[:, None] * (np.interp(w, M.W_GRID, M.WEAKEN) - lat_a)
    w = np.clip(w + DT * rate, M.W_ON, M.W_OFF)
    if (step + 1) % int(round(0.4 / DT)) == 0:
        snaps.append((t + DT, w < M.W_TH)); vh_log.append(vh.copy())

if DEBUG:
    for e in EV: print(e)
    print('ca', ca, 'vp', vp)
# --- report ---
print(f"mode {mode}, start {START}; gate {GATE} (+{GATE_HOLD*1e6:g} us after own spike); inhibitor pull {INH*1e9:g} nA, feed {I_FEED/I_LINE_ON:g} lines; "
      f"switch spread {SPREAD:.0%}; line L {LINE_L} um, input x{ISCALE:g}; latch {'x0.25' if LEAKV == 'a' else 'cut'}; jumps x{JUMP}; weaken x{M.WEAKEN_RATIO}; core-high level {M.VMTH} V; calcium start {M.TH1}; seed {SEED}")
for k in range(NL):
    print(f"neuron {k+1} starters {starters[k]}")
print("patterns:", pats)
allp = set(sum(pats.values(), []))
if HOMEO:
    print(f"switch budget {BUDGET}")
    print(f"homeostasis ON: charge {H_UP} V/s quiet, drain {H_DN} V/s while spiking, range {H_LO}-{H_HI} V (gain x{np.exp((H_LO-H_REF)/H_VE):.2f}-x{np.exp((H_HI-H_REF)/H_VE):.1f})")
for (tt, on), hv in zip(snaps, vh_log):
    print(f"t={tt*1e3:5.0f} ms  " + " | ".join(
        f"n{k+1}: " + " ".join(f"{n}{len(set(np.flatnonzero(on[k]).tolist()) & set(p))}" for n, p in pats.items())
        + f" bg{len(set(np.flatnonzero(on[k]).tolist()) - allp)}" for k in range(NL)) + ("  vh " + " ".join(f"{x:.2f}" for x in hv) if HOMEO else ""))
last = range(max(0, nslot - 60), nslot)
print("spikes per showing, last 600 ms (neuron 1-4, inhibitor):")
for n in "ABCD":
    sl = [x for x in last if order[x] == n]
    if sl:
        print(f"  {n}: " + "  ".join(f"{spk_count[k, sl].mean():5.1f}" for k in range(N)))
sl = [x for x in last if order[x] is None]
print("  gap: " + "  ".join(f"{spk_count[k, sl].mean():5.1f}" for k in range(N)))
