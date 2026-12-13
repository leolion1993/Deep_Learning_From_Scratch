# patterns.py : the SPICE-valued Python model (switch_rule_spice.py) on different input patterns.
# Same neuron, same switches, same values. Only the input activity changes.
# Run one case:  python3 patterns.py B      (no letter = all cases, one after another)
import sys, os, numpy as np
import switch_rule_spice as M
from switch_rule_spice import run
if len(sys.argv) > 2: M.set_calcium(sys.argv[2])
if len(sys.argv) > 3: M.JUMP = float(sys.argv[3])
LEAKV = os.environ.get("LEAKV", "none")   # a = weakened latch x0.25, b = no latch; leak median 0.5 V/s, log-normal sigma 0.5
if LEAKV != "none": M.set_leak(float(os.environ.get("LEAKMED", 0.5)), 0.5, 0.25 if LEAKV == "a" else 0.0)

SLOT = 10e-3
N = int(os.environ.get("NSLOT", 60))   # run length in 10 ms slots

def make(pattern, nslot, every=2, noise=0.1, show=1.0, seed=11, phases=None):
    """which lines are active in each 10 ms slot.
    pattern: lines of the pattern; it is shown every `every`-th slot.
    noise: chance per slot that each other line is active.  show: share of pattern lines active per showing.
    phases: list of (pattern, number of slots) to change the pattern mid-run."""
    rng = np.random.default_rng(seed)
    act = rng.random((100, nslot)) < noise
    phases = phases or [(pattern, nslot)]
    s0 = 0
    for pat, n in phases:
        pat = np.array(pat)
        act[pat, s0:s0 + n] = False
        for s in range(s0, s0 + n, every):
            act[pat, s] = rng.random(len(pat)) < show
        s0 += n
    return act

P0 = list(range(10))                                         # lines 0-9
SCAT = sorted(np.random.default_rng(1).choice(100, 10, replace=False).tolist())
BG_ON = [50, 60, 70]
CASES = {
    "A": ("baseline (SPICE test): lines 0-9, every 2nd slot, noise 10%", P0, make(P0, N), P0[:3] + BG_ON),
    "B": (f"scattered pattern {SCAT}", SCAT, make(SCAT, N), SCAT[:3] + [l for l in BG_ON if l not in SCAT]),
    "C": ("small pattern: 5 lines", P0[:5], make(P0[:5], N), P0[:2] + BG_ON),
    "D": ("big pattern: 20 lines", list(range(20)), make(list(range(20)), N), P0[:3] + BG_ON),
    "E": ("rare pattern: every 4th slot", P0, make(P0, N, every=4), P0[:3] + BG_ON),
    "F": ("noisy background: 30%", P0, make(P0, N, noise=0.3), P0[:3] + BG_ON),
    "G": ("very noisy background: 50%", P0, make(P0, N, noise=0.5), P0[:3] + BG_ON),
    "H": ("incomplete pattern: each showing only ~6 of 10 lines", P0, make(P0, N, show=0.6), P0[:3] + BG_ON),
    "I": ("no pattern switch ON at start (only 3 background ON)", P0, make(P0, N), BG_ON),
}

def summary(name, desc, pat, act, start_on, extra=None):
    log, up_t, dn_t = run(act, start_on)
    pat = set(pat)
    first_full = next((tt for tt, on, *_ in log if pat <= set(on.tolist())), None)
    print(f"{name}: {desc}")
    for tt, on, ft, c in log[1::2]:
        on = set(on.tolist())
        print(f"   t={tt*1e3:4.0f} ms  pattern ON {len(on & pat):2d}/{len(pat)}  background ON {len(on - pat):2d}/{100-len(pat)}"
              + (f"  [{extra[0]} {len(on & set(extra[1]))}/{len(extra[1])}]" if extra else "") + f"  firing {ft/50e-3*100:3.0f}%")
    print(f"   all pattern ON first seen at: {first_full*1e3:.0f} ms" if first_full else "   pattern never fully ON")
    sys.stdout.flush()

which = (sys.argv[1] if len(sys.argv) > 1 else None) if __name__ == "__main__" else "none"
for k, (desc, pat, act, st) in CASES.items():
    if which in (None, k):
        summary(k, desc, pat, act, st)
# J / K: switch pattern mid-run. A = lines 0-9 for the first half (N/2 slots), then B = lines 40-49 for N slots.
PB = list(range(40, 50))
if which in (None, "J"):
    act = make(None, N // 2 * 3, phases=[(P0, N // 2), (PB, N)])
    summary("J", "A (0-9) for 300 ms, then B (40-49) for 600 ms; B has 3 switches ON at start", PB, act,
            P0[:3] + PB[:3] + [60, 70], extra=("A", P0))
if which in (None, "K"):
    act = make(None, N // 2 * 3, phases=[(P0, N // 2), (PB, N)])
    summary("K", "same, but B has NO switch ON at start", PB, act, P0[:3] + [60, 70], extra=("A", P0))
