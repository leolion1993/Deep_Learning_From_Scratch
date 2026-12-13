# switch_rule_spice.py : the same Python test as switch_rule.py, but every number is taken from the
# SPICE circuit on the PR 7 branch (sims/neuron_v6/spice/syn/ + indiveri/), not from the 2007 paper.
# leo 2026-12-13: "set it up like the spice values you have them".
#
# Same parts as before, nothing added:
#   neuron core (Indiveri), its adaptation, 100 lines with a line transistor + switch,
#   strengthen / weaken while a line is active, calcium stop-learning with the run-2 levels.
#
# Where each number comes from (scripts in calibration/, tables in spice_tables/):
#   switch_rates.npz : how fast the memory capacitor voltage moves (V per second) at every voltage
#                      from 1.06 (ON) to 1.80 (OFF): latch only, strengthen on, weaken on.
#                      Measured in SPICE on the real switch cell (calibration/sw.py).
#   linew.npy        : current one ACTIVE line gives the neuron at each memory voltage (calibration/linew.py).
#                      ON 0.887 nA, OFF ~0. A half-flipped switch gives part of it.
#   ftab.npz         : current flowing into the neuron core (Cmem 500 fF) for every core voltage,
#                      input current and adaptation level (calibration/ftab.py). Spike starts at 0.57 V.
#   calcium, while firing and while quiet: read off SPICE runs of the full neuron (calibration/tran.py).
#                      Calcium and adaptation are the same circuit with the same biases; in SPICE they
#                      stayed within 1 mV of each other, so one number is used for both here.
#   core-high fraction while firing: SPICE core is above 0.5 V for 0.77 / 0.82 / 0.84 of the time
#                      at 3 / 10 / 30 active ON lines (calibration/tran.py).
#   stop-learning levels: SPICE run 2 (th1 0.05, th3 0.27 up-stop, th2 0.45 down-stop, core level 0.5).
# Simplification (no new part): the neuron fires every 0.2-0.7 ms but a switch needs ~14 ms to flip,
# so inside a firing stretch the rule uses the measured share of time the core is high
# instead of following every single spike.
import numpy as np, os
from scipy.interpolate import RegularGridInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, "spice_tables")

# ---------- SPICE tables ----------
s = np.load(os.path.join(TAB, "switch_rates.npz"))
W_GRID = s["w"]
LATCH, LATCH_ACT, STRENGTH, WEAKEN = s["latch"], s["latch_active"], s["strengthen"], s["weaken"]
lw = np.load(os.path.join(TAB, "linew.npy"))
LINE_W, LINE_I = lw[0], lw[1]
f = np.load(os.path.join(TAB, "ftab.npz"))
VM, IIN, VP, F = f["VM"], f["IIN"], f["VP"], f["F"]
core_current = RegularGridInterpolator((VP, IIN, VM), F, bounds_error=False, fill_value=None)
CMEM, SPIKE_AT = 500e-15, 0.57
CA_LEVEL = np.array([0, .02, .04, .06, .08, .10, .12, .14, .16, .18, .20, .22, .24, .26, .28, .29, .296, .40])
CA_FIRING = np.array([18.2, 18.2, 17.0, 16.5, 16.4, 16.2, 15.7, 15.5, 14.9, 13.9, 12.3, 10.2, 7.5, 4.6, 1.9, 0.6, 0, -3.8])
CA_QUIET = np.array([-0.29, -1.92, -2.9, -3.31, -3.48, -3.57, -3.63, -3.67, -3.71, -3.74, -3.76, -3.79, -3.82, -3.83, -3.79, -3.79, -3.79, -3.8])
HIGH_IIN, HIGH_FRAC = np.array([2.66e-9, 8.87e-9, 26.6e-9]), np.array([0.77, 0.82, 0.84])
TH1, TH3, TH2, VMTH = 0.05, 0.27, 0.45, 0.50

# ---------- calcium setting (leo 2026-12-13: "slow" = fills slowly, tracks firing instead of saturating) ----------
# "spice": calcium exactly as measured (same curves as the adaptation, full in ~15-25 ms of firing).
# "slow" : same calcium parts, weaker charge and a leak proportional to level (stays in the circuit's linear range):
#          charges while the spike line is low, like the SPICE circuit. Share of time the spike line is low,
#          measured in SPICE: 0.43 / 0.52 / 0.63 at 3 / 10 / 30 active ON lines (calibration/tran.py).
#          Fade 60 ms (Brader 2007 / Mitra 2009 value). Level 0.20 V for nonstop firing at 10 lines.
#          Stop levels inside its range: learning starts 0.02, strengthening stops 0.12, weakening stops 0.45 (unchanged).
CALCIUM = "spice"
# fix 1 (leo 2026-12-13): JUMP scales the strengthen and weaken speeds; latch drift unchanged. 1 = SPICE.
JUMP = 1.0
# leaky switches (leo 2026-12-13). LATCH_SCALE: 1 = SPICE latch, <1 weakened, 0 = no latch (analog weight).
# LEAK: per-switch steady drift of the memory voltage toward OFF (V/s), log-normal spread across switches.
LATCH_SCALE = 1.0
# lopsided balance (leo 2026-12-13): weakening speed = WEAKEN_RATIO x strengthening speed scale
WEAKEN_RATIO = float(os.environ.get("WEAKEN_RATIO", 1.0))
LEAK = np.zeros(100)
def set_leak(median, sigma_ln, latch_scale, seed=3, n=100):
    global LEAK, LATCH_SCALE
    LATCH_SCALE = latch_scale
    LEAK = median * np.exp(sigma_ln * np.random.default_rng(seed).standard_normal(n)) if median > 0 else np.zeros(n)
    return LEAK
LOW_IIN, LOW_FRAC = np.array([2.66e-9, 8.87e-9, 26.6e-9]), np.array([0.43, 0.52, 0.63])
SLOW_TAU, SLOW_FULL = 60e-3, 0.20
SLOW_TH = (0.02, 0.12, 0.45)

def set_calcium(mode):
    global CALCIUM, TH1, TH3, TH2
    CALCIUM = mode
    TH1, TH3, TH2 = {"spice": (0.05, 0.27, 0.45), "slow": SLOW_TH, "none": (-1.0, 1e9, 1e9)}[mode]
    # "none" (leo 2026-12-13): no calcium / stop-learning; learning always enabled (windows never close)
W_ON, W_OFF, W_TH = 1.06, 1.80, 1.45

def fires(ca, iin):
    """the core keeps firing if its current stays positive all the way up to the spike point"""
    vm = VM[VM <= SPIKE_AT]
    return core_current(np.column_stack([np.full(len(vm), ca), np.full(len(vm), iin), vm])).min() > 0

# ---------- one run: act = which lines are active in each 10 ms slot (100 x slots) ----------
SLOT, DT = 10e-3, 2e-6

def run(act, start_on, report_every=50e-3):
    nslot = act.shape[1]; T = nslot * SLOT
    w = np.array([W_ON if i in start_on else W_OFF for i in range(100)])   # memory capacitor voltages
    vmem, ca, vp, firing = 0.0, 0.0, 0.0, False   # vp = adaptation level (unchanged circuit)
    fire_time, log, up_t, dn_t = 0.0, [], 0.0, 0.0
    nsteps = int(round(T / DT))
    for step in range(nsteps):
        t = step * DT
        a = act[:, min(int(t / SLOT), nslot - 1)]
        iin = np.dot(a, np.interp(w, LINE_W, LINE_I))
        if firing and not fires(vp, iin):
            firing, vmem = False, 0.0
        if not firing:
            vmem += DT * core_current((vp, iin, vmem)) / CMEM
            vmem = max(vmem, 0.0)
            if vmem >= SPIKE_AT:
                firing = True
        if firing:
            high = np.interp(iin, HIGH_IIN, HIGH_FRAC)   # share of time core is above 0.5 V
            fire_time += DT
            vp += DT * np.interp(vp, CA_LEVEL, CA_FIRING)
            charge = np.interp(iin, LOW_IIN, LOW_FRAC) / 0.52 * SLOW_FULL / SLOW_TAU
        else:
            high = 1.0 if vmem > VMTH else 0.0
            vp += DT * np.interp(vp, CA_LEVEL, CA_QUIET)
            charge = 0.0
        vp = max(vp, 0.0)
        if CALCIUM == "spice":
            ca = vp                                   # same circuit, same biases: identical in SPICE
        else:
            ca += DT * (charge - ca / SLOW_TAU)
        up = high * (TH1 < ca < TH3)          # strengthen enable on (share of this step)
        dn = (1 - high) * (TH1 < ca < TH2)    # weaken enable on
        up_t += DT * up; dn_t += DT * dn
        rate = LATCH_SCALE * np.where(a, np.interp(w, W_GRID, LATCH_ACT), np.interp(w, W_GRID, LATCH)) + LEAK
        if up:
            rate = rate + JUMP * a * up * (np.interp(w, W_GRID, STRENGTH) - np.interp(w, W_GRID, LATCH_ACT))
        if dn:
            rate = rate + JUMP * WEAKEN_RATIO * a * dn * (np.interp(w, W_GRID, WEAKEN) - np.interp(w, W_GRID, LATCH_ACT))
        w = np.clip(w + DT * rate, W_ON, W_OFF)
        if (step + 1) % int(round(report_every / DT)) == 0:
            log.append((t + DT, np.flatnonzero(w < W_TH), fire_time, ca))
            fire_time = 0.0


    return log, up_t, dn_t

def report(log):
    for tt, on, ft, c in log:
        print(f"t={tt*1e3:4.0f} ms: pattern ON {(on < 10).sum()}/10, background ON {(on >= 10).sum()}/90, "
              f"firing {ft/50e-3*100:3.0f}% of last 50 ms, calcium {c:.3f} V")

if __name__ == "__main__":
    # same test as SPICE q4_pattern.py
    START_ON = [0, 1, 2, 50, 60, 70]
    rng = np.random.default_rng(11)
    act = np.zeros((100, 30), bool)
    act[:10, ::2] = True
    act[10:, :] = rng.random((90, 30)) < 0.1
    print("SPICE-valued Python model, same test as SPICE q4 run 2")
    log, up_t, dn_t = run(act, START_ON)
    report(log)
    print(f"strengthen enabled {up_t*1e3:.0f} ms, weaken enabled {dn_t*1e3:.0f} ms of 300 ms")
    print("final ON lines:", log[-1][1].tolist())
