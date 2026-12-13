# switch_rule.py : idealized (no circuit) model of the SPICE neuron in PR 7 (sims/neuron_v6/spice/syn/).
# Purpose: does the learning rule work IN PRINCIPLE, without wiring or transistor problems?
#
# Parts (only what the circuit has):
#   1. Neuron  = Indiveri/Chicca adaptive integrate-and-fire: leaky core, threshold, reset,
#                short refractory pause, adaptation (each spike adds a slowly fading "tiredness").
#   2. 100 input lines, each through one switch = Fusi/Indiveri bistable synapse:
#                memory value X between 0 and 1. X > 0.5 means ON (passes the input fully),
#                X < 0.5 means OFF (passes 1000x less). X drifts to 1 or 0, whichever is nearer.
#   3. Learning while an input line is active (no clock, continuous):
#                core high (above 0.8 of threshold) -> strengthen jump (X goes up)
#                core low                          -> weaken jump    (X goes down)
#   4. Stop-learning (Mitra/Indiveri 2009): "calcium" = leaky meter, +1 per output spike.
#                Strengthening only allowed while calcium is inside its up-window,
#                weakening only inside its down-window.
#
# Parameter sources (Brader, Senn & Fusi 2007, Table 1, quoted from memory, not re-checked):
#   drift 3.5 /s both ways, switch threshold 0.5, learning core-level 0.8 of fire threshold,
#   calcium fade 60 ms, +1 per spike, up-window 3..13, down-window 3..4.
#   Neuron fade 20 ms, refractory 2 ms (typical Brader / Indiveri values).
# Choices of mine (SPICE values cannot be converted 1:1, so these are flagged):
#   JUMP_RATE  : how fast X moves while a line is active and the rule says so.
#                Brader: 0.1 per input spike; at 50 spikes/s that is 5 /s. The SPICE switch flips
#                in a few 10 ms slots, which is about 30 /s, so the main run uses 30 /s.
#   DRIVE      : one active ON line alone pushes the core to 1.5x threshold (fires alone).
#   ADAPT      : each spike adds 0.05 (in threshold units) of tiredness, fading over 100 ms
#                (SPICE adaptation recovered in ~200 ms).
import numpy as np, sys

# ---------- test setup: same as SPICE q4_pattern.py ----------
T, DT, SLOT, PB = 0.300, 1e-4, 10e-3, 0.1       # 300 ms, 0.1 ms steps, 10 ms slots
START_ON = [0, 1, 2, 50, 60, 70]                 # 3 pattern + 3 background switches start ON
rng = np.random.default_rng(11)                  # same seed and same draws as the SPICE file
nslot = int(round(T / SLOT))
act = np.zeros((100, nslot), bool)
act[:10, ::2] = True                             # pattern: lines 0-9 active in every even slot
act[10:, :] = rng.random((90, nslot)) < PB       # background: lines 10-99, 10% chance per slot

# ---------- parameters ----------
JUMP_RATE = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0   # per second
DRIFT = 3.5            # per second
X_TH = 0.5             # ON if X above this
J_ON, J_OFF = 1.0, 1e-3
DRIVE = 1.5            # core level one active ON line settles to (threshold = 1)
TAU_V, T_REF = 20e-3, 2e-3
ADAPT, TAU_A = 0.05, 100e-3
V_LEARN = 0.8          # "core high" means V above 0.8
TAU_C = 60e-3
UP_LO, UP_HI = 3.0, 13.0
DN_LO, DN_HI = 3.0, 4.0

# ---------- state ----------
X = np.array([1.0 if i in START_ON else 0.0 for i in range(100)])  # switch memories
V, A, C, ref = 0.0, 0.0, 0.0, 0.0          # core, tiredness, calcium, refractory time left
spikes, log = [], []
up_time = dn_time = 0.0
high_time = 0.0; cal_up_time = 0.0                    # how long learning was allowed (for the report)

for step in range(int(round(T / DT))):
    t = step * DT
    s = act[:, min(int(t / SLOT), nslot - 1)]          # which input lines are active now
    w = np.where(X > X_TH, J_ON, J_OFF)               # switch ON or OFF
    # neuron core: leaky, filled by active lines through their switches, minus tiredness
    if ref > 0:
        ref -= DT
    else:
        V += DT / TAU_V * (-V + DRIVE * np.dot(w, s) - A)
        V = max(V, 0.0)
        if V >= 1.0:                                   # fire
            spikes.append(t); V = 0.0; ref = T_REF
            A += ADAPT; C += 1.0
    A -= DT / TAU_A * A
    C -= DT / TAU_C * C
    # learning on active lines only
    up_ok = V > V_LEARN and UP_LO < C < UP_HI
    dn_ok = V <= V_LEARN and DN_LO < C < DN_HI
    high_time += DT * (V > V_LEARN); cal_up_time += DT * (UP_LO < C < UP_HI)
    up_time += DT * up_ok; dn_time += DT * dn_ok
    if up_ok:
        X[s] += JUMP_RATE * DT
    if dn_ok:
        X[s] -= JUMP_RATE * DT
    # drift toward the nearer stable state (always on)
    X += np.where(X > X_TH, DRIFT, -DRIFT) * DT
    np.clip(X, 0, 1, out=X)
    if (step + 1) % int(round(50e-3 / DT)) == 0:
        log.append((t + DT, np.flatnonzero(X > X_TH), len(spikes), C))

# ---------- report ----------
print(f"jump rate {JUMP_RATE}/s, drift {DRIFT}/s")
prev = 0
for tt, on, n, c in log:
    pat, bg = (on < 10).sum(), (on >= 10).sum()
    print(f"t={tt*1e3:4.0f} ms: pattern ON {pat}/10, background ON {bg}/90, "
          f"spikes in last 50 ms {n-prev:3d}, calcium {c:4.1f}   ON lines {on.tolist()}")
    prev = n
sp = np.array(spikes)
in_pat = (np.floor(sp / SLOT).astype(int) % 2 == 0).sum()
print(f"spikes total {len(sp)}: in pattern slots {in_pat}, in background-only slots {len(sp)-in_pat}")
print(f"core high (above {V_LEARN}) {high_time*1e3:.0f} ms; calcium inside up-window {cal_up_time*1e3:.0f} ms")
print(f"strengthen allowed {up_time*1e3:.0f} ms, weaken allowed {dn_time*1e3:.0f} ms of {T*1e3:.0f} ms")
