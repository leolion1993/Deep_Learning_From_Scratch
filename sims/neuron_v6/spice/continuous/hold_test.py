# hold_test.py : continuous neuron + leo's emptying fix (2026-12-12 14:36):
# exit switch held on (2-transistor hold) until the core is empty, output wire
# split to the next neurons' input lines and a drain to ground (a strip 1.2x
# as long as an input line's, i.e. a bit harder to pass). Base 0.6 V (not yet
# chosen by leo; at 0.3 V the core can't push through the next lines' diodes).
# Run: python hold_test.py      (about 5 minutes)
import os
import numpy as np
import cont

out = []
def say(s=""):
    print(s); out.append(s)

BASE = 0.6
p0 = dict(cont.DEF, hold=True, vbase=BASE, Ctap=60e-15)
PULSE = "PWL(0 0 1u 0 1.01u 1.8 13u 1.8 13.01u 0)"   # input on 1-13 us, then off


def fires(r, tag):
    t = r["time"]; y = r[f"v(yes{tag})".lower()] > 0.9
    on = np.flatnonzero(np.diff(y.astype(int)) == 1)
    if y[0]:
        on = np.r_[0, on]
    off = np.flatnonzero(np.diff(y.astype(int)) == -1)
    ev = []
    for a in on:
        b = off[off > a][0] if (off > a).any() else None
        ev.append((t[a], None if b is None else t[b], r[f"v(core{tag})".lower()][a],
                   r[f"v(core{tag})".lower()][b if b is not None else -1],
                   r[f"v(th{tag})".lower()][max(a - 2, 0)], r[f"v(th{tag})".lower()][min((b or len(t) - 1) + 20, len(t) - 1)]))
    return ev


say(f"Base threshold {BASE} V, tap cap 60 fF. Drain strip 0.42 x 120 um (input lines 0.42 x 100 um + diode).")
say()
say("1) Input ON for 12 us then OFF (1 line, 1.8 V). One fire expected.")
say("   next lines  fire lasts   core at start -> end   charge to next   charge to ground   threshold step")
for load in [1, 10, 100]:
    p = dict(p0, load=load)
    body = cont.common(p) + cont.neuron("A", p, cont.zero(1), [PULSE], [True])
    r = cont.run(f"h1_{load}", body, "120u", ["v(coreA)", "v(thA)", "v(yesA)", "v(c2A)", "i(VdrA)"], step="5n")
    ev = fires(r, "A")
    qg = np.trapezoid(r["i(vdra)"], r["time"]) * 1e12
    qn = r["v(c2a)"][-1] * p["Cc"] * load * 1e12
    for (t0, t1, c0, c1, th0, th1) in ev[:1]:
        dur = "still on" if t1 is None else f"{(t1-t0)*1e6:6.1f} us"
        say(f"   {load:5d}      {dur}     {c0*1e3:5.0f} -> {c1*1e3:5.1f} mV       {qn:6.2f} pC         {qg:6.2f} pC        {(th1-th0)*1e3:+5.1f} mV")
    say(f"          (fires: {len(ev)})")
say()

say("2) 30 neurons with real mismatch, same 12 us input, 10 next lines: does every core empty?")
rng = np.random.default_rng(61)
p = dict(p0, load=10)
body = cont.common(p)
for i in range(30):
    body += cont.neuron(f"M{i}", p, cont.mismatch(rng, 1), [PULSE], [True])
r = cont.run("h2", body, "120u", [f"v(coreM{i})" for i in range(30)] + [f"v(yesM{i})" for i in range(30)] + [f"v(thM{i})" for i in range(30)], step="10n")
ends, durs, stuck = [], [], 0
for i in range(30):
    ev = fires(r, f"M{i}")
    if not ev:
        continue
    t0, t1, c0, c1, _, _ = ev[0]
    if t1 is None:
        stuck += 1
    else:
        ends.append(c1 * 1e3); durs.append((t1 - t0) * 1e6)
say(f"   fired: {sum(1 for i in range(30) if fires(r, f'M{i}'))}/30, still stuck on at 120 us: {stuck}")
if ends:
    say(f"   core left after the fire: {np.mean(ends):.1f} mV average (min {np.min(ends):.1f}, max {np.max(ends):.1f});"
        f" fire lasts {np.mean(durs):.0f} us (min {np.min(durs):.0f}, max {np.max(durs):.0f})")
say()

say("3) Input stays ON (steady 1.8 V), 1 / 10 / 100 lines on, 10 next lines, 120 us")
for n_on in [1, 10, 100]:
    p = dict(p0, load=10)
    body = cont.common(p) + cont.neuron("S", p, cont.zero(100), ["PWL(0 0 1u 0 1.01u 1.8)"] * n_on + ["DC 0"] * (100 - n_on),
                                        [True] * n_on + [False] * (100 - n_on))
    r = cont.run(f"h3_{n_on}", body, "120u", ["v(coreS)", "v(thS)", "v(yesS)"], step="10n")
    ev = fires(r, "S")
    t0, t1, c0, c1, _, _ = ev[0]
    say(f"   {n_on:3d} lines: {len(ev)} fire(s); first starts at {t0*1e6:.1f} us; "
        + ("never turns off" if t1 is None else f"lasts {(t1-t0)*1e6:.1f} us")
        + f"; core during fire settles at {r['v(cores)'][-1]*1e3:.0f} mV")

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "hold_output.txt"), "w") as f:
    f.write("\n".join(out) + "\n")
