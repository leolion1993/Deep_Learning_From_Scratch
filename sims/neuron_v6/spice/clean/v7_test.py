# v7_test.py : the v7 neuron EXACTLY as in results/neuron_schematic_v7.png.
#  1 inputs: 100 lines, each ONLY an on/off switch = two-state resistance
#            (on 2 Mohm, off 200 Mohm; no spread in these runs). No diode.
#            Senders: 0 V quiet, 1.8 V active.
#  2 core cap 4.5 pF. Quiet closed lines = its leak toward 0 V.
#  3 threshold cap 1 pF in series core -> inverter 1. No base wire (inverter 1's
#    N transistor goes to ground). leo's output tap: 60 fF + 2 valves.
#  4 axon hillock: 2 inverters + feedback cap (1 pF AND 4.5 pF) + reset.
#  5 output wire -> 10 next neurons' input lines (switch only, on) + drain 2.4 Mohm.
# Supply 1.8 V.  Run: python v7_test.py   (about 15 minutes)
import os
import numpy as np
import clean

out = []
def say(s=""):
    print(s); out.append(s)

V7 = dict(clean.DEF, latch="hillock", series_th=True, base_node="0", diode=False,
          Ctap=60e-15, valves=True, load=10, Ron=2e6, Roff=200e6, Rdrain=2.4e6, Cc=4.5e-12, Cth=1e-12)
ACTIVE = "PWL(0 0 1u 0 1.01u 1.8)"


def spikes(r, tag):
    t = r["time"]; y = r[f"v(spk{tag})".lower()] > 0.9
    on = list(np.flatnonzero(np.diff(y.astype(int)) == 1))
    off = np.flatnonzero(np.diff(y.astype(int)) == -1)
    core = r[f"v(core{tag})".lower()]; u = r[f"v(u{tag})".lower()]
    ev = []
    for a in on:
        b = off[off > a][0] if (off > a).any() else None
        ev.append(dict(t=t[a], end=None if b is None else t[b], gap=(core[a - 3] - u[a - 3]) * 1e3,
                       fire_at=core[a - 3] * 1e3, low=core[(b or len(t) - 1):(b or len(t) - 1) + 400].min() * 1e3))
    return ev


def neuron_run(name, p, inputs, on, tstop, extra_vecs=()):
    body = clean.common(p) + clean.neuron("A", p, clean.zero(100), inputs, on)
    return clean.run(name, body, tstop, ["v(coreA)", "v(uA)", "v(spkA)"] + list(extra_vecs), step="10n")


for cfb in [1e-12, 4.5e-12]:
    p = dict(V7, Cfb=cfb)
    say(f"===== feedback cap {cfb*1e12:.1f} pF =====")

    # Q1 cool-down: 1 line on, active 1-60 us, then quiet (0 V) for 5 ms
    r = neuron_run(f"v7q1_{cfb}", p, ["PWL(0 0 1u 0 1.01u 1.8 60u 1.8 60.01u 0)"] + ["DC 0"] * 99,
                   [True] + [False] * 99, "5m")
    ev = spikes(r, "A"); t = r["time"]; gap = (r["v(corea)"] - r["v(ua)"]) * 1e3
    say("Q1 threshold gap (core minus hillock input), 1 line active 60 us then quiet:")
    say("   gap before each spike (mV): " + ", ".join(f"{e['gap']:.0f}" for e in ev))
    say("   after the input stops: " + ", ".join(f"{lab} {np.interp(tt, t, gap):.0f} mV"
                                              for lab, tt in [("70 us", 70e-6), ("0.5 ms", 5e-4), ("1 ms", 1e-3), ("5 ms", 5e-3)]))

    # Q2 10 and 100 lines active steady, 300 us
    say("Q2 lines active, steady 1.8 V, 300 us:")
    for n in [1, 10, 100]:
        r = neuron_run(f"v7q2_{cfb}_{n}", p, [ACTIVE] * n + ["DC 0"] * (100 - n), [True] * n + [False] * (100 - n), "300u")
        ev = spikes(r, "A")
        stuck = [e for e in ev if e["end"] is None]
        times = ", ".join(f"{e['t']*1e6:.0f}" for e in ev[:12]) + (" ..." if len(ev) > 12 else "")
        say(f"   {n:3d} active: {len(ev)} spikes at {times} us"
            + (f"; LAST SPIKE NEVER ENDS (stuck from {stuck[0]['t']*1e6:.0f} us)" if stuck else "; every spike ends")
            + (f"; gap {ev[0]['gap']:.0f} -> {ev[-1]['gap']:.0f} mV" if ev else "")
            + f"; core at end {r['v(corea)'][-1]*1e3:.0f} mV")

    # Q3 10 lines ON, only some active (the quiet ON lines are the leak)
    say("Q3 10 lines ON, only some active, 100 us:")
    for k in [1, 3, 5, 10]:
        r = neuron_run(f"v7q3_{cfb}_{k}", p, [ACTIVE] * k + ["DC 0"] * (100 - k), [True] * 10 + [False] * 90, "100u")
        ev = spikes(r, "A")
        say(f"   {k:2d} of 10 active: core settles toward {r['v(corea)'].max()*1e3:.0f} mV (ideal {1.8*k/10*1e3:.0f}), "
            f"{len(ev)} spikes" + ("" if not ev else f", first at {ev[0]['t']*1e6:.1f} us"))
    say()

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "v7_output.txt"), "w") as f:
    f.write("\n".join(out) + "\n")
