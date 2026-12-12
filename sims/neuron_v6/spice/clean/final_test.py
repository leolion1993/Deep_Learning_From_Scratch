# final_test.py : leo's clean neuron, final version (2026-12-12 ~15:40).
#   1 inputs: diode + RRAM (ASSUMED on 2 Mohm / off 200 Mohm, 10% spread)
#   2 core 4.5 pF, natural leak
#   3 threshold cap 1 pF IN SERIES between core and the hillock input; base
#     voltage 0.2 V on the first inverter's N source. No tap (leo: dropped).
#   4 firing: axon hillock (2 inverters + 1 pF feedback cap + reset transistor)
#   5 output wire -> 10 next neurons' input lines + drain 2.4 Mohm to ground
# Run: python final_test.py      (about 10 minutes)
import os
import numpy as np
import clean

out = []
def say(s=""):
    print(s); out.append(s)

P = dict(clean.DEF, latch="hillock", series_th=True, Cfb=1e-12, Ctap=0, load=10)
ON = "PWL(0 0 1u 0 1.01u 1.8)"


def spikes(r, tag):
    t = r["time"]; y = r[f"v(spk{tag})".lower()] > 0.9
    on = np.flatnonzero(np.diff(y.astype(int)) == 1)
    off = np.flatnonzero(np.diff(y.astype(int)) == -1)
    core = r[f"v(core{tag})".lower()]; u = r[f"v(u{tag})".lower()]
    ev = []
    for a in on:
        b = off[off > a][0] if (off > a).any() else len(t) - 1
        ev.append(dict(t=t[a], dur=t[b] - t[a], fire_at=core[max(a - 3, 0)],
                       low=core[b:b + 400].min(), extra=core[max(a - 3, 0)] - u[max(a - 3, 0)]))
    return ev


# 1) threshold climbs per fire, then cools down? (input on 1-60 us, then off for 5 ms)
say("1) THRESHOLD extra above base, input on 60 us then off (feedback cap 1 pF)")
for name, extra_p in [("no tap", dict(Ctap=0, valves=False)),
                      ("tap's 2 valves only", dict(Ctap=0, valves=True)),
                      ("full tap 60 fF", dict(Ctap=60e-15, valves=True))]:
    p = dict(P, **extra_p)
    body = clean.common(p) + clean.neuron("A", p, clean.zero(1), ["PWL(0 0 1u 0 1.01u 1.8 60u 1.8 60.01u 0)"], [True])
    r = clean.run("final1", body, "5m", ["v(coreA)", "v(uA)", "v(spkA)"], step="5n")
    ev = spikes(r, "A")
    t = r["time"]; extra = (r["v(corea)"] - r["v(ua)"]) * 1e3
    say(f"   {name:20s}: before each spike " + ", ".join(f"{e['extra']*1e3:.0f}" for e in ev)
        + f" mV; after input stops: 70 us {np.interp(70e-6, t, extra):.0f}, 1 ms {np.interp(1e-3, t, extra):.0f},"
        f" 5 ms {np.interp(5e-3, t, extra):.0f} mV")
say()

# 2) 30 mismatched neurons, 1 line steady
rng = np.random.default_rng(71)
body = clean.common(P)
for i in range(30):
    body += clean.neuron(f"M{i}", P, clean.mismatch(rng, 1), [ON], [True])
r = clean.run("final2", body, "100u", [f"v(coreM{i})" for i in range(30)] + [f"v(uM{i})" for i in range(30)]
              + [f"v(spkM{i})" for i in range(30)], step="10n")
first = []; counts = []; lows = []
for i in range(30):
    ev = spikes(r, f"M{i}")
    counts.append(len(ev))
    if ev:
        first.append(ev[0]["fire_at"] * 1e3); lows.append(ev[0]["low"] * 1e3)
first, counts, lows = map(np.array, (first, counts, lows))
say("2) 30 NEURONS with mismatch (1 line, steady 1.8 V, 100 us)")
say(f"   all fire: {np.sum(counts > 0)}/30; spikes each {counts.min()}-{counts.max()}")
say(f"   first fire at core {first.mean():.0f} mV, spread {first.std():.0f} mV; core after spike {lows.mean():.0f} mV, spread {lows.std():.0f} mV")
say()

# 3) 1 / 10 / 100 lines on, steady input
say("3) LINES ON (steady 1.8 V, 100 us)")
for n_on in [1, 10, 100]:
    body = clean.common(P) + clean.neuron("S", P, clean.zero(100), [ON] * n_on + ["DC 0"] * (100 - n_on),
                                          [True] * n_on + [False] * (100 - n_on))
    r = clean.run(f"final3_{n_on}", body, "100u", ["v(coreS)", "v(uS)", "v(spkS)", "v(c2S)", "i(VdrS)"], step="5n")
    ev = spikes(r, "S")
    gaps = np.diff([e["t"] for e in ev])
    qn = r["v(c2s)"][-1] * P["Cc"] * P["load"] * 1e12
    qg = np.trapezoid(r["i(vdrs)"], r["time"]) * 1e12
    say(f"   {n_on:3d} lines: {len(ev)} spikes" + (f", every {gaps.mean()*1e6:.1f} us" if len(gaps) else "")
        + (f", each {np.mean([e['dur'] for e in ev])*1e6:.1f} us, core {ev[0]['fire_at']*1e3:.0f} -> {ev[0]['low']*1e3:.0f} mV" if ev else "")
        + f"; to next {qn:.1f} pC, to drain {qg:.1f} pC")
say()

# 4) core ceiling (no firing part), 1 line, 100 us
p = dict(P, latch="none")
body = clean.common(p) + clean.neuron("C", p, clean.zero(1), [ON], [True])
r = clean.run("final4", body, "200u", ["v(coreC)"], step="20n")
say(f"4) CORE CEILING with RRAM inputs (1 line, 1.8 V, no firing): {r['v(corec)'][-1]*1e3:.0f} mV")

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "final_output.txt"), "w") as f:
    f.write("\n".join(out) + "\n")
