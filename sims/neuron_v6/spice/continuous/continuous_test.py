# continuous_test.py : leo's continuous neuron (no clock), measured.
# Run from this folder:  python continuous_test.py     (about 10 minutes)
import numpy as np
import cont

out = []
def say(s=""):
    print(s); out.append(s)

rng = np.random.default_rng(51)
p = dict(cont.DEF)
say(f"Design: core {p['Cc']*1e12:.1f} pF, switch strip 0.42 x {p['Lsw']} um, diode 0.42 x 1 um, "
    f"threshold cap {p['Cth']*1e12:.0f} pF on base {p['vbase']} V, tap {p['Ctap']*1e15:.0f} fF")
say()

# ---------------------------------------------------------------- A) fill vs input strength
levels = [0.6, 0.9, 1.2, 1.5, 1.8]
body = cont.common(p)
for i, v in enumerate(levels):
    body += cont.neuron(f"F{i}", p, cont.zero(1), [f"DC {v}"], [True], fire=False)
r = cont.run("cA", body, "60u", [f"v(coreF{i})" for i in range(len(levels))])
t = r["time"]
say("A) ONE line on, steady input, no firing. Core voltage (mV) over time:")
say("   input    rate at start   after 11 us   after 60 us (ceiling)")
for i, v in enumerate(levels):
    c = r[f"v(coref{i})"]
    rate = np.interp(0.5e-6, t, c) / 0.5e-6 * 1e-6 * 1e3
    say(f"   {v:.1f} V   {rate:7.1f} mV/us     {np.interp(11e-6, t, c)*1e3:6.0f}        {c[-1]*1e3:6.0f}")
c = r["v(coref4)"]
say("   1.8 V input: fill speed when the core is at "
    + ", ".join(f"{lv} mV: {np.gradient(c, t)[np.argmax(c >= lv/1e3)]*1e-6*1e3:.0f} mV/us" for lv in [0, 200, 400, 600, 800]))
say()

# ---------------------------------------------------------------- B) line-to-line spread
N = 30
mm = cont.mismatch(rng, N)
body = cont.common(p)
for i in range(N):
    one = dict(dd=mm["dd"][i:i+1], ds=mm["ds"][i:i+1], d1=0, d2=0, d3=0, d4=0)
    body += cont.neuron(f"M{i}", p, one, ["DC 1.8"], [True], fire=False)
r = cont.run("cB", body, "11u", [f"v(coreM{i})" for i in range(N)])
v = np.array([np.interp(2e-6, r["time"], r[f"v(corem{i})"]) for i in range(N)])
say(f"B) line-to-line spread (30 lines, real mismatch, 1.8 V input): charge in first 2 us "
    f"{v.mean()*1e3:.0f} mV, spread {v.std()/v.mean()*100:.1f}%")
say()

# ---------------------------------------------------------------- C) firing, 1/10/100 lines, fan-out 1 and 100
say("C) Firing: steady 1.8 V inputs, base 0.3 V, 60 us. Output wire feeds 1 or 100 next neurons.")
say("   lines on  fan-out  fire starts  core range while firing   threshold at end   charge sent out")
for load in [1, 100]:
    for n_on in [1, 10, 100]:
        pp = dict(p, load=load)
        body = cont.common(pp) + cont.neuron("C", pp, cont.zero(100), ["DC 1.8"] * n_on + ["DC 0"] * (100 - n_on),
                                             [True] * n_on + [False] * (100 - n_on))
        r = cont.run(f"cC_{load}_{n_on}", body, "60u", ["v(coreC)", "v(thC)", "v(yesC)", "v(c2C)"], step="5n")
        t = r["time"]; core = r["v(corec)"]; y = r["v(yesc)"] > 0.9
        starts = int(np.sum(np.diff(y.astype(int)) == 1))
        firing = core[y] if y.any() else np.array([np.nan])
        qout = r["v(c2c)"][-1] * pp["Cc"] * load * 1e12   # pC landed in the next neurons
        say(f"   {n_on:5d}    {load:5d}     {starts:5d}      {np.nanmin(firing)*1e3:5.0f}-{np.nanmax(firing)*1e3:5.0f} mV"
            f"            {r['v(thc)'][-1]*1e3:6.0f} mV        {qout:6.2f} pC")
say()

# ---------------------------------------------------------------- D) natural leak
pp = dict(p, load=1)
body = cont.common(pp) + cont.neuron("L", pp, cont.zero(100), ["DC 0"] * 100, [True] + [False] * 99)
body = body.replace(".ic v(coreL)=0", ".ic v(coreL)=0.25").replace(f".ic v(thL)={pp['vbase']}", f".ic v(thL)={pp['vbase']+0.1}")
r = cont.run("cD", body, "2m", ["v(coreL)", "v(thL)"], step="2u")
t = r["time"]
for name, wire, v0 in [("core (held 250 mV, below threshold)", "v(corel)", 0.25),
                       ("threshold extra (100 mV above base)", "v(thl)", pp["vbase"] + 0.1)]:
    dv = (r[wire][-1] - v0) * 1e3
    say(f"D) natural leak, {name}: changed {dv:+.3f} mV in 2 ms at 27 C")
say()

# ---------------------------------------------------------------- E) neuron-to-neuron firing point
N = 30
body = cont.common(p)
for i in range(N):
    m = cont.mismatch(rng, 1)
    body += cont.neuron(f"E{i}", p, m, ["DC 1.8"], [True])
r = cont.run("cE", body, "15u", [f"v(coreE{i})" for i in range(N)] + [f"v(yesE{i})" for i in range(N)], step="5n")
fire_v = []
for i in range(N):
    y = r[f"v(yese{i})"] > 0.9
    if y.any():
        fire_v.append(r[f"v(coree{i})"][np.argmax(y)] * 1e3)
fire_v = np.array(fire_v)
say(f"E) neuron-to-neuron: core voltage at first fire (base 300 mV), 30 neurons: "
    f"{fire_v.mean():.1f} mV average, spread {fire_v.std():.1f} mV")

import os
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "continuous_output.txt"), "w") as f:
    f.write("\n".join(out) + "\n")
