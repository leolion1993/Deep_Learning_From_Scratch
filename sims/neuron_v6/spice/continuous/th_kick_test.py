# th_kick_test.py : MEASUREMENT ONLY (leo, 2026-12-12 14:52). Design unchanged.
# Tap disconnected. How much does one fire move the threshold wire, and where
# does it come from?
#   run 1: the real circuit (real comparator + hold switches)
#   run 2: same, but the comparator is an ideal one that takes no charge from
#          its inputs, so only the hold switches act on the threshold wire
#   comparator's share = run 1 - run 2
import os
import numpy as np
import cont

PULSE = "PWL(0 0 1u 0 1.01u 1.8 13u 1.8 13.01u 0)"
out = []
def say(s=""):
    print(s); out.append(s)

res = {}
for name, ideal in [("real circuit", False), ("ideal comparator (hold switches only)", True)]:
    p = dict(cont.DEF, hold=True, vbase=0.6, Ctap=0, load=10, ideal_cmp=ideal)
    body = cont.common(p) + cont.neuron("A", p, cont.zero(1), [PULSE], [True])
    r = cont.run("thk_" + str(ideal), body, "80u", ["v(thA)", "v(yesA)", "v(coreA)"], step="2n")
    t = r["time"]; y = r["v(yesa)"] > 0.9; th = r["v(tha)"] * 1e3
    a = np.argmax(y); b = a + np.argmax(~y[a:])
    at = lambda tt: np.interp(tt, t, th)
    before, after_start = at(t[a] - 0.5e-6), at(t[a] + 1e-6)
    before_end, after_end = at(t[b] - 0.5e-6), at(t[b] + 2e-6)
    res[ideal] = (after_start - before, before_end - after_start, after_end - before_end, after_end - before)
    say(f"{name}: fire {t[a]*1e6:.1f}-{t[b]*1e6:.1f} us")
    say(f"   fire starts: {res[ideal][0]:+.2f} mV   during the fire: {res[ideal][1]:+.2f} mV   fire ends: {res[ideal][2]:+.2f} mV"
        f"   NET per fire: {res[ideal][3]:+.2f} mV"
        f"   (threshold {before:.1f} -> {after_end:.1f} mV)")
d = [res[False][i] - res[True][i] for i in range(4)]
say(f"comparator's share (difference): start {d[0]:+.2f}, during {d[1]:+.2f}, end {d[2]:+.2f}, net {d[3]:+.2f} mV")
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "th_kick_output.txt"), "w") as f:
    f.write("\n".join(out) + "\n")
