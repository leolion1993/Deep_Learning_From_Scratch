# kick_test.py : leo's idea - can the comparator's own nudge on the threshold
# wire BE the threshold step (no step pump)?
# 20 neurons with real mismatch, NO step pump, NO threshold leak, so any
# change of the threshold wire comes only from the nudges.
# Each neuron gets 4 lines every tick, so it fires about every 2nd tick.
# We read the threshold wire at the end of every tick and split the changes
# into "ticks where it fired" and "ticks where it didn't".
# Run: python kick_test.py         (about 3 minutes)
import sys
import numpy as np
import build as b
import spice

rng = np.random.default_rng(11)
NN, NL, NT = 20, 8, 12
out = []
for label, idle, cth in [("comparator always on", 0.0, 50e-15),
                         ("comparator always on", 0.0, 100e-15),
                         ("comparator on only at CHECK", 0.2, 100e-15)]:
    p = dict(b.DEFAULT, step_pump=False, th_keep=1.0, cmp_idle=idle, Cth=cth, vbase=0.05)
    body = b.globals_(p, NT)
    sig = [[1] * NT if i < 4 else [0] * NT for i in range(NL)]
    for n in range(NN):
        body += b.neuron(f"N{n}", p, b.random_mismatch(rng, NL, p), [True] * NL, sig)
    r = spice.run("kick", body, f"tran 2n {NT*b.T}\nwrdata OUT "
                  + " ".join(f"v(thN{n}) v(fireN{n})" for n in range(NN)))
    t = b.sample_times(NT)
    fire_steps, quiet_steps = [], []
    for n in range(NN):
        th = b.at(r, f"v(thn{n})", np.r_[0.0, t["end"]]) * 1e3
        fired = b.at(r, f"v(firen{n})", t["end"] - 240e-9) > 0.9
        d = np.diff(th)
        fire_steps += list(d[fired]); quiet_steps += list(d[~fired])
    fs, qs = np.array(fire_steps), np.array(quiet_steps)
    s = (f"{label}, Cth {cth*1e15:.0f} fF: per FIRE {fs.mean():+.2f} mV (spread {fs.std():.2f}, "
         f"{len(fs)} fires); per quiet tick {qs.mean():+.2f} mV (spread {qs.std():.2f})")
    print(s); out.append(s)
open("results/kick_output.txt", "w").write("\n".join(out) + "\n")
