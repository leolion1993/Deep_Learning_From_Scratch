import sys, numpy as np
B = "/home/user/pr7/sims/neuron_v6/spice"
sys.path[:0] = [B + "/syn", B, B + "/indiveri"]
import syn as S, indiveri as I, spice
p = dict(S.SDEF); p.update(vmth=0.5, th1=0.05, th2=0.45, th3=0.27)   # SPICE run 2 values
def calcium_block():
    # stop_learning() without the ideal comparators (UP / DNB are fixed sources in calibration)
    return "\n".join(l for l in S.stop_learning("reqbA", "vmemA", p).split("\n") if not l.startswith("B"))
def neuron_body(extra=""):
    return ["Vdd2 vdd 0 1.8", I.globals_(I.DEF).replace("Vdd vdd 0 1.8\n", ""), S.biases(p),
            I.neuron("A", I.DEF), calcium_block(), extra]
