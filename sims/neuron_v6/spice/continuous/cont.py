# cont.py : netlist builder for leo's CONTINUOUS neuron (2026-12-12, no clock).
# Only what leo specified:
#   input line  = diode (diode-wired N transistor) + learned switch (N transistor,
#                 0.42 x 100 um, long and thin so it is the "resistor" when on)
#   core        = 4.5 pF cap, leaks only naturally (no leak part added)
#   comparator  = always on, compares core with threshold continuously
#   fire        = comparator output opens a transistor from the core to the
#                 OUTPUT wire: the core's own charge is the output pulse
#   threshold   = threshold cap sitting on the shared base voltage, stepped by
#                 leo's output tap (tiny cap + 2 one-way valves), leaking
#                 back only naturally
# Values leo has not chosen yet (base voltage, threshold cap, tap cap) are
# parameters, reported with the results.
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import spice
from build import sigma

DEF = dict(Cc=4.5e-12, Cth=1e-12, Ctap=23e-15, vbase=0.3, Lsw=100, icmp=1e-6, load=1, hold=False, Ldrain=120, ideal_cmp=False)


def mismatch(rng, n):
    s = lambda k, W, L, size=None: rng.normal(0, sigma(k, W, L), size)
    return dict(dd=s("n", 0.42, 1, n), ds=s("n", 0.42, 100, n),
                d1=s("p", 4, 1), d2=s("p", 4, 1), d3=s("n", 1, 2), d4=s("n", 1, 2))


def zero(n):
    return dict(dd=np.zeros(n), ds=np.zeros(n), d1=0, d2=0, d3=0, d4=0)


def common(p):
    return f"Vdd vdd 0 1.8\nVbase vbase 0 {p['vbase']}\nXbc vbc vdd cbias ib={p['icmp']}\n"


def neuron(tag, p, mm, inputs, switch_on, fire=True):
    """inputs: list of SPICE source values (e.g. 'DC 1.8' or 'PWL(...)'), one per line."""
    s = []
    for i, (src, on) in enumerate(zip(inputs, switch_on)):
        s.append(f"Vi{tag}_{i} in{tag}_{i} 0 {src}")
        s.append(f"Xd{tag}_{i} in{tag}_{i} in{tag}_{i} m{tag}_{i} 0 nmos W=0.42 L=1 dvt={mm['dd'][i]:.5g}")
        s.append(f"Xs{tag}_{i} m{tag}_{i} {'vdd' if on else '0'} core{tag} 0 nmos W=0.42 L={p['Lsw']} dvt={mm['ds'][i]:.5g}")
    s.append(f"Cc{tag} core{tag} 0 {p['Cc']}")
    s.append(f".ic v(core{tag})=0")
    if fire and p["hold"]:
        # leo's emptying fix (2026-12-12 14:36):
        # HOLD (2 transistors): while not firing, the comparator's minus input
        # sees the threshold; once it fires, it sees ground instead, so the
        # exit switch stays on as long as the core holds any charge.
        if p["ideal_cmp"]:
            # MEASUREMENT ONLY: an ideal comparator that draws no charge from
            # its inputs, to separate the hold switch's effect from the real one's
            s.append(f"Byes{tag} yes{tag} 0 V=1.8/(1+exp(-(v(core{tag})-v(cin{tag}))/0.001))")
            s.append(f"Bb{tag} b{tag} 0 V=1.8-v(yes{tag})")
        else:
            s.append(f"Xk{tag} core{tag} cin{tag} yes{tag} b{tag} vdd 0 vbc comparator_b d1={mm['d1']:.5g} d2={mm['d2']:.5g} d3={mm['d3']:.5g} d4={mm['d4']:.5g}")
        s.append(f"Xh1{tag} cin{tag} b{tag} th{tag} 0 nmos W=0.42 L=0.15")
        s.append(f"Xh2{tag} cin{tag} yes{tag} 0 0 nmos W=0.42 L=0.15")
        # EXIT SWITCH: core -> output wire while firing
        s.append(f"Xdump{tag} out{tag} yes{tag} core{tag} 0 nmos W=1 L=0.15")
        # DRAIN to ground: long-thin strip, a bit longer (harder) than an input line's
        s.append(f"Vdr{tag} out{tag} dr{tag} 0")
        s.append(f"Xdr1{tag} dr{tag} vdd dm{tag} 0 nmos W=0.42 L=100")
        s.append(f"Xdr2{tag} dm{tag} vdd 0 0 nmos W=0.42 L={p['Ldrain']-100}")
        s.append(f"Cth{tag} th{tag} vbase {p['Cth']}")
        s.append(f".ic v(th{tag})={p['vbase']}")
        if p["Ctap"] > 0:
            s.append(f"Ctap{tag} yes{tag} x{tag} {p['Ctap']}")
            s.append(f"XD1{tag} x{tag} x{tag} th{tag} 0 nmos W=0.42 L=0.5")
            s.append(f"XD2{tag} 0 0 x{tag} 0 nmos W=0.42 L=0.5")
        n = p["load"]
        s.append(f"Xld{tag} out{tag} out{tag} o2{tag} 0 nmos W={0.42*n:.4g} L=1")
        s.append(f"Xls{tag} o2{tag} vdd c2{tag} 0 nmos W={0.42*n:.4g} L={p['Lsw']}")
        s.append(f"Cn{tag} c2{tag} 0 {p['Cc']*n:.4g}")
        s.append(f".ic v(c2{tag})=0")
    elif fire:
        s.append(f"Xk{tag} core{tag} th{tag} yes{tag} vdd 0 vbc comparator d1={mm['d1']:.5g} d2={mm['d2']:.5g} d3={mm['d3']:.5g} d4={mm['d4']:.5g}")
        s.append(f"Xdump{tag} out{tag} yes{tag} core{tag} 0 nmos W=1 L=0.15")
        s.append(f"Cth{tag} th{tag} vbase {p['Cth']}")
        s.append(f".ic v(th{tag})={p['vbase']}")
        s.append(f"Ctap{tag} yes{tag} x{tag} {p['Ctap']}")
        s.append(f"XD1{tag} x{tag} x{tag} th{tag} 0 nmos W=0.42 L=0.5")
        s.append(f"XD2{tag} 0 0 x{tag} 0 nmos W=0.42 L=0.5")
        if p["load"]:
            # TEST LOAD on the output wire: `load` next neurons, each listening
            # through one input line (drawn as one line `load` times as wide
            # into one cap `load` times as big - same thing electrically)
            n = p["load"]
            s.append(f"Xld{tag} out{tag} out{tag} o2{tag} 0 nmos W={0.42*n:.4g} L=1")
            s.append(f"Xls{tag} o2{tag} vdd c2{tag} 0 nmos W={0.42*n:.4g} L={p['Lsw']}")
            s.append(f"Cn{tag} c2{tag} 0 {p['Cc']*n:.4g}")
            s.append(f".ic v(c2{tag})=0")
    return "\n".join(s) + "\n"


def run(name, body, tstop, vecs, step="20n"):
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    return spice.run(name, body, f"tran {step} {tstop} 0 {step}\nwrdata OUT " + " ".join(vecs))
