# syn.py : switch built from published circuits (leo approved 2026-12-12 21:41-21:43).
#   memory capacitor + bistable latch + strengthen/weaken paths: the Indiveri/Fusi bistable
#   synapse (Indiveri, Chicca & Douglas 2006; Mitra, Fusi & Indiveri 2009), mirrored so that
#   "on" = low memory voltage (fits the pFET line transistor).
#   stop-learning (input budget): Mitra 2009 / Indiveri & Fusi 2007: calcium integrator of the
#   neuron's spikes + comparators -> UP / DN enable lines shared by all switches of the neuron.
# Flagged adaptations (OK'd): updates run while the input is active (no input spikes exist);
#   each line has a 2-transistor inverter (the paper's synapse uses pre and ~pre);
#   the per-neuron comparators/logic are ideal (behavioural) in the simulation.
import numpy as np, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import spice

SDEF = dict(Cm=50e-15, Wl=0.42, Ll=4.0,
            von=1.06,      # on level wire (latch floor, strengthen path drains here)
            vwth=1.45,     # latch threshold: below = flips to ON, above = flips to OFF
            vilk=1.35,     # latch drift bias (tail of the 5T amplifier, source at von)
            vp=1.45,       # strengthen current bias (nFET, source at von)
            vd=1.35,       # weaken current bias (pFET from 1.8 V)
            # stop-learning (per neuron)
            vcaw=1.30, vcathr=0.25, vcatau=0.15, Cca=500e-15,
            vmth=0.45, th1=0.02, th2=0.30, th3=0.30)

def mm(rng, kind, W, L):
    if rng is None:
        return 0.0
    s = spice.NFET_SLOPE if kind == "n" else spice.PFET_SLOPE
    return rng.normal(0, s / np.sqrt(W * L))

def synapse(t, s, n1, p, rng=None):
    """one switch. s = input line (sender), n1 = neuron input node. Shared per neuron:
    UP (strengthen enable, high), DNB (weaken enable, low), biases."""
    w, sb, a, tl, p1, p2, d1, d2 = (f"w{t}", f"sb{t}", f"a{t}", f"tl{t}", f"p1{t}", f"p2{t}", f"d1{t}", f"d2{t}")
    W = 0.42
    def n(name, dr, g, so, Wd=W, L=1.0):
        return f"X{name}{t} {dr} {g} {so} 0 nmos W={Wd} L={L} dvt={mm(rng, 'n', Wd, L):.5f}"
    def pm(name, dr, g, so, Wd=W, L=1.0):
        return f"X{name}{t} {dr} {g} {so} vdd pmos W={Wd} L={L} dvt={mm(rng, 'p', Wd, L):.5f}"
    return "\n".join([
        # input inverter (paper's ~pre)
        pm("iip", sb, s, "vdd"), n("iin", sb, s, "0"),
        # line transistor: input -> neuron, gate = memory capacitor (low = on)
        f"Xline{t} {n1} {w} {s} vdd pmos W={p['Wl']} L={p['Ll']} dvt={mm(rng, 'p', p['Wl'], p['Ll']):.5f}",
        # bistable latch: 5-transistor amplifier, + input = w, - input = vwth, output = w
        n("b1", a, w, tl), n("b2", w, "vwth", tl),
        pm("b3", a, a, "vdd"), pm("b4", w, a, "vdd"),
        n("b5", tl, "vilk", "von", L=4.0),
        # strengthen (pull w down toward on level): input active AND UP
        *([n("u1", w, s, p1), n("u2", p1, "UP", p2), n("u3", p2, "vp", "von", L=4.0)] if not p.get("order") else
          # order 1: enable switch moved to the rail end, bias transistor in the middle
          [n("u1", w, s, p1), n("u3", p1, "vp", p2, L=4.0), n("u2", p2, "UP", "von")]),
        # weaken (pull w up toward 1.8 V): input active (sb low) AND DN (DNB low)
        *([pm("d3", d2, "vd", "vdd", L=4.0), pm("d2", d1, "DNB", d2), pm("d1", w, sb, d1)] if not p.get("order") else
          [pm("d2", d2, "DNB", "vdd"), pm("d3", d1, "vd", d2, L=4.0), pm("d1", w, sb, d1)]),
        f"Cm{t} {w} 0 {p['Cm']}",
    ])

def biases(p):
    return "\n".join(f"V{k} {k} 0 {p[k]}" for k in ["von", "vwth", "vilk", "vp", "vd", "vcaw", "vcathr", "vcatau"])

def cmp_(a, b, w=2e-3):
    """comparator a > b as a smooth 0..1 step, w volts wide"""
    return f"(0.5+0.5*tanh(({a}-({b}))/{w}))"

def stop_learning(reqb, vmem, p):
    """per neuron: spike cleaner, calcium integrator (DPI, same layout as the neuron's
    adaptation block), ideal comparators/logic -> UP, DNB."""
    return "\n".join([
        f"Xscp spk {reqb} vdd vdd pmos W=0.42 L=1", f"Xscn spk {reqb} 0 0 nmos W=0.42 L=1",
        f"XC1 c1 {reqb} vdd vdd pmos W=1 L=1", "XC2 c2 vcaw c1 vdd pmos W=1 L=1",
        "XC3 0 vcathr c2 c2 pmos W=1 L=1", "XC4 vca vca c2 c2 pmos W=1 L=1",
        "XC5 vca vcatau 0 0 nmos W=1 L=1", f"Cca vca 0 {p['Cca']}",
        # comparators: ideal but with finite gain (2 mV wide edge) instead of an infinitely sharp step;
        # a perfect step chattered when Vmem sat right on vmth and stalled the simulator
        "BUP UP 0 V = 1.8*" + cmp_("v(vca)", p["th1"]) + "*" + cmp_(p["th3"], "v(vca)") + "*" + cmp_(f"v({vmem})", p["vmth"]),
        "BDN DNB 0 V = 1.8 - 1.8*" + cmp_("v(vca)", p["th1"]) + "*" + cmp_(p["th2"], "v(vca)") + "*" + cmp_(p["vmth"], f"v({vmem})"),
    ])
