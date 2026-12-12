# indiveri.py : builds Indiveri's published adaptive I&F neuron (the "DPI neuron",
# Chicca, Stefanini, Bartolozzi & Indiveri 2014, Proc. IEEE, Fig. 2) for SPICE,
# with ONLY its input changed to leo's 100 switch lines.
#
# Blocks (names as in the paper):
#   ML1-ML3  input DPI + leak          (Cmem = membrane cap, node vmem)
#   MA1-MA6  spike generation: positive feedback current Ia
#   MR1-MR6  reset + refractory period (C_R, bias Vref)
#   MG1-MG6  spike-frequency adaptation (C_P, biases Vahp, Vthrahp, Vlkahp)
# Changes from the paper (flagged):
#   1. input: Iin source replaced by leo's lines (sender 0 V / 1.8 V -> switch
#      resistance -> node n1). No diode.
#   2. supply 1.8 V (paper's chip used 3.3 V), so bias voltages re-chosen.
#   3. no AER bus: /ACK tied to /REQ (the neuron acknowledges itself).
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import spice

DEF = dict(
    Cmem=500e-15, Cp=500e-15, Cr=100e-15,
    vthr=0.50, vlk=0.20,                       # input DPI gain bias, membrane leak bias
    vahp=1.30, vthrahp=0.25, vlkahp=0.15,      # adaptation: step size, gain, recovery speed
    vref=0.35,                                 # refractory period bias
    Ron=1e9, Roff=100e9, rspread=0.10,         # leo's switch: on / off resistance
    W=1.0, L=1.0,                              # all transistors
)

def neuron(tag, p, rng=None, sw_on=None, senders=None):
    """One neuron. sw_on: list of 100 bools (switch state). senders: list of 100
    node names (each sender's voltage). rng given -> random mismatch."""
    W, L = p["W"], p["L"]
    def d(kind):
        if rng is None:
            return 0.0
        slope = spice.NFET_SLOPE if kind == "n" else spice.PFET_SLOPE
        return rng.normal(0, slope / np.sqrt(W * L))
    t = tag
    L_ = []
    def n(name, dr, g, s, b="0"):
        L_.append(f"X{name}{t} {dr} {g} {s} {b} nmos W={W} L={L} dvt={d('n'):.5f}")
    def pm(name, dr, g, s, b="vdd"):
        L_.append(f"X{name}{t} {dr} {g} {s} {b} pmos W={W} L={L} dvt={d('p'):.5f}")
    vm, n1 = f"vmem{t}", f"n1{t}"
    # ---- input: leo's lines (replaces Iin) ----
    if senders is not None:
        for i, (on, s) in enumerate(zip(sw_on, senders)):
            R = p["Ron"] if on else p["Roff"]
            if rng is not None:
                R *= 1 + p["rspread"] * rng.standard_normal()
            L_.append(f"Rin{i}{t} {s} {n1} {R:.4g}")
    # ---- ML1-ML3 input DPI + leak ----
    pm("ML1", "0", "vthr", n1, n1)
    pm("ML2", vm, vm, n1, n1)
    n("ML3", vm, "vlk", "0")
    L_.append(f"Cmem{t} {vm} 0 {p['Cmem']}")
    # ---- MA1-MA6 positive feedback ----
    a1, a4, a5, rqb = f"a1{t}", f"a4{t}", f"a5{t}", f"reqb{t}"
    pm("MA1", a1, a1, "vdd")
    pm("MA2", rqb, vm, a1)
    n("MA3", rqb, vm, a4)
    n("MA4", a4, a4, "0")
    pm("MA5", a5, a1, "vdd")
    pm("MA6", vm, rqb, a5)
    # ---- MR1-MR6 reset + refractory ----
    # /REQ low (spike) -> MR3 charges VR (C_R) through MR1 + diode MR2;
    # VR high -> MR6 pulls vmem to 0. /REQ high again -> MR4 lets C_R drain
    # slowly through MR5 (bias Vref) = refractory period.
    r1, r2, r4, vr = f"r1{t}", f"r2{t}", f"r4{t}", f"vr{t}"
    ack = rqb                                   # change 3: /ACK = /REQ
    pm("MR1", r1, ack, "vdd")
    pm("MR2", r2, r2, r1)
    pm("MR3", vr, rqb, r2)
    n("MR4", vr, rqb, r4)
    n("MR5", r4, "vref", "0")
    n("MR6", vm, vr, "0")
    L_.append(f"Cr{t} {vr} 0 {p['Cr']}")
    # ---- MG1-MG6 adaptation ----
    g1, g2, vp = f"g1{t}", f"g2{t}", f"vp{t}"
    pm("MG1", g1, rqb, "vdd")
    pm("MG2", g2, "vahp", g1)
    pm("MG3", "0", "vthrahp", g2, g2)
    pm("MG4", vp, vp, g2, g2)
    n("MG5", vp, "vlkahp", "0")
    n("MG6", vm, vp, "0")
    L_.append(f"Cp{t} {vp} 0 {p['Cp']}")
    return "\n".join(L_)

def globals_(p):
    return "\n".join([
        "Vdd vdd 0 1.8",
        f"Vthr vthr 0 {p['vthr']}", f"Vlk vlk 0 {p['vlk']}",
        f"Vahp vahp 0 {p['vahp']}", f"Vthrahp vthrahp 0 {p['vthrahp']}",
        f"Vlkahp vlkahp 0 {p['vlkahp']}", f"Vref vref 0 {p['vref']}",
    ])

def spikes(t, reqb, level=0.9):
    """spike times = where /REQ (active low) falls through `level`"""
    dn = np.where((reqb[:-1] > level) & (reqb[1:] <= level))[0]
    return t[dn]
