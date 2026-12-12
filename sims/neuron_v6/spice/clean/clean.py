# clean.py : leo's consolidated neuron (2026-12-12 15:23). ONLY these 5 parts:
#  1 inputs : 100 lines, each = diode (diode-wired N transistor) + RRAM cell.
#             RRAM = simple two-state resistor (ASSUMED: on 2 Mohm, off 200 Mohm,
#             10% device-to-device spread). Continuous input voltages.
#  2 core   : 4.5 pF capacitor, natural leak only.
#  3 thresh : threshold cap (1 pF) sitting on the base voltage, raised by leo's
#             output tap (cap + 2 one-way valves from the OUTPUT wire), natural leak.
#  4 firing : ONE transistor: P transistor, source = core, gate = threshold wire,
#             drain = output wire. It opens when the core rises a transistor
#             threshold (~0.5-0.7 V) above the threshold wire.
#  5 output : output wire -> next neurons' input lines (diode + RRAM on)
#             and a drain to ground (ASSUMED 2.4 Mohm, a bit harder than a line).
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import spice
from build import sigma

DEF = dict(Cc=4.5e-12, Cth=1e-12, Ctap=60e-15, vbase=0.2, Ron=2e6, Roff=200e6,
           rspread=0.10, Rdrain=2.4e6, load=10, Wf=1, Lf=0.5,
           latch=False, Wg=1, Lg=0.15, Cfb=0.5e-12)


def mismatch(rng, n):
    return dict(dd=rng.normal(0, sigma("n", 0.42, 1), n), rr=rng.normal(0, 1, n),
                df=rng.normal(0, sigma("p", 1, 0.5)), dg=rng.normal(0, sigma("n", 1, 0.15)))


def zero(n):
    return dict(dd=np.zeros(n), rr=np.zeros(n), df=0.0)


def common(p):
    return f"Vdd vdd 0 1.8\nVbase vbase 0 {p['vbase']}\n"


def neuron(tag, p, mm, inputs, on):
    s = []
    for i, (src, o) in enumerate(zip(inputs, on)):
        R = (p["Ron"] if o else p["Roff"]) * (1 + p["rspread"] * mm["rr"][i])
        s.append(f"Vi{tag}_{i} in{tag}_{i} 0 {src}")
        if p.get("diode", True):
            s.append(f"Xd{tag}_{i} in{tag}_{i} in{tag}_{i} m{tag}_{i} 0 nmos W=0.42 L=1 dvt={mm['dd'][i]:.5g}")
            s.append(f"Rr{tag}_{i} m{tag}_{i} core{tag} {R:.4g}")
        else:
            # v7: the line is ONLY the on/off switch (two-state resistance), no diode
            s.append(f"Rr{tag}_{i} in{tag}_{i} core{tag} {R:.4g}")
    s.append(f"Cc{tag} core{tag} 0 {p['Cc']}")
    s.append(f".ic v(core{tag})=0")
    # 3 threshold
    series = p.get("series_th", False)
    if series:
        # threshold cap IN SERIES between the core and the hillock's input u.
        # u = core - (charge on the cap). Base voltage = the first inverter's
        # N-transistor source. The tap pulls charge out of u on each fire.
        s.append(f"Cth{tag} core{tag} u{tag} {p['Cth']}")
        s.append(f".ic v(u{tag})=0")
        if p["Ctap"] > 0 or p.get("valves"):
            # the tap's 2 one-way valves; with Ctap=0 and valves=True only the
            # valves are kept (they clip the dip below ground after each spike)
            if p["Ctap"] > 0:
                s.append(f"Ctap{tag} out{tag} x{tag} {p['Ctap']}")
            s.append(f"XD1{tag} u{tag} u{tag} x{tag} 0 nmos W=0.42 L=0.5")
            s.append(f"XD2{tag} x{tag} x{tag} 0 0 nmos W=0.42 L=0.5")
    else:
        s.append(f"Cth{tag} th{tag} vbase {p['Cth']}")
        s.append(f".ic v(th{tag})={p['vbase']}")
    if p["Ctap"] > 0 and not series:
        s.append(f"Ctap{tag} out{tag} x{tag} {p['Ctap']}")
        s.append(f"XD1{tag} x{tag} x{tag} th{tag} 0 nmos W=0.42 L=0.5")
        s.append(f"XD2{tag} 0 0 x{tag} 0 nmos W=0.42 L=0.5")
    if p.get("latch") == "none":
        pass   # no firing part (used only to measure the core's ceiling)
    elif p.get("latch") == "hillock":
        # 4 firing part = Mead's axon hillock (leo OK'd 2026-12-12 15:33):
        #   inverter 1 (P + N): its N transistor sits on the THRESHOLD wire,
        #     so it flips when the core gets ~a transistor threshold above it
        #   inverter 2 (P + N): makes the clean spike (0 -> 1.8 V)
        #   feedback cap Cfb from spike back to core: the snap (positive feedback)
        #   reset transistor (N), gate = spike: dumps the core onto the output wire
        inp = f"u{tag}" if series else f"core{tag}"
        src = p.get("base_node", "vbase") if series else f"th{tag}"
        s.append(f"Xa1p{tag} a{tag} {inp} vdd vdd pmos W=0.42 L=2")
        s.append(f"Xa1n{tag} a{tag} {inp} {src} 0 nmos W=0.42 L=1 dvt={mm['df']:.5g}")
        s.append(f"Xa2p{tag} spk{tag} a{tag} vdd vdd pmos W=0.84 L=0.15")
        s.append(f"Xa2n{tag} spk{tag} a{tag} 0 0 nmos W=0.42 L=0.15")
        s.append(f"Cfb{tag} spk{tag} core{tag} {p['Cfb']}")
        s.append(f"Xrs{tag} core{tag} spk{tag} out{tag} 0 nmos W={p['Wg']} L={p['Lg']}")
    elif p.get("latch"):
        # 4 firing part, 2 transistors (leo OK'd 2026-12-12 15:25):
        #   TRIGGER: P transistor (own well tied to the core): opens when the core
        #            gets ~0.45 V above the threshold wire, and charges the tiny
        #            gate wire g of the GATE transistor from the core.
        #   GATE:    N transistor from core to output wire. Once g is charged it
        #            stays on by itself (g has no path down) until the core has
        #            emptied; g then sinks back through the trigger's own well.
        s.append(f"Xf{tag} g{tag} th{tag} core{tag} core{tag} pmos W={p['Wf']} L={p['Lf']} dvt={mm['df']:.5g}")
        s.append(f"Xg{tag} core{tag} g{tag} out{tag} 0 nmos W={p['Wg']} L={p['Lg']} dvt={mm.get('dg', 0):.5g}")
        s.append(f".ic v(g{tag})=0")
    else:
        # 4 firing transistor (body tied to vdd, as every P transistor here)
        s.append(f"Xf{tag} out{tag} th{tag} core{tag} vdd pmos W={p['Wf']} L={p['Lf']} dvt={mm['df']:.5g}")
    # 5 output: next neurons' lines (load lines in parallel) + drain
    n = p["load"]
    if p.get("diode", True):
        s.append(f"Xld{tag} out{tag} out{tag} o2{tag} 0 nmos W={0.42*n:.4g} L=1")
        s.append(f"Rln{tag} o2{tag} c2{tag} {p['Ron']/n:.4g}")
    else:
        # v7: next neurons' input lines are switches only (no diode)
        s.append(f"Rln{tag} out{tag} c2{tag} {p['Ron']/n:.4g}")
    s.append(f"Cn{tag} c2{tag} 0 {p['Cc']*n:.4g}")
    s.append(f".ic v(c2{tag})=0")
    s.append(f"Vdr{tag} out{tag} dr{tag} 0")
    s.append(f"Rdr{tag} dr{tag} 0 {p['Rdrain']}")
    return "\n".join(s) + "\n"


def run(name, body, tstop, vecs, step="10n"):
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    return spice.run(name, body, f"tran {step} {tstop} 0 {step}\nwrdata OUT " + " ".join(vecs))
