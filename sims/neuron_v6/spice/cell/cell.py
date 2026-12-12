# cell.py : leo's capacitor switch cell (one per input line), MIRRORED polarity
# (pFET line transistor) because an nFET line lets quiet ON lines pull uA out of the
# neuron (measured in cell/line_in_neuron.py: the neuron then fires only if EVERY on
# line is active).
#
# Per cell (7 transistors + 1 cap):
#   line      pFET  sender -> n1, gate = memory node M.  ON: M at feed level (~1.1 V),
#                   barely on.  OFF: M at 1.8 V, shut.  One-way: a quiet sender (0 V)
#                   can't pull current back out of n1.
#   latch     inverter (2T, powered between 1.8 V and the feed line F): M -> Mb
#             feed gate nFET M -> F, gate Mb: ON cell's M is tied to F; OFF cell is cut off.
#   draw      tiny pFET from 1.8 V into M (bias vlkf): ON cells draw it from the feed
#             (this is what makes the budget real); OFF cells are held firmly at 1.8 V.
#   drip      2 nFETs in series, M -> the feed reference rail von (an ON cell already sits at ~von, so it gets ~nothing): gate 1 = the input line, gate 2 = the
#             neuron's spike pulse. Pulls M toward ON only when input active AND spike.
#             One-way: it can only pull M down (toward ON), never drain it the other way.
#   Cm        memory cap on M.
# Per neuron (shared): feed line F held at von by a current-limited nFET (gate vfb);
# spike pulse = /REQ through one inverter (2T) so the drip sees a clean 0 / 1.8 V pulse.
import numpy as np, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import spice

CDEF = dict(Wl=0.42, Ll=4.0, Cm=50e-15, Lfg=1.0, Llk=4.0, Wd=0.42, Ld=20.0, Win=0.42, Linp=1.0, Wd3=0.42, block=1, vdrip=0.6, von=1.06, vfb=1.7, vlkf=1.3)

def cell(tag, sender, n1, F, spk, p, rng=None):
    def d(kind, W, L):
        if rng is None:
            return 0.0
        s = spice.NFET_SLOPE if kind == "n" else spice.PFET_SLOPE
        return rng.normal(0, s / np.sqrt(W * L))
    M, Mb, x, y, z = f"m{tag}", f"mb{tag}", f"x{tag}", f"y{tag}", f"z{tag}"
    W = 0.42
    L = [
        f"Xline{tag} {n1} {M} {sender} vdd pmos W={p['Wl']} L={p['Ll']} dvt={d('p', p['Wl'], p['Ll']):.5f}",
        f"Xinp{tag} {Mb} {M} vdd vdd pmos W={W} L={p['Linp']} dvt={d('p', W, p['Linp']):.5f}",
        f"Xinn{tag} {Mb} {M} {F} 0 nmos W={p['Win']} L=1 dvt={d('n', p['Win'], 1):.5f}",
        f"Xfg{tag} {M} {Mb} {F} 0 nmos W={W} L={p['Lfg']} dvt={d('n', W, p['Lfg']):.5f}",
        f"Xlk{tag} {M} vlkf vdd vdd pmos W={W} L={p['Llk']} dvt={d('p', W, p['Llk']):.5f}",
        # growth drip: d2 (gate = clean spike, at the memory capacitor end) -> d1 (gate = input line)
        # -> [block d3, gate = memory capacitor] -> growth drip rail vdrip
        f"Xd2{tag} {M} {spk} {x} 0 nmos W={p['Wd']} L={p['Ld']} dvt={d('n', p['Wd'], p['Ld']):.5f}",
        f"Xd1{tag} {x} {sender} {z if p['block'] == 1 else 'vonr'} 0 nmos W={p['Wd']} L=1 dvt={d('n', p['Wd'], 1):.5f}",
    ]
    if p["block"] == 1:      # nFET, gate = M, at the rail end
        L.append(f"Xd3{tag} {z} {M} vdrip 0 nmos W={p['Wd3']} L=1 dvt={d('n', p['Wd3'], 1):.5f}")
    if p["block"] == 3:      # pFET, gate = Mb, at the memory-node end: open while OFF (Mb low), shut once ON (Mb high)
        L.append(f"Xd3{tag} {M} {Mb} {y} vdd pmos W={p['Wd3']} L=1 dvt={d('p', p['Wd3'], 1):.5f}")
    L += [
        f"Cm{tag} {M} 0 {p['Cm']}",
    ]
    return "\n".join(L)

def feed(tag, F, p, rng=None):
    """shared feed line F: held at von through a current-limited nFET (gate vfb)."""
    return f"Xfeed{tag} {F} vfb von 0 nmos W=0.42 L=4"

def spike_inv(reqb, spk):
    """per-neuron inverter: /REQ -> clean 0 / 1.8 V spike pulse spk."""
    return f"Xspp {spk} {reqb} vdd vdd pmos W=0.42 L=1\nXspn {spk} {reqb} 0 0 nmos W=0.42 L=1"

def globals_(p):
    return f"Vvdrip vdrip 0 {p['vdrip']}\nVvonr vonr 0 {p['von']}\nVvon von 0 {p['von']}\nVvfb vfb 0 {p['vfb']}\nVvlkf vlkf 0 {p['vlkf']}"

def ic(tag, on, p):
    return f"v(m{tag})={p['von'] if on else 1.8} v(mb{tag})={1.8 if on else p['von']}"
