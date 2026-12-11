# chip.py : the pieces parts 2 and 3 share: the flash cell's "program and
# verify" table, and a function that writes out one whole neuron (its column
# of cells, the two column regulators and the neuron circuit) as SPICE text.

import numpy as np
import spice

VDD = 1.8
VREF = 0.5          # column voltage (and "input 0")
VSCALE = 0.1        # 0.1 V of row voltage = input 1.0
VREAD = 1.5         # flash read voltage on the word lines

# ---------------------------------------------------------------------------
# Step 1: "program and verify" table. How much current does one flash cell
# pass at full input, for each stored charge (threshold shift)?
# ---------------------------------------------------------------------------
body = f"""
Vr row 0 {VREF + VSCALE}
Vc col 0 {VREF}
Vg g 0 {VREAD}
Xcell row col g cell
"""
d = spice.run("part2_cell_table", body, "dc Vg 0.3 %g 0.005\nwrdata OUT i(Vc)" % VREAD)
shift_table = VREAD - d["v-sweep"]          # threshold shift
i_table = np.abs(d["i(vc)"])                # current at full input
I_MAX = i_table[shift_table.argmin()]       # unshifted cell = weight 2
I_UNIT = I_MAX / 2                          # weight 1 x input 1
INFO = ("One cell at full input: %.0f nA unshifted (= weight 2). Weight 1 = %.0f nA." % (I_MAX * 1e9, I_UNIT * 1e9))

def shift_for_weight(w):
    # threshold shift that makes the cell carry |w| x I_UNIT at full input
    target = max(abs(w) * I_UNIT, 1e-13)
    order = np.argsort(i_table)
    return float(np.interp(np.log(target), np.log(i_table[order] + 1e-15), shift_table[order]))

R_OUT = VSCALE / I_UNIT          # Ohm's law: activation 1 -> 0.1 V
INFO += "\nOutput resistor %.0f kOhm (activation 1 = %.0f nA x R = 0.1 V)" % (R_OUT / 1e3, I_UNIT * 1e9)


def bias_lines(cf=10e-15, i_tail=0.5e-6):
    return f"""
Vdd vdd 0 {VDD}
Vref vref 0 {VREF}
Vrd vrd 0 {VREAD}
* bias for the amplifiers: {i_tail * 1e6:.1f} uA each
Ibp vbp 0 {i_tail}
Xbp vbp vbp vdd vdd pmos W=2 L=2
* clamp bias: the output can never pass I_UNIT (activation 1)
Icl vcl 0 {I_UNIT}
Xcl vcl vcl vdd vdd pmos W=2 L=4
"""


def neuron_lines(name, rows_in, w, out, mm=None, cf=10e-15):
    # rows_in: list of row wire names, w: weights (one per row)
    # mm: dict of random mismatch values (None = perfect transistors)
    mm = mm or {}
    lines = [f"* ---- neuron {name} ----"]
    for r, (row, wr) in enumerate(zip(rows_in, w)):
        sp = shift_for_weight(wr) if wr > 0 else 1.2     # plus cell (1.2 V shift = off)
        sm = shift_for_weight(wr) if wr < 0 else 1.2     # minus cell
        lines.append(f"Xp{name}_{r} {row} cp{name} vrd cell vt_shift={sp}")
        lines.append(f"Xm{name}_{r} {row} cm{name} vrd cell vt_shift={sm}")
    def m(k):
        return mm.get(k, 0.0)
    lines.append(f"Xrp{name} cp{name} gp{name} vref vdd 0 vbp colreg "
                 + " ".join(f"d{i}={m('rp%d' % i)}" for i in range(1, 6)) + f" ds={m('rps')}")
    lines.append(f"Xrm{name} cm{name} gm{name} vref vdd 0 vbp colreg "
                 + " ".join(f"d{i}={m('rm%d' % i)}" for i in range(1, 6)) + f" ds={m('rms')}")
    lines.append(f"Xn{name} gp{name} gm{name} {out} vref vdd 0 vbp vcl neuron Rout={R_OUT} Cf={cf} "
                 + " ".join(f"d{i}={m('n%d' % i)}" for i in range(1, 16)))
    return "\n".join(lines) + "\n"


def random_mismatch():
    # one random threshold shift per transistor, sized by W x L (see blocks.spice)
    mm = {}
    ota = [("p", 4, 1), ("p", 4, 1), ("n", 1, 2), ("n", 1, 2), ("p", 2, 2)]
    for side in ["rp", "rm"]:
        for i, (k, W, L) in enumerate(ota, 1):
            mm["%s%d" % (side, i)] = spice.mismatch(k, W, L)
        mm[side + "s"] = spice.mismatch("n", 2, 4)
    neu = [("n", 2, 4), ("p", 2, 4), ("p", 2, 4), ("n", 2, 4), ("n", 2, 4), ("n", 2, 4),
           ("p", 2, 4), ("n", 2, 4), ("p", 2, 4), ("n", 2, 4)] + ota
    for i, (k, W, L) in enumerate(neu, 1):
        mm["n%d" % i] = spice.mismatch(k, W, L)
    return mm


def row_sources(x):
    return "".join(f"Vin{r} row{r} 0 {VREF + VSCALE * xr}\n" for r, xr in enumerate(x))


def ideal(w, x):
    return float(np.clip(np.dot(w, x), 0, 1))


