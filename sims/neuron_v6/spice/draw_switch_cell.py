# draw_switch_cell.py : one switch cell (leo's capacitor switch, mirrored polarity)
# plus the parts shared by the whole neuron. Output: results/switch_cell.png
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "cell"))
import cell as C
P = C.CDEF
fig, ax = plt.subplots(figsize=(18, 11))
ax.set_xlim(0, 180); ax.set_ylim(0, 110); ax.axis("off")
K = "k"; BL = "#1f4e9c"; RD = "#b3261e"
def w(xs, ys, c=K, lw=1.6): ax.plot(xs, ys, color=c, lw=lw, solid_capstyle="round")
def dot(x, y): ax.plot(x, y, "o", color=K, ms=5)
def txt(x, y, s, size=10, c=K, ha="center", va="center", bold=False):
    ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, weight="bold" if bold else "normal")
def gnd(x, y):
    w([x, x], [y, y - 1.2]); w([x - 1.8, x + 1.8], [y - 1.2, y - 1.2]); w([x - 1.1, x + 1.1], [y - 1.8, y - 1.8]); w([x - .4, x + .4], [y - 2.4, y - 2.4])
def vdd(x, y): w([x, x], [y, y + 1]); w([x - 1.8, x + 1.8], [y + 1, y + 1]); txt(x, y + 2.4, "1.8 V", 8)
def box(x, y, wd, ht, c, label):
    ax.add_patch(FancyBboxPatch((x, y), wd, ht, boxstyle="round,pad=0.4,rounding_size=2", fc=c, ec="none", alpha=0.3))
    txt(x + wd / 2, y + ht - 2.2, label, 11, bold=True)
def cap(x, ytop, label):
    w([x, x], [ytop, ytop - 2.4]); w([x - 2, x + 2], [ytop - 2.4] * 2, lw=2.6); w([x - 2, x + 2], [ytop - 3.4] * 2, lw=2.6)
    w([x, x], [ytop - 3.4, ytop - 5]); gnd(x, ytop - 5); txt(x + 2.8, ytop - 2.9, label, 9, ha="left", bold=True)
def fet(x, y, p, side, name, gate=None):
    w([x, x], [y + 3, y + 1.6]); w([x, x], [y - 3, y - 1.6])
    w([x, x + side * 1.2], [y + 1.6] * 2); w([x, x + side * 1.2], [y - 1.6] * 2)
    w([x + side * 1.2] * 2, [y - 1.9, y + 1.9], lw=2.2); w([x + side * 2.0] * 2, [y - 1.9, y + 1.9], lw=2.2)
    g0 = x + side * 2.0
    if p:
        ax.add_patch(Circle((g0 + side * 0.6, y), 0.55, fc="white", ec=K, lw=1.4)); g0 += side * 1.2
    gx = x + side * 4.2; w([g0, gx], [y, y])
    txt(x - side * 1.2, y + 0.2, name, 8.5, ha="right" if side == 1 else "left")
    if gate: txt(gx + side * 0.6, y, gate, 8.5, ha="left" if side == 1 else "right", c=BL)
    return gx, y

box(2, 10, 128, 90, "#ffe066", "ONE switch cell (x100 per neuron): 7 transistors + 1 cap")
box(134, 10, 44, 90, "#8ab4f8", "Shared by the whole neuron")

# sender line and line transistor
txt(5, 88, "sender\n(0 V quiet / 1.8 V active)", 9, ha="left")
w([16, 30], [86, 86]); w([30, 30], [86, 84])
fet(30, 81, True, 1, "LINE", None)        # pFET, top = source (sender), bottom = drain
w([30, 30], [78, 70]); w([30, 18], [70, 70]); txt(17, 70, "to neuron\ninput n1", 9, ha="right", c=RD, bold=True)
txt(37, 84.5, "barely on when gate = feed level", 8, ha="left", c="#555")
# gate of line -> M
w([34.2, 40, 40], [81, 81, 60]); dot(40, 60)
# memory node M bus
w([12, 100], [60, 60], lw=2.4); txt(13, 62, "M (memory node)", 10, ha="left", bold=True)
cap(14, 60, f"Cm {P['Cm']*1e15:.0f} fF")
# standing draw pFET from 1.8 V into M
vdd(54, 80); fet(54, 74, True, 1, "DRAW", f"vlkf {P['vlkf']} V"); w([54, 54], [71, 60]); dot(54, 60)
# latch: inverter M -> Mb (powered 1.8 V .. F), feed gate nFET M -> F gate Mb
vdd(78, 92); fet(78, 86, True, -1, "INV p"); w([78, 78], [83, 78]); dot(78, 78)
w([78, 78], [78, 74]); fet(78, 71, False, -1, "INV n"); w([78, 78], [68, 64]); txt(79, 64.5, "F", 9, ha="left", c=RD, bold=True)
w([73.8, 70, 70, 73.8], [86, 86, 71, 71]); w([70, 70], [71, 60]); dot(70, 60)
w([78, 96], [78, 78]); txt(88, 80, "Mb", 10, bold=True)
fet(100, 50, False, -1, "FEED GATE"); w([95.8, 94, 94, 96], [50, 50, 78, 78]); w([100, 100], [53, 60]); dot(100, 60)
w([100, 100], [47, 22])
# drip: M -> d1 (gate sender) -> d2 (gate spk) -> F
fet(24, 48, False, -1, "DRIP 1", "sender"); w([24, 24], [51, 60]); dot(24, 60)
w([24, 24], [45, 40]); fet(24, 37, False, -1, "DRIP 2", "spike pulse"); w([24, 24], [34, 22])
txt(30, 42, "pulls M toward ON only when\ninput active AND spike; an ON cell\nis already at F, so it gets nothing", 8, ha="left", c="#555")
# feed line F bus
w([24, 176], [22, 22], lw=2.8, c=RD); txt(60, 19.5, "F = shared feed line (= the ON level of every switch)", 10, c=RD, bold=True)
# shared: feed source
fet(150, 32, False, 1, "FEED", "vfb (current limit)"); w([150, 150], [29, 22]); dot(150, 22)
w([150, 150], [35, 40]); txt(150, 41.5, f"von {P['von']} V", 9)
# shared: spike inverter
vdd(152, 82); fet(152, 76, True, -1, "p"); w([152, 152], [73, 68]); fet(152, 65, False, -1, "n"); w([152, 152], [62, 58]); gnd(152, 58)
w([147.8, 145, 145, 147.8], [76, 76, 65, 65]); w([145, 140], [70.5, 70.5]); txt(139.5, 70.5, "/REQ", 9, ha="right", c=RD, bold=True)
w([152, 162], [70.5, 70.5]); dot(152, 70.5); txt(163, 70.5, "spike pulse\n(0 / 1.8 V)", 9, ha="left", bold=True)
txt(156, 50, "clean spike for the drip:\n/REQ through one inverter", 8.5, c="#555")
txt(90, 105, "Switch cell on Indiveri's neuron: line + memory node + latch + standing draw + feed + drip", 13, bold=True)
txt(90, 5, f"Line pFET W {P['Wl']} x L {P['Ll']} um; latch, feed gate W 0.42 x L 1; draw W 0.42 x L {P['Llk']}; drip W {P['Wd']} x L 1 and {P['Ld']}; "
    f"feed nFET W 0.42 x L 4.  ON: M = F (~{P['von']} V).  OFF: M = 1.8 V.", 9.5)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "switch_cell.png")
fig.savefig(out, dpi=130, bbox_inches="tight"); print(out)
