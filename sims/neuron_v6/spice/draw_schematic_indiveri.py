# draw_schematic_indiveri.py : Indiveri's DPI adaptive neuron (Chicca et al. 2014,
# Fig. 2) with its input current replaced by leo's 100 switch lines.
# Output: results/neuron_schematic_indiveri.png
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "indiveri"))
import indiveri as I
P = I.DEF

fig, ax = plt.subplots(figsize=(20, 11))
ax.set_xlim(0, 200); ax.set_ylim(0, 110); ax.axis("off")
K = "k"

def w(xs, ys, c=K, lw=1.6):
    ax.plot(xs, ys, color=c, lw=lw, solid_capstyle="round")
def dot(x, y):
    ax.plot(x, y, "o", color=K, ms=5)
def txt(x, y, s, size=10, c=K, ha="center", va="center", bold=False):
    ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, weight="bold" if bold else "normal")
def gnd(x, y):
    w([x, x], [y, y - 1.2]); w([x - 1.8, x + 1.8], [y - 1.2, y - 1.2])
    w([x - 1.1, x + 1.1], [y - 1.8, y - 1.8]); w([x - 0.4, x + 0.4], [y - 2.4, y - 2.4])
def vdd(x, y):
    w([x, x], [y, y + 1]); w([x - 1.8, x + 1.8], [y + 1, y + 1]); txt(x, y + 2.4, "Vdd", 8)
def box(x, y, wd, ht, c, label):
    ax.add_patch(FancyBboxPatch((x, y), wd, ht, boxstyle="round,pad=0.4,rounding_size=2", fc=c, ec="none", alpha=0.35))
    txt(x + wd / 2, y + ht - 2, label, 11, bold=True)
def cap(x, ytop, label):
    w([x, x], [ytop, ytop - 2.4]); w([x - 2, x + 2], [ytop - 2.4, ytop - 2.4], lw=2.6)
    w([x - 2, x + 2], [ytop - 3.4, ytop - 3.4], lw=2.6); w([x, x], [ytop - 3.4, ytop - 5]); gnd(x, ytop - 5)
    txt(x + 2.8, ytop - 2.9, label, 9, ha="left", bold=True)
def fet(x, y, p, side, name, gate=None):
    """transistor centred at (x,y); terminals at (x, y+3) top and (x, y-3) bottom.
    side=-1 gate on the left, +1 right. Returns gate wire end point."""
    w([x, x], [y + 3, y + 1.6]); w([x, x], [y - 3, y - 1.6])
    w([x, x + side * 1.2], [y + 1.6, y + 1.6]); w([x, x + side * 1.2], [y - 1.6, y - 1.6])
    w([x + side * 1.2] * 2, [y - 1.9, y + 1.9], lw=2.2)
    w([x + side * 2.0] * 2, [y - 1.9, y + 1.9], lw=2.2)
    g0 = x + side * 2.0
    if p:
        ax.add_patch(Circle((g0 + side * 0.6, y), 0.55, fc="white", ec=K, lw=1.4)); g0 += side * 1.2
    gx = x + side * 4.2
    w([g0, gx], [y, y])
    txt(x - side * 1.2, y + 0.2, name, 8.5, ha="right" if side == 1 else "left")
    if gate:
        txt(gx + side * 0.6, y, gate, 8.5, ha="left" if side == 1 else "right", c="#1f4e9c")
    return gx, y

# ---------------- blocks ----------------
box(2, 8, 50, 92, "#ffe066", "Input (leo's lines) + leak")
box(56, 8, 44, 92, "#7fd88a", "Adaptation  MG1-MG6")
box(104, 8, 40, 92, "#f28b82", "Spike: positive feedback  MA1-MA6")
box(148, 8, 50, 92, "#8ab4f8", "Reset + refractory  MR1-MR6")

VM = 30  # vmem bus height
# ---------------- input lines ----------------
def res(x1, x2, y, label):
    n = 8; xs = [x1]; ys = [y]; st = (x2 - x1) / n
    for k in range(n):
        xs.append(x1 + (k + 1) * st); ys.append(y + (0.9 if k % 2 == 0 else -0.9))
    xs[-1] = x2; ys[-1] = y; w(xs, ys, lw=1.8)
    txt((x1 + x2) / 2, y + 2, label, 8)
for i, y in enumerate([88, 81, 70]):
    lab = ["sender 1", "sender 2", "sender 100"][i]
    txt(5, y, lab, 8.5, ha="left")
    w([14, 16], [y, y]); res(16, 26, y, "switch 1, 2 ... 100" if i == 0 else "")
    w([26, 34], [y, y])
txt(21, 76, "...", 14)
w([34, 34], [70, 88]); dot(34, 81); dot(34, 70)
txt(5, 93, "sender: 0 V quiet, 1.8 V active", 8.5, ha="left", c="#b3261e")
txt(5, 65.5, f"switch ON {P['Ron']/1e9:.0f} GΩ, OFF {P['Roff']/1e9:.0f} GΩ", 8.5, ha="left", c="#b3261e")
w([34, 34], [70, 60]); dot(34, 60); txt(35, 61.5, "n1", 9, ha="left", bold=True)
w([14, 44], [60, 60])
# ML1 (left) and ML2 (right) pFETs, sources at n1
w([14, 14], [60, 55]); g = fet(14, 52, True, -1, "ML1", None); txt(9.5, 50, "Vthr", 8.5, c="#1f4e9c", ha="right")
w([14, 14], [49, 44]); gnd(14, 44)
w([44, 44], [60, 55]); g = fet(44, 52, True, 1, "ML2")
w([48.2, 48.2], [52, 46]); w([44, 44], [49, 40]); w([44, 48.2], [46, 46]); dot(44, 46)
w([44, 44], [40, VM]); dot(44, VM)
g = fet(30, 20, False, -1, "ML3", "Vlk"); w([30, 30], [23, VM]); dot(30, VM); w([30, 30], [17, 14]); gnd(30, 14)
cap(40, VM, "Cmem"); dot(40, VM)
w([30, 196], [VM, VM], lw=2.4); txt(50, VM + 1.8, "vmem (membrane)", 10, ha="left", bold=True)

# ---------------- adaptation ----------------
vdd(66, 94); fet(66, 88, True, 1, "MG1", "/REQ")
w([66, 66], [85, 82]); fet(66, 79, True, 1, "MG2", "Vahp"); w([66, 66], [76, 72])
w([60, 76], [72, 72]); dot(66, 72); txt(67, 73.5, "I_Ca", 8.5, ha="left")
w([60, 60], [72, 69]); fet(60, 66, True, -1, "MG3", "Vthrahp"); w([60, 60], [63, 60]); gnd(60, 60)
w([76, 76], [72, 69]); fet(76, 66, True, 1, "MG4"); w([80.2, 80.2], [66, 58]); w([76, 76], [63, 52])
w([76, 80.2], [58, 58]); dot(76, 58); txt(77, 55, "VP", 10, ha="left", bold=True)
w([76, 92], [52, 52]); dot(76, 52)
cap(92, 52, "C_P")
fet(76, 45, False, 1, "MG5", "Vlkahp"); w([76, 76], [48, 52]); w([76, 76], [42, 40]); gnd(76, 40)
fet(64, 22, False, 1, "MG6"); w([68.2, 70, 70], [22, 22, 52]); w([70, 76], [52, 52]); dot(70, 52)
w([64, 64], [25, VM]); dot(64, VM); w([64, 64], [19, 15]); gnd(64, 15); txt(57, 25.5, "I_ahp", 8.5)

# ---------------- positive feedback ----------------
vdd(112, 94); vdd(134, 94)
fet(112, 88, True, 1, "MA5"); fet(134, 88, True, -1, "MA1")
w([116.2, 129.8], [88, 88]); w([129.8, 129.8], [88, 83.5]); w([134, 129.8], [83.5, 83.5]); dot(134, 83.5)
w([112, 112], [85, 82]); fet(112, 79, True, 1, "MA6", "/REQ"); w([112, 112], [76, VM]); dot(112, VM)
txt(110.5, 60, "I_a", 9, ha="right")
w([134, 134], [85, 62]); fet(134, 59, True, -1, "MA2"); w([134, 134], [56, 52]); dot(134, 52)
w([134, 140], [52, 52]); txt(140.5, 52, "/REQ", 10, ha="left", bold=True, c="#b3261e")
w([134, 134], [52, 48]); fet(134, 45, False, -1, "MA3")
w([129.8, 126, 126, 129.8], [59, 59, 45, 45]); w([126, 126], [45, VM]); dot(126, VM)
w([134, 134], [42, 39]); dot(134, 39); fet(134, 22, False, -1, "MA4"); w([134, 134], [39, 25])
w([129.8, 128, 128], [22, 22, 34]); w([128, 134], [34, 34]); dot(134, 34)
w([134, 134], [19, 15]); gnd(134, 15)

# ---------------- reset ----------------
vdd(164, 94); fet(164, 88, True, 1, "MR1", "/ACK = /REQ")
w([164, 164], [85, 82]); fet(164, 79, True, 1, "MR2"); w([168.2, 168.2], [79, 74]); w([164, 168.2], [74, 74])
w([164, 164], [76, 72]); dot(164, 74)
fet(164, 69, True, -1, "MR3"); w([164, 164], [66, 62])
w([159.8, 157, 157, 159.8], [69, 69, 55, 55]); txt(154, 62, "/REQ", 10, ha="right", bold=True, c="#b3261e")
w([157, 154.5], [62, 62])
w([164, 164], [62, 58]); fet(164, 55, False, -1, "MR4"); dot(164, 62)
w([164, 184], [62, 62]); txt(178, 64, "VR", 10, bold=True); cap(186, 62, "C_R"); w([184, 186], [62, 62])
w([164, 164], [52, 48]); fet(164, 45, False, 1, "MR5", "Vref"); w([164, 164], [42, 39]); gnd(164, 39)
fet(190, 22, False, -1, "MR6"); w([190, 190], [25, VM]); dot(190, VM); w([190, 190], [19, 15]); gnd(190, 15)
w([185.8, 180, 180, 175, 175, 164], [22, 22, 26, 26, 62, 62]); txt(181.5, 16.5, "I_r", 9)

txt(100, 106, "Indiveri's DPI adaptive neuron (Chicca, Stefanini, Bartolozzi & Indiveri 2014, Fig. 2) "
    "with ONLY the input changed to leo's switch lines", 13, bold=True)
txt(100, 3, f"Supply 1.8 V.  Cmem {P['Cmem']*1e15:.0f} fF, C_P {P['Cp']*1e15:.0f} fF, C_R {P['Cr']*1e15:.0f} fF.  "
    f"Vthr {P['vthr']} V, Vlk {P['vlk']} V, Vahp {P['vahp']} V, Vthrahp {P['vthrahp']} V, Vlkahp {P['vlkahp']} V, "
    f"Vref {P['vref']} V.  All transistors W {P['W']} um, L {P['L']} um (sky130 1.8 V).", 9.5)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "neuron_schematic_indiveri.png")
fig.savefig(out, dpi=130, bbox_inches="tight")
print(out)
