# draw_schematic_v7.py : the current PROPOSED neuron (2026-12-12 16:09), not yet
# simulated in this exact form. Output: results/neuron_schematic_v7.png
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Circle

fig, ax = plt.subplots(figsize=(17, 10))
ax.set_xlim(0, 170); ax.set_ylim(0, 100); ax.axis("off")
BL, RED, GR, OR, PU, GY = "#1f4e9c", "#b3261e", "#2e7d32", "#c96a00", "#6a1b9a", "#555"


def w(xs, ys, c="k", lw=1.8):
    ax.plot(xs, ys, color=c, lw=lw, solid_capstyle="round")


def dot(x, y, c="k"):
    ax.plot(x, y, "o", color=c, ms=5.5)


def txt(x, y, s, size=10, c="k", ha="center", va="center", bold=False):
    ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, weight="bold" if bold else "normal")


def gnd(x, y, c="k"):
    w([x, x], [y, y - 1], c); w([x - 2, x + 2], [y - 1, y - 1], c)
    w([x - 1.2, x + 1.2], [y - 1.6, y - 1.6], c); w([x - 0.5, x + 0.5], [y - 2.2, y - 2.2], c)


def vcap(x, ytop, ybot, c, label=None, side="right"):
    m = (ytop + ybot) / 2
    w([x, x], [ytop, m + 0.6], c); w([x, x], [m - 0.6, ybot], c)
    w([x - 2.2, x + 2.2], [m + 0.6, m + 0.6], c, 2.6); w([x - 2.2, x + 2.2], [m - 0.6, m - 0.6], c, 2.6)
    if label:
        txt(x + (3 if side == "right" else -3), m, label, 9, c, ha="left" if side == "right" else "right", bold=True)


def hcap(x1, x2, y, c, label=None):
    m = (x1 + x2) / 2
    w([x1, m - 0.6], [y, y], c); w([m + 0.6, x2], [y, y], c)
    w([m - 0.6, m - 0.6], [y - 2.2, y + 2.2], c, 2.6); w([m + 0.6, m + 0.6], [y - 2.2, y + 2.2], c, 2.6)
    if label:
        txt(m, y + 4, label, 9, c, bold=True)


def resistor(x1, x2, y, c, label=None):
    n = 6; xs = [x1]; ys = [y]
    step = (x2 - x1) / (n * 2)
    for k in range(n * 2):
        xs.append(x1 + (k + 1) * step); ys.append(y + (1.2 if k % 2 == 0 else -1.2))
    xs[-1] = x2; ys[-1] = y
    w(xs, ys, c, 2)
    if label:
        txt((x1 + x2) / 2, y + 3.2, label, 8.5, c, bold=True)


def vres(x, y1, y2, c):
    n = 6; xs = [x]; ys = [y1]
    step = (y2 - y1) / (n * 2)
    for k in range(n * 2):
        ys.append(y1 + (k + 1) * step); xs.append(x + (1.2 if k % 2 == 0 else -1.2))
    xs[-1] = x; ys[-1] = y2
    w(xs, ys, c, 2)


def inverter(x, y, c, label):
    ax.add_patch(Polygon([[x, y + 4], [x, y - 4], [x + 7, y]], closed=True, fc="white", ec=c, lw=2))
    ax.add_patch(Circle((x + 7.8, y), 0.8, fc="white", ec=c, lw=2))
    txt(x + 4, y - 6.5, label, 8, GY)


def valve(x, y, c, direction="down"):
    # diode triangle pointing in the flow direction
    if direction == "down":
        ax.add_patch(Polygon([[x - 1.8, y + 1.2], [x + 1.8, y + 1.2], [x, y - 1.2]], closed=True, fc=c, ec=c))
        w([x - 1.8, x + 1.8], [y - 1.2, y - 1.2], c, 2)


# ---------------- title
txt(85, 97, "ONE NEURON (proposed v7, not yet simulated in this form)", 15, bold=True)
txt(85, 93.5, "Blue = 1 inputs    Red = 2 core    Green = 3 threshold    Orange = 4 firing    Purple = 5 output", 10, GY)

# ---------------- 1 inputs
CX = 48
ax.add_patch(Rectangle((2, 30), 40, 56, fill=False, ec=BL, lw=1.2, ls="--"))
txt(22, 83, "1  INPUTS  (x 100 lines)", 11, BL, bold=True)
for k, y in enumerate([74, 64, 54]):
    txt(4, y + 2.5, f"sender {k+1}", 8.5, BL, ha="left")
    w([4, 14], [y, y], BL)
    resistor(14, 30, y, BL, "RRAM (on / off)")
    w([30, CX], [y, y], BL)
    dot(CX, y, RED)
txt(22, 46, "...  x 100", 12, BL, bold=True)
txt(22, 38.5, "Sender wire: 0 V when quiet, higher when active.\nOn RRAM passes charge; off RRAM blocks it.\n"
              "Quiet senders on ON lines pull the core\ntoward 0 V: that IS the core's leak.", 8.5, BL)

# ---------------- 2 core
w([CX, CX], [28, 80], RED, 2.6)
txt(CX, 82.5, "CORE wire", 10, RED, bold=True)
w([CX, 56], [34, 34], RED); vcap(56, 34, 26, RED, "2  CORE CAP", side="right"); gnd(56, 26, RED)

# ---------------- 3 threshold (series cap) + tap
U = 84            # hillock input wire u
w([CX, 66], [64, 64], RED, 2.2)
hcap(66, 78, 64, GR, "3  THRESHOLD CAP (in series)")
w([78, U], [64, 64], GR, 2.2); dot(U, 64, GR)
txt(U + 2, 61.5, "u", 10, GR, bold=True)
# tap: valve 1 from u down to x, valve 2 from x down to ground, tap cap from x to output wire
w([U, U], [64, 50], GR)
valve(U, 47.5, GR, "down"); txt(U - 2.5, 47.5, "valve 1", 8.5, GR, ha="right")
w([U, U], [46.3, 40]); dot(U, 40, GR); txt(U - 2, 40, "x", 9, GR, ha="right", bold=True)
w([U, U], [40, 33.5], GR)
valve(U, 31, GR, "down"); txt(U - 2.5, 31, "valve 2", 8.5, GR, ha="right")
w([U, U], [29.8, 27]); gnd(U, 27, GR)
w([U, 104], [40, 40], GR)
hcap(104, 116, 40, GR, "TAP CAP")
w([116, 140], [40, 40], GR)
ax.add_patch(Rectangle((72, 22), 58, 24, fill=False, ec=GR, lw=1, ls=":"))
txt(108, 26, "3  leo's output tap: each fire pulls charge\nout of u, so the threshold steps up", 8.5, GR)

# ---------------- 4 axon hillock
ax.add_patch(Rectangle((88, 52), 44, 34, fill=False, ec=OR, lw=1.2, ls="--"))
txt(110, 83, "4  FIRING: axon hillock (5 transistors + 1 cap)", 10.5, OR, bold=True)
w([U, 93], [64, 64], GR, 2)
inverter(93, 64, OR, "inverter 1 (2 transistors)\nits tipping point = the base")
w([101.6, 108], [64, 64], OR)
inverter(108, 64, OR, "inverter 2\n(2 transistors)")
w([116.6, 126], [64, 64], OR, 2.2); dot(126, 64, OR); txt(121, 67.5, "spike", 9.5, OR, bold=True)
# feedback cap from spike back to core (top)
w([126, 126], [64, 78], OR); w([126, 112], [78, 78], OR)
hcap(100, 112, 78, OR, None); txt(106, 74.3, "FEEDBACK CAP (the snap)", 8.5, OR, bold=True)
w([100, CX], [78, 78], OR); dot(CX, 78, RED)
# reset transistor: core -> output wire, gate = spike
w([CX, CX], [28, 16], RED, 2.2)
ax.add_patch(FancyBboxPatch((52, 12.5), 20, 7, boxstyle="round,pad=0.3", fc="white", ec=OR, lw=1.8))
txt(62, 17.2, "RESET transistor (N)", 9, OR, bold=True); txt(62, 14.3, "gate = spike", 8, GY)
w([CX, 52], [16, 16], RED, 2.2)
w([126, 126], [64, 56]); w([126, 136], [56, 56], OR); w([136, 136], [56, 6], OR, 1.4)
w([136, 62], [6, 6], OR, 1.4); w([62, 62], [6, 12.2], OR, 1.4)
txt(100, 7.8, "spike opens the reset", 8.5, OR)

# ---------------- 5 output
w([72.3, 140], [16, 16], PU, 2.6)
txt(106, 18.5, "5  OUTPUT wire (0 V when quiet): the core's own charge", 9.5, PU, bold=True)
w([140, 140], [16, 40], PU, 2.2); dot(140, 40, PU); dot(140, 16, PU)
w([140, 160], [40, 40], PU, 2.2)
ax.annotate("", xy=(168, 40), xytext=(160, 40), arrowprops=dict(arrowstyle="->", color=PU, lw=2.5))
txt(155, 46, "to the next neurons'\ninput lines (their RRAM)", 9.5, PU, bold=True)
w([140, 152], [16, 16], PU); vres(152, 16, 6, PU); gnd(152, 6, PU)
txt(155, 11, "DRAIN\nto ground", 9, PU, bold=True, ha="left")

plt.savefig("results/neuron_schematic_v7.png", dpi=130, bbox_inches="tight")
print("saved")
