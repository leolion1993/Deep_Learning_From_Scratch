# draw_schematic.py : draws the neuron circuit exactly as in lib/neuron.spice
# and build.py (default settings). Output: results/neuron_schematic.png
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

fig, ax = plt.subplots(figsize=(17, 10.5))
ax.set_xlim(0, 170); ax.set_ylim(0, 105); ax.axis("off")
BL, RED, GR, OR, GY = "#1f4e9c", "#b3261e", "#2e7d32", "#c96a00", "#555"


def w(xs, ys, c="k", lw=1.6):
    ax.plot(xs, ys, color=c, lw=lw, solid_capstyle="round")


def dot(x, y, c="k"):
    ax.plot(x, y, "o", color=c, ms=5)


def txt(x, y, s, size=10, c="k", ha="center", va="center", weight="normal"):
    ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, weight=weight)


def tbox(x, y, name, sub, c, wid=17, h=6):
    # a transistor drawn as a labeled box: (x, y) = center
    ax.add_patch(FancyBboxPatch((x - wid / 2, y - h / 2), wid, h, boxstyle="round,pad=0.3",
                                fc="white", ec=c, lw=1.8))
    txt(x, y + 1.2, name, 9.5, c, weight="bold")
    txt(x, y - 1.4, sub, 8, GY)


def cap(x, y, label, c="k", vertical=True):
    # capacitor between (x, y+2) and (x, y-2) with plates at y +- 0.6
    w([x, x], [y + 2.5, y + 0.6], c); w([x, x], [y - 0.6, y - 2.5], c)
    w([x - 2.2, x + 2.2], [y + 0.6, y + 0.6], c, 2.4); w([x - 2.2, x + 2.2], [y - 0.6, y - 0.6], c, 2.4)
    txt(x + 3, y, label, 9, c, ha="left")


def gnd(x, y):
    w([x, x], [y, y - 1]); w([x - 2, x + 2], [y - 1, y - 1]); w([x - 1.2, x + 1.2], [y - 1.6, y - 1.6])
    w([x - 0.5, x + 0.5], [y - 2.2, y - 2.2])


# ---------------- title
txt(85, 102, "ONE NEURON  (as simulated: SkyWater 130 nm, 1.8 V supply)", 15, weight="bold")
txt(85, 98.3, "Blue = input lines   Red = core   Green = threshold   Orange = comparator & output", 10, GY)

# ---------------- input line (one of 100)
ax.add_patch(Rectangle((2, 30), 44, 63, fill=False, ec=BL, lw=1.2, ls="--"))
txt(24, 90.5, "INPUT LINE  (x 100, all the same)", 11, BL, weight="bold")
txt(24, 87.2, "4 transistors per line", 9, GY)
txt(24, 83, "1.8 V supply", 9); w([24, 24], [81.8, 80]); w([20, 28], [81.8, 81.8], lw=2)
tbox(24, 76.5, "ON/OFF SWITCH", "P transistor, gate = stored bit", BL, 24)
w([24, 24], [73, 69.5])
tbox(24, 66, "CURRENT SOURCE", "P transistor, 2 x 4 um, ~16 nA", BL, 24)
txt(4, 66, "shared\nbias", 8, GY, ha="left")
w([24, 24], [62.5, 56]); dot(24, 56)
w([14, 34], [56, 56]); w([14, 14], [56, 52.5]); w([34, 34], [56, 52.5])
tbox(14, 49, "STEER IN", "on while signal", BL, 17)
tbox(34, 49, "STEER AWAY", "on while no signal", BL, 17)
w([34, 34], [45.5, 40]); txt(34, 38, "dump wire\n(0.3 V)", 8.5, GY)
w([14, 14], [45.5, 34]); w([14, 52], [34, 34], BL, 2)
txt(24, 31.8, "charge per line: 16 mV on the core\n(only if switch ON and signal)", 8.5, BL)

# ---------------- core
CX = 60
w([52, 60], [34, 34], RED, 2); dot(60, 34, RED)
w([CX, CX], [34, 70], RED, 2.2)
txt(CX + 1, 72.5, "CORE wire", 10.5, RED, weight="bold")
# core cap
w([CX, 54], [44, 44], RED); cap(54, 41.5, "", RED); gnd(54, 39)
txt(46, 41, "CORE CAP\n100 fF", 9, RED, weight="bold")
# reset
w([CX, 68], [44, 44], RED); w([68, 68], [44, 25.5], RED)
tbox(68, 22, "RESET", "N transistor, gate = FIRE", RED, 17); w([68, 68], [18.5, 16.5]); gnd(68, 16.5)
# leak bucket
w([CX, 64], [54, 54], RED)
ax.add_patch(Rectangle((64, 48.5), 21, 13.5, fill=False, ec=RED, lw=1, ls=":"))
txt(74.5, 60.5, "LEAK BUCKET", 9, RED, weight="bold")
txt(74.5, 57.5, "2 N switches + 11 fF cap", 8, GY)
txt(74.5, 54.5, "once per tick: share,\nthen empty to ground", 8, GY)
txt(74.5, 50.3, "core keeps ~0.92 / tick", 8, RED)

# ---------------- comparator
w([CX, 92], [70, 70], RED, 2.2)
ax.add_patch(Polygon([[92, 76], [92, 60], [106, 68]], closed=True, fc="white", ec=OR, lw=2))
txt(94, 72, "+", 13, OR); txt(94, 63.5, "-", 15, OR)
txt(99, 79.5, "COMPARATOR", 10.5, OR, weight="bold")
txt(99, 77, "9 transistors, 1 uA only while checking", 8, GY)
w([106, 112], [68, 68], OR, 2)
ax.add_patch(FancyBboxPatch((112, 64.5), 14, 7, boxstyle="round,pad=0.3", fc="white", ec=OR, lw=1.8))
txt(119, 69.2, "CHECK + LATCH", 8.5, OR, weight="bold"); txt(119, 66.3, "once per tick", 8, GY)
w([126, 166], [68, 68], OR, 2.4)
txt(148, 72, "FIRE  (the one output)", 11, OR, weight="bold")
ax.annotate("", xy=(170, 68), xytext=(165, 68), arrowprops=dict(arrowstyle="->", color=OR, lw=2.4))
w([131, 131], [68, 25], OR, 1.6); dot(131, 68, OR)
w([131, 68], [25, 25], OR, 1.4); txt(110, 22.8, "FIRE also opens RESET (core -> 0)", 8.5, OR)

# ---------------- threshold
TH = 89
w([92, TH], [63.5, 63.5], GR, 2.2); w([TH, TH], [63.5, 8], GR, 2.2)
txt(TH + 1.5, 47, "THRESHOLD\nwire", 10, GR, weight="bold", ha="left")
w([TH, 100], [40, 40], GR, 2); dot(TH, 40, GR)
cap(100, 36.5, "THRESHOLD CAP\n100 fF", GR); gnd(100, 34)
# threshold leak bucket to base
w([TH, 94], [8, 8], GR, 1.6)
ax.add_patch(Rectangle((94, 2), 30, 12, fill=False, ec=GR, lw=1, ls=":"))
txt(109, 11.5, "LEAK BUCKET -> BASE", 9, GR, weight="bold")
txt(109, 8, "2 N switches + 25 fF cap", 8, GY)
txt(109, 4.6, "extra keeps ~0.8 / tick, never below base", 8, GR)
w([124, 130], [8, 8], GR); txt(138, 8, "BASE VOLTAGE\n(shared later)", 9, GR, weight="bold")
# tap (leo's stepper)
ax.add_patch(Rectangle((136, 24), 32, 35, fill=False, ec=GR, lw=1.2, ls="--"))
txt(137.5, 55, "THRESHOLD STEPPER\nleo's output tap\n(3 parts)", 9, GR, weight="bold", ha="left")
w([160, 160], [68, 51.5], OR, 1.6); dot(160, 68, OR)
w([158, 162], [51, 51], GR, 2.4); w([158, 162], [49.6, 49.6], GR, 2.4)
txt(163, 50.3, "TAP CAP\n2.3 fF", 8.5, GR, ha="left", weight="bold")
w([160, 160], [49.6, 44]); dot(160, 44, GR); txt(162, 44, "x", 9, GR, ha="left")
w([160, 154.5], [44, 44], GR)
tbox(146, 44, "VALVE 1", "one-way: x -> thr.", GR, 16)
w([138, 104], [44, 44], GR); w([104, 104], [44, 40], GR); w([104, 100], [40, 40], GR)
w([160, 160], [44, 37.5], GR)
tbox(158, 34, "VALVE 2", "one-way: gnd -> x", GR, 16); w([158, 158], [30.5, 29.5]); gnd(158, 29.5)
txt(144, 27.5, "each FIRE adds\n~1 line-charge", 8.5, GR)

# ---------------- totals
txt(24, 15, "Per neuron: 100 lines x 4 = 400 transistors\n"
             "+ comparator 9 + reset 1 + 2 buckets 4 + tap 2\n"
             "+ caps 100 + 100 + 11 + 25 + 2.3 fF\n"
             "Latch + check timing: ideal helpers in this sim",
    9, GY)
plt.savefig("results/neuron_schematic.png", dpi=130, bbox_inches="tight")
print("saved results/neuron_schematic.png")
