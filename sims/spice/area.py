# area.py : how much chip area does ONE weight (synapse) take?
#
# Method: list every device the synapse needs (sizes from parts 1 and 2),
# turn each into a footprint using SkyWater 130 nm layout rules, add the
# synapse's share of the things 16 synapses share (comparator, spare), then
# add a factor for wiring and well spacing.
#
# This is NOT a real layout. It's a careful count. A real layout (drawn in
# a tool like Magic or KLayout and checked against all the rules) usually
# comes out within about +-30% of a count like this, if the count is honest.
#
# Run:  python area.py     (instant, no SPICE)

# ---------------------------------------------------------------------------
# SkyWater 130 nm layout rules we use (micrometers), from the sky130 docs
#   diff (active area) min width 0.42, spacing 0.27
#   poly (gate) min length 0.15
#   source/drain strip with a contact: 0.29 long (poly-to-contact 0.055
#     + contact 0.17 + enclosure 0.06)
#   n-well around P transistors: enclosure 0.18, n-well to N diff 0.34
#   MOS capacitor (thin gate oxide): about 8.5 fF per um^2
#   MIM capacitor (between metal 3 and 4): about 2 fF per um^2, and it sits
#     ABOVE the transistors, so it can cost no floor space if it fits
# ---------------------------------------------------------------------------
SD = 0.29        # source/drain strip length
SPACE = 0.27     # diff-to-diff spacing (half on each side of a device)
WELL = 0.5       # extra strip where N and P transistors meet (well rules)
MOSCAP = 8.5     # fF per um^2
MIMCAP = 2.0     # fF per um^2


def footprint(W, L, n=1):
    # one transistor: (W + spacing) x (L + two source/drain strips + spacing)
    return n * (W + SPACE) * (L + 2 * SD + SPACE)


def report(title, parts, shared, routing, cap_fF, cap_kind):
    print("\n" + title)
    total = 0.0
    for name, a in parts:
        print("   %-46s %7.2f um^2" % (name, a))
        total += a
    for name, a, k in shared:
        print("   %-46s %7.2f um^2  (%.1f shared by %d)" % (name, a / k, a, k))
        total += a / k
    if cap_kind == "mos":
        a = cap_fF / MOSCAP * 1.2      # +20% for its contacts and edges
        print("   %-46s %7.2f um^2" % ("cap %.0f fF as a MOS capacitor" % cap_fF, a))
        total += a
        under = 0
    else:
        under = cap_fF / MIMCAP * 1.2
        print("   %-46s %7s       (%.0f um^2 of MIM, stacked on top)" % ("cap %.0f fF as a MIM capacitor" % cap_fF, "0", under))
    devices = total
    total *= routing
    if under > total:
        print("   (the MIM cap is bigger than the transistors under it, so IT sets the size)")
        total = under
    print("   devices %.1f um^2  x %.1f for wiring and wells  ->  %.0f um^2 per weight"
          % (devices, routing, total))
    return total


# ---------------------------------------------------------------------------
# 1) EXACTLY what parts 1 and 2 simulated
# ---------------------------------------------------------------------------
as_simulated = report(
    "1) AS SIMULATED (parts 1 and 2), 130 nm",
    [("flash pair, 2 cells W 0.42 L 4", footprint(0.42, 4, 2)),
     ("flash select switches (spare swap), 2 min", footprint(0.42, 0.15, 2)),
     ("pump current sources, 2 x W 0.42 L 4", footprint(0.42, 4, 2)),
     ("pump steering switches, 4 min", footprint(0.42, 0.15, 4)),
     ("row x column coincidence (AND) switches, 4 min", footprint(0.42, 0.15, 4)),
     ("cap read + its twin, 2 x W 0.42 L 40", footprint(0.42, 40, 2)),
     ("reset switch to the middle, 1 min", footprint(0.42, 0.15, 1)),
     ("comparator access switch, 2 min", footprint(0.42, 0.15, 2)),
     ("well spacing (N and P in one cell)", WELL * 6.0)],
    [("comparator (9 transistors) + bias", 9 * footprint(1.5, 1.5), 16),
     ("spare synapse (1 per 16 cells)", 2 * footprint(0.42, 4), 16)],
    routing=1.4, cap_fF=100, cap_kind="mos")

# ---------------------------------------------------------------------------
# 2) The SAME circuit with the 3 fixes the simulations point to:
#    - cap read fed from a row at 1/7 voltage -> L 40 becomes L 6
#    - the trim cell absorbs pump mismatch -> pump sources can be L 2
#    - the cap moves up into a MIM capacitor above the transistors
# ---------------------------------------------------------------------------
improved = report(
    "2) WITH THE FIXES FROM THE SIMULATIONS, 130 nm",
    [("flash pair, 2 cells W 0.42 L 4", footprint(0.42, 4, 2)),
     ("flash select switches (spare swap), 2 min", footprint(0.42, 0.15, 2)),
     ("pump current sources, 2 x W 0.42 L 2", footprint(0.42, 2, 2)),
     ("pump steering switches, 4 min", footprint(0.42, 0.15, 4)),
     ("row x column coincidence (AND) switches, 4 min", footprint(0.42, 0.15, 4)),
     ("cap read + twin, 2 x W 0.42 L 6 (row/7 wire)", footprint(0.42, 6, 2)),
     ("reset switch to the middle, 1 min", footprint(0.42, 0.15, 1)),
     ("comparator access switch, 2 min", footprint(0.42, 0.15, 2)),
     ("well spacing (N and P in one cell)", WELL * 4.0)],
    [("comparator (9 transistors) + bias", 9 * footprint(1.5, 1.5), 16),
     ("spare synapse (1 per 16 cells)", 2 * footprint(0.42, 4), 16)],
    routing=1.4, cap_fF=100, cap_kind="mim")

# ---------------------------------------------------------------------------
# 3) 40 nm: what shrinks and what doesn't
#   - plain switches: shrink with the process, about (40/130)^2 = 0.09x
#   - matched / low-current analog transistors: their size is set by
#     matching, which only improves ~1.5x per side at 40 nm -> ~0.45x area
#   - the cap: set by charge per packet vs leakage and charge sharing, not by
#     the process. MIM/MOM caps are ~2 fF/um^2 at 40 nm too: ~1x
#   - 40 nm embedded flash cells are much smaller than our L 4 read device
#     (often under 0.2 um^2 per cell), but the read current must then be set
#     another way (lower read voltage or pulse-width inputs)
# ---------------------------------------------------------------------------
switch_130 = footprint(0.42, 0.15, 13)
analog_130 = improved / 1.4 - switch_130 - footprint(0.42, 4, 2) - WELL * 4.0
flash_40 = 2 * 0.2
est_40 = 1.4 * (0.09 * switch_130 + 0.45 * analog_130 + flash_40 + 0.3 * WELL * 4.0)
cap_40 = 100 / MIMCAP * 1.2
print("\n3) SCALED TO 40 nm (estimate)")
print("   transistors and wiring: about %.0f um^2" % est_40)
print("   the 100 fF cap as MIM/MOM above them: %.0f um^2" % cap_40)
if cap_40 > est_40:
    print("   -> the CAP sets the size at 40 nm: about %.0f um^2 per weight, unless the cap" % cap_40)
    print("      shrinks. With a 25 fF cap (needs ~4x less charge sharing per packet,")
    print("      plausible at 40 nm where switches are tiny): about %.0f um^2"
          % max(est_40, 25 / MIMCAP * 1.2))
best_40 = max(est_40, 25 / MIMCAP * 1.2)

# ---------------------------------------------------------------------------
# 4) Chip size for 10 million weights
# ---------------------------------------------------------------------------
print("\n4) 10 MILLION WEIGHTS (synapses only; neurons, routing between tiles,")
print("   flash high-voltage circuits and I/O add roughly 30% more)")
for name, a in [("130 nm, as simulated", as_simulated), ("130 nm, with fixes", improved),
                ("40 nm, 100 fF cap", max(est_40, cap_40)), ("40 nm, 25 fF cap", best_40)]:
    cm2 = a * 1e7 * 1.3 / 1e8
    print("   %-24s %6.0f um^2/weight -> %6.1f cm^2 chip  (%s)"
          % (name, a, cm2, "too big for one chip" if cm2 > 8 else "one chip"))
print("   (Biggest practical chips are about 8 cm^2. Our earlier guess was 7.6 um^2")
print("    per weight -> 1.1 cm^2.)")
