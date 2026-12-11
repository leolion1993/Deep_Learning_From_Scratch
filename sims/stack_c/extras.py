# extras.py
#
# Two design questions, tested on the improved recipe (IMPROVED in stack_c.py),
# 3 passes each:
#
# A. Unary vs binary-weighted switches.
#    Unary:  26 equal switches, strength = how many are on (0..26).
#    Binary: 5 switches worth 1, 2, 4, 8, 16 (0..31). Far fewer switches,
#            but stepping 15 -> 16 flips all five, and if the "16" switch is
#            10% off, the steps are uneven.
#    Each with perfect switches, then with 10% random size differences
#    (mismatch).
#
# B. leo's 80% exciting / 20% draining neurons (Dale's rule) vs plain
#    synapses that can be + or - on their own (26 filling + 26 draining
#    switches each).
#
# Run:  python extras.py      (about 10 minutes)

import stack_c as sc

data = sc.load_mnist()
I = sc.IMPROVED
results = [
    sc.experiment("A1. unary, 26 switches, perfect", dict(I), 3, data),
    sc.experiment("A2. unary, 26 switches, 10% mismatch", dict(I, mismatch=0.1), 3, data),
    sc.experiment("A3. binary 1-2-4-8-16, perfect", dict(I, coding="binary"), 3, data),
    sc.experiment("A4. binary 1-2-4-8-16, 10% mismatch", dict(I, coding="binary", mismatch=0.1), 3, data),
    sc.experiment("B1. 80/20 exciting/draining neurons (leo's design)", dict(I), 3, data),
    sc.experiment("B2. plain +/- synapses, no 80/20 split", dict(I, dale=False), 3, data),
]
print("\nSUMMARY")
for r in results:
    print(f"    {r['acc'] * 100:6.2f}%   flips/synapse {r['flips'][0]:6.1f} (hidden) "
          f"{r['flips'][1]:6.1f} (output)   {r['label']}")
