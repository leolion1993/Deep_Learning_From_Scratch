# switch_count_sweep.py
#
# Why does leo's pure recipe stall below 90%? This tries more switches per
# synapse (finer steps), with nothing else changed. The coin chances are
# scaled up by the same factor, so the AVERAGE learning speed stays the same
# and only the size of each individual step changes.
#
# Run:  python switch_count_sweep.py      (about 6 minutes)

import stack_c as sc

data = sc.load_mnist()
base = sc.default_settings()
results = []
for units in [26, 52, 104, 260]:
    f = units / 26
    results.append(sc.experiment(
        f"{units} switches per synapse (leo's recipe otherwise)",
        dict(units=units, eta_hidden=base["eta_hidden"] * f, eta_out=base["eta_out"] * f),
        3, data))
print("\nSUMMARY")
for r in results:
    print(f"    {r['acc'] * 100:6.2f}%   {r['label']}")
