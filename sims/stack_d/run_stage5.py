# run_stage5.py
#
# Stage 5b: leo's 1-to-100 pyramid on the 10-million-switch chip (stack_d6.py).
#   python run_stage5.py main      default layout, 3 passes (about 1 hour per pass on one core)
#   python run_stage5.py k20       20 winners per tile in bottom and middle, 3 passes
#   python run_stage5.py noteach   no teacher line on the answer tile, 3 passes
#   python run_stage5.py noroute   no tile routing, 3 passes
# Run groups in separate windows to use several cores. Every run adds one line
# to results_stage5.txt.

import sys
import json
import stack_d as sd
import stack_d6 as s6

GROUPS = dict(
    main=("1-to-100 pyramid, 3 passes", {}),
    k20=("20 winners per tile (bottom, middle), 3 passes", dict(k_win=(20, 20, 10))),
    noteach=("no teacher line on the answer tile, 3 passes", dict(teach=False)),
    noroute=("no tile routing, 3 passes", dict(route=False)),
)


def go(name, passes=3, **changes):
    s = s6.default_settings()
    s.update(changes)
    net, res = s6.experiment(name, s, passes, data)
    res["settings"] = {k: list(v) if isinstance(v, tuple) else v for k, v in changes.items()}
    with open("results_stage5.txt", "a") as f:
        f.write(json.dumps(res) + "\n")


data = sd.load_mnist()
for g in sys.argv[1:] or ["main"]:
    if g not in GROUPS:
        raise SystemExit("unknown group " + g + "; choose from " + ", ".join(GROUPS))
    name, ch = GROUPS[g]
    go(name, **ch)
