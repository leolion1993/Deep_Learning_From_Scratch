# mnist_stack_c.py
#
# The main Stack C test: can leo's brain-style chip learn to read
# handwritten digits ON ITS OWN, with leo's learning recipe?
#
#   Network: 1568 input lines (784 ON + 784 OFF) -> 200 hidden neurons
#            (160 exciting, 40 draining) -> 10 output neurons.
#   Every synapse: 26 on/off switches. Each picture is shown for 20 steps.
#
# Two runs:
#   1. leo's recipe exactly as designed (26 switches, nothing else).
#   2. The same recipe plus two cheap add-ons (see stack_c.py, IMPROVED).
#
# Run:  python mnist_stack_c.py      (about 6 minutes)

import stack_c as sc

data = sc.load_mnist()
sc.experiment("1. leo's recipe, exactly as designed (3 passes)", sc.PURE, 3, data)
sc.experiment("2. leo's recipe + finer inhibition synapse + 3-bit counters (6 passes)",
              sc.IMPROVED, 6, data)
