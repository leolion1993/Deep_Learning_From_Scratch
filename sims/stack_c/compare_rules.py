# compare_rules.py
#
# Same Stack C chip, three different ways of learning:
#
#   1. leo's recipe ("dfa"): one right/wrong wire per output neuron, and
#      fixed random +/- mixes of those wires for the hidden neurons.
#   2. Node perturbation ("perturb"): every neuron gets a small random wiggle;
#      ONE global number says whether the answer got better or worse than
#      usual; synapses keep the wiggles that helped.
#   3. Reward-only three-factor rule ("reward"): ONE global wire says
#      right or wrong; a synapse steps if its input was active AND its neuron
#      fired, in the direction of (reward - usual reward).
#
# All three use leo's 26 switches and nothing extra, for 3 passes.
#
# Run:  python compare_rules.py      (about 5 minutes)

import stack_c as sc

data = sc.load_mnist()
results = [
    sc.experiment("1. leo's recipe (per-neuron right/wrong + random feedback)", dict(rule="dfa"), 3, data),
    sc.experiment("2. node perturbation (one global better/worse number)", dict(rule="perturb"), 3, data),
    sc.experiment("3. reward only (one global right/wrong wire)", dict(rule="reward", eta_hidden=3e-5, eta_out=1e-4), 3, data),
]
print("\nSUMMARY")
for r in results:
    print(f"    {r['acc'] * 100:6.2f}%   {r['label']}")
