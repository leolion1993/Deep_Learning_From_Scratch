# spice.py : small helper that lets Python run ngspice and read its answers.
#
# The other files build a circuit description (a "netlist", plain text),
# then call run(). run() saves the netlist into results/netlists/ (so you can
# open it and read the circuit), runs ngspice on it, and hands back the
# numbers as numpy arrays.

import os
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NETLIST_DIR = os.path.join(HERE, "results", "netlists")

# Every netlist starts with these lines: load the transistor models and our blocks.
HEADER = """* {title}
.include "lib/sky130_mini.spice"
.include "lib/blocks.spice"
* ngspice normally puts a tiny 1e-12 siemens "helper" resistor on every
* junction to make solving easier. It would look like a fake leak on our
* tiny caps, so make it a million times smaller.
.options gmin=1e-18
"""

# Random mismatch size for one transistor (volts of threshold shift), from the
# SkyWater models: sigma = slope / sqrt(W x L), W and L in micrometers.
NFET_SLOPE = 3.356e-3
PFET_SLOPE = 5.856e-3

rng = np.random.default_rng(1)


def mismatch(kind, W, L):
    # one random threshold shift for one transistor of this size
    slope = NFET_SLOPE if kind == "n" else PFET_SLOPE
    return rng.normal(0, slope / np.sqrt(W * L))


def run(name, body, control, title=None):
    # name:    file name for the saved netlist
    # body:    the circuit lines
    # control: the ngspice commands (what to simulate, what to save)
    # Returns a dict: vector name -> numpy array
    os.makedirs(NETLIST_DIR, exist_ok=True)
    out_file = os.path.join(NETLIST_DIR, name + ".txt")
    text = HEADER.format(title=title or name) + body + "\n.control\nset wr_singlescale\nset wr_vecnames\n" \
        + control.replace("OUT", out_file) + "\n.endc\n.end\n"
    path = os.path.join(NETLIST_DIR, name + ".cir")
    with open(path, "w") as f:
        f.write(text)
    if os.path.exists(out_file):
        os.remove(out_file)
    p = subprocess.run(["ngspice", "-b", path], cwd=HERE, capture_output=True, text=True)
    if not os.path.exists(out_file):
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise RuntimeError("ngspice failed on " + path)
    with open(out_file) as f:
        names = f.readline().split()
    data = np.loadtxt(out_file, skiprows=1, ndmin=2)
    return {n.lower(): data[:, i] for i, n in enumerate(names)}
