# build.py : writes the SPICE circuit (netlist) for one or more neurons.
#
# One TICK of the Python neuron = 1 microsecond here. Inside each tick:
#     100-200 ns  input pulses: lines with a signal push charge into the core
#     600-650 ns  CHECK: the comparator's yes/no is caught in a tiny latch
#     700-800 ns  FIRE (only if caught yes): core reset + threshold step
#     900-950 ns  the latch is cleared for the next tick
# This is the same order as neuron.py's tick(): leak, add charge, compare, fire.
# The latch and the timing pulses are ideal digital helpers (not transistors);
# everything that touches the core or threshold wire is real sky130 transistors.

import numpy as np

T = 1e-6          # one tick
T_IN = 100e-9     # input pulse start
T_P = 100e-9      # input pulse length
EDGE = 2e-9

# Default design values (all changeable per run)
DEFAULT = dict(
    vdd=1.8,
    iref=20e-9,      # line current: 20 nA x 100 ns = 2 fC per line
    Cc=100e-15,      # core capacitor
    Cth=100e-15,     # threshold capacitor
    step_pump="tap", # "tap" = sip from the output pulse (leo, default), True = current pump
                     # (leo's idea), False = no stepper at all (kick test)
    Ctap=2.3e-15,     # "tap" stepper: size of the sipping cap
    istep=10e-9,     # threshold pump: 10 nA x 100 ns = 1 fC = 20 mV on 50 fF
    leak="bucket",   # "bucket" (switched cap, keeps a fraction per tick)
                     # or "transistor" (subthreshold leak transistor)
    core_keep=0.9,   # bucket leak: fraction the core keeps per tick
    th_keep=0.8,     # bucket leak: fraction of the threshold extra kept per tick
    vlk=0.0,         # transistor leak: core leak gate voltage (0 = off)
    vtl=0.0,         # transistor leak: threshold leak gate voltage (0 = off)
    vbase=0.05,      # base threshold voltage
    icmp=1e-6,       # comparator current
    cmp_idle=0.2,    # outside CHECK the comparator's tail gate is raised by this
                     # (volts) so it idles at a tiny current instead of fully off
    Wcs=2, Lcs=4,    # size of each line's current source
)

NFET_SLOPE = 3.356e-3   # sky130 mismatch: sigma(Vt) = slope / sqrt(W x L)
PFET_SLOPE = 5.856e-3


def sigma(kind, W, L):
    return (NFET_SLOPE if kind == "n" else PFET_SLOPE) / np.sqrt(W * L)


def random_mismatch(rng, n_lines, p):
    # one random threshold shift for every transistor that matters
    return dict(
        dcs=rng.normal(0, sigma("p", p["Wcs"], p["Lcs"]), n_lines),
        dlk=rng.normal(0, sigma("n", 0.42, 4)),
        dtl=rng.normal(0, sigma("n", 0.42, 4)),
        dst=rng.normal(0, sigma("p", p["Wcs"], p["Lcs"])),
        dd1=rng.normal(0, sigma("n", 0.42, 0.5)), dd2=rng.normal(0, sigma("n", 0.42, 0.5)),
        d1=rng.normal(0, sigma("p", 4, 1)), d2=rng.normal(0, sigma("p", 4, 1)),
        d3=rng.normal(0, sigma("n", 1, 2)), d4=rng.normal(0, sigma("n", 1, 2)),
    )


def no_mismatch(n_lines):
    return dict(dcs=np.zeros(n_lines), dlk=0, dtl=0, dst=0, dd1=0, dd2=0, d1=0, d2=0, d3=0, d4=0)


def pwl(bits, t0, width, high):
    # a voltage that is `high` during [t0, t0+width] of every tick whose bit is 1
    pts = ["0 0"]
    for k, b in enumerate(bits):
        if b:
            s = k * T + t0
            pts += [f"{s:.4g} 0", f"{s+EDGE:.4g} {high}",
                    f"{s+width:.4g} {high}", f"{s+width+EDGE:.4g} 0"]
    return "PWL(" + " ".join(pts) + ")"


def globals_(p, n_ticks):
    vdd = p["vdd"]
    pulse = lambda t0, w: f"PULSE(0 {vdd} {t0} {EDGE} {EDGE} {w} {T})"
    return f"""
Vdd vdd 0 {vdd}
Vchk chk 0 {pulse(600e-9, 50e-9)}
Vpclk pclk 0 {pulse(700e-9, 100e-9)}
Vclr clr 0 {pulse(900e-9, 50e-9)}
VphA phA 0 {pulse(20e-9, 40e-9)}
VphB phB 0 {pulse(940e-9, 40e-9)}
Vlk vlk 0 {p['vlk']}
Vtl vtl 0 {p['vtl']}
Vbase vbase 0 {p['vbase']}
Vdump dump 0 0.3
Xb vbp vdd bias Wcs={p['Wcs']} Lcs={p['Lcs']} iref={p['iref']}
Xbs vbs vdd bias Wcs={p['Wcs']} Lcs={p['Lcs']} iref={p['istep']}
Xbc vbc vdd cbias ib={p['icmp']}
* comparator runs at full current only from 500 to 660 ns (around CHECK) and
* idles at a tiny current otherwise, so the input pulses and the reset couple
* less through it into the threshold wire
Ven en 0 {pulse(500e-9, 160e-9)}
Bvbcg vbcg 0 V=v(vbc)+{p['cmp_idle']}*(1-v(en)/{vdd})
.model swm sw vt=0.9 vh=0.05 ron=1k roff=1e13
"""


def neuron(tag, p, mm, switch_on, signals, force_reset=None, th_fixed=None, extra=None):
    """One neuron. tag: name suffix. switch_on: list of bools (one per line).
    signals: list (one per line) of 0/1 per tick. force_reset: optional list of
    0/1 per tick that empties the core at the START of that tick (test only).
    th_fixed: if a number, the threshold wire is a fixed voltage (test only).
    extra: optional list, per tick, of extra charge (in mV on the core) pushed in
    by an ideal test current during the input pulse (test only)."""
    vdd = p["vdd"]
    s = [f"* ---- neuron {tag} ----"]
    for i, (on, bits) in enumerate(zip(switch_on, signals)):
        if any(bits):
            s.append(f"Vs{tag}_{i} sig{tag}_{i} 0 {pwl(bits, T_IN, T_P, vdd)}")
            s.append(f"Bsb{tag}_{i} sigb{tag}_{i} 0 V={vdd}-v(sig{tag}_{i})")
            sig, sigb = f"sig{tag}_{i}", f"sigb{tag}_{i}"
        else:
            sig, sigb = "0", "vdd"    # quiet line
        swb = "0" if on else "vdd"
        s.append(f"Xl{tag}_{i} core{tag} dump {sig} {sigb} {swb} vbp vdd line "
                 f"Wcs={p['Wcs']} Lcs={p['Lcs']} dcs={mm['dcs'][i]:.6g}")
    s.append(f"Xc{tag} core{tag} fire{tag} vlk core Cc={p['Cc']} dlk={mm['dlk']:.6g}")
    if p["leak"] == "bucket":
        cs = p["Cc"] * (1 / p["core_keep"] - 1)
        s.append(f"Xcb{tag} core{tag} 0 phA phB scleak Cs={cs:.4g}")
    if th_fixed is None:
        if p["step_pump"] == "tap":
            s.append(f"Xt{tag} th{tag} vbase fire{tag} fireb{tag} dump vbs vtl vdd threshold_tap "
                     f"Cth={p['Cth']} Ctap={p['Ctap']} dtl={mm['dtl']:.6g} "
                     f"dd1={mm['dd1']:.6g} dd2={mm['dd2']:.6g}")
            # start the sipping cap's inner node where it settles after a few
            # fires (-0.28 V, measured), so the first fire isn't a bigger step
            s.append(f".ic v(xt{tag}.x)=-0.277")
        else:
            thsub = "threshold" if p["step_pump"] else "threshold_nopump"
            s.append(f"Xt{tag} th{tag} vbase fire{tag} fireb{tag} dump vbs vtl vdd {thsub} "
                     f"Cth={p['Cth']} dtl={mm['dtl']:.6g} dst={mm['dst']:.6g} Wcs={p['Wcs']} Lcs={p['Lcs']}")
        s.append(f".ic v(th{tag})={p['vbase']}")
        if p["leak"] == "bucket" and p["th_keep"] < 1:
            cs = p["Cth"] * (1 / p["th_keep"] - 1)
            s.append(f"Xtb{tag} th{tag} vbase phA phB scleak Cs={cs:.4g}")
            s.append(f".ic v(xtb{tag}.m)={p['vbase']}")
    else:
        s.append(f"Vth{tag} th{tag} 0 {th_fixed}")
    s.append(f"Xk{tag} core{tag} th{tag} yes{tag} vdd 0 vbcg comparator "
             f"d1={mm['d1']:.6g} d2={mm['d2']:.6g} d3={mm['d3']:.6g} d4={mm['d4']:.6g}")
    # ideal digital helper: catch the yes/no at CHECK, fire during pclk
    s.append(f"Sl{tag} yes{tag} lat{tag} chk 0 swm")
    s.append(f"Cl{tag} lat{tag} 0 5f")
    s.append(f"Sc{tag} lat{tag} 0 clr 0 swm")
    s.append(f"Bf{tag} fire{tag} 0 V=v(pclk)*(v(lat{tag})>{vdd/2} ? 1 : 0)")
    s.append(f"Bfb{tag} fireb{tag} 0 V={vdd}-v(fire{tag})")
    s.append(f".ic v(core{tag})=0")
    if extra is not None:
        pts = ["0 0"]
        for k, x in enumerate(extra):
            i = x * 1e-3 * p["Cc"] / T_P
            s0 = k * T + T_IN
            pts += [f"{s0:.4g} 0", f"{s0+EDGE:.4g} {i:.4g}", f"{s0+T_P:.4g} {i:.4g}", f"{s0+T_P+EDGE:.4g} 0"]
        s.append(f"Ix{tag} 0 core{tag} PWL({' '.join(pts)})")
    if force_reset is not None and any(force_reset):
        s.append(f"Vfr{tag} fr{tag} 0 {pwl(force_reset, 10e-9, 60e-9, vdd)}")
        s.append(f"Xfr{tag} core{tag} fr{tag} 0 0 nmos W=0.42 L=0.15")
    return "\n".join(s) + "\n"


def sample_times(n_ticks):
    """Times inside each tick where we read the wires."""
    k = np.arange(n_ticks)
    return dict(
        before=k * T + 90e-9,    # just before the inputs
        after=k * T + 300e-9,    # after the inputs
        check=k * T + 600e-9,    # what the comparator saw
        settled=k * T + 480e-9,  # after the inputs, before the comparator wakes up
        end=k * T + 990e-9,      # end of tick
    )


def at(res, wire, times):
    return np.interp(times, res["time"], res[wire])
