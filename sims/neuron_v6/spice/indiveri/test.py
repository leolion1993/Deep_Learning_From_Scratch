# test.py : Indiveri DPI neuron + leo's 100 switch lines. Answers Q1-Q3 + 30 neurons.
# Each case: senders active 0-100 ms, quiet 100-300 ms, active again 300-350 ms.
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import indiveri as I, spice

P = dict(I.DEF)
ON_T, OFF_T, ON2_T, END = 100e-3, 300e-3, 350e-3, 350e-3
SRC = (f"Vact sact 0 PWL(0 0 10u 0 20u 1.8 {ON_T} 1.8 {ON_T+10e-6} 0 "
       f"{OFF_T} 0 {OFF_T+10e-6} 1.8 {END} 1.8)")

def case(name, n_on, n_act, n_neur=1, seed=None, save=True):
    """n_on switches ON (the first n_on lines), the first n_act of them have an
    active sender; all other senders quiet (0 V)."""
    rng = None if seed is None else np.random.default_rng(seed)
    body = [I.globals_(P), SRC]
    for k in range(n_neur):
        sw = [i < n_on for i in range(100)]
        snd = ["sact" if i < n_act else "0" for i in range(100)]
        body.append(I.neuron(f"N{k}", P, rng=rng, sw_on=sw, senders=snd))
    vecs = " ".join(f"v(reqbN{k}) v(vpN{k}) v(n1N{k}) v(vmemN{k})" for k in range(n_neur))
    ctrl = f"tran 2u {END} 0 1u\nwrdata OUT {vecs} i(Vdd) i(Vact)"
    t0 = time.time()
    r = spice.run(f"indiveri_{name}", "\n".join(body), ctrl)
    res = []
    t = r["time"]
    for k in range(n_neur):
        s = I.spikes(t, r[f"v(reqbn{k})"])
        a, b, c = s[s < ON_T], s[(s > ON_T) & (s < OFF_T)], s[s > OFF_T]
        vp = r[f"v(vpn{k})"]
        vp_at = lambda tt: vp[np.searchsorted(t, tt)]
        res.append(dict(rate_start=(a < 10e-3).sum() / 10e-3, rate_end=(a > 80e-3).sum() / 20e-3, n=len(a), isi_first=np.diff(a[:3]).mean()*1e3 if len(a) > 3 else np.nan,
                        isi_last=np.diff(a[-3:]).mean()*1e3 if len(a) > 3 else np.nan,
                        after_stop=len(b), again_first=np.diff(c[:3]).mean()*1e3 if len(c) > 3 else np.nan,
                        vp_end=vp_at(ON_T-1e-4), vp_150=vp_at(150e-3), vp_300=vp_at(OFF_T-1e-4),
                        n1=r[f"v(n1n{k})"][np.searchsorted(t, 50e-3)],
                        vmem_max=r[f"v(vmemn{k})"][(t > 50e-3) & (t < ON_T)].max()))
    m = (t > 20e-3) & (t < ON_T)
    i_sup = -r["i(vdd)"][m].mean() / n_neur
    i_in = -r["i(vact)"][m].mean() / n_neur
    i_idle = -r["i(vdd)"][(t > 200e-3) & (t < OFF_T)].mean() / n_neur
    return res, i_sup, i_in, i_idle, time.time() - t0

def job2(c):
    return c, case(*c)

CASES = [("a1_on1", 1, 1), ("a10_on10", 10, 10), ("a100_on100", 100, 100),
         ("on10_a1", 10, 1), ("on10_a3", 10, 3), ("on10_a5", 10, 5), ("on10_a7", 10, 7),
         ("on100_a10", 100, 10), ("on100_a50", 100, 50)]

def job(c):
    return c, case(*c)

def row(label, x, iin, isup):
    return (f"{label} | {x['rate_start']:.0f} -> {x['rate_end']:.0f} | {x['n']} | {x['isi_first']:.2f}/{x['isi_last']:.2f} | {x['after_stop']} | "
            f"{x['vp_end']:.3f}/{x['vp_150']:.3f}/{x['vp_300']:.3f} | {x['again_first']:.2f} | {x['n1']:.3f} | "
            f"{x['vmem_max']:.3f} | {iin*1e9:.2f} | {isup*1e9:.2f}")

if __name__ == "__main__":
    from multiprocessing import Pool
    out = []
    def pr(s=""):
        print(s); out.append(s); sys.stdout.flush()
    pr("Indiveri DPI neuron + leo's switch lines. Senders 1.8 V on 0-100 ms, 0 V 100-300 ms, 1.8 V again 300-350 ms.")
    pr(f"values: {P}")
    hdr = ("case | rate first 10 ms -> last 20 ms (spikes/s) | spikes 0-100ms | ISI first/last 3 (ms) | spikes after stop | adaptation vp at 100/150/300 ms (V) | "
           "ISI on restart (ms) | n1 (V) | vmem max (V) | sender current (nA) | supply current (nA)")
    pr(hdr)
    with Pool(4) as pool:
        for c, (res, isup, iin, iidle, dt) in pool.imap(job, CASES if "mm" not in sys.argv else []):
            pr(row(f"{c[1]} ON, {c[2]} active", res[0], iin, isup))
        pr("")
        pr("30 neurons with transistor mismatch + 10% switch spread (each its own random draw):")
        pr(hdr)
        mm = [(f"mm{s}_{c[0]}_{c[1]}", c[0], c[1], 1, 100 + s) for s in range(30) for c in [(10, 10), (100, 100)]]
        rows = {}
        for (nm, n_on, n_act, _, seed), (res, isup, iin, iidle, dt) in pool.imap(job2, mm):
            rows.setdefault((n_on, n_act), []).append(res[0])
        for k, xs in rows.items():
            for key in ["rate_start", "rate_end", "n", "isi_first", "isi_last", "after_stop", "vp_end", "vp_300", "again_first", "vmem_max"]:
                v = np.array([x[key] for x in xs], float)
                pr(f"{k[0]} ON, {k[1]} active, 30 neurons: {key} mean {np.nanmean(v):.3f}, min {np.nanmin(v):.3f}, max {np.nanmax(v):.3f}, nan {np.isnan(v).sum()}")
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "indiveri_output.txt"), "a" if "mm" in sys.argv else "w").write("\n".join(out) + "\n")
