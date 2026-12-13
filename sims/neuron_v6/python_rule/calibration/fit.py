from common import *
from scipy.interpolate import RegularGridInterpolator as RGI
d = np.load("/home/user/cal/ftab.npz"); VM, IIN, VP, F, REQB = d["VM"], d["IIN"], d["VP"], d["F"], d["REQB"]
flip = VM[np.argmax(REQB[0, 5] < 0.9)]
print("flip vmem by vp:", [VM[np.argmax(REQB[a, 5] < 0.9)] for a in range(len(VP))], "by Iin:", [VM[np.argmax(REQB[0, b] < 0.9)] for b in range(1,len(IIN))])
f = RGI((VP, IIN, VM), F, bounds_error=False, fill_value=None)
Cm = 500e-15
def rise(Iin, vp, dt=1e-7):
    v, t = 0.0, 0.0
    while v < flip and t < 0.1:
        v += dt * f((vp, Iin, v)) / Cm; t += dt
    return t
for N in (3, 10, 30):
    r = dict(np.load(f"/home/user/cal/tran{N}.npz")); t = r["time"]; sp = I.spikes(t, r["v(reqba)"])
    n1 = r["v(n1a)"]
    for k in (2, 40, len(sp) - 3):
        i = np.searchsorted(t, sp[k]); isi = sp[k + 1] - sp[k]; vp = r["v(vpa)"][i]
        tr = rise(0.893e-9 * N, vp)
        print(f"N {N} spike {k}: ISI {isi*1e6:.0f} us, vp {vp:.3f}, table rise 0->flip {tr*1e6:.0f} us -> dead time {(isi-tr)*1e6:.0f} us")
    # calcium/vp leak in quiet period and per-spike jump while firing
    for key in ("v(vca)", "v(vpa)"):
        v = r[key]; q = (t > 52e-3)
        dv = np.gradient(v[q], t[q]); lv = v[q]
        idx = [np.searchsorted(t, s) for s in sp]
        vv = v[idx]; jumps = np.diff(vv); lev = vv[:-1]; isi = np.diff(sp)
        leakat = np.interp(lev, lv[::-1], dv[::-1])
        J = jumps - leakat * isi
        print(f"  {key}: leak dv/dt at 0.29/0.25/0.2/0.1/0.05: {[round(float(np.interp(x, lv[::-1], dv[::-1])),2) for x in (0.29,0.25,0.2,0.1,0.05)]} V/s;"
              f" jump per spike at level 0.02/0.1/0.2/0.25/0.28/0.29: {[round(float(np.interp(x, np.sort(lev), J[np.argsort(lev)]))*1e3,2) for x in (0.02,0.1,0.2,0.25,0.28,0.29)]} mV")
