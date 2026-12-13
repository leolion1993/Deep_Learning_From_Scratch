# Reference transient: N ON lines (line transistor, memory held at 1.06 V) active 0-50 ms, quiet 50-150 ms.
from common import *
import sys
N = int(sys.argv[1]); T = 0.15
body = neuron_body("Vw wfix 0 1.06\nVs s 0 PWL(0 0 10u 0 11u 1.8 50m 1.8 50.001m 0)\n" +
                   "\n".join(f"XL{i} n1A wfix s vdd pmos W={p['Wl']} L={p['Ll']}" for i in range(N)))
r = spice.run(f"cal_tran{N}", "\n".join(body), f"tran 1u {T} 0 1u\nwrdata OUT v(vmemA) v(reqbA) v(vpA) v(vrA) v(vca) v(n1A)")
np.savez(f"/home/user/cal/tran{N}.npz", **r)
t = r["time"]; sp = I.spikes(t, r["v(reqba)"])
print(f"N={N}: spikes {len(sp)} (0-50 ms); first ISIs ms {np.round(np.diff(sp[:6])*1e3,3)} last {np.round(np.diff(sp[-4:])*1e3,3)}")
for tt in (5e-3, 20e-3, 49e-3, 60e-3, 80e-3, 100e-3, 149e-3):
    i = np.searchsorted(t, tt); print(f"  t {tt*1e3:5.1f} ms vp {r['v(vpa)'][i]:.3f} vca {r['v(vca)'][i]:.3f} vmem {r['v(vmema)'][i]:.3f} n1 {r['v(n1a)'][i]:.3f}")
# spike width and reset/refractory
low = r["v(reqba)"] < 0.9
if len(sp) > 3:
    i0 = np.searchsorted(t, sp[2]); j = i0
    while low[j]: j += 1
    k = j
    while r["v(vra)"][k] > 0.4: k += 1
    print(f"  spike width {(t[j]-t[i0])*1e6:.1f} us; vr>0.4 V for {(t[k]-t[i0])*1e6:.1f} us; vmem at spike {r['v(vmema)'][i0-1]:.3f}")
