# Neuron + calcium driven by a fixed input current into n1 (instead of lines): timing at weak input.
from common import *
import sys
ii = float(sys.argv[1]) * 1e-9; T = float(sys.argv[2]) if len(sys.argv) > 2 else 0.06
body = neuron_body(f"Iin 0 n1A PWL(0 0 10u 0 11u {ii} {T*2/3} {ii} {T*2/3+1e-6} 0)")
r = spice.run(f"cal_ti{sys.argv[1]}", "\n".join(body), f"tran 2u {T} 0 2u\nwrdata OUT v(vmemA) v(reqbA) v(vpA) v(vca)")
np.savez(f"/home/user/cal/tran_i{sys.argv[1]}.npz", **r)
t = r["time"]; rq = r["v(reqba)"]; vm = r["v(vmema)"]
sp = I.spikes(t, rq)
up = np.where((rq[:-1] <= 0.9) & (rq[1:] > 0.9))[0]   # spike line back high
print(f"Iin {sys.argv[1]} nA: {len(sp)} spikes in {T*2/3*1e3:.0f} ms; ISIs first {np.round(np.diff(sp[:4])*1e3,3)} last {np.round(np.diff(sp[-3:])*1e3,3)} ms")
for k in (1, len(sp) // 2, len(sp) - 2):
    if k < 1 or k >= len(sp): continue
    s0 = sp[k]; e = t[up[up > np.searchsorted(t, s0)][0]] if (up > np.searchsorted(t, s0)).any() else np.nan
    prev_end = t[up[up < np.searchsorted(t, s0)][-1]] if (up < np.searchsorted(t, s0)).any() else np.nan
    m = (t > prev_end) & (t < s0)
    cross = t[m][np.argmax(vm[m] > 0.57)] if (vm[m] > 0.57).any() else np.nan
    print(f"  spike {k}: rise(reset->0.57) {(cross-prev_end)*1e6:.0f} us, hold {(s0-cross)*1e6:.0f} us, spike-line-low {(e-s0)*1e6:.0f} us, vp {np.interp(s0,t,r['v(vpa)']):.3f} ca {np.interp(s0,t,r['v(vca)']):.3f}")
print(f"  calcium end of drive {np.interp(T*2/3, t, r['v(vca)']):.3f}, max {r['v(vca)'].max():.3f}")
