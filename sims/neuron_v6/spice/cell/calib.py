# DC currents: standing draw per ON cell (pFET, M at 1.1 V) vs vlkf; feed limit vs vfb.
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import spice
for v in [1.2, 1.3, 1.35, 1.4, 1.45]:
    r = spice.run("cal_lk", f"Vdd vdd 0 1.8\nVg g 0 {v}\nVm m 0 1.1\nX1 m g vdd vdd pmos W=0.42 L=4", "op\nwrdata OUT i(Vm)")
    print(f"draw, vlkf {v}: {abs(r['i(vm)'][0])*1e12:.1f} pA")
for v in [1.3, 1.35, 1.4, 1.45, 1.5, 1.6]:
    r = spice.run("cal_fd", f"Vg g 0 {v}\nVon on 0 1.1\nVf f 0 1.6\nX1 f g on 0 nmos W=0.42 L=4", "op\nwrdata OUT i(Vf)")
    print(f"feed limit, vfb {v}: {abs(r['i(vf)'][0])*1e12:.1f} pA")
