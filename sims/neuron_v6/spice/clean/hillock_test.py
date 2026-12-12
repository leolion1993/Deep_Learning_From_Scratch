# hillock_test.py : leo's clean neuron with Mead's axon hillock as the firing part.
# Usage: python hillock_test.py 'PWL(0 0 1u 0 1.01u 1.8)' 0.5e-12   (input, feedback cap)
import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, clean
p=dict(clean.DEF, latch="hillock", Cfb=float(sys.argv[2]))
body=clean.common(p)+clean.neuron("A",p,clean.zero(1),[sys.argv[1]],[True])
r=clean.run("cl_hill",body,"100u",["v(coreA)","v(thA)","v(spkA)","v(outA)","v(c2A)","i(VdrA)"],step="5n")
t=r['time']; y=r['v(spka)']>0.9
on=np.flatnonzero(np.diff(y.astype(int))==1); off=np.flatnonzero(np.diff(y.astype(int))==-1)
print("spikes", len(on))
for a in on[:8]:
    b=off[off>a][0] if (off>a).any() else len(t)-1
    print(f" t={t[a]*1e6:6.2f}us dur={(t[b]-t[a])*1e9:7.0f}ns core before {r['v(corea)'][a-3]*1e3:5.0f} min after {r['v(corea)'][b:b+400].min()*1e3:6.1f} th {r['v(tha)'][a-3]*1e3:5.1f}->{r['v(tha)'][min(b+100,len(t)-1)]*1e3:5.1f}")
print("end core", r['v(corea)'][-1], "next", r['v(c2a)'][-1], "drainQ pC", np.trapezoid(r['i(vdra)'],t)*1e12)
