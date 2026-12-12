# hillock_series_test.py : axon hillock with the threshold cap IN SERIES between core and hillock.
# Usage: python hillock_series_test.py 'PWL(0 0 1u 0 1.01u 1.8)' Cfb Ctap [tstop]
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, clean
p=dict(clean.DEF, latch="hillock", series_th=True, Cfb=float(sys.argv[2]), Ctap=float(sys.argv[3]))
body=clean.common(p)+clean.neuron("A",p,clean.zero(1),[sys.argv[1]],[True])
r=clean.run("cl_hill_s",body,sys.argv[4] if len(sys.argv)>4 else "100u",["v(coreA)","v(uA)","v(spkA)","v(outA)","v(c2A)","i(VdrA)"],step="5n")
t=r['time']; y=r['v(spka)']>0.9
on=np.flatnonzero(np.diff(y.astype(int))==1); off=np.flatnonzero(np.diff(y.astype(int))==-1)
print("spikes", len(on))
th=(r['v(corea)']-r['v(ua)'])*1e3
for a in on[:10]:
    b=off[off>a][0] if (off>a).any() else len(t)-1
    print(f" t={t[a]*1e6:6.2f}us dur={(t[b]-t[a])*1e9:6.0f}ns core at fire {r['v(corea)'][a-3]*1e3:5.0f} min after {r['v(corea)'][b:b+400].min()*1e3:6.1f}  threshold extra {th[a-3]:5.1f}->{th[min(b+400,len(t)-1)]:5.1f} mV")
print(f"next {r['v(c2a)'][-1]*45:.2f} pC, drain {np.trapezoid(r['i(vdra)'],t)*1e12:.2f} pC")
