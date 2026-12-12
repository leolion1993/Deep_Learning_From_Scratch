# two_transistor_test.py : leo's clean neuron with a 2-transistor firing part
# (trigger P + self-holding N gate, both powered only by the core).
# Usage: python two_transistor_test.py 'PWL(0 0 1u 0 1.01u 1.8 15u 1.8 15.01u 0)'
import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, clean
p=dict(clean.DEF, latch=True)
body=clean.common(p)+clean.neuron("A",p,clean.zero(1),[sys.argv[1]],[True])
r=clean.run("cl_latch",body,"150u",["v(coreA)","v(thA)","v(outA)","v(gA)","v(c2A)","i(VdrA)"],step="5n")
t=r['time']
for tt in np.arange(0,150e-6,4e-6):
    i=np.searchsorted(t,tt); print(f"{tt*1e6:4.0f}us core {r['v(corea)'][i]*1e3:6.1f} th {r['v(tha)'][i]*1e3:6.1f} g {r['v(ga)'][i]*1e3:6.1f} out {r['v(outa)'][i]*1e3:6.1f} next {r['v(c2a)'][i]*1e3:6.1f}")
