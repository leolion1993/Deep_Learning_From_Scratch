# one_transistor_test.py : leo's clean 5-part neuron with ONE firing transistor.
# 1 line on at 1.8 V from 1 us. Prints core, threshold, output wire, next
# neurons' core and drain current every 5 us.
import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, clean
p=dict(clean.DEF)
body=clean.common(p)+clean.neuron("A",p,clean.zero(1),["PWL(0 0 1u 0 1.01u 1.8)"],[True])
r=clean.run("cl_smoke",body,"100u",["v(coreA)","v(thA)","v(outA)","v(c2A)","i(VdrA)"])
t=r['time']
for tt in np.arange(0,100e-6,5e-6):
    i=np.searchsorted(t,tt); print(f"{tt*1e6:4.0f}us core {r['v(corea)'][i]*1e3:6.1f} th {r['v(tha)'][i]*1e3:6.1f} out {r['v(outa)'][i]*1e3:6.1f} next {r['v(c2a)'][i]*1e3:6.1f} drain {r['i(vdra)'][i]*1e9:6.1f}nA")
