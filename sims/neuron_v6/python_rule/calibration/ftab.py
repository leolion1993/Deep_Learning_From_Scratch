# Membrane table: net current into the neuron core (vmem) for pinned vmem, input current Iin into n1,
# adaptation node vp pinned, refractory node vr pinned at 0. Gives dvmem/dt = F / Cmem.
from common import *
VM = np.round(np.arange(0, 0.8001, 0.005), 4)
IIN = np.array([0, 0.05, 0.1, 0.2, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 90]) * 1e-9
VP = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.22, 0.24, 0.26, 0.28, 0.3, 0.32])
F = np.zeros((len(VP), len(IIN), len(VM))); REQB = np.zeros_like(F)
for a, vp in enumerate(VP):
    for b, ii in enumerate(IIN):
        body = ["Vdd vdd 0 1.8", I.globals_(I.DEF).replace("Vdd vdd 0 1.8\n", ""), I.neuron("A", I.DEF),
                f"Vvm vmemA 0 0", "Vvr vrA 0 0", f"Vvp vpA 0 {vp}", f"Iin 0 n1A DC {ii}"]
        r = spice.run("cal_f", "\n".join(body), "dc Vvm 0 0.8 0.005\nwrdata OUT i(Vvm) v(reqbA)")
        F[a, b] = r["i(vvm)"]; REQB[a, b] = r["v(reqba)"]
np.savez("/home/user/cal/ftab.npz", VM=VM, IIN=IIN, VP=VP, F=F, REQB=REQB)
for b in (5, 10, 13):
    print(f"Iin {IIN[b]*1e9} nA, vp 0: F(pA) at vmem 0/.2/.4/.5/.6/.65/.7:",
          [round(F[0, b, np.searchsorted(VM, v)]*1e12, 2) for v in (0, .2, .4, .5, .6, .65, .7)])
print("reqb flips (vp 0, Iin 1n) at vmem", VM[np.argmax(REQB[0, 5] < 0.9)])
