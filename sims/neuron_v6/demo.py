# demo.py - watch one neuron charge, leak and fire.
# Run from the repo folder:   python sims/neuron_v6/demo.py

from neuron import Neuron

n = Neuron(num_points=4)

on_lines = [line for line in range(100) if n.switch_on[line]]
print("4 data points -> 25 lines each. Switches on at start:", on_lines)
print()

# Each row is one tick: the 4 data points (1 = signal, 0 = none).
inputs = [
    [1, 0, 0, 0],   # 1 line on -> small charge
    [1, 0, 0, 0],   # builds up
    [1, 0, 0, 0],   # builds up, still under 3
    [0, 0, 0, 0],   # quiet -> core leaks
    [0, 0, 0, 0],   # quiet -> core leaks
    [1, 1, 1, 1],   # all 4 at once -> fires
    [1, 1, 1, 1],   # threshold went up, still fires
    [1, 1, 1, 1],   # threshold now too high -> no fire
    [1, 1, 1, 1],   # charge kept from last tick -> fires
    [0, 0, 0, 0],   # quiet -> threshold leaks back toward 3
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [1, 1, 1, 1],
]

print("tick  input          core   threshold   result")
for t, data in enumerate(inputs):
    fired = n.tick(data)
    result = "FIRE -> core reset to 0" if fired else ""
    print(f"{t:4}  {data}   {n.core_checked:5.2f}   {n.threshold_checked:6.2f}     {result}")

print()
for points in [100, 200]:
    m = Neuron(num_points=points)
    print(f"{points} data points: line 0 listens to point(s) {m.points_on_line[0]}, "
          f"line 99 to {m.points_on_line[99]}, switches on = {sum(m.switch_on)}")
