switches_a = [1, 1, 1] + [0] * 23
switches_b = [1, 1, 1] + [0] * 23

threshold = 10.0
leak = 0.9

def neuron_fires(a, b):
    weight_a = sum(switches_a)
    weight_b = sum(switches_b)
    charge = 0.0
    for step in range(10):
        charge = charge * leak
        charge = charge + a * weight_a + b * weight_b
        if charge >= threshold:
            return 1
    return 0
def switch_on(switches):
    if 0 in switches:
        switches[switches.index(0)] = 1

def switch_off(switches):
    if 1 in switches:
        switches[switches.index(1)] = 0

days = [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 1]]

for epoch in range(4):
    print("epoch", epoch, "weight a:", sum(switches_a), "weight b:", sum(switches_b))
    for day in days:
        a = day[0]
        b = day[1]
        target = day[2]
        fired = neuron_fires(a, b)
        if fired == 1 and target == 0:
            if a == 1:
                switch_off(switches_a)
            if b == 1:
                switch_off(switches_b)
        if fired == 0 and target == 1:
            if a == 1:
                switch_on(switches_a)
            if b == 1:
                switch_on(switches_b)

for day in days:
    print("a", day[0], "b", day[1], "target", day[2], "fired", neuron_fires(day[0], day[1]))