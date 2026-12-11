#two synapses with 26 switch weight gradding
switches_a = [0] * 26
switches_a[0] = 1

switches_b = [0] * 26
switches_b[0] = 1

weight_a = sum(switches_a)
weight_b = sum(switches_b)
print("weight a:", weight_a, " weight b:", weight_b)

#Neuron Core with leaking cappacitor. 
charge = 0.0
leak = 0.9
threshold = 10.0

for step in range(10):
    charge = charge * leak
    charge = charge + weight_a + weight_b
    if charge >= threshold:
        print("step", step, "FIRE!")
        charge = 0.0
    else:
        print("step", step, "charge:", round(charge, 2))
    