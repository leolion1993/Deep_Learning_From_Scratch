# My first neuron, "Should I Go To The Beach?"

import math

#Inputs
sunny = 1
warm = 1
raining = 1

#weights:
weight_sunny = 2.0
weight_warm = 1.5
weight_raining = -3.0

bias = -2.0

total = sunny * weight_sunny + warm * weight_warm + raining * weight_raining + bias

# activation (sigmoid) = 1 / (1 + e^(−total))

output = 1 / (1 + math.exp(-total))

print ("total:", total)
print ("output:" , output)

