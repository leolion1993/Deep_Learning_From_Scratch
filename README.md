# Deep Learning From Scratch

Building a self-learning analog neuron network from the ground up.

## Goal

Design and build a network of analog neurons that learns on its own: starting from
the behavior of a single neuron, through the circuits and models that implement it,
up to a network that adapts its own connections without an external training loop.

## What's here

- `neuron.py`: a first single neuron with weighted inputs and a bias.
- `synapse.py`: synapses whose weight is set by a bank of switches, feeding a leaky
  capacitor neuron core.
- `two_neurons.py`, `Two_neurons_Learning.py`: two connected neurons, then learning between them.
- `neuronlearning.py`, `learn_spiking.py`: learning rules for spiking neurons.
- `photocell_neuron.py`: a photocell charging a capacitor that fires through an output
  when it passes a threshold (needs `matplotlib` for the plot).
- `photocell_array_neuron.py`: the same neuron with a 3x3 grid of 9 photocells all
  feeding one capacitor, tuned for low power and speed (10 µm photodiodes, 10 fF).
- `color_photodiode_neuron.py`: 27 photodiodes, 3 per grid spot with overlapping
  blue, green and red color ranges, all feeding one capacitor.
- `red_seeking_neuron.py`: the color neuron with a gate per color and a fire-rate
  tracker; it learns to fire for red and stay quiet for blue and green.
- `single_valve_neuron.py`: all 27 diodes through one valve into the capacitor, with
  the fire-rate tracker working the valve.
- `color_test.py`: fire rate of the color neuron for red, green, blue, yellow, cyan,
  magenta and white light.
- `side_by_side_test.py`: colors placed side by side on the grid vs the same light blended.
- `neuron_array.py`: a 3x3 grid of 9 color neurons (27 diodes + 1 capacitor each)
  covering a 9x9 image, one fire rate per patch.
- `physical_neuron_array.py`: the same 9-neuron grid behind a lens, looking at printed
  cards in daylight, with photon noise, dark current, leakage, mismatch and reset time.
- `color_neurons_physical.py`: physical red, green and blue neurons. Diodes wired one way
  charge the capacitor, reversed diodes drain it; together they give each color card its own pattern.
- `spice/run_neuron_spice.py`, `spice/neuron_axon_hillock.cir`: one red neuron simulated in
  ngspice with the open SkyWater 130 nm (SKY130) models: real photodiode junctions and an
  axon-hillock spike circuit (two inverters, feedback cap, reset transistors) instead of a
  Python `if`. Compares fire rate and energy per spike with the Python model (`neuron_spice.png`).
- `spice/try_fixes.py`: the same SPICE neuron with smaller diodes, small junctions, and a
  current-limited first inverter, compared side by side (`neuron_spice_fixes.png`).
- `camera_picture.py`: a red, green and blue neuron in each of the 9 patches; their fire
  rates are turned back into a 3x3 picture of what the array sees.
- `mnist_camera.py`: the same camera looking at printed MNIST handwritten digits
  (downloads `mnist.npz` on first run).
- `camera_27x27.py`: the same camera scaled to 27x27 patches (2,187 neurons, 59,049
  diodes), run on MNIST digits and the color cards. Uses numpy; takes about 5 minutes.
- `photo_camera.py`: feed any photo through the 27x27 camera (`python photo_camera.py photo.jpg`).
