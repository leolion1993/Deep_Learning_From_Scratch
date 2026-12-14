# MNIST camera: show the camera from camera_picture.py some handwritten digits.
#
# The digits come from MNIST (70,000 handwritten digits, 28x28 pixels). Each one is
# printed as a card: dark ink on white paper, with the gray edges of the pen
# strokes printed as gray. The camera is the same as camera_picture.py: daylight,
# lens, flaws, 9 patches with a red, green and blue neuron each, white-balanced.
# Each digit is shown above the 3x3 picture the neurons make of it.

import math
import random
import os
import urllib.request
import numpy as np
import matplotlib.pyplot as plt

random.seed(1)

# ---------------- Light ----------------
wavelengths = list(range(400, 701, 10))   # nm, 400 to 700 (the IR-cut filter stops the rest)

def daylight(wavelength):
    # Sunlight is close to the glow of a 5500 K hot body (Planck's law, relative units)
    meters = wavelength * 1e-9
    return 1.0 / (meters ** 5 * (math.exp(1.4388e-2 / (meters * 5500)) - 1))

sun = [daylight(w) for w in wavelengths]

# ---------------- Printed card inks ----------------
# How much of each wavelength an ink reflects (0 to 1). Real inks have soft edges
# and never reflect all or nothing.
paper_white = 0.85
ink_black = 0.05

def step_up(wavelength, edge):
    # Smooth step from 0 to 1 around the edge wavelength
    return 1.0 / (1.0 + math.exp(-(wavelength - edge) / 12))

def reflect(ink, w):
    if isinstance(ink, float):
        # A gray level from 0 (no ink, white paper) to 1 (full black ink)
        return paper_white - (paper_white - ink_black) * ink
    if ink == "white":
        amount = 1.0
    elif ink == "black":
        amount = 0.0
    elif ink == "red":
        amount = step_up(w, 590)
    elif ink == "green":
        amount = step_up(w, 490) * (1 - step_up(w, 580))
    elif ink == "blue":
        amount = 1 - step_up(w, 510)
    elif ink == "yellow":
        amount = step_up(w, 500)
    elif ink == "cyan":
        amount = 1 - step_up(w, 585)
    elif ink == "magenta":
        amount = 1 - step_up(w, 490) * (1 - step_up(w, 590))
    return ink_black + (paper_white - ink_black) * amount

# ---------------- Photodiodes ----------------
peak_current = 30e-12          # amps at the diode's best color, for a white card in daylight
color_peaks = [450, 540, 600]  # nm: blue, green, red diode filters
color_width = 50               # nm
dark_current = 1e-15           # amps per diode, flows even in total darkness
mismatch = 0.05                # each diode is up to about 5% more or less sensitive

def diode_filter(peak, w):
    distance = (w - peak) / color_width
    return math.exp(-0.5 * distance * distance)

# Scale so a white card lights the green diode at about peak_current
scale = peak_current / sum(s * paper_white * diode_filter(540, w) for s, w in zip(sun, wavelengths))

def ink_currents(ink):
    # Current each diode type (blue, green, red) would get from this ink, if the
    # ink filled the diode
    return [scale * sum(s * reflect(ink, w) * diode_filter(p, w) for s, w in zip(sun, wavelengths))
            for p in color_peaks]

# ---------------- Lens ----------------
# The image on the diodes is 9x9 spots (each spot has a blue, green and red diode).
# We draw the card 3 times finer (27x27) so the lens can blur across spots.
fine = 27
blur = 1.2                     # lens blur, in fine pixels (about 0.4 of a spot)
corner_dimming = 0.15          # corners get 15% less light (vignetting)

def lens(card_image):
    # card_image: 27x27 list of ink names. Returns 9x9 spots of [blue, green, red] currents.
    looked_up = {}
    raw = []
    for row in card_image:
        raw_row = []
        for ink in row:
            if ink not in looked_up:
                looked_up[ink] = ink_currents(ink)
            raw_row.append(looked_up[ink])
        raw.append(raw_row)

    # Blur: each fine pixel gets a weighted mix of its neighbors
    reach = 3
    kernel = {}
    total = 0.0
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            kernel[(dy, dx)] = math.exp(-(dx * dx + dy * dy) / (2 * blur * blur))
            total = total + kernel[(dy, dx)]
    blurred = []
    for y in range(fine):
        blurred_row = []
        for x in range(fine):
            mix = [0.0, 0.0, 0.0]
            for (dy, dx), k in kernel.items():
                yy = min(max(y + dy, 0), fine - 1)   # past the card's edge: same as the edge
                xx = min(max(x + dx, 0), fine - 1)
                for i in range(3):
                    mix[i] = mix[i] + k / total * raw[yy][xx][i]
            # Vignetting: dimmer away from the center
            r2 = ((x - 13) ** 2 + (y - 13) ** 2) / (2 * 13 ** 2)
            dim = 1 - corner_dimming * r2
            blurred_row.append([m * dim for m in mix])
        blurred.append(blurred_row)

    # Each spot's diodes collect the light on their 3x3 fine pixels
    spots = []
    for sy in range(9):
        spot_row = []
        for sx in range(9):
            got = [0.0, 0.0, 0.0]
            for y in range(sy * 3, sy * 3 + 3):
                for x in range(sx * 3, sx * 3 + 3):
                    for i in range(3):
                        got[i] = got[i] + blurred[y][x][i] / 9
            spot_row.append(got)
        spots.append(spot_row)
    return spots

# ---------------- Cards ----------------
def solid(ink):
    return [[ink] * fine for y in range(fine)]

def side_by_side(left, right):
    return [[left if x < fine // 2 else right for x in range(fine)] for y in range(fine)]

def checker(ink_a, ink_b, square):
    # square = size of each checker square in fine pixels (3 = one diode spot)
    return [[ink_a if (x // square + y // square) % 2 == 0 else ink_b for x in range(fine)] for y in range(fine)]

# ---------------- MNIST digit cards ----------------
mnist_file = "mnist.npz"
if not os.path.exists(mnist_file):
    print("downloading MNIST...")
    urllib.request.urlretrieve("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz", mnist_file)
mnist = np.load(mnist_file, allow_pickle=False)
digit_images = mnist["x_test"]
digit_labels = mnist["y_test"]

def digit_card(index):
    # 28x28 MNIST pixels -> a 27x27 card (drop one empty border row and column)
    pixels = digit_images[index]
    return [[round(float(pixels[y][x]) / 255, 2) for x in range(fine)] for y in range(fine)]

# Two examples of each digit, 0 to 9
chosen = []
for digit in range(10):
    found = [i for i in range(len(digit_labels)) if digit_labels[i] == digit][:2]
    chosen = chosen + found

# ---------------- The neurons ----------------
capacitance = 30e-15           # farads, each neuron
threshold = 0.5                # volts
threshold_mismatch = 0.02      # each neuron's threshold is up to about 2% off
leak_time = 2e-3               # seconds: charge slowly leaks off the capacitor
reset_time = 1e-6              # seconds: after a spike, the capacitor is held empty this long
electron = 1.602e-19           # coulombs

dt = 1e-7                      # 0.1 microsecond per step
steps = 50000                  # 5 milliseconds per card

# Wiring for each color neuron (same as color_neurons_physical.py):
# (blue, green, red) diodes. + charges, - drains, size = strength
neurons = {
    "red":   [+0.18, -0.69, +1.0],
    "green": [-0.36, +1.0, -0.33],
    "blue":  [+1.0, -0.46, +0.14],
}

# Fixed flaws, made once like on a real chip: every neuron has its own 27 diodes
diode_gain = {}
neuron_threshold = {}
for ny in range(3):
    for nx in range(3):
        for name in neurons:
            diode_gain[(ny, nx, name)] = [[[1 + random.gauss(0, mismatch) for color in range(3)]
                                           for sx in range(3)] for sy in range(3)]
            neuron_threshold[(ny, nx, name)] = threshold * (1 + random.gauss(0, threshold_mismatch))

def fire_rate(charge_current, drain_current, my_threshold):
    charge_electrons = charge_current * dt / electron
    drain_electrons = drain_current * dt / electron
    voltage = 0.0
    hold = 0
    spikes = 0
    for step in range(steps):
        if hold > 0:
            hold = hold - 1
            continue
        # Photon noise on both the charging and the draining current
        electrons_in = random.gauss(charge_electrons, math.sqrt(charge_electrons))
        electrons_out = random.gauss(drain_electrons, math.sqrt(drain_electrons))
        voltage = voltage + (electrons_in - electrons_out) * electron / capacitance
        voltage = voltage - voltage / leak_time * dt
        if voltage < 0.0:
            voltage = 0.0      # the capacitor can't be drained below empty
        if voltage >= my_threshold:
            spikes = spikes + 1
            voltage = 0.0
            hold = int(reset_time / dt)
    return spikes / (steps * dt)

def look_at(card_image):
    # Returns the fire rates: rates[ny][nx] = [red, green, blue] neuron rates for that patch
    spots = lens(card_image)
    rates = []
    for ny in range(3):
        rate_row = []
        for nx in range(3):
            patch_rates = []
            for name, wiring in neurons.items():
                gain = diode_gain[(ny, nx, name)]
                charge = 0.0
                drain = 0.0
                for sy in range(3):
                    for sx in range(3):
                        spot = spots[ny * 3 + sy][nx * 3 + sx]
                        for i in range(3):
                            current = (spot[i] * gain[sy][sx][i] + dark_current) * abs(wiring[i])
                            if wiring[i] > 0:
                                charge = charge + current
                            else:
                                drain = drain + current
                patch_rates.append(fire_rate(charge, drain, neuron_threshold[(ny, nx, name)]))
            rate_row.append(patch_rates)
        rates.append(rate_row)
    return rates

# White balance: each neuron's rate on a white card counts as full brightness
white_rates = look_at(solid("white"))

def picture(rates):
    # Turn fire rates into pixel colors (0 to 1 for red, green, blue)
    image = []
    for ny in range(3):
        row = []
        for nx in range(3):
            pixel = []
            for i in range(3):
                full = max(white_rates[ny][nx][i], 1.0)
                pixel.append(min(rates[ny][nx][i] / full, 1.0))
            row.append(pixel)
        image.append(row)
    return image

print("what the neurons see (gray level of each pixel, 0 = black, 1 = white)")
fig, axes = plt.subplots(4, 10, figsize=(16, 7))
for n, index in enumerate(chosen):
    card = digit_card(index)
    seen = picture(look_at(card))
    print("  digit", digit_labels[index])
    for row in seen:
        print("      ", "  ".join(str(round(sum(pixel) / 3, 2)) for pixel in row))

    card_ax = axes[(n % 2) * 2][n // 2]
    seen_ax = axes[(n % 2) * 2 + 1][n // 2]
    card_ax.imshow([[1 - v for v in row] for row in card], cmap="gray", vmin=0, vmax=1)
    card_ax.set_title("digit " + str(digit_labels[index]), fontsize=10)
    seen_ax.imshow(seen, interpolation="nearest")
    for ax in [card_ax, seen_ax]:
        ax.set_xticks([])
        ax.set_yticks([])
for r in [0, 2]:
    axes[r][0].set_ylabel("the card")
    axes[r + 1][0].set_ylabel("what the\nneurons see")
fig.suptitle("MNIST digits through the 3x3 neuron camera")
plt.tight_layout()
plt.savefig("mnist_camera.png")
plt.show()
