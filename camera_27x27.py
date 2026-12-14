# 27x27 camera: the camera from camera_picture.py, scaled up from 3x3 to 27x27 patches.
#
# Same physics: daylight on a printed card, a lens (a little blur, dimmer corners,
# IR-cut filter), photodiodes with noise, dark current and mismatch, leaky capacitors,
# reset time. Each of the 729 patches has a red, a green and a blue neuron, each with
# 27 diodes (3x3 spots, a blue, green and red diode per spot) and its own capacitor:
# 2,187 neurons and 59,049 diodes. Each patch's three fire rates become one pixel,
# so the picture is 27x27.
#
# With this many neurons, plain Python loops are too slow, so this script uses numpy
# to run all the neurons at once. The math for each neuron is the same as before.

import os
import math
import urllib.request
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)

patches = 27                   # 27x27 patches = the picture's pixels
spots = patches * 3            # 81x81 diode spots
fine = spots * 3               # 243x243: the card is drawn 3 times finer than the spots

# ---------------- Light (same as before) ----------------
wavelengths = np.arange(400, 701, 10)     # nm (the lens's IR-cut filter stops the rest)
meters = wavelengths * 1e-9
sun = 1.0 / (meters ** 5 * (np.exp(1.4388e-2 / (meters * 5500)) - 1))   # 5500 K daylight

# ---------------- Printed card inks (same as before) ----------------
paper_white = 0.85
ink_black = 0.05

def step_up(edge):
    return 1.0 / (1.0 + np.exp(-(wavelengths - edge) / 12))

ink_amount = {
    "white": np.ones(len(wavelengths)),
    "black": np.zeros(len(wavelengths)),
    "red": step_up(590),
    "green": step_up(490) * (1 - step_up(580)),
    "blue": 1 - step_up(510),
    "yellow": step_up(500),
    "cyan": 1 - step_up(585),
    "magenta": 1 - step_up(490) * (1 - step_up(590)),
}

# ---------------- Photodiodes (same as before) ----------------
peak_current = 30e-12          # amps, a white card on a green diode
color_peaks = [450, 540, 600]  # nm: blue, green, red diode filters
color_width = 50               # nm
dark_current = 1e-15           # amps per diode
mismatch = 0.05                # each diode up to about 5% off

filters = np.array([np.exp(-0.5 * ((wavelengths - p) / color_width) ** 2) for p in color_peaks])
scale = peak_current / np.sum(sun * paper_white * filters[1])

def ink_currents(ink):
    # Current from one diode of each color (blue, green, red) if this ink filled it
    reflect = ink_black + (paper_white - ink_black) * ink_amount[ink]
    return scale * filters @ (sun * reflect)

# ---------------- Lens (same as before) ----------------
blur = 1.2                     # lens blur, in fine pixels (about 0.4 of a spot)
corner_dimming = 0.15          # corners get 15% less light

def blur_1d(image, axis):
    reach = 3
    weights = np.exp(-np.arange(-reach, reach + 1) ** 2 / (2 * blur * blur))
    weights = weights / weights.sum()
    padded = np.pad(image, [(reach, reach) if a == axis else (0, 0) for a in range(image.ndim)], mode="edge")
    out = np.zeros_like(image)
    for k, w in enumerate(weights):
        out = out + w * np.take(padded, range(k, k + image.shape[axis]), axis=axis)
    return out

center = (fine - 1) / 2
yy, xx = np.mgrid[0:fine, 0:fine]
dimming = 1 - corner_dimming * ((xx - center) ** 2 + (yy - center) ** 2) / (2 * center ** 2)

def lens(card_currents):
    # card_currents: (243, 243, 3) currents for blue, green, red diodes at each fine pixel
    # returns (81, 81, 3): the light each spot's three diodes collect
    blurred = blur_1d(blur_1d(card_currents, 0), 1) * dimming[:, :, None]
    return blurred.reshape(spots, 3, spots, 3, 3).mean(axis=(1, 3))

# ---------------- The neurons (same as before) ----------------
capacitance = 30e-15           # farads, each neuron
threshold = 0.5                # volts
threshold_mismatch = 0.02
leak_time = 2e-3               # seconds
reset_time = 1e-6              # seconds
electron = 1.602e-19           # coulombs

dt = 1e-7                      # 0.1 microsecond per step
steps = 50000                  # 5 milliseconds per card

# Wiring for each color neuron (same as color_neurons_physical.py):
# rows = red, green, blue neuron; columns = blue, green, red diodes
wiring = np.array([[+0.18, -0.69, +1.0],
                   [-0.36, +1.0, -0.33],
                   [+1.0, -0.46, +0.14]])

# Fixed flaws, made once like on a real chip:
# every neuron has its own 27 diodes: (patch y, patch x, neuron, spot y, spot x, diode color)
diode_gain = 1 + rng.normal(0, mismatch, (patches, patches, 3, 3, 3, 3))
neuron_threshold = threshold * (1 + rng.normal(0, threshold_mismatch, (patches, patches, 3)))

def look_at(card_currents):
    # Returns fire rates, shape (27, 27, 3): red, green, blue neuron of each patch
    spot_light = lens(card_currents).reshape(patches, 3, patches, 3, 3).transpose(0, 2, 1, 3, 4)
    # Each neuron's 27 diodes: light x mismatch + dark current, times wiring strength
    diode = spot_light[:, :, None] * diode_gain + dark_current          # (27,27,3,3,3,3)
    signed = diode * wiring[None, None, :, None, None, :]
    charge = np.where(signed > 0, signed, 0).sum(axis=(3, 4, 5))
    drain = np.where(signed < 0, -signed, 0).sum(axis=(3, 4, 5))

    charge_electrons = charge * dt / electron
    drain_electrons = drain * dt / electron
    voltage = np.zeros_like(charge)
    hold = np.zeros(charge.shape, dtype=int)
    spikes = np.zeros(charge.shape)
    hold_steps = int(reset_time / dt)
    for step in range(steps):
        active = hold == 0
        # Photon noise on both the charging and the draining current
        electrons_in = rng.normal(charge_electrons, np.sqrt(charge_electrons))
        electrons_out = rng.normal(drain_electrons, np.sqrt(drain_electrons))
        new_voltage = voltage + (electrons_in - electrons_out) * electron / capacitance
        new_voltage = new_voltage - new_voltage / leak_time * dt
        new_voltage = np.maximum(new_voltage, 0.0)        # can't drain below empty
        voltage = np.where(active, new_voltage, voltage)
        fired = active & (voltage >= neuron_threshold)
        spikes = spikes + fired
        voltage = np.where(fired, 0.0, voltage)
        hold = np.where(fired, hold_steps, np.maximum(hold - 1, 0))
    return spikes / (steps * dt)

# ---------------- Cards ----------------
def ink_card(ink_image):
    # ink_image: 243x243 list of ink names
    table = {ink: ink_currents(ink) for ink in ink_amount}
    return np.array([[table[ink] for ink in row] for row in ink_image])

def solid(ink):
    return [[ink] * fine for y in range(fine)]

def side_by_side(left, right):
    return [[left if x < fine // 2 else right for x in range(fine)] for y in range(fine)]

def checker(ink_a, ink_b, square):
    return [[ink_a if (x // square + y // square) % 2 == 0 else ink_b for x in range(fine)] for y in range(fine)]

mnist_file = "mnist.npz"
if not os.path.exists(mnist_file):
    print("downloading MNIST...")
    urllib.request.urlretrieve("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz", mnist_file)
mnist = np.load(mnist_file, allow_pickle=False)

def digit_card(index):
    # The 28x28 digit printed to fill the card: 0 = white paper, 1 = full black ink
    pixels = mnist["x_test"][index] / 255
    ink = pixels[(np.arange(fine) * 28) // fine][:, (np.arange(fine) * 28) // fine]
    white = ink_currents("white")
    black = ink_currents("black")
    return white * (1 - ink[:, :, None]) + black * ink[:, :, None]

# White balance: each neuron's rate on a white card counts as full brightness
print("white balance...")
white_rates = np.maximum(look_at(ink_card(solid("white"))), 1.0)

def picture(card_currents):
    return np.minimum(look_at(card_currents) / white_rates, 1.0)

# ---------------- Show it cards ----------------
swatch = {"red": "#d62728", "green": "#2ca02c", "blue": "#1f5fd6", "yellow": "#f2d21b",
          "cyan": "#17becf", "magenta": "#d61fd6", "white": "#f4f4f4", "black": "#111111"}

def show(cards, title, file_name, rows=1):
    per_row = (len(cards) + rows - 1) // rows
    fig, axes = plt.subplots(2 * rows, per_row, figsize=(2.3 * per_row, 4.6 * rows))
    for n, (name, (card_image, card_currents)) in enumerate(cards.items()):
        print("  ", name)
        r = (n // per_row) * 2
        c = n % per_row
        axes[r][c].imshow(card_image, cmap="gray", vmin=0, vmax=1)
        axes[r][c].set_title(name, fontsize=10)
        axes[r + 1][c].imshow(picture(card_currents), interpolation="nearest")
        for ax in [axes[r][c], axes[r + 1][c]]:
            ax.set_xticks([])
            ax.set_yticks([])
        if c == 0:
            axes[r][c].set_ylabel("the card")
            axes[r + 1][c].set_ylabel("what the\nneurons see")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(file_name)

def color_cards(named_images):
    cards = {}
    for name, image in named_images.items():
        shown = [[[int(swatch[ink][i:i + 2], 16) / 255 for i in (1, 3, 5)] for ink in row] for row in image]
        cards[name] = (shown, ink_card(image))
    return cards

if __name__ == "__main__":
    # MNIST digits: two of each, 0 to 9
    digit_cards = {}
    for digit in range(10):
        for k, index in enumerate(np.where(mnist["y_test"] == digit)[0][:2]):
            card = digit_card(index)
            shown = 1 - mnist["x_test"][index] / 255
            digit_cards["digit " + str(digit) + ("" if k == 0 else " ")] = (shown, card)
    print("MNIST digits")
    show(digit_cards, "MNIST digits through the 27x27 neuron camera", "camera_27x27_mnist.png", rows=2)

    print("Solid colors")
    show(color_cards({ink: solid(ink) for ink in ["red", "green", "blue", "yellow", "cyan", "magenta"]}),
         "Solid colors, 27x27 camera", "camera_27x27_solid_colors.png")

    print("Two colors side by side")
    show(color_cards({
        "red | green": side_by_side("red", "green"),
        "red | blue": side_by_side("red", "blue"),
        "green | blue": side_by_side("green", "blue"),
        "yellow | blue": side_by_side("yellow", "blue"),
        "cyan | red": side_by_side("cyan", "red"),
        "magenta | green": side_by_side("magenta", "green"),
    }), "Two colors side by side, 27x27 camera", "camera_27x27_side_by_side.png")

    print("Checkerboards")
    show(color_cards({
        "red/green big": checker("red", "green", fine // 3),
        "red/green small": checker("red", "green", fine // 9),
        "red/green tiny": checker("red", "green", fine // 27),
        "black/white big": checker("black", "white", fine // 3),
        "black/white small": checker("black", "white", fine // 9),
        "black/white tiny": checker("black", "white", fine // 27),
    }), "Checkerboards, 27x27 camera", "camera_27x27_checkerboards.png")

    plt.show()
