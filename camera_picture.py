# Camera picture: the neurons output what they "see" as a picture.
#
# The 3x3 grid from physical_neuron_array.py looks at printed cards through the lens.
# Each of the 9 patches now has three neurons: a red, a green and a blue one, wired
# like color_neurons_physical.py (27 diodes each, its own capacitor). Each patch's
# three fire rates become one pixel: the red neuron's rate sets how red the pixel is,
# green sets green, blue sets blue. 9 patches = a 3x3 picture.
#
# Like a real camera, it's white-balanced first: we show it a white card and
# remember each neuron's rate as "full brightness".

import math
import random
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

card_sets = {
    "Solid colors": {
        "white": solid("white"), "red": solid("red"), "green": solid("green"), "blue": solid("blue"),
        "yellow": solid("yellow"), "cyan": solid("cyan"), "magenta": solid("magenta"),
    },
    "Two colors side by side": {
        "red | green": side_by_side("red", "green"),
        "red | blue": side_by_side("red", "blue"),
        "green | blue": side_by_side("green", "blue"),
        "yellow | blue": side_by_side("yellow", "blue"),
        "cyan | red": side_by_side("cyan", "red"),
        "magenta | green": side_by_side("magenta", "green"),
    },
    "Checkerboards": {
        "red/green big": checker("red", "green", 9),
        "red/green small": checker("red", "green", 3),
        "red/green tiny": checker("red", "green", 1),
        "black/white big": checker("black", "white", 9),
        "black/white small": checker("black", "white", 3),
        "black/white tiny": checker("black", "white", 1),
    },
}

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

swatch = {"red": "#d62728", "green": "#2ca02c", "blue": "#1f5fd6", "yellow": "#f2d21b",
          "cyan": "#17becf", "magenta": "#d61fd6", "white": "#f4f4f4", "black": "#111111"}

for set_name, cards in card_sets.items():
    print(set_name)
    fig, axes = plt.subplots(2, len(cards), figsize=(2.4 * len(cards), 5))
    for col, card_name in enumerate(cards):
        image = cards[card_name]
        seen = picture(look_at(image))
        print("  ", card_name)
        for row in seen:
            print("      ", "   ".join("(" + " ".join(str(round(v, 2)) for v in pixel) + ")" for pixel in row))

        card_ax = axes[0][col]
        card_ax.imshow([[[int(swatch[ink][i:i + 2], 16) / 255 for i in (1, 3, 5)] for ink in row] for row in image])
        card_ax.set_xticks([])
        card_ax.set_yticks([])
        card_ax.set_title(card_name, fontsize=10)

        seen_ax = axes[1][col]
        seen_ax.imshow(seen, interpolation="nearest")
        seen_ax.set_xticks([])
        seen_ax.set_yticks([])
    axes[0][0].set_ylabel("the card")
    axes[1][0].set_ylabel("what the\nneurons see")
    fig.suptitle(set_name)
    plt.tight_layout()
    plt.savefig("camera_picture_" + set_name.lower().replace(" ", "_") + ".png")

plt.show()
