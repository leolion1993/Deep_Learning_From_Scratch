# Physical neuron array: the 3x3 grid of 9 color neurons (27 photodiodes and one
# capacitor each, 243 diodes in all) behind a lens, looking at printed cards.
#
# What happens, like the real thing:
# 1. Daylight (a full spectrum, not one color) shines on a printed card.
# 2. The card's ink reflects some wavelengths and soaks up others.
# 3. A lens focuses the card onto the diodes. The image is a little blurry,
#    a little dimmer in the corners, and an IR-cut filter blocks light past 700 nm.
# 4. Each diode turns the light that lands on it into current, through its color filter.
# 5. Flaws: photon noise, dark current, diodes that don't quite match, charge
#    leaking off the capacitor, thresholds that don't quite match, and a short
#    reset time after each spike.
# 6. Each neuron's capacitor charges and fires. We count spikes for 5 ms per card.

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

# ---------------- The 9 neurons ----------------
capacitance = 30e-15           # farads, each neuron
threshold = 0.5                # volts
threshold_mismatch = 0.02      # each neuron's threshold is up to about 2% off
leak_time = 2e-3               # seconds: charge slowly leaks off the capacitor
reset_time = 1e-6              # seconds: after a spike, the capacitor is held empty this long
electron = 1.602e-19           # coulombs

dt = 1e-7                      # 0.1 microsecond per step
steps = 50000                  # 5 milliseconds per card

# Fixed flaws, made once like on a real chip
diode_gain = [[[1 + random.gauss(0, mismatch) for color in range(3)] for sx in range(9)] for sy in range(9)]
neuron_threshold = [[threshold * (1 + random.gauss(0, threshold_mismatch)) for c in range(3)] for r in range(3)]

def look_at(card_image):
    spots = lens(card_image)
    rate_map = []
    for ny in range(3):
        rate_row = []
        for nx in range(3):
            # This neuron's 27 diodes: the 3x3 spots in its part of the image
            current = 0.0
            for sy in range(ny * 3, ny * 3 + 3):
                for sx in range(nx * 3, nx * 3 + 3):
                    for i in range(3):
                        current = current + spots[sy][sx][i] * diode_gain[sy][sx][i] + dark_current
            electrons_per_step = current * dt / electron

            voltage = 0.0
            hold = 0
            spikes = 0
            for step in range(steps):
                if hold > 0:
                    hold = hold - 1
                    continue
                # Photon noise: the number of electrons each step is random
                electrons = random.gauss(electrons_per_step, math.sqrt(electrons_per_step))
                voltage = voltage + electrons * electron / capacitance
                voltage = voltage - voltage / leak_time * dt
                if voltage >= neuron_threshold[ny][nx]:
                    spikes = spikes + 1
                    voltage = 0.0
                    hold = int(reset_time / dt)
            rate_row.append(spikes / (steps * dt))
        rate_map.append(rate_row)
    return rate_map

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
        "red": solid("red"), "green": solid("green"), "blue": solid("blue"),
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

swatch = {"red": "#d62728", "green": "#2ca02c", "blue": "#1f5fd6", "yellow": "#f2d21b",
          "cyan": "#17becf", "magenta": "#d61fd6", "white": "#f4f4f4", "black": "#111111"}

for set_name, cards in card_sets.items():
    print(set_name, "(fire rates, thousand spikes per second)")
    results = {}
    for card_name, image in cards.items():
        results[card_name] = look_at(image)
        print("  ", card_name)
        for row in results[card_name]:
            print("      ", "  ".join(str(round(r / 1000, 1)).rjust(5) for r in row))

    # Plot: each card on top, the 9 neurons' fire rates below
    fig, axes = plt.subplots(2, len(cards), figsize=(2.6 * len(cards), 5.4))
    for col, card_name in enumerate(cards):
        card_ax = axes[0][col]
        rate_ax = axes[1][col]
        image = cards[card_name]
        card_ax.imshow([[[int(swatch[ink][i:i + 2], 16) / 255 for i in (1, 3, 5)] for ink in row] for row in image])
        for line in [8.5, 17.5]:
            card_ax.axhline(line, color="gray", linewidth=0.8)
            card_ax.axvline(line, color="gray", linewidth=0.8)
        card_ax.set_xticks([])
        card_ax.set_yticks([])
        card_ax.set_title(card_name, fontsize=10)

        rate_map = results[card_name]
        rate_ax.imshow([[r / 1000 for r in row] for row in rate_map], cmap="gray", vmin=0, vmax=40)
        for r in range(3):
            for c in range(3):
                rate_ax.text(c, r, str(round(rate_map[r][c] / 1000, 1)), ha="center", va="center",
                             color="tab:orange", fontsize=10)
        rate_ax.set_xticks([])
        rate_ax.set_yticks([])
    axes[0][0].set_ylabel("card\n(gray lines: each\nneuron's part)")
    axes[1][0].set_ylabel("fire rate\n(thousand / s)")
    fig.suptitle(set_name)
    plt.tight_layout()
    file_name = "physical_" + set_name.lower().replace(" ", "_") + ".png"
    plt.savefig(file_name)

plt.show()
