# Wide-spectrum camera: the camera from camera_27x27.py, widened from red/green/blue
# to 9 bands, from deep ultraviolet (260 nm) to thermal infrared (10 um), and made
# bigger: 81x81 patches.
#
# Each of the 6,561 patches has 9 neurons, one per band. Each neuron works like the RGB
# ones: detectors for its own band charge its capacitor, detectors for the neighboring
# bands are wired the other way round and drain it, and it fires when the capacitor
# reaches its threshold.
#
# No single detector material covers this whole range, so a patch mixes four kinds:
#   deep UV            AlGaN photodiode (sees 230-280 nm, blind to sunlight's longer light)
#   near UV to near IR silicon photodiodes behind color filters (6 bands)
#   short-wave IR      InGaAs photodiode (900-1,700 nm)
#   thermal IR         microbolometer: a tiny resistor that warms up when it absorbs
#                      8-14 um heat glow. A shaded twin drains, so only the difference counts.
# No glass passes all of this either (glass blocks deep UV and thermal IR), so the
# "lens" is two aluminum mirrors, which reflect UV through thermal IR.
#
# Light: real measured sunlight (the ASTM G173 standard spectrum, downloaded on first run).
# The scene: a person in a garden, holding a hot mug, with sunscreen on one cheek, next to
# a leafy plant, with grass below and blue sky behind. A normal photo can't be used: it has
# no UV or IR in it. So the scene is drawn from materials, and each material's reflectance
# curve is typed in by hand from the shapes of published measurements (not the measured
# data files themselves).
# Thermal: everything glows by its own temperature. Skin and the mug have fixed temperatures
# (body heat, hot drink); the rest come from a simple heat balance: sunlight absorbed
# versus heat carried off by the air (and by evaporating water, for leaves).

import os
import math
import urllib.request
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)

patches = 81                   # 81x81 patches = the picture's pixels
spots = patches * 3            # 243x243 detector spots
fine = spots * 3               # 729x729: the scene is drawn 3 times finer than the spots

# ---------------- Sunlight (real, measured) ----------------
sun_file = "ASTMG173.csv"
if not os.path.exists(sun_file):
    print("downloading the ASTM G173 sunlight spectrum...")
    urllib.request.urlretrieve("https://raw.githubusercontent.com/pvlib/pvlib-python/main/pvlib/data/ASTMG173.csv", sun_file)
table = np.loadtxt(sun_file, delimiter=",", skiprows=2)
wavelengths = np.arange(220, 1701, 5.0)                    # nm
sun = np.interp(wavelengths, table[:, 0], table[:, 2], left=0.0)   # W/m2 per nm, sunlight on the ground
# (Below 290 nm the ozone layer removes almost all sunlight, and the data shows it.)

def curve(points):
    # Straight lines between (wavelength, value) points
    return np.interp(wavelengths, [p[0] for p in points], [p[1] for p in points])

# ---------------- The scene's materials ----------------
paper = curve([(220, 0.20), (300, 0.35), (350, 0.55), (400, 0.78), (450, 0.85), (1300, 0.85),
               (1450, 0.65), (1550, 0.75), (1700, 0.75)])   # plain paper, no optical brightener

def step_up(edge):
    return 1.0 / (1.0 + np.exp(-(wavelengths - edge) / 12))

# Dyes absorb UV, color the visible, and are see-through in infrared,
# so in IR a dyed shirt looks like plain white cotton.
dye_uv = 0.15 + 0.85 * step_up(400)
dye_ir = step_up(730)
cotton = 0.95 * paper

leaf = curve([(220, 0.04), (400, 0.05), (450, 0.06), (500, 0.08), (550, 0.14), (600, 0.09),
              (670, 0.05), (700, 0.12), (750, 0.48), (800, 0.52), (1100, 0.50), (1200, 0.45),
              (1300, 0.47), (1450, 0.22), (1550, 0.33), (1650, 0.38), (1700, 0.37)])
skin = curve([(220, 0.05), (300, 0.08), (365, 0.15), (400, 0.20), (450, 0.28), (500, 0.32), (540, 0.30),
              (575, 0.30), (600, 0.45), (650, 0.58), (700, 0.62), (900, 0.62), (970, 0.55), (1100, 0.60),
              (1200, 0.50), (1300, 0.50), (1450, 0.10), (1550, 0.20), (1700, 0.25)])   # light skin
zinc_oxide = 0.1 + 0.9 * step_up(385)     # mineral sunscreen: blocks light below ~380 nm

materials = {
    "paper": paper,            # not in the scene: the white reference the chip is designed around
    "sky": np.minimum(1.0, 0.3 * (450 / wavelengths) ** 4),   # blue sky (scattered sunlight)
    "grass": leaf,
    "leaves": leaf,
    "skin": skin,
    "sunscreen": (0.8 * skin + 0.15) * zinc_oxide,   # a white-ish layer on skin
    "hair": curve([(220, 0.03), (500, 0.04), (600, 0.06), (700, 0.10), (850, 0.18), (1000, 0.25),
                   (1300, 0.32), (1450, 0.25), (1700, 0.30)]),   # dark brown hair
    "blue shirt": cotton * (0.06 + 0.94 * np.maximum(1 - step_up(510), dye_ir) * dye_uv),
    "mug": curve([(220, 0.10), (300, 0.15), (360, 0.30), (400, 0.70), (450, 0.82), (1700, 0.80)]),  # white glazed
}
emissivity = {"paper": 0.93, "sky": 1.0, "grass": 0.97, "leaves": 0.97, "skin": 0.98, "sunscreen": 0.96,
              "hair": 0.95, "blue shirt": 0.90, "mug": 0.92}   # how well each glows at 10 um (1 = perfect)

# ---------------- Temperatures ----------------
air = 25.0                     # degrees C
temperature = {
    "skin": 34.0, "sunscreen": 34.0,   # the body keeps skin near 34 C
    "mug": 60.0,                       # hot drink
    "sky": -30.0,                      # a clear sky glows like something very cold at 10 um
}
cooling = {"paper": 25.0, "grass": 50.0, "leaves": 50.0, "hair": 40.0, "blue shirt": 40.0}   # W/m2 per degree
sweat = {"grass": 250.0, "leaves": 250.0}   # W/m2 carried off by evaporating water
for name, reflect in materials.items():
    if name not in temperature:
        absorbed = np.sum(sun * (1 - reflect)) * 5.0   # W/m2 of sunlight absorbed (5 nm steps)
        temperature[name] = air + (absorbed - sweat.get(name, 0.0)) / cooling[name]
# (The shirt is also warmed by the body under it; that's ignored.)

# ---------------- Optics: two aluminum mirrors ----------------
f_number = 1.0                 # fast optics, which the thermal band needs
mirror = curve([(220, 0.92), (400, 0.92), (700, 0.90), (800, 0.87), (850, 0.865), (900, 0.89),
                (1000, 0.94), (1500, 0.97), (1700, 0.97)])
optics = mirror ** 2           # light bounces off two mirrors
optics_thermal = 0.98 ** 2
to_image = 1.0 / (4 * f_number ** 2 + 1)   # scene brightness -> light on the chip
blur = 1.2                     # optics blur, in fine pixels
corner_dimming = 0.15

# ---------------- Photodiodes (bands 0-7) ----------------
def quantum_efficiency(points):
    # electrons per photon -> amps per watt
    return curve(points) * wavelengths / 1240.0

silicon = quantum_efficiency([(220, 0.0), (280, 0.25), (350, 0.45), (400, 0.60), (500, 0.75), (700, 0.80),
                              (800, 0.75), (900, 0.60), (1000, 0.25), (1100, 0.02), (1150, 0.0), (1700, 0.0)])
algan = quantum_efficiency([(220, 0.30), (250, 0.50), (270, 0.45), (280, 0.10), (290, 0.0), (1700, 0.0)])
ingaas = quantum_efficiency([(220, 0.0), (870, 0.0), (900, 0.40), (1000, 0.70), (1600, 0.85), (1650, 0.60),
                             (1700, 0.10)])

def color_filter(peak, width=50):
    return np.exp(-0.5 * ((wavelengths - peak) / width) ** 2)   # 50 nm wide, like the RGB camera

bands = ["deep UV 260", "near UV 365", "blue 450", "green 540", "red 600", "deep red 700",
         "near IR 850", "short IR 1300", "thermal 10um"]
response = np.array([algan,
                     silicon * color_filter(365, 15),   # narrow UV-pass filter, so violet light doesn't leak in
                     silicon * color_filter(450),
                     silicon * color_filter(540),
                     silicon * color_filter(600),
                     silicon * color_filter(700),
                     silicon * color_filter(850),
                     ingaas])   # amps per watt, bands 0-7
dark_current = np.array([0.01e-15, 1e-15, 1e-15, 1e-15, 1e-15, 1e-15, 1e-15, 10e-15])   # amps
mismatch = 0.05

def light_per_um2(reflect):
    # watts per nm landing on 1 um2 of chip, looking at this material
    return sun * reflect * optics * to_image * 1e-12

# Detector size, chosen once on the chip: so that white paper gives about 30 pA per detector
# (between 1 and 20 um across). The deep UV one gets the largest size: sunlight has
# almost nothing for it.
target = 30e-12
paper_per_um2 = response @ light_per_um2(paper) * 5.0
side = np.clip(np.sqrt(target / np.maximum(paper_per_um2, 1e-30)), 1, 20)
area = side ** 2               # um2

# Wiring (same rule for every band): own band charges at full size. Each neighbor band
# drains, in proportion to how much its light overlaps this band's. All the drains together
# are sized to cancel half of what white paper gives, so mixed light still gets through
# (like the loosened drains of the RGB neurons). No fitting to the test scene.
seen = response * light_per_um2(paper)                    # what each band sees of white paper, per nm
paper_current = paper_per_um2 * area                      # each detector on white paper, amps
wiring = np.zeros((8, 8))
for b in range(8):
    wiring[b, b] = 1.0
    overlap = {}
    for n in [b - 1, b + 1]:
        if 0 <= n < 8:
            overlap[n] = np.sum(seen[b] * seen[n]) / max(np.sum(seen[n] * seen[n]), 1e-60)
    drained = sum(overlap[n] * paper_current[n] for n in overlap)
    if drained > 0:
        for n in overlap:
            wiring[b, n] = -0.5 * paper_current[b] / drained * overlap[n]

# ---------------- Microbolometer (band 8) ----------------
bolo_side = 17.0               # um
bolo_absorb = 0.8              # of the 8-14 um light hitting it
bolo_conductance = 1e-8        # W per degree: how well its thin legs carry heat away
bolo_resistance = 100e3        # ohms
bolo_tcr = -0.02               # resistance falls 2% per degree warmer (vanadium oxide)
bolo_bias = 3.3e-3             # volts across it: about 33 nA, keeps power tiny
bolo_trim = 0.001              # after factory trimming, each pixel's offset is within ~0.1%
chip_temperature = air
boltzmann = 1.381e-23

def glow_8_to_14(celsius):
    # W/m2 a perfect black body gives off between 8 and 14 um (Planck's law)
    t = celsius + 273.15
    um = np.arange(8.0, 14.01, 0.05)
    m = um * 1e-6
    return np.sum(3.7418e-16 / (m ** 5 * (np.exp(1.4388e-2 / (m * t)) - 1))) * 0.05e-6

def bolo_warming(name):
    # How much warmer than the chip the bolometer gets, looking at this material
    glow = emissivity[name] * glow_8_to_14(temperature[name])
    power = (glow - glow_8_to_14(chip_temperature)) * optics_thermal * to_image * bolo_side ** 2 * 1e-12 * bolo_absorb
    return power / bolo_conductance

# The shaded twin drains: sized so a scene at 0 C would give zero
bolo_current = bolo_bias / bolo_resistance
cold_warming = (0.95 * glow_8_to_14(0.0) - glow_8_to_14(chip_temperature)) * optics_thermal * to_image \
               * bolo_side ** 2 * 1e-12 * bolo_absorb / bolo_conductance
twin_size = 1 - bolo_tcr * cold_warming

# ---------------- The neurons (same as the RGB camera) ----------------
capacitance = 30e-15
threshold = 0.5
threshold_mismatch = 0.02
leak_time = 2e-3
reset_time = 1e-6
electron = 1.602e-19
dt = 1e-7
steps = 50000                  # 5 ms

# Fixed flaws, made once like on a real chip
# photodiodes: (patch y, patch x, neuron, spot y, spot x, detector band)
diode_gain = 1 + rng.normal(0, mismatch, (patches, patches, 8, 3, 3, 8))
bolo_gain = 1 + rng.normal(0, bolo_trim, (patches, patches, 3, 3))
neuron_threshold = threshold * (1 + rng.normal(0, threshold_mismatch, (patches, patches, 9)))

# ---------------- The scene: a person in a garden ----------------
names = list(materials)
layout = np.full((fine, fine), names.index("sky"))
y, x = np.mgrid[0:fine, 0:fine] / fine        # 0 to 1 across the picture

def paint(name, where):
    layout[where] = names.index(name)

def ellipse(cx, cy, rx, ry, angle=0.0):
    dx = x - cx
    dy = y - cy
    c, s_ = math.cos(angle), math.sin(angle)
    return ((dx * c + dy * s_) / rx) ** 2 + ((-dx * s_ + dy * c) / ry) ** 2 <= 1

paint("grass", y > 0.75 + 0.02 * np.sin(x * 20))
# A leafy plant on the left: a stem and 40 leaf-shaped ellipses
paint("leaves", (abs(x - 0.2) < 0.01) & (y > 0.35))
for k in range(40):
    cy = rng.uniform(0.25, 0.8)
    cx = 0.2 + rng.uniform(-0.15, 0.15) * (0.4 + (cy - 0.25))
    paint("leaves", ellipse(cx, cy, 0.045, 0.016, rng.uniform(0, math.pi)))
# The person on the right
paint("blue shirt", ellipse(0.62, 0.82, 0.21, 0.3) & (y > 0.5))
paint("skin", (abs(x - 0.62) < 0.035) & (y > 0.42) & (y < 0.53))        # neck
paint("skin", ellipse(0.62, 0.32, 0.1, 0.13))                           # face
paint("hair", ellipse(0.62, 0.27, 0.11, 0.11) & (y < 0.25))             # hair on top
paint("hair", ellipse(0.585, 0.31, 0.012, 0.008) | ellipse(0.655, 0.31, 0.012, 0.008))   # eyes
paint("sunscreen", ellipse(0.565, 0.37, 0.035, 0.03))                   # sunscreen on one cheek
paint("skin", ellipse(0.47, 0.67, 0.05, 0.04))                          # hand
paint("mug", (x > 0.37) & (x < 0.46) & (y > 0.58) & (y < 0.72))         # mug held in the hand
paint("mug", ellipse(0.37, 0.65, 0.03, 0.04) & ~ellipse(0.37, 0.65, 0.015, 0.022) & (x < 0.37))   # handle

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

def look_at(layout):
    # Per fine pixel: current from 1 um2 of each photodiode band, and the bolometer warming
    per_material = np.array([response @ light_per_um2(materials[n]) * 5.0 for n in names])   # (6, 8)
    warm = np.array([bolo_warming(n) for n in names])
    image = np.concatenate([per_material[layout], warm[layout][:, :, None]], axis=2)
    image = blur_1d(blur_1d(image, 0), 1)
    image[:, :, :8] = image[:, :, :8] * dimming[:, :, None]       # dimming only matters for light, not heat
    spot = image.reshape(spots, 3, spots, 3, 9).mean(axis=(1, 3))
    spot = spot.reshape(patches, 3, patches, 3, 9).transpose(0, 2, 1, 3, 4)   # (27,27,3,3,9)

    # Photodiode neurons 0-7: each detector's current x its size x mismatch, + dark, x wiring
    diode = spot[:, :, None, :, :, :8] * area * diode_gain + dark_current     # (27,27,8,3,3,8)
    signed = diode * wiring[None, None, :, None, None, :]
    charge = np.where(signed > 0, signed, 0).sum(axis=(3, 4, 5))
    drain = np.where(signed < 0, -signed, 0).sum(axis=(3, 4, 5))
    shot = charge + drain                                         # photon noise grows with both

    # Thermal neuron 8: 9 bolometers charge, their 9 shaded twins drain
    warming = spot[:, :, :, :, 8]
    bolo_in = (bolo_current * (1 - bolo_tcr * warming) * bolo_gain).sum(axis=(2, 3))
    bolo_out = bolo_current * twin_size * 9 * np.ones_like(bolo_in)
    charge = np.concatenate([charge, bolo_in[:, :, None]], axis=2)
    drain = np.concatenate([drain, bolo_out[:, :, None]], axis=2)
    # Resistors have thermal (Johnson) noise instead of photon noise: 18 resistors
    johnson = 18 * 4 * boltzmann * (chip_temperature + 273.15) / bolo_resistance * dt / 2
    noise = np.concatenate([np.sqrt(shot * dt / electron),
                            np.full((patches, patches, 1), math.sqrt(johnson) / electron)], axis=2)

    net_electrons = (charge - drain) * dt / electron
    voltage = np.zeros_like(net_electrons)
    hold = np.zeros(net_electrons.shape, dtype=int)
    spikes = np.zeros(net_electrons.shape)
    hold_steps = int(reset_time / dt)
    for step in range(steps):
        active = hold == 0
        new_voltage = voltage + rng.normal(net_electrons, noise) * electron / capacitance
        new_voltage = new_voltage - new_voltage / leak_time * dt
        new_voltage = np.maximum(new_voltage, 0.0)
        voltage = np.where(active, new_voltage, voltage)
        fired = active & (voltage >= neuron_threshold)
        spikes = spikes + fired
        voltage = np.where(fired, 0.0, voltage)
        hold = np.where(fired, hold_steps, np.maximum(hold - 1, 0))
    return spikes / (steps * dt)

# ---------------- Run ----------------
print("detector sizes (um across):", " ".join(f"{b}: {s:.1f}" for b, s in zip(bands, side)))
print("wiring (rows = neurons, columns = detector bands):")
print(np.round(wiring, 2))
print("running 59,049 neurons for 5 ms...")
rates = look_at(layout)

# Rates for each material: average over patches that sit fully on it
patch_material = layout.reshape(patches, 9, patches, 9)
print()
print("fire rate, spikes per second")
print("material    " + "".join(b.rjust(14) for b in bands))
for k, name in enumerate(names):
    inside = np.all(patch_material == k, axis=(1, 3))
    if inside.any():
        print(name.ljust(12) + "".join(str(round(r)).rjust(14) for r in rates[inside].mean(axis=0)))
print()
print("temperatures (C):", " ".join(f"{n}: {temperature[n]:.0f}" for n in names if n != "paper"))

# ---------------- Pictures ----------------
# Each band: its rate divided by the rate white paper would give (white balance, done in
# Python from the paper currents: rate = net current / (capacitance x threshold)).
# Thermal is scaled from its lowest to highest rate.
paper_net = (wiring * paper_current[None, :]).sum(axis=1) * 9
paper_rates = np.maximum(paper_net / (capacitance * threshold), 1.0)
fig, axes = plt.subplots(2, 5, figsize=(16, 7.4))
rgb = np.minimum(rates[:, :, [4, 3, 2]] / paper_rates[[4, 3, 2]], 1.0)
axes[0][0].imshow(rgb, interpolation="nearest")
axes[0][0].set_title("normal view\n(red, green, blue neurons)", fontsize=10)
for b in range(9):
    ax = axes[(b + 1) // 5][(b + 1) % 5]
    if b == 8:
        low, high = rates[:, :, 8].min(), rates[:, :, 8].max()
        gray = (rates[:, :, 8] - low) / max(high - low, 1.0)
    else:
        gray = np.minimum(rates[:, :, b] / paper_rates[b], 1.0)
    ax.imshow(gray, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(bands[b] + ("" if b < 8 else "\n(dark = cool, bright = warm)"), fontsize=10)
for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("Wide-spectrum camera in sunlight: a person with a hot mug and sunscreen on one cheek, a leafy plant, grass and sky")
plt.tight_layout()
plt.savefig("wide_spectrum_camera.png")
plt.show()
