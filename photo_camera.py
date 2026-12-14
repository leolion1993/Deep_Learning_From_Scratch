# Photo camera: feed a photo through the 27x27 neuron camera (camera_27x27.py).
#
# The photo is treated like a print held in front of the lens, lit by the same daylight.
# Each photo pixel's red, green and blue amounts set how much of the red, green and
# blue parts of the spectrum that spot of the print reflects. The camera is unchanged.
#
# Run it with:  python photo_camera.py my_photo.jpg

import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

import camera_27x27 as camera

photo_file = sys.argv[1]

# Load the photo, turn it the right way up, and take the middle square
photo = ImageOps.exif_transpose(Image.open(photo_file)).convert("RGB")
side = min(photo.size)
left = (photo.size[0] - side) // 2
top = (photo.size[1] - side) // 2
photo = photo.crop((left, top, left + side, top + side)).resize((camera.fine, camera.fine), Image.LANCZOS)
rgb = np.asarray(photo) / 255

# Photo files store brightness bent by a "gamma" curve; undo it to get the real amount of light
linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

# Split the spectrum into a blue, green and red part. A pixel's red, green and blue
# amounts say how much of each part the print reflects there.
blue_part = 1 - camera.step_up(490)
green_part = camera.step_up(490) * (1 - camera.step_up(580))
red_part = camera.step_up(580)
parts = np.array([red_part, green_part, blue_part])                    # (3, wavelengths)
amount = linear @ parts                                                 # (243, 243, wavelengths)
reflect = camera.ink_black + (camera.paper_white - camera.ink_black) * amount

# Current each diode color (blue, green, red) would get from each spot of the print
card_currents = (reflect * camera.sun * camera.scale) @ camera.filters.T   # (243, 243, 3)

print("looking at the photo...")
seen = camera.picture(card_currents)

# The neurons' output is the real amount of light; bend it with the same gamma
# curve photo files use, so it looks right on a screen
seen_display = np.where(seen <= 0.0031308, seen * 12.92, 1.055 * seen ** (1 / 2.4) - 0.055)

fig, (left_ax, right_ax) = plt.subplots(1, 2, figsize=(10, 5))
left_ax.imshow(rgb)
left_ax.set_title("the photo (the part in front of the lens)")
right_ax.imshow(seen_display, interpolation="nearest")
right_ax.set_title("what the 27x27 neurons see")
for ax in [left_ax, right_ax]:
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.savefig("photo_camera.png")
plt.show()
