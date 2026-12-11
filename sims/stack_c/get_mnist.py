# get_mnist.py
#
# Downloads MNIST: 70,000 small pictures of handwritten digits (0 to 9),
# each 28 x 28 pixels, with the right answer for each.
#   60,000 are for training, 10,000 are kept aside for testing.
#
# It saves one file, data/mnist.npz (about 11 MB). That folder is NOT put
# into git (see .gitignore), so the repo stays small.
#
# Run it once with:   python get_mnist.py

import os
import urllib.request

url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
path = os.path.join(folder, "mnist.npz")

if os.path.exists(path):
    print("Already downloaded:", path)
else:
    os.makedirs(folder, exist_ok=True)
    print("Downloading MNIST (about 11 MB)...")
    urllib.request.urlretrieve(url, path)
    print("Saved to", path)
