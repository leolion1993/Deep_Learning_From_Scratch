#!/bin/bash
# setup.sh: installs the two free tools these simulations need.
#   1. ngspice: the circuit simulator (it solves the circuit's equations).
#   2. The SkyWater 130 nm transistor models: open numbers that describe how
#      real transistors from a real (open-source) chip factory behave.
# Run it once, from this folder:   bash setup.sh
set -e
cd "$(dirname "$0")"

echo "== 1/3 installing ngspice (needs sudo, about 1 minute) =="
if ! command -v ngspice >/dev/null; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq ngspice
fi
ngspice -v | head -2

echo "== 2/3 downloading only the transistor models we need (about 100 MB) =="
if [ ! -d pdk/sky130_fd_pr ]; then
  mkdir -p pdk
  git clone -q --depth 1 --filter=blob:none --sparse \
    https://github.com/google/skywater-pdk-libs-sky130_fd_pr.git pdk/sky130_fd_pr
  cd pdk/sky130_fd_pr
  git sparse-checkout set cells/nfet_01v8 cells/pfet_01v8 models/corners/tt models/parameters
  cd ../..
fi

echo "== 3/3 python add-ons for the plots =="
pip install -q numpy matplotlib

echo "Done. Now try:   python part1_synapse.py"
