#!/bin/bash
# Builds libttsim_bh_<name>.so from a ttsim v1.18.0 checkout with rounds.patch, and maybe ../ttsim-macro/macro.patch, applied.
# usage: build.sh <ttsim checkout> <output directory> [name, "rounds" if not given]
set -e
out=$(realpath "$2")
name=${3:-rounds}
cd "$1/src"
mkdir -p _out/bh
python3 riscv_gen_decode.py
python3 tensix_gen_decode.py --chip bh --out _out/bh/tensix_decode.h
python3 gen_fw_blob.py --bin ../data/bh/eth_fw.bin --out _out/bh/eth_fw_blob.h
python3 tensix_gen_regs.py --chip bh --out _out/bh/tensix_regs.h
python3 tile_gen_regs.py --tile ../data/bh/tile_regs.json --out _out/bh/tile_regs.h
flags="-std=c++20 -fPIC -fvisibility=hidden -fno-exceptions -fno-rtti -ffp-contract=off -fno-semantic-interposition"
flags="$flags -march=x86-64-v3 -O2 -DTT_ARCH_VERSION=1 -I_out/bh"
for f in libttsim pcie common rv32 tensix tile; do g++ $flags -c $f.cpp -o _out/bh/$f.o; done
g++ $flags -DNUM_CHIPS=1 -DNUM_MMIO_CHIPS=1 -c sim.cpp -o _out/bh/sim.o
g++ _out/bh/{libttsim,pcie,common,rv32,tensix,tile,sim}.o -shared -Wl,-Bsymbolic -Wl,--no-undefined \
    -Wl,--version-script=libttsim.map -Wl,--strip-all -o "$out/libttsim_bh_$name.so"
