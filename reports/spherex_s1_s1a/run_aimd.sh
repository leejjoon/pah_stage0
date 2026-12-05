#!/bin/bash
# Gate S1a DFT-AIMD: one trajectory per (molecule, charge, T), GPU4PySCF + density fitting, 4 per GPU.
# usage: run_aimd.sh OUTDIR XYZDIR(<mol>_q<c>.xyz = B3LYP minima) NVT_PS NVE_PS
# Each run resumes from its npz checkpoint if restarted. Frames (positions + velocities) every 2 fs.
O=$1; X=$2; NVT=$3; NVE=$4
cd ~/projects/pah_check01
k=0
for mol in C18H12_2355_M1 C18H12_2355_H2; do for q in 0 1; do for T in 300 900; do
  m=$(( q + 1 )); g=$(( k % 2 )); k=$((k + 1))
  out=$O/${mol}_q${q}_${T}K_r0.npz
  CUDA_VISIBLE_DEVICES=$g CUPY_ACCELERATORS=cub OMP_NUM_THREADS=8 setsid nohup apptainer exec --nv \
    /var/tmp/jjlee-pah/sif/D_gpu4pyscf.sif python d1/aimd_pyscf.py $X/${mol}_q$q.xyz $out --charge $q --mult $m \
    --T $T --seed $(( T * 10 + q )) --nvt-ps $NVT --nve-ps $NVE --gpu --df --frames-fs 2 --ckpt-fs 100 \
    > ${out%.npz}.log 2>&1 &
done; done; done
