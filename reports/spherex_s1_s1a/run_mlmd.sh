#!/bin/bash
# MLMD (v8 + polar_v7) for Gate S1a: refs and 32 replicas x {300, 900} K per molecule and charge.
# usage: run_mlmd.sh OUTDIR XYZDIR(with <mol>_q<c>.xyz) GPU
O=$1; X=$2; G=$3
cd ~/projects/pah_check01
M=/var/tmp/jjlee-pah/d1/mace_torch/v8/baseline.model; P=/var/tmp/jjlee-pah/d1/polar_v7/polar_v7-2026-11-25/model
run() { CUDA_VISIBLE_DEVICES=$G PYTHONPATH=/var/tmp/jjlee-pah/venvs/polar_overlay/site:$P apptainer exec --nv /var/tmp/jjlee-pah/sif/B_torch.sif python d1/mlmd_polar.py "$@"; }
for mol in C18H12_2355_M1 C18H12_2355_H2; do for q in 0 1; do
  x=$X/${mol}_q$q.xyz
  echo "== $mol q$q $(date -Is)"
  run ref $x $O/ref_${mol}_q$q.npz --charge $q --force $M --dipole $P/polar.model 2>&1 | grep -v -i "warn\|torch.load"
  run run $x $O --charge $q --force $M --dipole $P/polar.model --temps 300,900 --replicas 32 --nvt-ps 1 --nve-ps 25 \
      --tag $mol --frames-fs 10 2>&1 | grep -v -i "warn\|torch.load" | tail -3
done; done
echo "== done $(date -Is)"
