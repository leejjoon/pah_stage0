#!/bin/bash
# SPHEREx Stage 1 Phase 1 NEUTRAL MLMD (Gate S0 neutral domain, 104 species; d1/neutral_aliph_inputs.py): per species,
# MACE v8 (head q0) dynamics from the B3LYP minimum (gap-fill) or the PAHdb B3LYP geometry, 300/600/900 K x 8 replicas,
# 2 ps NVT + 64 ps NVE, polar_v7 dipole every 2 fs. Neutrals take the plain polar_v7 dipole (Gate S1a), but positions
# and velocities are also kept every 2 fs (not 10): polar_v7's harmonic aliphatic C-H intensity is 1.4x (CH2) and 2.1x
# (H2t) the DFT value on the gap-fill neutral minima (2026-12-05), so a hyb correction (apt_hyb_post.py) stays possible
# if neutral DFT polar tensors are computed later. Also the v8 harmonic reference (mlmd_polar.py ref).
#   neutral_aliph_mlmd.sh <list of xyz files> <out dir> <GPU> [extra mlmd_polar.py run options, e.g. --nve-ps 1]
# Out: <out>/run/<tag>_q0_<T>K_r<k>.npz (tag = job name without _q0), <out>/ref/ref_<job>.npz, <out>/logs/.
# A species with all 24 run files is skipped, so the script can be rerun after a stop.
L=$1; O=$2; G=$3; shift 3
cd ~/projects/pah_check01
M=/var/tmp/jjlee-pah/d1/mace_torch/v8/baseline.model; PD=/var/tmp/jjlee-pah/d1/polar_v7/polar_v7-2026-11-25/model
mkdir -p $O/run $O/ref $O/logs
ex() { CUDA_VISIBLE_DEVICES=$G PYTHONPATH=/var/tmp/jjlee-pah/venvs/polar_overlay/site:$PD apptainer exec --nv /var/tmp/jjlee-pah/sif/B_torch.sif "$@"; }
for x in $(cat $L); do
  j=$(basename $x .xyz); t=${j%_q0}
  [ "$(ls $O/run/${t}_q0_*K_r*.npz 2>/dev/null | wc -l)" -ge 24 ] && { echo "skip $j"; continue; }
  echo "== $j start $(date -Is)"
  [ -s $O/ref/ref_${j}.npz ] || ex python d1/mlmd_polar.py ref $x $O/ref/ref_${j}.npz --charge 0 --force $M \
      --dipole $PD/polar.model > $O/logs/${j}_ref.log 2>&1
  ex python d1/mlmd_polar.py run $x $O/run --charge 0 --force $M --dipole $PD/polar.model --temps 300,600,900 \
      --replicas 8 --nvt-ps 2 --nve-ps 64 --dipole-fs 2 --frames-fs 2 --tag $t "$@" > $O/logs/${j}_run.log 2>&1
  rc=$?; echo "== $j run rc=$rc $(grep -cE '^done' $O/logs/${j}_run.log) done-lines end $(date -Is)"
  [ $rc -ne 0 ] && tail -3 $O/logs/${j}_run.log
done
echo "== list done $(date -Is)"
