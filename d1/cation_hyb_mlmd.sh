#!/bin/bash
# SPHEREx Stage 1 Phase 1 (Gate S1b) cation MLMD with the hyb dipole (reports/spherex_s1_polar_topup/README.md sections
# 6-7): per species, MACE v8 dynamics from the B3LYP minimum, 300/600/900 K x 8 replicas, 2 ps NVT + 64 ps NVE
# (plan: 8 x 64 ps, 2 fs dipole stride), polar_v7 dipole every 2 fs with frames every 2 fs, then d1/apt_hyb_post.py
# (hyb dipole, frames thinned to 10 fs, raw run deleted). Also the v8 harmonic reference (mlmd_polar.py ref) for
# mode_energy.py / mlmd_tslopes.py.
#   cation_hyb_mlmd.sh <species list (one aliph_dft json per line)> <out dir> <GPU>
# Out: <out>/raw/ (transient), <out>/hyb/<job>_<T>K_r<k>.npz (job names end in _q1), <out>/ref/ref_<job>.npz, <out>/xyz/, logs/.
# A species with all 24 hyb files is skipped, so the script can be rerun after a stop.
# POST env: options of apt_hyb_post.py (default --rm). cation_mlmd_v2 (2026-12-09, chiral superH cations whose CH2
# pucker flips to the mirror minimum): POST=--mirror, raw 2 fs runs kept until QA.
L=$1; O=$2; G=$3
cd ~/projects/pah_check01
M=/var/tmp/jjlee-pah/d1/mace_torch/v8/baseline.model; PD=/var/tmp/jjlee-pah/d1/polar_v7/polar_v7-2026-11-25/model
A=/var/tmp/jjlee-pah/spherex_s1/apt
mkdir -p $O/raw $O/hyb $O/ref $O/xyz $O/logs
ex() { CUDA_VISIBLE_DEVICES=$G PYTHONPATH=/var/tmp/jjlee-pah/venvs/polar_overlay/site:$PD apptainer exec --nv /var/tmp/jjlee-pah/sif/B_torch.sif "$@"; }
for p in $(cat $L); do
  j=$(basename $p .json); t=${j%_q1}     # run tag: mlmd_polar.py appends _q1
  [ "$(ls $O/hyb/${t}_q1_*K_r*.npz 2>/dev/null | wc -l)" -ge 24 ] && { echo "skip $j"; continue; }
  echo "== $j start $(date -Is)"
  python3 -c "
import json; d=json.load(open('$p')); assert d['charge']==1
open('$O/xyz/$j.xyz','w').write(f\"{len(d['sym'])}\n$j q=1 B3LYP/6-31G* minimum (aliph_dft.py, E {d['E_opt']})\n\"+''.join(f'{s} {x:.8f} {y:.8f} {z:.8f}\n' for s,(x,y,z) in zip(d['sym'],d['pos'])))"
  [ -s $O/ref/ref_${j}.npz ] || ex python d1/mlmd_polar.py ref $O/xyz/$j.xyz $O/ref/ref_${j}.npz --charge 1 --force $M \
      --dipole $PD/polar.model > $O/logs/${j}_ref.log 2>&1
  ex python d1/mlmd_polar.py run $O/xyz/$j.xyz $O/raw --charge 1 --force $M --dipole $PD/polar.model --temps 300,600,900 \
      --replicas 8 --nvt-ps 2 --nve-ps 64 --dipole-fs 2 --frames-fs 2 --tag $t > $O/logs/${j}_run.log 2>&1
  rc=$?; grep -E "^done" $O/logs/${j}_run.log
  [ $rc -ne 0 ] && { echo "== $j run rc=$rc"; tail -3 $O/logs/${j}_run.log; continue; }
  ex python d1/apt_hyb_post.py $A/cation_polar/ref/ref_$j.npz $A/cation_dft/$j.apt.npy $A/cation_polar/$j.polar_apt.npy \
      $O/hyb $O/raw/${t}_q1_*K_r*.npz ${POST:---rm} > $O/logs/${j}_post.log 2>&1
  echo "== $j post rc=$? $(tail -1 $O/logs/${j}_post.log | grep -o 'rms.*') end $(date -Is)"
done
echo "== list done $(date -Is)"
