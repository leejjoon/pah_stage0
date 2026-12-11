#!/bin/bash
# RunPod worker (bundle: runpod_setup.sh uploads it with mlmd_polar.py, models, site-packages overlay, xyz, lists) for neutral_mlmd_v1 (same settings as d1/neutral_aliph_mlmd.sh): runs the xyz names in lists/$1.txt
# one after another, 1 process per GPU. Out: /workspace/b/run, ref, logs; DONE marker when the list is finished.
cd /workspace/b; export PYTHONPATH=/workspace/b/site:/workspace/b/models; mkdir -p run ref logs
for f in $(cat lists/$1.txt); do
  j=${f%.xyz}; t=${j%_q0}
  [ "$(ls run/${t}_q0_*K_r*.npz 2>/dev/null | wc -l)" -ge 24 ] && { echo "skip $j"; continue; }
  echo "== $j start $(date -Is)"
  [ -s ref/ref_${j}.npz ] || python mlmd_polar.py ref xyz/$f ref/ref_${j}.npz --charge 0 --force models/baseline.model \
      --dipole models/polar.model > logs/${j}_ref.log 2>&1
  python mlmd_polar.py run xyz/$f run --charge 0 --force models/baseline.model --dipole models/polar.model \
      --temps 300,600,900 --replicas 8 --nvt-ps 2 --nve-ps 64 --dipole-fs 2 --frames-fs 2 --tag $t > logs/${j}_run.log 2>&1
  echo "== $j run rc=$? end $(date -Is)"
done
echo "== list $1 done $(date -Is)"; touch DONE_$1
