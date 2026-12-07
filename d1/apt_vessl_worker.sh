#!/bin/bash
# VESSL Cloud worker for DFT atomic polar tensors (d1/dft_apt.py) at stored gap-fill minima (SPHEREx Stage 1 cation
# dipole workaround, reports/spherex_s1_polar_topup/README.md section 6). Runs in an x86 nvidia/cuda devel image on one
# GPU, with the same pinned stack as d1/aliph_vessl_worker.sh (which reproduced container D to 1e-9 Ha). Volume at $DATA:
#   code/  dft_apt.py uks_ir.py aliph_dft.py polar_topup_frames.py, this script
#   in/    <job>.json and <job>.hess.npy (d1/aliph_dft.py outputs)     shards/<SHARD>.txt  one job name per line
#   out/   <job>.apt.npy, <job>.apt.json, <job>.log, worker_<SHARD>.log
# Jobs with out/<job>.apt.npy are skipped. env: DATA (default /data), SHARD (required)
set -u
DATA=${DATA:-/data}; SHARD=${SHARD:?SHARD not set}
OUT=$DATA/out; mkdir -p "$OUT"; W=/tmp/work; mkdir -p $W/res
exec > >(tee -a "$OUT/worker_${SHARD}.log") 2>&1
echo "== worker $SHARD start $(date -Is) on $(hostname)"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

if [ ! -x /opt/v/bin/python ]; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq && apt-get install -y -qq python3-venv python3-pip >/dev/null || { echo "apt failed"; exit 1; }
  python3 -m venv /opt/v
  /opt/v/bin/pip install -q --no-cache-dir pyscf==2.15.0 gpu4pyscf-cuda12x==1.9.2 gpu4pyscf-libxc-cuda12x==0.9.0 \
      cupy-cuda12x==14.2.0 cutensor-cu12==2.8.1 ase==3.29.0 numpy==2.4.6 scipy==1.17.1 || { echo "pip failed"; exit 1; }
fi
/opt/v/bin/python -c "import gpu4pyscf, cupy; print('gpu4pyscf', gpu4pyscf.__version__, 'cupy', cupy.__version__, cupy.cuda.runtime.getDeviceCount(), 'GPU')"

export CUPY_ACCELERATORS=cub OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
cp "$DATA"/code/{dft_apt,uks_ir,aliph_dft,polar_topup_frames}.py $W/

while read -r job; do
  [ -z "$job" ] && continue
  if [ -s "$OUT/$job.apt.npy" ]; then echo "skip $job (done)"; continue; fi
  echo "== $job start $(date -Is)"
  cp -f "$DATA/in/$job.json" "$DATA/in/$job.hess.npy" $W/
  ( cd $W && /opt/v/bin/python dft_apt.py "$W/$job.json" --out $W/res ) > $W/$job.log 2>&1
  rc=$?
  for f in $W/res/$job.apt.npy $W/res/$job.apt.json $W/$job.log; do [ -e "$f" ] && cp -f "$f" "$OUT/"; done
  echo "== $job rc=$rc end $(date -Is)"; grep '^{' $W/$job.log || tail -5 $W/$job.log
  rm -f $W/$job.json $W/$job.hess.npy
done < "$DATA/shards/$SHARD.txt"
echo "== worker $SHARD done $(date -Is)"
