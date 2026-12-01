#!/bin/bash
# VESSL Cloud worker for the SPHEREx Stage 1 gap-fill DFT (d1/aliph_dft.py). Runs inside an x86 nvidia/cuda devel
# image on one GPU. The object volume is mounted at $DATA and holds:
#   code/   aliph_dft.py, uks_ir.py, this script        xyz/   start geometries      shards/<SHARD>.tsv   job list
#   out/    results: <job>.json, .hess.npy, .opt.log, .log, .json.cur.xyz (latest optimisation geometry, for restarts)
# Shard file columns (tab-separated, no header): job  start_xyz(relative to $DATA)  charge  mult
# Jobs with out/<job>.json are skipped; a job with out/<job>.json.cur.xyz restarts from that geometry. Work happens on
# local disk; the work files are copied to the volume every 2 minutes and at the end (plain cp, no rename on the
# volume). Packages pinned to container D (containers/requirements-D_gpu4pyscf-container.txt).
#   env: DATA (default /data), SHARD (required)
set -u
DATA=${DATA:-/data}; SHARD=${SHARD:?SHARD not set}
OUT=$DATA/out; mkdir -p "$OUT"; W=/tmp/work; mkdir -p $W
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
cp "$DATA"/code/aliph_dft.py "$DATA"/code/uks_ir.py $W/

sync_job() { for f in $W/$1.*; do [ -e "$f" ] && cp -f "$f" "$OUT/"; done; }

while IFS=$'\t' read -r job xyz q m; do
  [ -z "$job" ] && continue
  if [ -s "$OUT/$job.json" ]; then echo "skip $job (done)"; continue; fi
  [ -s "$OUT/$job.json.cur.xyz" ] && cp -f "$OUT/$job.json.cur.xyz" $W/ && echo "restart $job from $job.json.cur.xyz"
  echo "== $job q=$q m=$m start $(date -Is)"
  ( while sleep 120; do sync_job "$job"; done ) & SYNC=$!
  ( cd $W && /opt/v/bin/python aliph_dft.py "$DATA/$xyz" "$W/$job.json" --charge "$q" --mult "$m" ) > $W/$job.log 2>&1
  rc=$?
  kill $SYNC 2>/dev/null; wait $SYNC 2>/dev/null
  sync_job "$job"
  echo "== $job rc=$rc end $(date -Is)"; tail -5 $W/$job.log
done < "$DATA/shards/$SHARD.tsv"
echo "== worker $SHARD done $(date -Is)"
