#!/bin/bash
# SPHEREx Stage 1 Phases 4-5 driver on x86_64 (z2mini):
#   bash slice/run_spherex_p45.sh <phase23_v2_dir> <out_dir> [pdrs4all_dir]
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
P23=${1:-/var/tmp/$USER-pah/spherex_s1_p45/spherex_s1_phase23_v2-2026-12-14}
OUT=${2:-/var/tmp/$USER-pah/spherex_s1_p45/sr_v1}
PDR=${3:-/var/tmp/$USER-pah/data/pdrs4all}
mkdir -p "$OUT" "$OUT/orion"

export JULIA_DEPOT_PATH=${JULIA_DEPOT_PATH:-/var/tmp/$USER-pah/julia_depot_x86}
export PYTHON_JULIAPKG_PROJECT=${PYTHON_JULIAPKG_PROJECT:-/var/tmp/$USER-pah/juliapkg_x86}
export PYTHON_JULIAPKG_OFFLINE=yes
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

PY=(uv run -q --python 3.12 --with pysr==2.7.2 --with scikit-learn==1.9.1 --with scipy --with h5py --with matplotlib python)

t0=$(date +%s)
echo "[$(date -Is)] Step 1/3: Measuring JWST Orion Bar templates (Phase 5)..."
"${PY[@]}" "$REPO/slice/orion_spherex.py" "$P23/template_v2b.json" "$OUT/orion" --pdrs4all "$PDR" --nmc 30 | tee "$OUT/orion.log"

ORI="$OUT/orion/feat_orion_spherex.csv"

# Balanced 3-way split of the 43 PySR target evolutions across 32 CPU cores (~14 PySR evolutions per worker, ~10 cores each)
W1="main:single:80:M1:f_aliph+eta_CH2+pysr,main:single:80:M1_lin:f_aliph+eta_CH2+pysr,main:single:80:M2:f_aliph+eta_CH2+E_eV+pysr,main:single:30:M1:f_aliph+eta_CH2+pysr,main:single:200:M1:f_aliph+eta_CH2+pysr,main:dither:80:M1:f_aliph+eta_CH2+pysr,s3:single:80:M1:eta_CH2+pysr,s3:single:200:M1:eta_CH2+pysr,main:single:0:M1:f_aliph+eta_CH2,main:dither:200:M1:f_aliph+eta_CH2,s3:single:30:M1:eta_CH2,s3:dither:80:M1:eta_CH2,s3:dither:200:M1:eta_CH2"

W2="main:single:80:M2c:f_aliph+eta_CH2+E_eV+pysr,main:single:80:MIRI:f_cation+logNc+E_eV+pysr,main:single:30:M2c:f_aliph+eta_CH2+pysr,main:single:30:M3:f_aliph+eta_CH2+pysr,main:single:200:M2c:f_aliph+eta_CH2+pysr,main:dither:80:M3:f_aliph+eta_CH2+pysr,s3:single:80:M3:eta_CH2+pysr,main:single:0:M3:f_aliph+eta_CH2,main:dither:200:M3:f_aliph+eta_CH2"

W3="main:single:80:M3:f_aliph+eta_CH2+f_cation+logNc+E_eV+pysr,main:single:200:M3:f_aliph+eta_CH2+pysr,main:nirspec:80:M1:f_aliph+eta_CH2+pysr,main:nirspec:80:M1_lin:f_aliph+eta_CH2+pysr,main:nirspec:80:M3:f_aliph+eta_CH2+f_cation+logNc+E_eV+pysr,s3:nirspec:80:M1:eta_CH2+pysr,s3:nirspec:80:M3:eta_CH2+pysr,s3:nirspec:200:M1:eta_CH2+pysr,main:nirspec:200:M1:f_aliph+eta_CH2,main:nirspec:0:M1:f_aliph+eta_CH2,s3:nirspec:30:M1:eta_CH2"

echo "[$(date -Is)] Step 2/3: Launching 3 parallel PySR workers (procs=10 each)..."
"${PY[@]}" "$REPO/slice/regress_spherex.py" "$P23" "$OUT/w1" --orion "$ORI" --tasks "$W1" --niter "${NITER:-200}" --procs 10 --rf-jobs 10 > "$OUT/w1.log" 2>&1 &
p1=$!
"${PY[@]}" "$REPO/slice/regress_spherex.py" "$P23" "$OUT/w2" --orion "$ORI" --tasks "$W2" --niter "${NITER:-200}" --procs 10 --rf-jobs 10 > "$OUT/w2.log" 2>&1 &
p2=$!
"${PY[@]}" "$REPO/slice/regress_spherex.py" "$P23" "$OUT/w3" --orion "$ORI" --tasks "$W3" --niter "${NITER:-200}" --procs 10 --rf-jobs 10 > "$OUT/w3.log" 2>&1 &
p3=$!

wait "$p1" "$p2" "$p3"

echo "[$(date -Is)] Step 3/3: Merging results..."
"${PY[@]}" "$REPO/slice/regress_spherex.py" "$P23" "$OUT" --merge "$OUT/w1" "$OUT/w2" "$OUT/w3"

{
  echo "date: $(date -Is)"
  echo "host: $(hostname) ($(uname -m), $(nproc) cores)"
  echo "repo commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "phase23_v2 sha256: $(sha256sum /home/jjlee/projects/pah-data-mirror/spherex_s1_phase23_v2-2026-12-14.tgz | cut -d' ' -f1)"
  "${PY[@]}" -c "import pysr, sklearn, scipy, juliacall; print('pysr', pysr.__version__, '| scikit-learn', sklearn.__version__, '| scipy', scipy.__version__, '| julia', juliacall.Main.seval('string(VERSION)'))"
  echo "wall time: $(( $(date +%s) - t0 )) s"
} | tee "$OUT/provenance_p45.txt"
