#!/bin/bash
# Archive of the 2 fs raw MLMD frames of SPHEREx Stage 1 Phase 1 to the user's MinIO (user request 2026-12-13):
# neutral_mlmd_v1/run (2,496 runs, 135 GB) and cation_mlmd_v2/raw (648 runs, 35 GB). The 10 fs-thinned copies are in the
# gh200 store (aliph_*_mlmd_traj_T*_v1-2026-12-12). One package per charge and T: stage (hard links + inner
# SHA256SUMS, d1/aliph_mlmd_pack.py stage), tar + zstd, sha256 sidecar; then upload and verify (d1/minio_put.py).
#   bash d1/aliph_raw2fs_minio.sh <tag> [bucket] [prefix]      e.g. 2026-12-13 pah aliph_mlmd_raw2fs
set -euo pipefail
TAG=$1; BUCKET=${2:-pah}; PREFIX=${3:-aliph_mlmd_raw2fs}
S=/var/tmp/jjlee-pah/spherex_s1; P=$S/pack/raw2fs; ST=$P/stage; mkdir -p $ST
HERE=$(cd "$(dirname "$0")" && pwd)
PY="apptainer exec --env TMPDIR=/var/tmp/jjlee-pah/tmp /var/tmp/jjlee-pah/sif/C_cpu.sif python $HERE/aliph_mlmd_pack.py"
CODE=$(git -C $HERE rev-parse --short HEAD)
N=$S/neutral_mlmd_v1/run; C2=$S/cation_mlmd_v2/raw
readme() {  # name, text
  mkdir -p $ST/$1; printf '%s\n' "$1-$TAG" "" "$2" "" "Produced on gh200 by d1/aliph_raw2fs_minio.sh (code at $CODE);" \
    "inner SHA256SUMS lists every file (relative paths). Record: reports/spherex_s1_phase1/README.md (branch feat-spherex-aliph)." > $ST/$1/README.txt; }
pack() {    # name
  ( cd $ST && tar -cf - $1 | zstd -q -T24 -3 > $P/$1-$TAG.tar.zst.part && mv $P/$1-$TAG.tar.zst.part $P/$1-$TAG.tar.zst \
    && cd $P && sha256sum $1-$TAG.tar.zst > $1-$TAG.tar.zst.sha256 )
  echo "packed $1 $(du -h $P/$1-$TAG.tar.zst | cut -f1)"; }
NAMES=()
for T in 300 600 900; do
  n=aliph_neutral_mlmd_raw2fs_T${T}_v1
  readme $n "Neutral MLMD at $T K, raw 2 fs output (104 species x 8 replicas; MACE v8 q0): run/<job>_${T}K_r<r>.npz with frames_pos/frames_vel every
2 fs (frames_every 4 MD steps of 0.5 fs), the 2 fs dipole, qa, seed/T/thermostat metadata; run/*_timing.json. 10 fs copies: aliph_neutral_mlmd_traj_T${T}_v1."
  $PY stage $n $ST "$N/*_${T}K_r*.npz:run,$N/*_timing.json:run"; NAMES+=($n)
  n=aliph_cation_mlmd_raw2fs_T${T}_v1
  readme $n "Cation MLMD at $T K, raw 2 fs output of the 27 chiral cations rerun (cation_mlmd_v2, MACE v8 q1, x 8 replicas): raw/<job>_${T}K_r<r>.npz,
frames_pos/frames_vel every 2 fs (frames_every 4), the 2 fs MACE dipole, qa, metadata; raw/*_timing.json. hyb (10 fs) copies: aliph_cation_mlmd_traj_T${T}_v1 (v2_hyb/)."
  $PY stage $n $ST "$C2/*_${T}K_r*.npz:raw,$C2/*_timing.json:raw"; NAMES+=($n)
done
for n in "${NAMES[@]}"; do pack $n & done; wait
echo ALL_PACKED
FILES=(); for n in "${NAMES[@]}"; do FILES+=($P/$n-$TAG.tar.zst); done
python3 $HERE/minio_put.py put $BUCKET $PREFIX "${FILES[@]}"
python3 $HERE/minio_put.py verify $BUCKET $PREFIX "${FILES[@]}"
