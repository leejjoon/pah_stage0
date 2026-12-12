#!/bin/bash
# Archive split of the SPHEREx Stage 1 Phase 1 MLMD (coordinator 2026-12-12 item 4): stage (hard links + inner
# SHA256SUMS, d1/aliph_mlmd_pack.py stage), tar + gzip, sha256 of the tarball. Runs on gh200; store copy is separate.
#   bash d1/aliph_mlmd_pack.sh <tag>        e.g. 2026-12-12
# Spectra packages (mirrored to z2mini): aliph_{neutral,cation}_mlmd_spectra_v1-<tag>.tgz
# Trajectory packages (gh200 store only): aliph_{neutral,cation}_mlmd_traj_T{300,600,900}_v1-<tag>.tgz
# Left out: neutral_mlmd_v1/run (2 fs frames; thinned copies in the traj packages), neutral_mlmd_v1/quarantine_ecc_p4
# (1.4 GB, the RunPod pod-4 ECC-error outputs, rerun elsewhere), queue files; cation_mlmd_v2/raw/*.npz (2 fs raw runs
# of the 27-cation rerun, kept on gh200 NVMe by user decision 2026-12-10; thinned hyb copies are in the traj packages).
set -euo pipefail
TAG=$1; S=/var/tmp/jjlee-pah/spherex_s1; P=$S/pack; ST=$P/stage; mkdir -p $ST
HERE=$(cd "$(dirname "$0")" && pwd)
PY="apptainer exec --env TMPDIR=/var/tmp/jjlee-pah/tmp /var/tmp/jjlee-pah/sif/C_cpu.sif python $HERE/aliph_mlmd_pack.py"
CODE=$(git -C $HERE rev-parse --short HEAD)
readme() {  # name, text
  mkdir -p $ST/$1; printf '%s\n' "$1-$TAG" "" "$2" "" "Produced on gh200 by d1/aliph_mlmd_pack.sh (code at $CODE + working tree of 2026-12-12);" \
    "inner SHA256SUMS lists every file (relative paths). Record: reports/spherex_s1_phase1/README.md (branch feat-spherex-aliph)." > $ST/$1/README.txt; }
pack() {    # name
  ( cd $ST && tar -cf - $1 | gzip -6 > $P/$1-$TAG.tgz.part && mv $P/$1-$TAG.tgz.part $P/$1-$TAG.tgz && cd $P && sha256sum $1-$TAG.tgz > $1-$TAG.tgz.sha256 )
  echo "packed $1 $(du -h $P/$1-$TAG.tgz | cut -f1)"; }
N=$S/neutral_mlmd_v1; C1=$S/cation_mlmd_v1; C2=$S/cation_mlmd_v2
n=aliph_neutral_mlmd_spectra_v1
readme $n "Neutral MLMD of SPHEREx Stage 1 Phase 1: 104 aliphatic neutrals (MACE v8 q0 + polar_v7), 300/600/900 K x 8 replicas, 2 ps NVT + 64 ps NVE.
ref/ minima + v8 modes + polar_v7 intensities; dip/polar/<job>_<T>K_spec.npz 2 fs dipoles of every replica; spec/polar_{L16,L5}/ Rule B1 spectra;
bands/ band integrals; species.tsv, lists/, xyz/, logs/, ecc_check/, pod_sums/ (RunPod), *.log. No trajectories (see aliph_neutral_mlmd_traj_T*_v1)."
$PY stage $n $ST "$N/species.tsv:.,$N/ref:.,$N/dip:.,$N/spec:.,$N/bands:.,$N/lists:.,$N/logs:.,$N/ecc_check:.,$N/pod_sums:.,$N/xyz:.,$N/*.log:.,$N/runpod_50.txt:.,$N/worker.sh:."
n=aliph_cation_mlmd_spectra_v1
readme $n "Cation MLMD of SPHEREx Stage 1 Phase 1: 86 gap-fill cations (MACE v8 q1, hyb = polar_v7 + DFT-APT correction, and polar_v7), 300/600/900 K x 8 replicas;
cation_mlmd_v1/ all 86 (first run), cation_mlmd_v2/ the 27 chiral cations rerun with the mirror-aware correction (supersedes v1 for them).
Per run dir: ref/, dip/{hyb,polar}/ 2 fs dipoles, spec/{hyb,polar}_{L16,L5}/ spectra, bands/, qa/, lists/, logs/, xyz/, raw/*.json timings, *.log. No trajectories."
$PY stage $n $ST "$C1/ref:cation_mlmd_v1,$C1/dip:cation_mlmd_v1,$C1/spec:cation_mlmd_v1,$C1/bands:cation_mlmd_v1,$C1/qa:cation_mlmd_v1,$C1/lists:cation_mlmd_v1,$C1/logs:cation_mlmd_v1,$C1/xyz:cation_mlmd_v1,$C1/raw:cation_mlmd_v1,$C1/*.log:cation_mlmd_v1,$C2/ref:cation_mlmd_v2,$C2/dip:cation_mlmd_v2,$C2/spec:cation_mlmd_v2,$C2/bands:cation_mlmd_v2,$C2/qa:cation_mlmd_v2,$C2/lists:cation_mlmd_v2,$C2/logs:cation_mlmd_v2,$C2/xyz:cation_mlmd_v2,$C2/check_v1_H2:cation_mlmd_v2,$C2/check_v1_H2t:cation_mlmd_v2,$C2/raw/*.json:cation_mlmd_v2/raw,$C2/*.log:cation_mlmd_v2,$C2/launch_when_free.sh:cation_mlmd_v2"
for T in 300 600 900; do
  n=aliph_neutral_mlmd_traj_T${T}_v1
  readme $n "Neutral MLMD trajectories at $T K (104 species x 8 replicas; MACE v8 q0): traj/<job>_${T}K_r<r>.npz with frames_pos/frames_vel every 10 fs
(thinned from 2 fs: frames_every 20 MD steps of 0.5 fs, thinned_from/thin_every recorded), the 2 fs dipole [32000, 3], qa, seed/T/thermostat metadata."
  $PY stage $n $ST "$P/neutral_traj_10fs/*_${T}K_r*.npz:traj"
  n=aliph_cation_mlmd_traj_T${T}_v1
  readme $n "Cation MLMD trajectories at $T K (MACE v8 q1, hyb runs, frames every 10 fs as produced): v1_hyb/ the 86 cations of cation_mlmd_v1,
v2_hyb/ the 27 chiral cations rerun (cation_mlmd_v2, mirror-aware correction; supersedes v1 for them). Each npz: frames_pos/vel, dipole (hyb) and dipole_polar at 2 fs, qa, metadata."
  $PY stage $n $ST "$C1/hyb/*_${T}K_r*.npz:v1_hyb,$C2/hyb/*_${T}K_r*.npz:v2_hyb"
done
for n in aliph_neutral_mlmd_spectra_v1 aliph_cation_mlmd_spectra_v1 aliph_{neutral,cation}_mlmd_traj_T{300,600,900}_v1; do pack $n & done; wait
echo ALL_PACKED
