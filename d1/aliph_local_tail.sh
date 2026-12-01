#!/bin/bash
# Run the SPHEREx S1 gap-fill DFT jobs on gh200 (one local GPU, container D) from the TAIL of the VESSL shard lists,
# while the VESSL workers (d1/aliph_vessl_worker2.sh) go head -> tail. Each job is claimed on the VESSL volume first
# (a placeholder out/<job>.json, which makes a VESSL worker skip it) and the real result is uploaded over it.
# A job is not taken if the local result exists or if a VESSL worker's log shows it started or done.
# Shards interleave round-robin from their ends (smallest jobs first). When the VESSL budget guard stops the cloud
# workers, this keeps going through what is left.
#   env: GPU (default 0), SHARDS (dir with shard*.tsv), VOL (volume slug), OUT (local results dir)
#   setsid nohup bash d1/aliph_local_tail.sh > $OUT/local_tail.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
GPU=${GPU:-0}; SHARDS=${SHARDS:-/tmp/claude-1010/up2/shards}; VOL=${VOL:-objvol-jf7ci2skmwpz}
OUT=${OUT:-/var/tmp/jjlee-pah/spherex_s1/local_out}; SIF=/var/tmp/jjlee-pah/sif/D_gpu4pyscf.sif
V=$HOME/.local/bin/vesslctl; mkdir -p "$OUT"
echo "== local tail runner start $(date -Is) GPU $GPU"

# round-robin over the shard files read backwards
python3 - "$SHARDS" > "$OUT/tail_order.tsv" <<'EOF'
import sys, glob
L = [list(reversed([l.rstrip("\n").split("\t") for l in open(f) if l.strip()]))
     for f in sorted(glob.glob(sys.argv[1] + "/shard*.tsv"))]
for i in range(max(map(len, L))):
    for s in L:
        if i < len(s):
            print("\t".join(s[i]))
EOF

remote_seen() {  # job started or finished on any VESSL worker, running or already finished?
  # (2026-12-01: checking running workers only missed jobs done by workers that had finished their shard, and the
  # claim placeholder then overwrote those results on the volume; three jobs ran twice)
  local job=$1
  for j in $(timeout 60 $V job list --per-page 100 2>/dev/null | awk 'index($2,"pah-aliph-shard")==1 && $3 ~ /running|succeeded/{print $1}'); do
    timeout 60 $V job logs $j --limit 1000 2>/dev/null | grep -q -E "== $job (q=|rc=)|skip $job " && return 0
  done
  return 1
}

upload() {  # upload files of $1 (in $OUT) into the volume's out/
  local job=$1 U; U=$(mktemp -d); mkdir -p "$U/out"; cp "$OUT"/"$job".* "$U/out/" 2>/dev/null
  timeout 300 $V volume upload $VOL "$U" --overwrite >/dev/null 2>&1; rm -rf "$U"
}

# finish a job left running by a previous runner instance: wait for its python, then upload its result
if [ -n "${ADOPT:-}" ]; then
  while pgrep -f "aliph_dft.py .*/$ADOPT.xyz" >/dev/null; do sleep 30; done
  echo "== $ADOPT (adopted) end $(date -Is)"; upload "$ADOPT"
fi
refresh() { timeout 300 $V volume download $VOL /var/tmp/jjlee-pah/spherex_s1/vessl_out --remote-prefix out/ --overwrite >/dev/null 2>&1; }
refresh

while IFS=$'\t' read -r job xyz q m; do
  grep -q '"freq"' "/var/tmp/jjlee-pah/spherex_s1/vessl_out/$job.json" 2>/dev/null && continue
  [ -s "$OUT/$job.json" ] && grep -q '"freq"' "$OUT/$job.json" && continue
  [ -s "/var/tmp/jjlee-pah/spherex_s1/vessl_out/$job.json" ] && continue
  if remote_seen "$job"; then echo "skip $job (on VESSL)"; continue; fi
  case "$xyz" in xyz2/*) src=d1/aliph_gapfill_v1/xyz_v2/${xyz#xyz2/};; *) src=d1/aliph_gapfill_v1/xyz_pahdb/${xyz#xyz/};; esac
  echo '{"claimed_by": "gh200 local tail runner"}' > "$OUT/$job.json"; upload "$job"; rm -f "$OUT/$job.json"
  echo "== $job q=$q m=$m start $(date -Is)"
  CUDA_VISIBLE_DEVICES=$GPU CUPY_ACCELERATORS=cub OMP_NUM_THREADS=8 numactl --cpunodebind=0 --membind=0 \
    apptainer exec --nv "$SIF" python d1/aliph_dft.py "$src" "$OUT/$job.json" --charge "$q" --mult "$m" \
    > "$OUT/$job.log" 2>&1
  rc=$?
  echo "== $job rc=$rc end $(date -Is)"
  # on failure, replace the claim with an empty file (the VESSL worker only skips a non-empty .json)
  [ $rc -ne 0 ] && : > "$OUT/$job.json"
  upload "$job"
done < "$OUT/tail_order.tsv"
echo "== local tail runner done $(date -Is)"
