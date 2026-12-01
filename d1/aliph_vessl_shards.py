"""Split the gap-fill job list (reports/spherex_s1_phase0/gapfill_proposal_v1.csv) into N shards for VESSL workers,
balanced by estimated GPU hours (longest-processing-time first). Each shard runs its jobs largest first, so the
jobs left unfinished by a stopped shard are the small, cheap ones.
  python3 d1/aliph_vessl_shards.py N OUTDIR [--scale S] [--exclude job1,job2] [--v2 d1/aliph_gapfill_v1/xyz_v2]
Writes OUTDIR/shardK.tsv (job, start xyz relative to the volume, charge, mult): xyz2/<job>.xyz when the job has an
xTB-minimum-checked start in --v2 (d1/aliph_xtb_minfix.py), else xyz/<job>.xyz and prints the planned hours per shard (est * S)."""
import argparse, csv, os

ap = argparse.ArgumentParser(); ap.add_argument("n", type=int); ap.add_argument("outdir")
ap.add_argument("--csv", default="reports/spherex_s1_phase0/gapfill_proposal_v1.csv")
ap.add_argument("--scale", type=float, default=1.0); ap.add_argument("--v2", default="d1/aliph_gapfill_v1/xyz_v2"); ap.add_argument("--exclude", default="")
a = ap.parse_args()
ex = set(filter(None, a.exclude.split(",")))
jobs = [r for r in csv.DictReader(open(a.csv)) if r["job"] not in ex]
jobs.sort(key=lambda r: -float(r["est_gpu_h"]))
shards = [[] for _ in range(a.n)]; load = [0.0] * a.n
for r in jobs:
    k = load.index(min(load)); shards[k].append(r); load[k] += float(r["est_gpu_h"]) * a.scale
os.makedirs(a.outdir, exist_ok=True)
for k, s in enumerate(shards):
    with open(os.path.join(a.outdir, f"shard{k}.tsv"), "w") as f:
        for r in s:
            d = "xyz2" if os.path.exists(os.path.join(a.v2, r["job"] + ".xyz")) else "xyz"
            f.write(f"{r['job']}\t{d}/{r['job']}.xyz\t{r['charge']}\t{r['mult']}\n")
    print(f"shard{k}: {len(s)} jobs, {load[k]:.1f} h")
print(f"total {sum(load):.1f} GPU-h, {len(jobs)} jobs")
