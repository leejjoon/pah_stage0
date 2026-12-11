# Species list and start geometries for the SPHEREx Stage 1 Phase 1 NEUTRAL MLMD (Gate S0 neutral domain: methyl 47 +
# superH 57 = 104 singlet neutrals, 20-100 C): the 65 gap-fill q0 B3LYP/6-31G* minima (aliph_dft.py JSON) and the 39
# PAHdb v4.00 neutrals (spin verdict ok, methyl/superH, even H, 20-100 C; phase0/aliph_pahdb_v1.csv) at their PAHdb
# B3LYP/6-31G* geometry.
#   python neutral_aliph_inputs.py <gapfill results dir> <aliph_pahdb_v1.csv> <pahdb xml> <out dir>
# Out: <out>/xyz/<job>.xyz (job = <name>_q0; PAHdb: C<n>H<m>_<uid>_q0), <out>/species.tsv (job, source, cls, nC, nH,
# heldout_core, natoms).
import argparse, csv, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aliph_build import read_cores  # noqa: E402

EXCL = {73, 63}  # C27H14_73, C19H12_63: q0 minima are BS-UKS diradicaloids labelled RKS (feat-gpu-gh200 pre-freeze)


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("gapfill", "pahdb_csv", "xml", "out")]; a = ap.parse_args()
    os.makedirs(f"{a.out}/xyz", exist_ok=True); rows = []
    for p in sorted(glob.glob(f"{a.gapfill}/*_q0.json")):
        d = json.load(open(p)); assert d["charge"] == 0; j = os.path.basename(p)[:-5]
        nC = d["sym"].count("C"); nH = d["sym"].count("H")
        cls = "methyl" if "_M" in j else "superH"
        with open(f"{a.out}/xyz/{j}.xyz", "w") as f:
            f.write(f"{len(d['sym'])}\n{j} q=0 B3LYP/6-31G* minimum (aliph_dft.py, E {d['E_opt']})\n")
            f.writelines(f"{s} {x:.8f} {y:.8f} {z:.8f}\n" for s, (x, y, z) in zip(d["sym"], d["pos"]))
        rows.append(dict(job=j, source="gapfill", cls=cls, nC=nC, nH=nH, heldout_core=0, natoms=nC + nH))
    sel = [r for r in csv.DictReader(open(a.pahdb_csv)) if r["charge"] == "0" and r["verdict"] == "ok"
           and r["cls"] in ("methyl", "superH") and 20 <= int(r["nC"]) <= 100 and int(r["nH"]) % 2 == 0]
    assert not EXCL & {int(r["uid"]) for r in sel}
    geo = read_cores(a.xml, {int(r["uid"]) for r in sel})
    for r in sel:
        u = int(r["uid"]); g = geo[u]; j = f"{r['formula']}_{u}_q0"
        with open(f"{a.out}/xyz/{j}.xyz", "w") as f:
            f.write(f"{len(g['sym'])}\n{j} q=0 PAHdb v4.00 uid {u} B3LYP/6-31G* geometry\n")
            f.writelines(f"{s} {x:.8f} {y:.8f} {z:.8f}\n" for s, (x, y, z) in zip(g["sym"], g["P"]))
        rows.append(dict(job=j, source="pahdb", cls=r["cls"], nC=int(r["nC"]), nH=int(r["nH"]),
                         heldout_core=int(r["heldout_core"]), natoms=len(g["sym"])))
    with open(f"{a.out}/species.tsv", "w") as f:
        f.write("\t".join(rows[0]) + "\n"); f.writelines("\t".join(str(v) for v in r.values()) + "\n" for r in rows)
    print(len(rows), "species;", sum(r["cls"] == "methyl" for r in rows), "methyl,", sum(r["cls"] == "superH" for r in rows), "superH")


if __name__ == "__main__":
    main()
