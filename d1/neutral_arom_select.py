# Pure-aromatic NEUTRAL species for the SPHEREx Stage 1 aromatic-neutral MLMD (user decision 2026-12-14; pins the
# neutral Delta-A zero point and window shape, which Phase 1 fitted on methyl neutrals only).
#   python neutral_arom_select.py <species_nc_v1.csv> <pahdb_v4_screen_spin_v1.csv> <pahdb-v4.00.xml> <out.csv> <xyz dir>
#                                 [--cores 2347,2231,...] [--per-bin 7]
# First the aromatic parent cores of the 65 gap-fill neutrals (--cores, PAHdb uids; their methyl / CH2 derivatives are in
# neutral_mlmd_v1, so core and derivative pair up), then a fill from slice/species_nc_v1.csv neutrals (status use, C/H
# only) up to --per-bin species in each of 4 Nc bins (20-35, 36-55, 56-80, 81-100), stratified over H-edge class and Nc
# as d1/cation_mlmd_select.py does. Every species: charge 0 verdict ok in the spin screen, singlet, C/H only, no sp3
# carbon, Kekule skeleton (cation_mlmd_select.kekule), not uid 63 / 73 (BS-UKS diradicaloids).
# Writes <out.csv> and <xyz dir>/C<n>H<m>_<uid>_q0.xyz (PAHdb B3LYP/6-31G* geometry, the MD start; neutral_mlmd_v1 naming).
import argparse, csv, os, sys
import xml.etree.ElementTree as ET
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cation_mlmd_select import NS, CLASSES, neighbours, kekule  # noqa: E402

BINS = [(20, 35), (36, 55), (56, 80), (81, 100)]
CORES = "2347,2231,7277,3161,7130,7069,6804,3173,6673,9884,6581,6503,3211"
EXCL = {"63", "73"}


def main():
    ap = argparse.ArgumentParser()
    for x in ("species", "screen", "xml", "out", "xyz_dir"):
        ap.add_argument(x)
    ap.add_argument("--cores", default=CORES); ap.add_argument("--per-bin", type=int, default=7)
    a = ap.parse_args(); os.makedirs(a.xyz_dir, exist_ok=True)
    ok_uid = {r["uid"] for r in csv.DictReader(open(a.screen)) if r["charge"] == "0" and r["verdict"] == "ok"}
    cores = a.cores.split(",")
    fill = {r["uid"]: r for r in csv.DictReader(open(a.species)) if r["charge"] == "0" and r["status"] == "use"
            and r["nN"] == "0" and 20 <= int(r["nC"]) <= 100 and r["uid"] in ok_uid and r["uid"] not in EXCL}
    want = set(fill) | set(cores)
    geo, why, info = {}, {}, {}
    for _, sp in ET.iterparse(a.xml, events=("end",)):
        if sp.tag != NS + "specie":
            continue
        u = sp.get("uid")
        if u in want and sp.get("charge", "0") in ("0", None):
            atoms = sp.find(NS + "geometry").findall(NS + "atom")
            el = [{1: "H", 6: "C"}.get(int(x.find(NS + "type").text), "X") for x in atoms]
            xyz = np.array([[float(x.find(NS + t).text) for t in ("x", "y", "z")] for x in atoms])
            nb = neighbours(el, xyz) if "X" not in el else None
            k, imb = kekule(el, nb) if nb else (None, None)
            if "X" in el:
                why[u] = "atoms other than C/H"
            elif any(e == "C" and len(nb[i]) == 4 for i, e in enumerate(el)):
                why[u] = "sp3 carbon"
            elif not k:
                why[u] = "non-alternant or non-Kekule skeleton"
            elif u not in ok_uid:
                why[u] = "spin screen not ok"
            else:
                H = [i for i, e in enumerate(el) if e == "H"]; C = [i for i, e in enumerate(el) if e == "C"]
                nH_on = {c: sum(1 for j in nb[c] if el[j] == "H") for c in C}
                assert all(v <= 1 for v in nH_on.values()), u
                geo[u] = (el, xyz, imb); info[u] = dict(nC=len(C), nH=len(H))
        sp.clear()
    for u in cores:
        if u not in geo:
            sys.exit(f"core uid {u} rejected: {why.get(u, 'not found as a neutral in the XML')}")
    for u, w in sorted(why.items()):
        print(f"excluded uid {u}: {w}", file=sys.stderr)

    def hclass(r):
        return CLASSES[int(np.argmax([int(r[c]) for c in CLASSES]))]
    pick = [dict(uid=u, role="gapfill_core", **info[u]) for u in cores]
    for lo, hi in BINS:
        have = sum(lo <= p["nC"] <= hi for p in pick); left = max(a.per_bin - have, 0)
        b = [r for u, r in fill.items() if u in geo and u not in cores and lo <= int(r["nC"]) <= hi]
        by = {c: sorted([r for r in b if hclass(r) == c], key=lambda r: (int(r["nC"]), int(r["uid"]))) for c in CLASSES}
        quota = dict.fromkeys(CLASSES, 0)
        while left:
            moved = False
            for c in CLASSES:
                if left and quota[c] < len(by[c]):
                    quota[c] += 1; left -= 1; moved = True
            if not moved:
                break
        for c in CLASSES:
            if quota[c]:
                idx = np.unique(np.round(np.linspace(0, len(by[c]) - 1, quota[c])).astype(int))
                pick += [dict(uid=r["uid"], role=f"fill_{c}", **info[r["uid"]]) for r in (by[c][i] for i in idx)]
        print(f"Nc {lo}-{hi}: {have} cores + " + ", ".join(f"{c} {len(by[c])}->{quota[c]}" for c in CLASSES))
    cols = ["job", "uid", "nC", "nH", "role", "bin", "xyz"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for p in sorted(pick, key=lambda r: (r["nC"], int(r["uid"]))):
            el, xyz, _ = geo[p["uid"]]; job = f"C{p['nC']}H{p['nH']}_{p['uid']}_q0"
            with open(f"{a.xyz_dir}/{job}.xyz", "w") as g:
                g.write(f"{len(el)}\n{job} PAHdb v4.00 uid {p['uid']} charge 0 mult 1 (B3LYP/6-31G*)\n")
                g.write("".join(f"{e} {x:.8f} {y:.8f} {z:.8f}\n" for e, (x, y, z) in zip(el, xyz)))
            w.writerow(dict(job=job, uid=p["uid"], nC=p["nC"], nH=p["nH"], role=p["role"],
                            bin=next(f"{lo}-{hi}" for lo, hi in BINS if lo <= p["nC"] <= hi), xyz=f"{job}.xyz"))
    print(f"wrote {len(pick)} species to {a.out}")


if __name__ == "__main__":
    main()
