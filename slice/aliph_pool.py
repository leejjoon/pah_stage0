# Species table of SPHEREx Stage 1 Phase 2 (slice/species_aliph_v1.csv): the Stage-0 v5 aromatic pool plus the
# aliphatic carriers of Phase 0, with the columns the carrier-split C-H stretch rules (d1/tdep_rules_aliph_v1.csv)
# and the v5_ch2_ch3 populations need.
#   python3 slice/aliph_pool.py <pahdb xml(.gz)> <gap-fill results dir> <out csv> <gap-fill sticks npz>
# Rows:
#   aromatic   every status = use row of slice/species_nc_v1.csv (PAHdb neutrals and cations, own high-spin neutrals):
#              carrier arom, nH_arom = nH
#   PAHdb      reports/spherex_s1_phase0/aliph_pahdb_v1.csv, verdict ok, C/H only: carrier CH3 (class methyl) or CH2
#              (class superH: CH2 and tertiary CH), source pahdb
#   gap-fill   the 151 B3LYP/6-31G* jobs of aliph_gapfill_dft_v1 (13 cores x M1/M2/M4/H2/H2t x q0/q1 + 21 PAHdb superH
#              cations): source gapfill; sticks written to <gap-fill sticks npz> (see below)
# Screen (coordinator 2026-12-12, CPHF poles): status = drop_Ipc for a species whose total intensity exceeds 500 km/mol
#   per C, or, for aromatic species, whose C-H stretch intensity (> 2500 cm^-1, the 3.3 um band) exceeds 1500 km/mol
#   (C94H26_v4u9427_q1: 1,374 km/mol/C, 2,883 km/mol). The C-H cap is not applied to aliphatic species: heavily
#   hydrogenated cations (e.g. C96H47+, 47 H) carry 4,000-5,600 km/mol of C-H stretch without a pole.
# Frequency axes (coordinator 2026-12-13, guardrail 2.1). The aliphatic rules were fitted on sticks scaled by 0.9578
#   (v8 neutrals, gap-fill DFT) except the q1 arom carrier (D1 cations, PAHdb sticks as stored, 0.9597 above 1800 cm^-1).
#   ch_scale is the factor emission.py applies to lines above 2500 cm^-1 so that each species' C-H stretches sit on the
#   axis of the rule it takes: 0.9578 / 0.9597 = 0.99802 for PAHdb and own rows except aromatic cations (1, their rule's
#   own axis); 1 for gap-fill rows, whose sticks are written already scaled: PAHdb's piecewise factors below 1800
#   cm^-1 (0.9794 / 0.9691, so the 6-17 um Stage-0 rules apply as for PAHdb), 0.9597 for 1800-2500 and 0.9578 above.
# Labels per row: nH_CH3, nH_CH2, nH_tert, nH_arom, nH_aliph, f_aliph_mol, eta_CH2_mol (Phase 0 definitions,
# d1/profile_xyz.py), solo/duo/trio/quartet; Ipc (km/mol per C), I_CH (km/mol, > 2500 cm^-1).
import csv, gzip, json, os, sys
import xml.etree.ElementTree as ET
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(REPO, "d1"))
from profile_xyz import profile_atoms  # noqa: E402
from own_spectra import load_own_sticks  # noqa: E402

NS = "{http://www.astrochemistry.org/pahdb/theoretical}"
R_AX = 0.9578 / 0.9597
IPC_MAX, ICH_MAX = 500.0, 1500.0
COLS = ["species", "source", "uid", "structure_id", "formula", "charge", "mult", "nC", "nH", "nN", "cls", "solo", "duo", "trio",
        "quartet", "status", "carrier", "ch_scale", "nH_CH3", "nH_CH2", "nH_tert", "nH_arom", "nH_aliph", "f_aliph_mol", "eta_CH2_mol",
        "Ipc", "I_CH", "origin"]


def gf_scale(nu):
    return nu * np.where(nu < 1111.05, 0.9794, np.where(nu < 1800.05, 0.9691, np.where(nu < 2500.0, 0.9597, 0.9578)))


def main():
    xml, gdir, out, gnpz = sys.argv[1:5]
    rows = []
    for r in csv.DictReader(open(os.path.join(HERE, "species_nc_v1.csv"))):
        if r["status"] != "use":
            continue
        q = int(r["charge"])
        rows.append(dict(species=r["species"], source=r["source"], uid=r["uid"], structure_id=r["structure_id"], formula=r["formula"],
                         charge=q, mult=r["mult"], nC=r["nC"], nH=r["nH"], nN=r["nN"], cls=r["cls"], solo=r["solo"], duo=r["duo"],
                         trio=r["trio"], quartet=r["quartet"], carrier="arom", ch_scale=1.0 if q else R_AX, nH_CH3=0, nH_CH2=0,
                         nH_tert=0, nH_arom=r["nH"], nH_aliph=0, f_aliph_mol=0.0, eta_CH2_mol="", origin="species_nc_v1"))
    P = os.path.join(REPO, "reports/spherex_s1_phase0/aliph_pahdb_v1.csv")
    for r in csv.DictReader(open(P)):
        if r["verdict"] != "ok" or int(r["nN"]) + int(r["nO"]) or r["cls"] not in ("methyl", "superH"):
            continue
        q = int(r["charge"]); name = f"{r['formula']}_v4u{r['uid']}" + ("_q1" if q else "")
        sid = r["partner_uid"] if (q and r["partner_uid"]) else r["uid"]
        rows.append(dict(species=name, source="pahdb", uid=r["uid"], structure_id=f"al{sid}_q{q}", formula=r["formula"], charge=q, mult="",
                         nC=r["nC"], nH=r["nH"], nN=0, cls=r["cls"], solo=r["solo"], duo=r["duo"], trio=r["trio"], quartet=r["quartet"],
                         carrier="CH3" if r["cls"] == "methyl" else "CH2", ch_scale=R_AX, nH_CH3=r["nH_CH3"], nH_CH2=r["nH_CH2"],
                         nH_tert=r["nH_tert"], nH_arom=r["nH_arom"], nH_aliph=r["nH_aliph"], f_aliph_mol=r["f_aliph_mol"],
                         eta_CH2_mol=r["eta_CH2_mol"], origin="aliph_pahdb_v1"))
    G = list(csv.DictReader(open(os.path.join(REPO, "reports/spherex_s1_phase0/gapfill_proposal_v1.csv"))))
    gst = {}
    for r in G:
        j = json.load(open(os.path.join(gdir, r["job"] + ".json")))
        at = [(s, *p) for s, p in zip(j["sym"], j["pos"])]
        pr = profile_atoms(at, r["job"])
        f = np.array(j["freq"]); I = np.array(j["I"]); k = f > 0
        gst[r["job"]] = (gf_scale(f[k]), I[k])
        q = int(r["charge"]); core = r["job"].rsplit("_q", 1)[0]
        cls = "methyl" if pr["CH3"] and not (pr["CH2sp3"] or pr["tertCH"]) else ("superH" if not pr["CH3"] and (pr["CH2sp3"] or pr["tertCH"]) else "mixed")
        assert cls == r["cls"], (r["job"], cls, r["cls"])
        nal = 3 * pr["CH3"] + 2 * pr["CH2sp3"] + pr["tertCH"]
        rows.append(dict(species=r["job"], source="gapfill", uid="", structure_id=f"gf_{core}_q{q}", formula=r["formula"], charge=q,
                         mult=r["mult"], nC=pr["nC"], nH=pr["nH"], nN=0, cls=cls, solo=pr["solo"], duo=pr["duo"], trio=pr["trio"],
                         quartet=pr["quartet"], carrier="CH3" if cls == "methyl" else "CH2", ch_scale=1.0, nH_CH3=3 * pr["CH3"],
                         nH_CH2=2 * pr["CH2sp3"], nH_tert=pr["tertCH"], nH_arom=pr["nH"] - nal, nH_aliph=nal,
                         f_aliph_mol=round(nal / pr["nH"], 4), eta_CH2_mol=round((2 * pr["CH2sp3"] + pr["tertCH"]) / nal, 4) if nal else "",
                         origin="aliph_gapfill_dft_v1"))
    np.savez(gnpz, names=np.array(list(gst)), **{f"f_{k}": v[0] for k, v in gst.items()}, **{f"I_{k}": v[1] for k, v in gst.items()})
    # intensities for the screen
    want = {int(r["uid"]) for r in rows if r["source"] == "pahdb"}; tot = {}
    with (gzip.open(xml) if xml.endswith(".gz") else open(xml, "rb")) as fh:
        for ev, el in ET.iterparse(fh, events=("end",)):
            if el.tag != NS + "specie":
                continue
            u = int(el.get("uid"))
            if u in want:
                ms = el.find(NS + "transitions").findall(NS + "mode")
                f = np.array([float(m.find(NS + "frequency").text) for m in ms]); I = np.array([float(m.find(NS + "intensity").text) for m in ms])
                tot[u] = (I.sum(), I[f > 2500].sum())
            el.clear()
    own = load_own_sticks()
    seen = set(); nd = 0
    for r in rows:
        assert r["species"] not in seen, r["species"]; seen.add(r["species"])
        if r["source"] == "pahdb":
            It, Ich = tot[int(r["uid"])]
        elif r["source"] == "own":
            f, I = own[r["species"]]; It, Ich = I.sum(), I[f > 2500].sum()
        else:
            f, I = gst[r["species"]]; It, Ich = I.sum(), I[f > 2500].sum()
        r["Ipc"] = round(It / int(r["nC"]), 2); r["I_CH"] = round(Ich, 1)
        r["status"] = "use" if (r["Ipc"] <= IPC_MAX and (Ich <= ICH_MAX or r["carrier"] != "arom")) else "drop_Ipc"
        if r["status"] != "use":
            nd += 1; print(f"screen: {r['species']} Ipc {r['Ipc']} km/mol/C, I_CH {r['I_CH']} km/mol -> dropped", flush=True)
        r["ch_scale"] = f"{float(r['ch_scale']):.6f}"
    with open(out, "w", newline="") as fo:
        w = csv.DictWriter(fo, COLS); w.writeheader(); w.writerows(rows)
    from collections import Counter
    c = Counter((r["charge"], r["carrier"], r["source"]) for r in rows if r["status"] == "use")
    print(f"{len(rows)} rows, {len(rows) - nd} use, {nd} dropped by the screen; use rows by (charge, carrier, source): {dict(sorted(c.items()))}")


if __name__ == "__main__":
    main()
