"""Build the Gate S0 gap-fill molecules (SPHEREX_STAGE1_PLAN Phase 0) from PAHdb v4.00 parent geometries.

Per parent core (closed-shell Kekule PAH neutral uid) five variants:
  M1  one CH3 replacing an edge H (solo preferred, then duo; never a bay/fjord H: any other H within 2.3 A)
  M2  two CH3, the second as far as possible from the first
  M4  four CH3, greedy farthest-point; chosen H atoms >= 3.5 A apart (no ortho or peri pairs)
  H2  +2 H on one duo pair (two bonded CH carbons -> -CH2-CH2-), the remaining sp2 graph Kekule
  H2t +2 H: one on an edge junction C (3 C neighbours -> tertiary CH) and one on a bonded CH carbon (-> CH2), Kekule
Each start geometry is relaxed with GFN2-xTB (tblite, ASE BFGS, fmax 0.03 eV/A) as a neutral singlet, then checked:
bond graph unchanged by the relaxation, carrier class pure (methyl: eta 0; superH: eta 1), sp2 framework Kekule,
ring core not in a held-out split of the MLFF dataset, full graph distinct from PAHdb and from the other builds.
The q1 start geometry is the same file (B3LYP optimises both charges next).
  python d1/aliph_build.py --xml PAHDB.xml --cores 7277,2347,... --dataset DATASET_DIR --out OUTDIR [--procs 16]
Env: /var/tmp/jjlee-pah/mamba/xtb (tblite, ase). Writes OUTDIR/xyz/<name>_q{0,1}.xyz and OUTDIR/build_v1.csv.
"""
import argparse, csv, glob, os, sys
from multiprocessing import Pool
from xml.etree.ElementTree import iterparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aliph_audit as A  # noqa: E402
from profile_xyz import bonds, profile_atoms  # noqa: E402
from kekule_check import kekule  # noqa: E402

BAY = 2.3; SEP = 3.5


def read_cores(xml, uids):
    out = {}
    for _, el in iterparse(open(xml, 'rb'), events=('end',)):
        if A.L(el) != 'specie':
            continue
        u = int(el.get('uid'))
        if u in uids:
            g = A.kid(el, 'geometry')
            out[u] = dict(formula=A.kid(el, 'formula').text,
                          sym=[A.ZS[int(A.kid(x, 'type').text)] for x in g],
                          P=np.array([[float(A.kid(x, c).text) for c in 'xyz'] for x in g]))
        el.clear()
    return out


def plane_normal(P):
    c = P - P.mean(0)
    return np.linalg.svd(c)[2][2]


def sites(sym, P, nb):
    """Edge H atoms: (H index, its C, adjacency class 1..4, bay flag)."""
    at = list(zip(sym, *P.T))
    pr_groups = {}
    ch = [i for i, s in enumerate(sym) if s == 'C' and len(nb[i]) == 3 and sum(sym[j] == 'H' for j in nb[i]) == 1]
    chs = set(ch); seen = set()
    for i in ch:
        if i in seen:
            continue
        comp, st = [], [i]; seen.add(i)
        while st:
            v = st.pop(); comp.append(v)
            for w in nb[v]:
                if w in chs and w not in seen:
                    seen.add(w); st.append(w)
        for v in comp:
            pr_groups[v] = min(len(comp), 4)
    Hs = [i for i, s in enumerate(sym) if s == 'H']
    out = []
    for c in ch:
        h = [j for j in nb[c] if sym[j] == 'H'][0]
        dmin = min(np.linalg.norm(P[h] - P[k]) for k in Hs if k != h)
        out.append((h, c, pr_groups[c], dmin < BAY))
    return out


def add_methyl(sym, P, h, c, n):
    u = (P[h] - P[c]); u /= np.linalg.norm(u)
    cm = P[c] + 1.50 * u
    v = np.cross(u, n); v /= np.linalg.norm(v)
    new = []
    for k in range(3):
        t = 2 * np.pi * k / 3
        d = 0.334 * u + 0.943 * (np.cos(t) * n + np.sin(t) * v)
        new.append(cm + 1.09 * d)
    sym2 = list(sym); P2 = P.copy()
    sym2[h] = 'C'; P2[h] = cm
    return sym2 + ['H'] * 3, np.vstack([P2] + new)


def add_h(sym, P, c, n, nb):
    """Add one H out of plane on carbon c; if c already has an H, tilt it to the other face (CH2)."""
    hs = [j for j in nb[c] if sym[j] == 'H']
    sgn = 1.0
    P2 = P.copy()
    if hs:
        h = hs[0]; u = P[h] - P[c]; u /= np.linalg.norm(u)
        P2[h] = P[c] + 1.10 * (0.55 * u - 0.83 * n)
        newh = P[c] + 1.10 * (0.55 * u + 0.83 * n)
    else:
        newh = P[c] + 1.10 * sgn * n
    return list(sym) + ['H'], np.vstack([P2, newh])


def is_kekule(sym, P):
    k, _ = kekule(list(zip(sym, *P.T)))
    return k == 1


def variants(core):
    sym, P = core['sym'], core['P']
    nb = bonds(list(zip(sym, *P.T))); n = plane_normal(P)
    S = [s for s in sites(sym, P, nb) if not s[3] and s[2] <= 2]
    S.sort(key=lambda s: (s[2], s[0]))                       # solo first, then duo; deterministic
    out = {}
    if S:
        def far(chosen, pool, k):
            ch = list(chosen)
            while len(ch) < k:
                best = None
                for s in pool:
                    if s in ch:
                        continue
                    d = min(np.linalg.norm(P[s[0]] - P[t[0]]) for t in ch)
                    if d >= SEP and (best is None or (s[2], -d) < (best[0], best[1])):
                        best = (s[2], -d, s)
                if best is None:
                    return None
                ch.append(best[2])
            return ch
        first = S[0]
        for name, k in (('M1', 1), ('M2', 2), ('M4', 4)):
            ch = far([first], S, k)
            if ch is None:
                continue
            s2, P2 = list(sym), P.copy()
            # replace H atoms from the highest index down so earlier indices stay valid
            for h, c, _, _ in sorted(ch, key=lambda s: -s[0]):
                s2, P2 = add_methyl(s2, P2, h, c, n)
            out[name] = (s2, P2, ';'.join(f'H{h}@C{c}({"solo duo trio quartet".split()[g - 1]})' for h, c, g, _ in ch))
    # H2: duo pairs
    allS = sites(sym, P, nb); cls = {c: g for _, c, g, _ in allS}
    duo = [(a, b) for a in cls for b in nb[a] if b in cls and a < b and cls[a] == 2 and cls[b] == 2]
    for a, b in sorted(duo):
        s2, P2 = add_h(sym, P, a, n, nb); nb2 = bonds(list(zip(s2, *P2.T)))
        s3, P3 = add_h(s2, P2, b, -n, nb2)
        if is_kekule(s3, P3):
            out['H2'] = (s3, P3, f'+H C{a},C{b} (duo pair)'); break
    # H2t: edge junction carbon (no H, 3 C neighbours, bonded to an edge CH carbon) + that CH carbon
    junc = [j for j, s in enumerate(sym) if s == 'C' and len(nb[j]) == 3 and all(sym[k] == 'C' for k in nb[j])]
    cands = sorted((j, c) for j in junc for c in nb[j] if c in cls)
    cands.sort(key=lambda t: (cls[t[1]] != 1, t))           # prefer a solo neighbour
    for j, c in cands:
        s2, P2 = add_h(sym, P, j, n, nb); nb2 = bonds(list(zip(s2, *P2.T)))
        s3, P3 = add_h(s2, P2, c, -n, nb2)
        if is_kekule(s3, P3):
            out['H2t'] = (s3, P3, f'+H C{j}(junction),C{c}'); break
    return out


def relax(job):
    name, sym, P = job
    from ase import Atoms
    from ase.optimize import BFGS
    from tblite.ase import TBLite
    at = Atoms(sym, positions=P)
    at.calc = TBLite(method='GFN2-xTB', verbosity=0, charge=0, multiplicity=1)
    opt = BFGS(at, logfile=None); ok = opt.run(fmax=0.03, steps=600)
    return name, list(at.get_chemical_symbols()), at.get_positions() - at.get_center_of_mass(), bool(ok), opt.nsteps, float(at.get_potential_energy())


def write_xyz(path, sym, P, comment):
    with open(path, 'w') as f:
        f.write(f'{len(sym)}\n{comment}\n')
        for s, (x, y, z) in zip(sym, P):
            f.write(f'{s} {x:.6f} {y:.6f} {z:.6f}\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xml', required=True); ap.add_argument('--cores', required=True)
    ap.add_argument('--dataset', required=True); ap.add_argument('--pahdb-aliph', default='')
    ap.add_argument('--out', required=True); ap.add_argument('--procs', type=int, default=16)
    a = ap.parse_args()
    os.makedirs(f'{a.out}/xyz', exist_ok=True)
    uids = [int(x) for x in a.cores.split(',')]
    cores = read_cores(a.xml, set(uids))
    held = set()
    for f in glob.glob(f'{a.dataset}/*_q0.extxyz'):
        if os.path.basename(f).startswith('train'):
            continue
        for pair, (s, P) in A.read_extxyz_first(f).items():
            held.add(A.hashes(s, P)[1])
    known = set()
    if a.pahdb_aliph:
        known = {r['full_hash'] for r in csv.DictReader(open(a.pahdb_aliph))}
    jobs, meta = [], {}
    for u in uids:
        for v, (s, P, desc) in variants(cores[u]).items():
            nm = f"{cores[u]['formula']}_{u}_{v}"
            pre = profile_atoms(list(zip(s, *P.T)), nm)
            jobs.append((nm, s, P)); meta[nm] = dict(core_uid=u, core_formula=cores[u]['formula'], variant=v, sites=desc,
                                                     pre_full=A.hashes(s, P)[0])
    with Pool(a.procs) as pool:
        res = pool.map(relax, jobs)
    rows, seen = [], set()
    for nm, s, P, ok, nst, e in res:
        m = meta[nm]; p = profile_atoms(list(zip(s, *P.T)), nm)
        full, core = A.hashes(s, P)
        cls = A.cls_of(p)
        want = 'methyl' if m['variant'].startswith('M') else 'superH'
        checks = dict(xtb_conv=ok, graph_kept=full == m['pre_full'], cls_ok=cls == want, kekule=is_kekule(s, P),
                      core_not_heldout=core not in held, new_vs_pahdb=full not in known, unique=full not in seen,
                      frags1=p['frags'] == 1)
        seen.add(full)
        passed = all(checks.values())
        for q in (0, 1):
            write_xyz(f'{a.out}/xyz/{nm}_q{q}.xyz', s, P,
                      f'{nm} q={q} mult={1 + q} GFN2-xTB start geometry from PAHdb v4.00 uid {m["core_uid"]}; {m["sites"]}')
        rows.append(dict(name=nm, **{k: m[k] for k in ('core_uid', 'core_formula', 'variant', 'sites')},
                         formula=f"C{p['nC']}H{p['nH']}", nC=p['nC'], nH=p['nH'], cls=cls, CH3=p['CH3'], CH2=p['CH2sp3'],
                         tert=p['tertCH'], f_aliph_mol=p['f_aliph_mol'], eta_CH2_mol=p['eta_CH2_mol'],
                         sizebin=A.sizebin(p['nC']), xtb_steps=nst, xtb_E_eV=round(e, 4), full_hash=full, core=core,
                         **{k: int(v) for k, v in checks.items()}, passed=int(passed)))
    rows.sort(key=lambda r: (r['nC'], r['name']))
    with open(f'{a.out}/build_v1.csv', 'w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    missing = [(u, v) for u in uids for v in ('M1', 'M2', 'M4', 'H2', 'H2t')
               if f"{cores[u]['formula']}_{u}_{v}" not in meta]
    print(f'{len(rows)} built, {sum(r["passed"] for r in rows)} passed all checks; variants not buildable: {missing}')
    for r in rows:
        if not r['passed']:
            print('FAIL', r['name'], {k: r[k] for k in ('xtb_conv', 'graph_kept', 'cls_ok', 'kekule', 'core_not_heldout', 'new_vs_pahdb', 'unique', 'frags1')})


if __name__ == '__main__':
    main()
