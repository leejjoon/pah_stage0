"""Phase 0 inventory of aliphatic (sp3 C-H) carriers for SPHEREx Stage 1 (SPHEREX_STAGE1_PLAN.md, Gate S0).

Audits PAHdb v4.00 (spin screen verdict == ok, B3LYP/6-31G*, charge 0/+1, nC window) plus our own AL3/al4t pairs and
the held-out (validation/final_test/transfer_test) species of an MLFF dataset. Each species is profiled with
profile_xyz.profile_atoms and put in a carrier class: 'methyl' (CH3 only), 'superH' (CH2 and/or tertiary CH only),
'mixed' (both). Leakage check: the ring core is the carbon graph after repeatedly pruning carbons with <= 1 carbon
neighbour (removes methyl/ethyl side chains; hydrogenation does not change it). A species whose core hash equals the
core of a held-out MLFF species is flagged heldout_core = 1 and must never go into MLFF training.

  python3 d1/aliph_audit.py --xml PAHDB.xml --screen d1/pahdb_v4_screen_spin_v1.csv --dataset DATASET_DIR \
      --own DIR[,DIR...] --out OUTDIR [--cmin 20 --cmax 140]
Writes OUTDIR/{aliph_pahdb_v1.csv, aliph_own_v1.csv, heldout_aliph_v1.csv, summary.md}.
"""
import argparse, collections, csv, glob, hashlib, os, re, sys
from xml.etree.ElementTree import iterparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from profile_xyz import profile_atoms  # noqa: E402

RCOV = {'H': 0.31, 'C': 0.76, 'N': 0.71, 'O': 0.66}
ZS = {1: 'H', 6: 'C', 7: 'N', 8: 'O'}
L = lambda e: e.tag.split('}')[-1]
BINS = [(20, 35), (36, 50), (51, 75), (76, 140)]


def kid(e, t):
    for k in e:
        if L(k) == t:
            return k


def adjacency(sym, P):
    r = np.array([RCOV[s] for s in sym]); d = np.linalg.norm(P[:, None] - P[None], axis=-1)
    a = (d < 1.15 * (r[:, None] + r[None])) & ~np.eye(len(sym), dtype=bool)
    h = np.array([s == 'H' for s in sym]); a[np.ix_(h, h)] = False
    return a


def wl_hash(labels, adj, rounds=5):
    lab = list(labels)
    for _ in range(rounds):
        lab = [hashlib.md5((lab[i] + '|' + ','.join(sorted(lab[j] for j in np.nonzero(adj[i])[0]))).encode()).hexdigest()[:12]
               for i in range(len(lab))]
    return hashlib.md5(','.join(sorted(lab)).encode()).hexdigest()[:12]


def hashes(sym, P):
    """(full graph hash with H, ring-core carbon hash)."""
    adj = adjacency(sym, P)
    full = wl_hash(sym, adj)
    c = [i for i, s in enumerate(sym) if s == 'C']
    ca = adj[np.ix_(c, c)].copy(); keep = np.ones(len(c), bool)
    while True:
        deg = (ca & keep[None]).sum(1)
        drop = keep & (deg <= 1)
        if not drop.any():
            break
        keep &= ~drop
    k = np.nonzero(keep)[0]
    core = wl_hash(['C'] * len(k), ca[np.ix_(k, k)]) if len(k) else 'none'
    return full, core


def has_aliph(sym, P):
    adj = adjacency(sym, P)
    for i, s in enumerate(sym):
        if s == 'C' and adj[i].sum() == 4 and any(sym[j] == 'H' for j in np.nonzero(adj[i])[0]):
            return True
    return False


def cls_of(p):
    if not p['nH_aliph']:
        return 'arom'
    a, b = p['CH3'] > 0, (p['CH2sp3'] + p['tertCH']) > 0
    return 'mixed' if a and b else ('methyl' if a else 'superH')


def sizebin(n):
    for lo, hi in BINS:
        if lo <= n <= hi:
            return f'{lo}-{hi}'
    return 'out'


def read_xyz(path):
    with open(path) as f:
        n = int(f.readline()); f.readline()
        rows = [f.readline().split() for _ in range(n)]
    return [r[0] for r in rows], np.array([[float(x) for x in r[1:4]] for r in rows])


def read_extxyz_first(path):
    """First frame per pair (pair from source=<pair>_q<c>.xyz) of an extxyz file."""
    out = {}
    with open(path) as f:
        while True:
            l = f.readline()
            if not l:
                break
            n = int(l); hdr = f.readline()
            rows = [f.readline().split() for _ in range(n)]
            m = re.search(r'source=(\S+)_q\d\.xyz', hdr)
            pair = m.group(1) if m else '?'
            if pair not in out:
                out[pair] = ([r[0] for r in rows], np.array([[float(x) for x in r[1:4]] for r in rows]))
    return out


def profile(sym, P, name):
    p = profile_atoms([(s, *x) for s, x in zip(sym, P)], name)
    p['cls'] = cls_of(p)
    p['full_hash'], p['core'] = hashes(sym, P)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xml', required=True); ap.add_argument('--screen', required=True)
    ap.add_argument('--dataset', required=True); ap.add_argument('--own', default='')
    ap.add_argument('--out', required=True); ap.add_argument('--cmin', type=int, default=20)
    ap.add_argument('--cmax', type=int, default=140)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    # held-out species of the MLFF dataset (first frame per pair; neutral file defines the core)
    held = {}
    for f in sorted(glob.glob(f'{a.dataset}/*_q*.extxyz')):
        split = os.path.basename(f).rsplit('_q', 1)[0]
        q = int(os.path.basename(f).rsplit('_q', 1)[1][0])
        for pair, (sym, P) in read_extxyz_first(f).items():
            p = profile(sym, P, pair); p.update(split=split, charge=q, pair=pair)
            held[(pair, q)] = p
    held_core = {p['core'] for p in held.values() if p['split'] != 'train'}
    train_core = {p['core'] for p in held.values() if p['split'] == 'train'}
    print(f'dataset: {len(held)} pair-charges, {len(held_core)} held-out cores, {len(train_core)} train cores')

    scr = {r['uid']: r for r in csv.DictReader(open(a.screen))}
    rows, nskip = [], collections.Counter()
    for _, el in iterparse(open(a.xml, 'rb'), events=('end',)):
        if L(el) != 'specie':
            continue
        uid = el.get('uid'); q = int(kid(el, 'charge').text)
        atoms = [(int(kid(x, 'type').text), [float(kid(x, c).text) for c in 'xyz']) for x in kid(el, 'geometry')]
        com = ' '.join((x.text or '') for x in kid(el, 'comments')).lower()
        m = re.search(r'b3lyp/([\w\-\+\*\(\),]+)', com); basis = m.group(1) if m else '?'
        formula, method = kid(el, 'formula').text, kid(el, 'method').text
        el.clear()
        Z = [z for z, _ in atoms]; nC = Z.count(6)
        v = scr.get(uid, {}).get('verdict', 'missing')
        if q not in (0, 1):
            nskip['charge'] += 1; continue
        if not (a.cmin <= nC <= a.cmax):
            nskip['nC'] += 1; continue
        if not basis.startswith('6-31g*'):
            nskip['basis'] += 1; continue
        if any(z not in ZS for z in Z) or 1 not in Z:
            nskip['elements'] += 1; continue
        sym = [ZS[z] for z in Z]; P = np.array([p for _, p in atoms])
        if not has_aliph(sym, P):
            nskip['no_aliph'] += 1; continue
        p = profile(sym, P, f'{formula}_{uid}')
        p.update(uid=uid, formula=formula, charge=q, method=method, basis=basis, verdict=v,
                 sizebin=sizebin(nC), heldout_core=int(p['core'] in held_core),
                 train_core=int(p['core'] in train_core))
        rows.append(p)
        if v != 'ok':
            nskip['aliph_not_ok'] += 1
    print('pahdb skipped:', dict(nskip), 'aliphatic kept rows:', len(rows))
    # neutral/cation pairing by full graph hash (first record per hash and charge)
    byh = collections.defaultdict(dict)
    for p in rows:
        if p['verdict'] == 'ok':
            byh[p['full_hash']].setdefault(p['charge'], p['uid'])
    for p in rows:
        p['partner_uid'] = byh[p['full_hash']].get(1 - p['charge'], '') if p['verdict'] == 'ok' else ''

    own = []
    for d in [x for x in a.own.split(',') if x]:
        for f in sorted(glob.glob(f'{d}/*.xyz')):
            name = os.path.basename(f)[:-4]; pair, q = name.rsplit('_q', 1)
            if q not in ('0', '1'):
                continue
            sym, P = read_xyz(f); p = profile(sym, P, name)
            p.update(pair=pair, charge=int(q), source=os.path.basename(os.path.dirname(d.rstrip('/'))) + '/' + os.path.basename(d.rstrip('/')),
                     sizebin=sizebin(p['nC']), heldout_core=int(p['core'] in held_core))
            own.append(p)

    def dump(path, rr, first):
        if not rr:
            return
        keys = first + [k for k in rr[0] if k not in first]
        with open(path, 'w') as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(rr)
    dump(f'{a.out}/aliph_pahdb_v1.csv', rows, ['uid', 'formula', 'charge', 'verdict', 'cls', 'sizebin', 'partner_uid',
                                               'heldout_core', 'train_core', 'method', 'basis'])
    dump(f'{a.out}/aliph_own_v1.csv', own, ['pair', 'charge', 'source', 'cls', 'sizebin', 'heldout_core'])
    ha = [p for p in held.values() if p['cls'] != 'arom']
    dump(f'{a.out}/heldout_aliph_v1.csv', ha, ['pair', 'charge', 'split', 'cls'])

    # summary
    md = ['# Aliphatic carrier inventory (Phase 0, Gate S0)', '',
          f'PAHdb v4.00: charge 0/+1, {a.cmin} <= nC <= {a.cmax}, B3LYP/6-31G*, elements C/H/N/O, >= 1 sp3 C-H. '
          f'Skipped before the aliphatic test: {dict(nskip)}.', '']
    for label, sel in [('C/H only, verdict ok', lambda p: p['verdict'] == 'ok' and p['nN'] == 0 and p['nO'] == 0),
                       ('C/H only, verdict ok, core not held out', lambda p: p['verdict'] == 'ok' and p['nN'] == 0 and p['nO'] == 0 and not p['heldout_core']),
                       ('with N/O, verdict ok', lambda p: p['verdict'] == 'ok' and (p['nN'] or p['nO'])),
                       ('verdict not ok (excluded)', lambda p: p['verdict'] != 'ok')]:
        md += [f'## PAHdb: {label}', '', '| charge | class | ' + ' | '.join(f'{lo}-{hi}' for lo, hi in BINS) + ' | total |',
               '|---|---|' + '---|' * (len(BINS) + 1)]
        for q in (0, 1):
            for c in ('methyl', 'superH', 'mixed'):
                cnt = collections.Counter(p['sizebin'] for p in rows if sel(p) and p['charge'] == q and p['cls'] == c)
                md.append(f'| {q:+d} | {c} | ' + ' | '.join(str(cnt[f"{lo}-{hi}"]) for lo, hi in BINS) + f' | {sum(cnt.values())} |')
        md.append('')
    md += ['## Own AL3/al4t pairs (all nC)', '', '| charge | class | <20 | ' + ' | '.join(f'{lo}-{hi}' for lo, hi in BINS) + ' |',
           '|---|---|---|' + '---|' * len(BINS)]
    for q in (0, 1):
        for c in ('methyl', 'superH', 'mixed', 'arom'):
            cnt = collections.Counter(p['sizebin'] if p['nC'] >= 20 else '<20' for p in own if p['charge'] == q and p['cls'] == c)
            md.append(f'| {q:+d} | {c} | {cnt["<20"]} | ' + ' | '.join(str(cnt[f"{lo}-{hi}"]) for lo, hi in BINS) + ' |')
    md += ['', '## Aliphatic species in the MLFF dataset by split', '', '| split | charge | methyl | superH | mixed |', '|---|---|---|---|---|']
    for s in ('train', 'validation', 'final_test', 'transfer_test'):
        for q in (0, 1):
            cnt = collections.Counter(p['cls'] for p in held.values() if p['split'] == s and p['charge'] == q)
            md.append(f'| {s} | {q:+d} | {cnt["methyl"]} | {cnt["superH"]} | {cnt["mixed"]} |')
    open(f'{a.out}/summary.md', 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
