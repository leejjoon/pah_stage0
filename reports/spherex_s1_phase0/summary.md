# Aliphatic carrier inventory (Phase 0, Gate S0)

PAHdb v4.00: charge 0/+1, 20 <= nC <= 140, B3LYP/6-31G*, elements C/H/N/O, >= 1 sp3 C-H. Skipped before the aliphatic test: {'nC': 409, 'charge': 4108, 'elements': 800, 'no_aliph': 5294, 'basis': 32, 'aliph_not_ok': 11}.

## PAHdb: C/H only, verdict ok

| charge | class | 20-35 | 36-50 | 51-75 | 76-140 | total |
|---|---|---|---|---|---|---|
| +0 | methyl | 1 | 0 | 4 | 4 | 9 |
| +0 | superH | 14 | 5 | 7 | 14 | 40 |
| +0 | mixed | 0 | 0 | 0 | 0 | 0 |
| +1 | methyl | 1 | 0 | 4 | 4 | 9 |
| +1 | superH | 10 | 0 | 7 | 16 | 33 |
| +1 | mixed | 0 | 0 | 0 | 0 | 0 |

## PAHdb: C/H only, verdict ok, core not held out

| charge | class | 20-35 | 36-50 | 51-75 | 76-140 | total |
|---|---|---|---|---|---|---|
| +0 | methyl | 0 | 0 | 0 | 4 | 4 |
| +0 | superH | 9 | 5 | 6 | 14 | 34 |
| +0 | mixed | 0 | 0 | 0 | 0 | 0 |
| +1 | methyl | 0 | 0 | 0 | 4 | 4 |
| +1 | superH | 4 | 0 | 0 | 16 | 20 |
| +1 | mixed | 0 | 0 | 0 | 0 | 0 |

## PAHdb: with N/O, verdict ok

| charge | class | 20-35 | 36-50 | 51-75 | 76-140 | total |
|---|---|---|---|---|---|---|
| +0 | methyl | 0 | 0 | 0 | 0 | 0 |
| +0 | superH | 4 | 0 | 0 | 0 | 4 |
| +0 | mixed | 0 | 0 | 0 | 0 | 0 |
| +1 | methyl | 0 | 0 | 0 | 0 | 0 |
| +1 | superH | 0 | 0 | 0 | 0 | 0 |
| +1 | mixed | 0 | 0 | 0 | 0 | 0 |

## PAHdb: verdict not ok (excluded)

| charge | class | 20-35 | 36-50 | 51-75 | 76-140 | total |
|---|---|---|---|---|---|---|
| +0 | methyl | 0 | 0 | 0 | 0 | 0 |
| +0 | superH | 3 | 4 | 4 | 0 | 11 |
| +0 | mixed | 0 | 0 | 0 | 0 | 0 |
| +1 | methyl | 0 | 0 | 0 | 0 | 0 |
| +1 | superH | 0 | 0 | 0 | 0 | 0 |
| +1 | mixed | 0 | 0 | 0 | 0 | 0 |

## Own AL3/al4t pairs (all nC)

| charge | class | <20 | 20-35 | 36-50 | 51-75 | 76-140 |
|---|---|---|---|---|---|---|
| +0 | methyl | 6 | 0 | 0 | 0 | 0 |
| +0 | superH | 11 | 0 | 0 | 0 | 0 |
| +0 | mixed | 14 | 1 | 0 | 0 | 0 |
| +0 | arom | 12 | 6 | 0 | 0 | 0 |
| +1 | methyl | 6 | 0 | 0 | 0 | 0 |
| +1 | superH | 11 | 0 | 0 | 0 | 0 |
| +1 | mixed | 14 | 1 | 0 | 0 | 0 |
| +1 | arom | 12 | 6 | 0 | 0 | 0 |

## Aliphatic species in the MLFF dataset by split

| split | charge | methyl | superH | mixed |
|---|---|---|---|---|
| train | +0 | 10 | 24 | 15 |
| train | +1 | 10 | 24 | 15 |
| validation | +0 | 2 | 0 | 0 |
| validation | +1 | 2 | 0 | 0 |
| final_test | +0 | 0 | 6 | 0 |
| final_test | +1 | 0 | 6 | 0 |
| transfer_test | +0 | 0 | 0 | 0 |
| transfer_test | +1 | 0 | 0 | 0 |
| charge | class | source | 20-35 | 36-50 | 51-75 | 76-100 | total |
|---|---|---|---|---|---|---|---|
| +0 | methyl | PAHdb | 1 | 0 | 4 | 3 | 8 |
| +0 | methyl | new | 10 | 8 | 10 | 11 | 39 |
| +0 | methyl | total | 11 | 8 | 14 | 14 | **47** |
| +0 | superH | PAHdb | 14 | 5 | 7 | 5 | 31 |
| +0 | superH | new | 8 | 6 | 6 | 6 | 26 |
| +0 | superH | total | 22 | 11 | 13 | 11 | **57** |
| +1 | methyl | PAHdb | 1 | 0 | 4 | 3 | 8 |
| +1 | methyl | new | 10 | 8 | 10 | 11 | 39 |
| +1 | methyl | total | 11 | 8 | 14 | 14 | **47** |
| +1 | superH | PAHdb | 4 | 0 | 0 | 1 | 5 |
| +1 | superH | new | 14 | 11 | 12 | 10 | 47 |
| +1 | superH | total | 18 | 11 | 12 | 11 | **52** |
