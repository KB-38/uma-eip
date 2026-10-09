# Example: TS2a NEB-TS Search (Ir-PCP Alkane Dehydrogenation)

Complete example of the pure-UMA TS search workflow:
UMA-optimized endpoints → ORCA NEB-TS → numerical frequency verification.

## Files

- `3a.xyz` — reactant (UMA-optimized, 90 atoms)
- `cis-4a.xyz` — product (UMA-optimized, 90 atoms)
- Expected result (paper): E_TS = -1964.363584 Eh, barrier ≈ +10.0 kcal/mol

## Steps

```bash
# 1. (Optional) Re-optimize endpoints with UMA
scripts/run_opt.sh 3a_dft.xyz --name 3a_opt
scripts/run_opt.sh cis-4a_dft.xyz --name cis4a_opt

# 2. NEB-TS search between UMA-optimized endpoints
scripts/run_nebts.sh 3a.xyz cis-4a.xyz --name ts2a_neb

# 3. Verify the TS (expect exactly 1 imaginary frequency)
scripts/run_freq.sh ts2a_neb.xyz --name ts2a_freq

# 4. Same workflow with ALPB solvation
scripts/run_nebts.sh 3a.xyz cis-4a.xyz --solvent toluene --name ts2a_neb_solv
```

## Validation vs Paper

| Quantity | This workflow | Paper (Table S1) |
|----------|---------------|------------------|
| E(3a) | -1964.3799 Eh | -1964.379890 Eh |
| E(cis-4a) | -1964.3726 Eh | -1964.372805 Eh |
| E(TS2a) | (NEB-TS result) | -1964.363584 Eh |
| Barrier | (NEB-TS result) | +10.0 kcal/mol |
