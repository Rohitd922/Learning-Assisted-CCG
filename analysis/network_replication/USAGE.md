# Function-preserving network replication

The two original source scripts and four compact CSV/JSON result files are
included byte for byte. `PROVENANCE.json` records their original paths and
SHA-256 hashes. They cover widths 1, 2, and 4 at 20, 50, and 80 items using the
same pretrained prediction function. They contain no independently trained
larger networks or end-to-end master runs.

Inspect and validate the recorded values without numerical execution through
`python -B analysis/reproduce_claims.py --check`. The historical observations
include prediction parity, parameter/activation counts, batch query timings,
and solver outcomes. Timing observations remain measurements of the recorded
host rather than promises about another machine.

For a fresh microbenchmark, use the wrapper, which preserves the original
source and refuses to replace existing output:

```sh
python analysis/network_replication/run_replication.py query --output runs/width_query
python analysis/network_replication/run_replication.py mip --output runs/width_mip --time-limit 5
```

These commands execute numerical work. Query evaluation requires NumPy and
PyTorch. The MIP experiment additionally requires `gurobi_ml` and a licensed
Gurobi installation. The retained MIP measurements used Gurobi 13.0.0,
one thread, and five seconds per size/width pair. The historical `gurobi_ml`
version was not recorded. Main benchmark campaigns used a different frozen
Gurobi 13.0.3 runtime. Record the installed packages and fresh timing results
when rerunning this separate microbenchmark.

The wrapper locates the included checkpoint from the repository root. Its
SHA-256 must equal the original retained model. Outputs go exclusively into a
new subdirectory of `runs/`; the historical `recorded/` evidence is preserved.
