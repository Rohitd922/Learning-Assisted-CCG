# Capital-budgeting comparison data

`capital_budgeting_250_comparisons.csv` has one row per project count and seed.
The three method groups contain independently evaluated revenue intervals,
original algorithm times, available termination statuses, and decision IDs.
The two identical-first-stage flags compare canonical binary portfolios.
Missing archived termination statuses remain empty.

All methods within an instance use its original fractional budget, unrestricted
binary recourse, and the same finite evaluation scenario set. Domain and
evaluator hashes identify this common context. The intervals describe the
finite scenario set, rather than certify continuous-box worst-case revenue.

Legacy `dla_ccg_*` fields refer to the method named LG-CCG in the final paper.
Recorded labels, values and measurement boundaries are preserved.

Run `python analysis/reproduce_claims.py --check` from the repository root to
check aggregate comparisons. No optimization is launched by that command.
