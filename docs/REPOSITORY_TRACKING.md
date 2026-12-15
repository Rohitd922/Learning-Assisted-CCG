# Repository tracking

Git ignores environments, caches, fresh runs, builds, archives, credentials, and other local outputs. Contributors can add source files normally. The separate [artifact catalog](../reproduce/manifest.json) selects the numerical sources, inputs, models, and evidence verified and exported with this repository.

## Preserve numerical identities

Keep registered observation and model bytes intact. Versioned source paths and legacy labels preserve imports and numerical compatibility. Changes to the numerical method require updated provenance, tests, and a fresh public run protocol; original result tables remain separate from new observations.

`.gitattributes` disables text conversion for registered scientific files. Only specified maintenance/documentation paths use LF normalization. Avoid bulk formatting or line-ending conversion of numerical sources and evidence.

New inputs, models, or proof dependencies need explicit catalog entries for validated export. Ordinary Git tracking and catalog membership are separate: committing a file does not automatically include it in an export.

## Maintain the ignore policy

The four ignore files share generated templates. After changing those templates:

```sh
python scripts/update_tracking.py
python scripts/update_tracking.py --check
```

Use fresh `runs/`, `outputs/`, or `dist/` destinations for generated work. Native `prepare` writes locally bound protocols below `runs/`; only `run` launches a numerical case. Keep solver licenses and installed runtimes outside version control.

On Windows, a short checkout path and Git long-path support help with retained proof filenames:

```sh
git -c core.longpaths=true clone https://github.com/Rohitd922/Learning-Assisted-CCG.git
```

For an existing checkout, use `git config core.longpaths true`.

## Review a change

```sh
python scripts/update_tracking.py --check
python scripts/check_repo_readiness.py
python scripts/check_links.py
python -m reproduce verify --assets
git status --short
git diff --check
git diff --stat
```

After staging selected changes:

```sh
python scripts/check_repo_readiness.py --staged
git diff --cached --check
git diff --cached --stat
```

The readiness checker detects oversized files, sensitive filenames, recognized token formats, and embedded repositories. Its text scan covers files up to 2 MiB; it is not a full secret scanner or history audit. Run the relevant reporting, numerical-contract, and protocol tests in [Reproducibility](REPRODUCIBILITY.md).
