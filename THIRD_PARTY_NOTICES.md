# Third-party notices

Original code is distributed under the [MIT License](LICENSE). Third-party code, data, and dependencies retain their existing notices and terms.

- Neur2RO supplies the upstream reference for benchmark comparisons. The pinned upstream commit and optional restoration instructions are in [External dependencies](docs/EXTERNAL_DEPENDENCIES.md). Included benchmark inputs and materialized reference-derived inputs retain the provenance recorded in [reproduce/manifest.json](reproduce/manifest.json) and the frozen study protocols. The project's MIT license does not newly relicense upstream data.
- Included pretrained models and configuration records retain their recorded provenance and any applicable third-party notices.
- Python, Julia, PyTorch, ONNX Runtime, Matplotlib, and other dependencies retain their own licenses. Install them through the documented environment setup.
- Native optimization requires a separately obtained Gurobi license. Installed solver runtimes, interpreter environments, and credentials are external dependencies.

User-facing documentation calls the method LG-CCG. Historical source identifiers and recorded result-column names are preserved for reproducibility.
