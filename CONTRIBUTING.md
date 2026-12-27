# Contributing to EvidRoute

Small reproductions help most. Include the platform, Python and package versions, synthetic inputs, expected decision and observed result. [Report security issues privately](SECURITY.md#reporting).

## Build and test

Use a fresh CPython 3.10+ environment, a native linker and current stable Rust with Clippy and rustfmt. Run from the repository root.

```sh
python -m pip install maturin==1.17.1 pytest==9.2.0 numpy==2.2.6 ruff==0.17.8
cargo fmt --check
cargo test --locked
cargo clippy --locked --all-targets --features pyo3 -- -D warnings
ruff check python tests benchmarks examples
ruff format --check python tests benchmarks examples
maturin build --locked --release -i python
python -m pip install evidroute --no-index --find-links=target/wheels --force-reinstall
python -m pytest -q
python examples/agent.py
python benchmarks/stress.py
python benchmarks/compare.py
python benchmarks/run_benchmarks.py
```

Rebuild and reinstall after edits. Use a clean wheel directory to avoid installing an older or unrelated artifact. The [CI matrix](.github/workflows/ci.yml) covers Linux on CPython 3.10 and 3.12, Windows and macOS on 3.12. The optional model studies are separate from CI.

## Change policy

- Keep the installed Python package free of third-party Python runtime dependencies. The Rust build uses the checked-in Cargo lockfile.
- Public Python names are listed in `evidroute.__all__`. Treat `_native`, private attributes and serialized internal state as unstable. For 1.x, reserve incompatible public API changes for a new major release. Explain changes to public defaults or behavior in the [changelog](CHANGELOG.md) and provide a migration example.
- Add a regression test for each fix. For numerical changes, compare against a reference and explain tolerances. For speed claims, include input layout, warm-up, hardware, median and p95 using the [benchmark protocol](benchmarks/README.md).
- Keep model weights, datasets, raw logs and private prompts out of commits. Include only synthetic fixtures or aggregate results with provenance.

## Release workflow

The manual [workflow](.github/workflows/release.yml) builds the three platform wheels, runs tests before upload and packages source on Linux. Its default operation ends after artifact creation. The separate publication job requires a matching version tag, explicit publish input, the repository switch `ENABLE_PYPI_PUBLISH=true`, a protected `pypi` environment and a configured [Trusted Publisher](https://docs.pypi.org/trusted-publishers/using-a-publisher/) for this repository and `release.yml`. Only that job receives OIDC permissions. Do not add a static upload token.
