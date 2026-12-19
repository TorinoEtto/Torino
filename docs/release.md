# Prepare a release

The application code is MIT-licensed. Python distributions include the
software and source documentation. Research point clouds and the original
CloudCompare CSV stay in the separately supplied data archive.

## Validation and packaging

From a clean checkout, install the test and desktop extras and run:

```sh
python -m pip install ".[test,desktop]" build twine
python -m pip check
python -m pytest -q
python -m build
python -m twine check --strict dist/*
```

The CI workflow runs the test suite on Linux, macOS and Windows. It also
renders both Qt/VTK views under Xvfb on Linux and uploads the validated wheel
and source archive. To test a local graphical session or an Xvfb display
independently, run `python scripts/desktop_smoke.py`. Pass
`--capture OUTPUT_DIR` to capture the linked views and the desktop window.

Install the wheel in a new virtual environment and verify the startup
commands. The desktop extra can be installed from the wheel using
`python -m pip install "computo_features-0.3.0-py3-none-any.whl[desktop]"`.
See the [desktop tutorial](desktop.md) for running it from Spyder and the
[performance check](performance.md) for the documented workload.

## Dependency and dataset licensing

The runtime depends on NumPy, SciPy, laspy, lazrs, PyArrow, pyproj, pye57,
Matplotlib, Plotly and filelock. PLY vertex I/O is implemented in this project.
The Python wheels declare permissive licenses for these core packages,
including BSD, MIT, Apache-2.0 and the Matplotlib license. Their wheels can
carry additional notices for bundled native libraries.

The optional desktop dependencies install PySide6 Essentials and Shiboken
under their published licensing terms, along with PyVista, PyVistaQt, QtPy and
VTK. The desktop uses the separately distributed Qt wheels and does not
bundle Qt into the CompuTO Features wheel. If distributing a native installer or frozen
application, retain the applicable dependency notices and satisfy Qt's LGPL
terms for that distribution.

The original point clouds and reference export are excluded from the package.
Before attaching research data to a public release or deposit, confirm the
redistribution terms and attribution for that specific material.

## Version and archive

Revision 3 uses version 0.3.0 while testing and metadata are completed. The
first public release is planned as 1.0.0. Confirm the paper or thesis citation
authors and authenticated ORCID identifiers before replacing the placeholders
in `CITATION.cff` and `.zenodo.json`. Add a Zenodo version DOI only after an
authorized deposit creates it.

1. Update the version in `pyproject.toml`, `CITATION.cff` and `.zenodo.json`. Confirm the
   citation authors and release notes with the project team.
2. Use the successful CI run for the release commit to prepare a version tag
   and a draft GitHub release. Attach the wheel and source archive. Verify
   the repository visibility with its owner before publishing publicly.
3. For an archival DOI, link the repository to Zenodo or deposit the tagged
   source archive manually if the repository cannot be linked. Verify
   authors, version, software license and repository link in the deposit.
   After Zenodo issues the version DOI, add it to the citation metadata.

Reproducing the historical 17-scene Gravina AUCs is a separate final
verification. The package checks and the documented performance workload use
the available fixtures and synthetic data.
