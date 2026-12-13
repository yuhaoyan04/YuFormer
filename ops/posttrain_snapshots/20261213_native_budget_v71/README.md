# Bound builder–collector–worker read budgets

This public snapshot requires an exact root scope that binds builder authority, candidate result, flat worker ticket and stage observation. Builder B, collector reservation C and worker cap W must fit the parent P; actual collector reads include bounded child stdout/stderr. A generated ticket is a candidate and never grants execution.

Code and fixtures are synthetic-safe public sources. The already-executed B-location scope33/9 is retained in SOURCE_PINS.json; this public location still needs its own execution receipt. Tests use new CPU DCP fixtures, never actual PT state/data/RNG or a GPU. Full tensor finiteness, RNG engine restore, actual stage-origin provenance and capability remain open. Run with the project CPU Torch interpreter and a TMPDIR supporting directory rename; keep CUDA hidden and the existing17/32GiB memory floors.
