# AO-IR pipeline — OpenBIM (IFC) to calibrated finite-element models

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25093078.svg)](https://doi.org/10.5281/zenodo.25093078)

From an IFC model of a framed structure to a solver-ready, calibrated FE model:

```
IFC ─► extract ─► AO-IR (geometry · topology · attributes) ─► abstraction ─► control (+ manual edits)
    ─► boundary conditions ─► FEA model (fea_basic.json) ─► modal ─► PSO model updating
    ─► SAP2000 .s2k / MIDAS .mgt export ─► figures
```

The **AO-IR** (analysis-oriented intermediate representation) is a set of plain
JSON files. Every stage reads the previous stage's JSON and writes its own, so each
step can be inspected, viewed in 3D and corrected by hand. OpenSeesPy is the
reference solver; the SAP2000 and MIDAS Gen exports are built from the same
OpenSees model, so all three solve the same structure.

---

## Install

```bash
git clone https://github.com/ali87t/aoir-pipeline.git
cd aoir-pipeline
conda env create -f environment.yml      # creates the env "aoir"
conda activate aoir
python -m aoir --help
```

An existing environment works too if it has numpy, scipy, matplotlib,
ifcopenshell, openseespy, pyvista + pyvistaqt (+ a Qt binding), vedo and tkinter.
Tested with Python 3.12–3.13, ifcopenshell 0.8, OpenSeesPy 3.8.

## Start here

**Windows:** double-click **`run.bat`**. It activates the conda env (`AOIR_ENV` if
set, otherwise the first of `aoir` and `ifc` that exists) and opens the **Home** window:

- every case in `cases/` with its pipeline status per stage
  (● up to date · ● out of date, with what changed · ○ not run);
- the model summary, first frequencies, manual-edit count, PSO runs, exports;
- a **Next** line telling you what to do (e.g. "re-run from control — eil/manual_edits.json changed");
- buttons for everything: run all / run from a stage, the pipeline window,
  3D viewers, settings panels, model updating, SAP2000/MIDAS export, figures,
  new case from an IFC, regression tests. Output streams into the log pane.

From a terminal: `python -m aoir` opens the same window;
`python -m aoir status` prints the same information as text.

## Quick start from the terminal (demo, ~1 min)

```bash
python -m aoir --case demo run           # IFC -> modal (+ static check)
python -m aoir --case demo pso           # updating against synthetic targets
python -m aoir --case demo export        # SAP2000 + MIDAS files
python -m aoir --case demo figs          # figures -> cases/demo/data/figures
python -m aoir --case demo gui           # the Tk launcher with all viewers/panels
```

`cases/demo` is a synthetic 2-storey braced steel frame
(`tools/make_demo_frame.py`). Its PSO "measurements" are the model's own modes
after a known brace-stiffness change (`tools/demo_synthetic_targets.py`); PSO
recovers 0.50 / 0.70.

## A new structure

```bash
python -m aoir new myframe --ifc path/to/model.ifc    # -> cases/myframe/
python -m aoir --case myframe run
```

Then iterate. Expect some manual work: real IFC exports are never clean.

| Step | Tool | Writes |
|---|---|---|
| Which IFC members are structural, roles, levels | `panel model` ⚙ / `view abstraction` | `config/model_config.json` |
| Fix topology: remove/add/weld/move, supports | `view control` | `eil/manual_edits.json` |
| Control steps and tolerances | `panel control` ⚙ | `config/control_config.json` |
| Supports, connections, floor masses, springs | `panel bc` ⚙ / `view bc` | `config/loads.json`, EIL |
| Member orientation (local axes) | `view orientation` | EIL |
| Section names the library does not know | edit | `config/aliases.json`, `config/sections_extra.json` |
| Updating parameters, support groups, OMA targets | `gui-updating` | `updating/pso_config.json` |
| OMA mode shapes from an FDD result | `tools/make_oma_shapes.py` | `updating/oma_shapes.json` |

Re-run from the stage you changed, e.g. `run --from control`. Manual edits always
win: they are matched by coordinates / IFC `GlobalId` (never by node or element
id, which change every run), so they survive re-runs.

## Case folder

```
cases/<name>/
  case.json            name, IFC file, abstraction scale, figure settings
  model.ifc
  config/              authored inputs (GUI panels write here)
  eil/                 manual_edits.json (+ .log) — the Engineer Interaction Layer
  updating/            pso_config.json, oma_shapes.json, sensors
  data/                everything generated — safe to delete and rebuild
    ao_ir/  ao_ir_abstracted/  ao_ir_refined/  boundary_conditions/
    fea/  updating/<run>/  figures/  logs/
```

Paths inside case configs are relative to the case folder. `--case` takes a
name under `cases/` or any folder path.

## Commands

| Command | Does |
|---|---|
| `python -m aoir` | Home window (`--case C home` opens it on that case) |
| `python -m aoir status` | per-case status and next steps (text) |
| `python -m aoir list` | cases |
| `python -m aoir new <name> --ifc F` | new case from an IFC |
| `... --case C run [--from S] [--to S] [--only S,S]` | stages: `extract gta abstract control bc fea modal static` |
| `... --case C pso [--config F]` | PSO updating → `data/updating/<run>/` |
| `... --case C sensitivity` | per-parameter modal sensitivity |
| `... --case C export [model.json ...]` | `.s2k` + `.mgt` (+ OpenSees reference modes) for fea_basic and every fea_updated |
| `... --case C figs [what ...]` | paper-style figures (see `aoir/viz/paper_figs.py`; `eil` = control/EIL changes before→after, `workflow` = pipeline schematic with the EIL) |
| `... --case C gui` / `gui-updating` | Tk launchers |
| `... --case C view <abstraction\|control\|bc\|fea\|orientation\|modal>` | 3D viewers |
| `... --case C panel <model\|control\|bc>` | config panels |
| `... --case C compare releases\|constraints\|free_ends` | modal sensitivity to an idealisation choice (Δf, MAC, modes paired one-to-one) |
| `... --case C families [RUN ...]` | PSO solution families + explicit selection rule |
| `... --case C identifiability [--run R]` | sensitivity SVD, condition number, correlations, drop-one-sensor, mass participation |
| `... --case C validate --oma-dir D --calib REC,...` | calibration / validation split on independent OMA records |
| `... --case C eil-stats` | Engineer Interaction Layer records per operation/tool + authoring effort |
| `... --case C export [model.json] --gravity` | also the physical gravity case: `_grav_sap.s2k`, `_grav_midas.mgt`, `_ops_static.json` |
| `... --case C compare-solvers [--model M] --sap FILE... --midas FILE...` | OpenSees vs SAP2000 / MIDAS: modal (Δf, MAC, MPR) and gravity (ΣRz, max UZ, displacement field) |
| `python -m aoir.export.compare_sap ref_ops_modes.json sap_tables.xlsx` | SAP2000 vs OpenSees: Δf, MAC, MPR |

Each stage runs as its own Python process (no stale state between stages, no
`__pycache__` written); logs go to `data/logs/`.

## Idealisation switches (loads.json)

Every switch defaults to the behaviour the published results were computed with.

| Key | Values | Meaning |
|---|---|---|
| `end_release` | `{"model": "reduced_I" \| "release" \| "spring", "i_factor", "fixity", "k_rot"}` | released member ends: reduced flexural inertia on the whole member (default, factor 0.05) · exact moment release per end/axis · rotational spring, k = 3γEI/((1−γ)L) with fixity γ. Per section via the `beam_connection` / `brace_connection` rule keys `model`, `fixity`, `k_rot`. |
| `auto_constraints` | `{"massless_floor_nodes": "pin" \| "pin_uz" \| "pin_rot" \| "free"}` | which of UZ, RX, RY are fixed at diaphragm nodes without nodal mass; every automatic constraint is listed in `data/fea/constraint_audit.json` |
| `free_end_candidates` | `"legacy"` \| `"ignore"` | beam ends the BC stage flags as free-end candidates: legacy release template (default) or information only |

`compare releases|constraints|free_ends` quantifies each choice on the case model.

## Updating diagnostics

- **Pairing** (`objective.pairing`): `mac` (greedy, one-to-one), `mac_hungarian`
  (optimal one-to-one), `mac_baseline` (track baseline shapes), `freq`, `index`;
  optional `tie_break_gap`, `ambiguity_gap`. `pso_log.json` records the pairing
  per iteration and, per target, the runner-up mode, MAC gap and how often the
  pairing was ambiguous.
- **Stopping**: `pso_log.json` "stopping" states which rule stopped the run
  (max iterations, target J, stall), iterations and evaluations used and the
  last improvement. `pso.stall_rel_tol` gives a relative stall test.
- **Families / selection** (`families`): runs grouped by pairing signature;
  `min_J_plausible` rejects runs with an unpaired FE mode inside the measured band
  that duplicates a measured shape (MAC ≥ 0.8, farther than 10 % from it).
- **Identifiability** (`identifiability`): weighted sensitivity matrix of the
  objective's observables w.r.t. log10 θ at the solution.
- **Validation** (`validate`): the updated model scored on independent OMA
  records (`tools/oma_batch.py` turns monitoring records into
  `oma_shapes_<record>.json` with the same FDD settings).

## Logs for effort and scaling

- `data/logs/run_log.json` — wall time and model size (IFC elements, AO-IR
  members, FE nodes/elements/DOFs, ...) per stage of every `run`.
- `eil-stats` — EIL records per operation and authoring tool, viewer saves
  (single / bulk), sessions and active editing time from `eil/manual_edits.log`.
- `tools/scaling.py --out DIR` — wall time vs size on synthetic frames.

## Package layout

```
aoir/
  extraction/   IFC -> raw_extracted.json
  model/        geometry, topology (+ repair helpers), attributes          ("GTA")
  abstraction/  roles, simplification, scale (global/detailed)
  control/      duplicates, verticality, merges, splits, joint repair, manual edits
  bc/           supports, connections, loads/masses
  fea/          fea_basic (canonical model), ops_builder (single OpenSees builder), modal, static,
                compare (idealisation sensitivity)
  updating/     PSO runner, parameter space, patcher, objective (freq + MAC), sensitivity,
                families, identifiability, validate
  export/       sap2000, midas, compare_sap
  viz/          paper_figs, calib_results
  gui/          launchers, panels, viewers
  runlog.py     stage timing + model size log
  eil_stats.py  EIL effort summary
  paths.py      every file location, from the case folder
  cli.py        python -m aoir
library/        steel section tables (HEA, HEB, IPE, UPN, angles, hollow), materials
tools/          make_demo_frame, demo_synthetic_targets, make_oma_shapes, oma_batch, scaling
tests/          regression gate (see below)
paper/          configuration + caches for the cross-case calibration figure
```

## Regression gate

```bash
python tests/regression.py          # new-case smoke test + every case with a baseline (~5 min)
python tests/regression.py --pso    # + re-run the locked PSO results (slow)
pytest tests                        # same, as pytest (+ analytical idealisation and pairing tests)
```

For `esedra` and `stella` the expected files were recorded from the original
research code and are reproduced bit for bit: every intermediate AO-IR file,
modal frequencies, FE model counts, the SAP2000/MIDAS exports, and the locked
PSO optimum (J, θ, frequencies) re-run from the frozen model it was computed on.
Cases whose folder is absent are skipped.

## Known limits

- Frame structures (beams, columns, braces). Slabs/walls enter as mass and
  rigid/flexible diaphragms, not as shell elements.
- No W-shape (AISC) table in `library/`; add one as `steel_w.json` or use
  `sections_extra.json` / `aliases.json`.
- Braces are recognised from IFC `PredefinedType=BRACE`, profile names (L, CHS,
  RO, ...) and abstraction rules; check the roles in `view abstraction` on a new
  model.
- `connections.json` is regenerated by the BC stage; persistent connection
  choices belong in `loads.json` (`brace_connection`, `beam_connection`) or the EIL.

## Known limitations (v1.0)

- The BC stage lists beam ends that touch no column or beam as *free-end
  candidates*, also when the end sits on a support. With the default
  `free_end_candidates: "legacy"` such ends get the legacy release template,
  which depends on the member's drawing direction. Set
  `"free_end_candidates": "ignore"` (used for the revised Exedra model) when
  the supports already model the bearing. The default is kept so that the
  published results reproduce.
- Sections parsed from a size string (e.g. `20X500`) are named `RC<b>x<h>`
  whatever their material; material and stiffness are correct. Section-based
  rules in `loads.json` and `pso_config.json` refer to these names, so the
  name is kept in v1.0.
- Real case studies (IFC models, monitoring data, calibrated models) are not in
  this repository; the regression test runs the cases that are present and
  skips the others. `cases/demo` runs everywhere.

## Licence and citation

Code: MIT licence (see `LICENSE`). The case data (IFC models, monitoring
records, calibrated models) are not part of this repository; see the data
availability statement of the article. If you use the code, please cite the
article in `CITATION.cff`. The code is archived on Zenodo:
https://doi.org/10.5281/zenodo.25093078 (all versions; v1.0-cacaie-rev1 =
https://doi.org/10.5281/zenodo.25093079).
