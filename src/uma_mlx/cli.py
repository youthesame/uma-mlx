"""Command line interface: uma-mlx setup | info | relax. Results go to stdout (one line or one
JSON object per structure), progress and errors to stderr.
"""

import argparse
import json
import sys
import tempfile
import time
import warnings
from importlib.metadata import version
from pathlib import Path

MODEL = "uma-s-1p2p1"
TASKS = {
    "omol": "molecules, with charge and spin (default for non-periodic input)",
    "omc": "molecular crystals",
    "omat": "inorganic materials (bulk, surfaces)",
    "odac": "metal-organic frameworks with adsorbed gases",
    "oc20": "catalysis: adsorbates on metal surfaces",
    "oc22": "catalysis: adsorbates on oxide surfaces",
    "oc25": "catalysis: solid-liquid interfaces",
}

MAIN_HELP = """\
Relax molecules and crystals with Meta's UMA potential on Apple Silicon (MLX).

first time:
  uma-mlx setup                         convert the model once (needs the repo's dev environment)

examples:
  uma-mlx relax mol.xyz                 relax a molecule -> mol_relaxed.xyz
  uma-mlx relax *.xyz -o relaxed/       many files, one model load
  uma-mlx relax crystal.cif --task omc  relax a molecular crystal, cell included
  uma-mlx relax ion.xyz --charge 1 --spin 2
  uma-mlx info                          show the model and the tasks

run 'uma-mlx <command> --help' for the options of a command."""

RELAX_HELP = """\
Molecules (no periodic directions) are relaxed with Sella in internal coordinates; crystals
with LBFGS, cell included unless --fix-cell. Any format ASE reads works (xyz, extxyz, cif,
POSCAR, ...). Each result is written next to its input as STEM_relaxed.EXT (or into --out-dir).
Formats ASE cannot write, such as OUTCAR, are written as STEM_relaxed.extxyz instead.

examples:
  uma-mlx relax aspirin.xyz
  uma-mlx relax conformers/*.xyz -o relaxed/ --json > results.jsonl
  uma-mlx relax benzene.cif --task omc --symmetry
  uma-mlx relax radical.xyz --spin 2 -v

exit status: 0 all converged, 1 error, 2 invalid usage, 3 some structure did not converge."""


class UsageError(Exception):
    pass


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="uma-mlx",
        description=MAIN_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--version", action="version", version=f"uma-mlx {version('uma-mlx')}"
    )
    sub = p.add_subparsers(dest="cmd", metavar="<command>")

    s = sub.add_parser(
        "setup",
        help="convert the model once (first-time setup)",
        description="Convert a fairchem UMA checkpoint into ~/.cache/uma-mlx (about 1.2 GB). "
        "Needs fairchem, which the repo's dev environment provides (uv sync).",
    )
    s.add_argument(
        "model",
        nargs="?",
        default=MODEL,
        help=f"model name or .pt path (default {MODEL})",
    )
    s.add_argument(
        "-f", "--force", action="store_true", help="convert again even if already done"
    )

    i = sub.add_parser(
        "info",
        help="show the model and the tasks",
        description="Show the model and the tasks.",
    )
    i.add_argument(
        "--model",
        default=MODEL,
        help=f"model name or .safetensors path (default {MODEL})",
    )

    o = sub.add_parser(
        "relax",
        help="relax structures",
        description=RELAX_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    o.add_argument("files", nargs="+", metavar="FILE", help="structure files")
    o.add_argument(
        "--task",
        choices=list(TASKS),
        help="default omol; required for periodic input (see 'uma-mlx info')",
    )
    o.add_argument(
        "--charge", type=int, help="total charge (default: from the file, else 0)"
    )
    o.add_argument(
        "--spin",
        type=int,
        help="spin multiplicity, 1 = singlet (default: from the file, else 1)",
    )
    o.add_argument(
        "--fmax",
        type=float,
        default=0.01,
        help="force convergence in eV/A (default 0.01)",
    )
    o.add_argument(
        "--steps", type=int, default=1000, help="maximum optimizer steps (default 1000)"
    )
    o.add_argument(
        "--fix-cell", action="store_true", help="crystals: relax the atoms only"
    )
    o.add_argument(
        "--symmetry",
        action="store_true",
        help="crystals: keep the space group (needs spglib)",
    )
    o.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        help="write results here instead of next to the inputs",
    )
    o.add_argument(
        "--json", action="store_true", help="one JSON object per structure on stdout"
    )
    o.add_argument("-q", "--quiet", action="store_true", help="no progress messages")
    o.add_argument(
        "-v", "--verbose", action="store_true", help="print every optimizer step"
    )
    o.add_argument(
        "--model",
        default=MODEL,
        help=f"model name or .safetensors path (default {MODEL})",
    )

    a = p.parse_args(argv)
    if a.cmd is None:
        p.print_help(sys.stderr)
        return 2
    try:
        return {"setup": setup, "info": info, "relax": relax_cmd}[a.cmd](a)
    except UsageError as e:
        print(f"uma-mlx {a.cmd}: {e}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ImportError, ValueError) as e:
        print(f"uma-mlx {a.cmd}: error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


def _not_set_up(model):
    return FileNotFoundError(
        f"model {model!r} is not set up yet. Run once:\n  uma-mlx setup {model}"
    )


def setup(a):
    from .convert import weights_path

    path = weights_path(Path(a.model).stem)
    if path.exists() and not a.force:
        print(f"already set up: {path} (use --force to convert again)", file=sys.stderr)
        return 0
    try:
        import fairchem.core  # noqa: F401
    except ImportError:
        raise ImportError(
            "setup needs fairchem: run it from the uma-mlx repository after 'uv sync' "
            "(fairchem is in the dev group)"
        ) from None
    from .convert import convert

    print(f"converting {a.model} (takes about 10 s) ...", file=sys.stderr)
    out = convert(a.model)
    print(out)
    print(
        f"done ({out.stat().st_size / 1e9:.1f} GB). Next: uma-mlx relax molecule.xyz",
        file=sys.stderr,
    )
    return 0


def info(a):
    from .convert import read_meta, weights_path

    path = weights_path(a.model)
    if not path.exists():
        raise _not_set_up(a.model)
    m = read_meta(a.model)
    print(f"model    {a.model} ({m['model_id']}, cutoff {m['cutoff']} A)")
    print(f"weights  {path} ({path.stat().st_size / 1e9:.1f} GB)")
    print(f"source   {m['source']}")
    print("tasks (--task):")
    for t in sorted(m["tasks"], key=list(TASKS).index):
        print(f"  {t:5s}  {TASKS.get(t, '')}")
    return 0


def _output(f, atoms, out_dir):
    """(path, format) for the result: STEM_relaxed.EXT next to the input or in out_dir, keeping
    a compression suffix (water.xyz.gz -> water_relaxed.xyz.gz). A trial write of the input
    decides whether that format works; if not (OUTCAR, vasprun.xml, or writers that need extra
    arguments like Quantum ESPRESSO input), the result goes to STEM_relaxed.extxyz."""
    from ase.io import write
    from ase.io.formats import filetype

    comp = f.suffix if f.suffix in (".gz", ".bz2", ".xz") else ""
    base = Path(f.name[: len(f.name) - len(comp)])
    out = (out_dir or f.parent) / f"{base.stem}_relaxed{base.suffix}{comp}"
    try:
        fmt = filetype(str(out), read=False)
        with tempfile.TemporaryDirectory() as d:
            write(Path(d) / out.name, atoms, format=fmt)
    except Exception:  # noqa: BLE001 (any writer failure means: use extxyz)
        return out.with_name(f"{base.stem}_relaxed.extxyz"), "extxyz"
    return out, fmt


def relax_cmd(a):
    from ase import Atoms
    from ase.io import read, write

    from .convert import weights_path

    if not weights_path(a.model).exists():
        raise _not_set_up(a.model)
    jobs = []  # read and check every input before any work
    for f in map(Path, a.files):
        if not f.is_file():
            raise FileNotFoundError(f"{f}: no such file")
        try:
            with warnings.catch_warnings():  # ASE's CIF setting notes are noise here
                warnings.simplefilter("ignore", UserWarning)
                atoms = read(f)
        except Exception as e:  # noqa: BLE001 (ASE raises many types for unreadable files)
            raise ValueError(f"{f}: cannot read as a structure ({e})") from None
        assert isinstance(atoms, Atoms)
        if atoms.pbc.any() and not a.task:
            raise UsageError(
                f"{f} is periodic: choose the task with --task, e.g. --task omc for a molecular "
                "crystal or --task omat for an inorganic one (list: uma-mlx info)"
            )
        for k in ("charge", "spin"):
            if getattr(a, k) is not None:
                atoms.info[k] = getattr(a, k)
        jobs.append((f, atoms, a.task or "omol", *_output(f, atoms, a.out_dir)))
    outs = [j[3] for j in jobs]
    if dup := next((o for o in outs if outs.count(o) > 1), None):
        raise UsageError(
            f"two inputs would both be written to {dup}; give them different names"
        )
    if a.out_dir:
        a.out_dir.mkdir(parents=True, exist_ok=True)

    from . import UMACalculator, relax

    calcs = {}  # one calculator per task, reused across files (stays compiled)
    failed = 0
    for n, (f, atoms, task, out, fmt) in enumerate(jobs, 1):
        kind = (
            "crystal, LBFGS"
            if atoms.pbc.all()
            else "slab, LBFGS"
            if atoms.pbc.any()
            else "molecule, Sella"
        )
        if not a.quiet:
            print(
                f"[{n}/{len(jobs)}] {f}: {len(atoms)} atoms, task {task}, {kind}",
                file=sys.stderr,
            )
        if task not in calcs:
            calcs[task] = UMACalculator(a.model, task)
        atoms.calc = calcs[task]
        t = time.perf_counter()
        o = relax(
            atoms,
            a.fmax,
            a.steps,
            cell=not a.fix_cell,
            symmetry=a.symmetry,
            logfile=sys.stderr if a.verbose else None,
        )
        conv = bool(o.converged())
        failed += not conv
        write(out, atoms, format=fmt)
        r = {
            "input": str(f),
            "output": str(out),
            "task": task,
            "natoms": len(atoms),
            "converged": conv,
            "steps": o.nsteps,
            "energy_eV": atoms.get_potential_energy(),
            "seconds": round(time.perf_counter() - t, 3),
        }
        if a.json:
            print(json.dumps(r), flush=True)
        else:
            print(
                f"{out}  E = {r['energy_eV']:.6f} eV  {r['steps']} steps  {r['seconds']:.2f} s"
                f"{'' if conv else '  NOT CONVERGED'}",
                flush=True,
            )
    if failed:
        print(
            f"{failed} of {len(jobs)} did not converge within {a.steps} steps",
            file=sys.stderr,
        )
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
