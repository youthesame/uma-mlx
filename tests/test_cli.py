"""uma-mlx command line: usage errors, messages for first-time users, and a real run."""

import json

import pytest
from ase.build import bulk, molecule
from ase.io import write

from uma_mlx.cli import main


def test_no_command_shows_help(capsys):
    assert main([]) == 2
    assert "uma-mlx setup" in capsys.readouterr().err


def test_missing_file(capsys):
    assert main(["relax", "missing.xyz"]) == 1
    assert "missing.xyz: no such file" in capsys.readouterr().err


def test_model_not_set_up(tmp_path, capsys):
    f = tmp_path / "w.xyz"
    write(f, molecule("H2O"))
    assert main(["relax", str(f), "--model", "not-converted"]) == 1
    assert "uma-mlx setup not-converted" in capsys.readouterr().err


def test_periodic_needs_task(tmp_path, capsys):
    f = tmp_path / "cu.cif"
    write(f, bulk("Cu"))
    assert main(["relax", str(f)]) == 2
    assert "--task" in capsys.readouterr().err


@pytest.mark.official
def test_relax_json(tmp_path, capsys):
    f = tmp_path / "w.xyz"
    a = molecule("H2O")
    a.rattle(0.05, seed=0)
    write(f, a)
    assert main(["relax", str(f), "-o", str(tmp_path / "out"), "--json", "-q"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["converged"] and r["task"] == "omol"
    assert (tmp_path / "out" / "w_relaxed.xyz").exists()


def test_same_output_name_is_rejected(tmp_path, capsys):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        write(tmp_path / d / "w.xyz", molecule("H2O"))
    argv = [
        "relax",
        str(tmp_path / "a/w.xyz"),
        str(tmp_path / "b/w.xyz"),
        "-o",
        str(tmp_path),
    ]
    assert main(argv) == 2
    assert "both be written" in capsys.readouterr().err


def test_outputs_are_writable(tmp_path):
    """Read-only formats (OUTCAR) and writers needing extra arguments (QE input) fall back to
    extxyz, and the result can be written and read back."""
    from ase.io import read

    from uma_mlx.cli import _output

    a = bulk("Si")
    names = {
        "w.xyz": "w_relaxed.xyz",
        "w.xyz.gz": "w_relaxed.xyz.gz",
        "si.cif": "si_relaxed.cif",
        "OUTCAR": "OUTCAR_relaxed.extxyz",
        "si.pwi": "si_relaxed.extxyz",
    }
    for name, expected in names.items():
        out, fmt = _output(tmp_path / name, a, None)
        assert out.name == expected
        write(out, a, format=fmt)
        assert len(read(out, format=fmt)) == len(a)
