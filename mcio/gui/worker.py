"""Background process for the GUI: loads STEP files and decomposes solids.

Running MCIO in its own process keeps the GUI responsive, and an OCCT crash or
hang cannot take the GUI down. The GUI reads the lines starting with ``@@`` on
stdout for progress; everything else (the MCIO log) is shown in its log panel.

Commands::

    python -m mcio.gui.worker load <step file> [<step file> ...] [--params params.json]
    python -m mcio.gui.worker decompose <cache dir> <indices.json> <results.pkl>
        [--cores N] [--params params.json]
    python -m mcio.gui.worker export <cache dir> <indices.json> <output.stp>
    python -m mcio.gui.worker void <cache dir> <indices.json> <void.pkl>
        [--params params.json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def emit(kind: str, *values: object) -> None:
    """Write a progress line for the GUI."""
    print("@@" + kind + " " + " ".join(str(v) for v in values), flush=True)


def _params(path: str | None):
    from mcio.decomposeparams import DecompositionParameters

    if path and os.path.exists(path):
        return DecompositionParameters.read(path)
    return DecompositionParameters()


def command_load(step_paths: list[str], params_path: str | None) -> None:
    """Load STEP files into one Decomposer, mesh the solids and write the cache."""
    from mcio.decompose import Decomposer

    from .session import SolidInfo, bbox_to_array, cache_dir_for, write_cache
    from .tessellate import default_deflection, tessellate_solids

    params = _params(params_path)

    emit("STAGE", "reading STEP files" if len(step_paths) > 1 else "reading STEP file")
    t0 = time.time()
    decomposer = Decomposer(
        step_file_paths=list(step_paths), decompose_parameters=params
    )
    solids = decomposer.decomposition_solids
    emit("LOG", f"read {len(solids)} solids in {time.time() - t0:.1f} s")
    if not solids:
        raise RuntimeError("no solids found in the STEP files")

    infos = []
    for i, ds in enumerate(solids):
        structure = list(ds.structure_in_input_file or [])
        rgb = ds.rgb
        colour = None
        if rgb is not None and min(rgb.red, rgb.green, rgb.blue) >= 0:
            colour = (int(rgb.red), int(rgb.green), int(rgb.blue))
        infos.append(
            SolidInfo(
                index=i,
                name=ds.name or (structure[-1] if structure else f"solid {i + 1}"),
                structure=structure,
                rgb=colour,
                bbox=bbox_to_array(ds.bounding_box),
            )
        )

    emit("STAGE", "meshing")
    t0 = time.time()
    boxes = [s.bbox for s in infos]
    lo = [min(b[k] for b in boxes) for k in (0, 2, 4)]
    hi = [max(b[k] for b in boxes) for k in (1, 3, 5)]
    diagonal = math.dist(lo, hi)
    deflection = default_deflection(diagonal)
    mesh = tessellate_solids([ds.original_solid for ds in solids], deflection)
    emit("LOG", f"meshed {mesh.n_triangles} triangles in {time.time() - t0:.1f} s")

    emit("STAGE", "writing cache")
    cache = cache_dir_for(step_paths)
    cache.mkdir(exist_ok=True)
    params.write(str(cache / "params.json"))
    decomposer.pickle(str(cache / "decomposer.pkl"))
    write_cache(step_paths, infos, mesh, deflection)
    emit("DONE", str(cache))


def _result_of(index: int, ds) -> object:
    """Light record of a decomposed solid, without OCP shapes."""
    from .session import (
        STATUS_FAILED,
        STATUS_MISMATCH,
        STATUS_OK,
        STATUS_RETRIED,
        SolidResult,
        bbox_to_array,
    )

    attempts = list(getattr(ds, "attempts", []) or [])
    errors = [a.get("error") for a in attempts if a.get("error")]
    splits = [(ss.volume, bbox_to_array(ss.bounding_box)) for ss in ds.split_solids]
    cell = ds.mcio_cell
    mismatch = ds.volume_mismatch

    if not splits or cell is None:
        status = STATUS_FAILED
    elif mismatch is not None and mismatch > ds.decom_params.split_volume_warning_tol:
        status = STATUS_MISMATCH
    elif len(attempts) > 1:
        status = STATUS_RETRIED
    else:
        status = STATUS_OK
    error = errors[-1] if errors else None
    if status == STATUS_FAILED and not error:
        error = "decomposition failed or timed out, see the log"

    return SolidResult(
        index=index,
        status=status,
        error=error,
        attempts=attempts,
        volume_mismatch=mismatch,
        time=ds.profile_time_decomposition,
        cell=cell if status != STATUS_FAILED else None,
        splits=splits if status != STATUS_FAILED else [],
    )


def load_decomposer(cache: Path):
    """The cached decomposer, read with ``Decomposer.unpickle`` so its solids
    are OCP shapes again (``Decomposer.pickle`` stores them serialised)."""
    from mcio.decompose import Decomposer

    return Decomposer.unpickle(cache / "decomposer.pkl")


def order_by_complexity(cache: Path, solids: list) -> list:
    """Solids sorted with the most complex first, by the number of triangles in
    their mesh (more faces and curved faces mean more triangles)."""
    try:
        with np.load(cache / "mesh.npz") as mesh:
            triangles = np.bincount(mesh["solid_ids"])
    except (OSError, KeyError, ValueError):
        return solids

    def size(ds) -> int:
        i = ds._mcio_gui_index
        return int(triangles[i]) if i < len(triangles) else 0

    return sorted(solids, key=size, reverse=True)


@contextmanager
def progress_per_solid(total: int):
    """Report each solid MCIO finishes: ``Decomposer.run`` advances its rich
    progress bar once per solid, in this process."""
    from rich.progress import Progress

    original = Progress.advance
    done = 0

    def advance(self, task_id, advance: float = 1) -> None:
        nonlocal done
        original(self, task_id, advance)
        done += int(advance)
        emit("PROGRESS", min(done, total), total)

    Progress.advance = advance
    try:
        yield
    finally:
        Progress.advance = original


def command_decompose(
    cache_dir: str,
    indices_path: str,
    results_path: str,
    cores: int,
    params_path: str | None,
) -> None:
    """Decompose some solids of a cached model with the MCIO Decomposer."""
    cache = Path(cache_dir)
    indices = json.loads(Path(indices_path).read_text())
    params = _params(params_path or str(cache / "params.json"))

    emit("STAGE", "loading model")
    decomposer = load_decomposer(cache)
    decomposer.decom_params = params
    all_solids = decomposer.decomposition_solids

    selected = []
    for i in indices:
        ds = all_solids[i]
        ds._mcio_gui_index = i
        ds.decom_params = params
        selected.append(ds)

    # the most complex solids first, so a slow one starts while the others run
    # rather than holding up the end of the run
    selected = order_by_complexity(cache, selected)

    n = len(selected)
    cores = max(1, min(cores, n))
    emit("STAGE", f"decomposing on {cores} core{'s' if cores != 1 else ''}")
    emit("PROGRESS", 0, n)
    # one run of all the solids: MCIO's pool gives each core the next solid as
    # soon as it is free, so no core waits for another's solid until the end
    decomposer.decomposition_solids = selected
    with progress_per_solid(n):
        try:
            decomposer.run(cores=cores, analyse_model=False, generate_void=False)
        except Exception as e:  # noqa: BLE001 - failed solids are reported per solid below
            emit("LOG", f"some solids failed: {str(e).splitlines()[0]}")

    emit("STAGE", "saving results")
    results = []
    decomposed = {}
    for ds in decomposer.decomposition_solids:
        result = _result_of(ds._mcio_gui_index, ds)
        results.append(result)
        if result.splits:
            ds.serialise()
            decomposed[ds._mcio_gui_index] = ds
    # keep the decomposed solids, which the void is generated around
    if decomposed:
        decomposed_dir = cache / "decomposed"
        decomposed_dir.mkdir(exist_ok=True)
        with open(decomposed_dir / f"{Path(results_path).stem}.pkl", "wb") as f:
            pickle.dump(decomposed, f)
    emit("PROGRESS", n, n)

    tmp = results_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(results, f)
    os.replace(tmp, results_path)
    emit("DONE", results_path)


def load_decomposed(cache: Path, indices: list[int]) -> dict[int, object]:
    """The latest decomposed solid of each index, from the cache's
    ``decomposed`` folder (the runs are named so they sort by time)."""
    wanted = set(indices)
    out = {}
    for path in sorted((cache / "decomposed").glob("*.pkl")):
        with open(path, "rb") as f:
            decomposed = pickle.load(f)
        for index, ds in decomposed.items():
            if index in wanted:
                out[index] = ds
    return out


def void_result(octree, indices: list[int], seconds: float):
    """The void cells of a void octree, with their bounding boxes."""
    from .session import (
        _UNBOUNDED,
        VOID_GRAVEYARD,
        VOID_OUTER,
        VoidCell,
        VoidResult,
        bbox_to_array,
    )

    cells = octree.mcio_cells
    leaves = octree.voids
    out = []
    for leaf, cell in zip(leaves, cells, strict=False):
        out.append(
            VoidCell(
                cell.name or "",
                cell.comment or "",
                cell,
                bbox_to_array(leaf.bounding_box),
            )
        )
    # the graveyard (outside the sphere round the octree) and the void between
    # the octree and the sphere
    sphere = octree.surf_stochastic_volume_sphere
    r = sphere.radius
    sphere_bbox = np.array(
        [
            sphere.x0 - r,
            sphere.x0 + r,
            sphere.y0 - r,
            sphere.y0 + r,
            sphere.z0 - r,
            sphere.z0 + r,
        ]
    )
    unbounded = np.array([-_UNBOUNDED, _UNBOUNDED] * 3)
    for cell in cells[len(leaves) :]:
        kind = VOID_GRAVEYARD if getattr(cell, "graveyard", False) else VOID_OUTER
        out.append(
            VoidCell(
                cell.name or kind,
                cell.comment or "",
                cell,
                unbounded if kind == VOID_GRAVEYARD else sphere_bbox,
                kind,
            )
        )
    return VoidResult(indices=sorted(indices), cells=out, time=seconds)


def command_void(
    cache_dir: str, indices_path: str, output_path: str, params_path: str | None
) -> None:
    """Generate the void around the decomposed solids, with MCIO's void octree."""
    from mcio.decomposesolid import generate_mcio_void_octree
    from mcio.surface import _map_of_duplicate_surfaces

    cache = Path(cache_dir)
    indices = json.loads(Path(indices_path).read_text())
    params = _params(params_path or str(cache / "params.json"))

    emit("STAGE", "loading decomposed solids")
    decomposed = load_decomposed(cache, indices)
    missing = sorted(set(indices) - set(decomposed))
    if missing:
        emit(
            "LOG",
            f"{len(missing)} solids have no saved decomposition (decompose them "
            "again to include them in the void)",
        )
    if not decomposed:
        raise RuntimeError(
            "no saved decompositions to generate the void around - decompose the "
            "solids again (results from before the void was added were not saved)"
        )
    solids = [decomposed[i] for i in sorted(decomposed)]
    for ds in solids:
        ds.deserialise()
        ds.decom_params = params

    emit("STAGE", f"generating the void around {len(solids)} solids")
    octree, seconds = generate_mcio_void_octree(
        solids, _map_of_duplicate_surfaces(), params, universe=None
    )
    result = void_result(octree, sorted(decomposed), seconds)
    emit("LOG", f"generated {len(result.cells)} void cells in {seconds:.1f} s")

    tmp = output_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(result, f)
    os.replace(tmp, output_path)
    emit("DONE", output_path)


def command_export(cache_dir: str, indices_path: str, output_path: str) -> None:
    """Write some of the original solids to a STEP file."""
    from mcio.ocpfilereadwrite import STEPFileWriter

    cache = Path(cache_dir)
    indices = json.loads(Path(indices_path).read_text())
    emit("STAGE", "loading model")
    decomposer = load_decomposer(cache)
    params = _params(str(cache / "params.json"))
    writer = STEPFileWriter(params)
    for i in indices:
        ds = decomposer.decomposition_solids[i]
        writer.add_solids([ds.original_solid], ds.name or f"solid_{i + 1}")
    emit("STAGE", "writing STEP file")
    path = writer.write(output_path)
    emit("DONE", path)


def _exit_with_gui() -> None:
    """Stop this worker if the GUI which started it ends. On Windows the GUI
    also puts the worker in a job object which does this, pool included."""
    gui_pid = os.environ.get("MCIO_GUI_PID")
    if not gui_pid or sys.platform == "win32":
        return
    import threading

    def watch() -> None:
        while True:
            time.sleep(2.0)
            if os.getppid() != int(gui_pid):
                os._exit(3)

    threading.Thread(target=watch, daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    _exit_with_gui()
    parser = argparse.ArgumentParser(prog="mcio.gui.worker")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("load")
    p.add_argument("step", nargs="+")
    p.add_argument("--params")

    p = sub.add_parser("decompose")
    p.add_argument("cache")
    p.add_argument("indices")
    p.add_argument("results")
    p.add_argument("--cores", type=int, default=1)
    p.add_argument("--params")

    p = sub.add_parser("void")
    p.add_argument("cache")
    p.add_argument("indices")
    p.add_argument("output")
    p.add_argument("--params")

    p = sub.add_parser("export")
    p.add_argument("cache")
    p.add_argument("indices")
    p.add_argument("output")

    args = parser.parse_args(argv)
    try:
        if args.command == "load":
            command_load(args.step, args.params)
        elif args.command == "decompose":
            command_decompose(
                args.cache, args.indices, args.results, args.cores, args.params
            )
        elif args.command == "export":
            command_export(args.cache, args.indices, args.output)
        elif args.command == "void":
            command_void(args.cache, args.indices, args.output, args.params)
    except Exception as e:  # noqa: BLE001 - reported to the GUI
        traceback.print_exc()
        emit("ERROR", str(e).splitlines()[0] if str(e) else type(e).__name__)
        return 1
    return 0


if __name__ == "__main__":
    # the decomposer uses multiprocessing, which needs the main guard on Windows
    sys.exit(main())
