"""Command line parser: methods exposed which can be
called from the command line.

Run as ``python -m mcio <command> ...``; sub-commands are ``decompose``,
``lost_particles``, ``analysis``, ``mcio_gui`` and ``stochastic_mcnp``. Heavy imports (OCP,
rich, mcio submodules) are deferred until after argument parsing, inside the
``__main__`` block, and the command functions rely on those module globals.
"""

from __future__ import annotations

import argparse
import os
import sys
import time


def run_decompose(args: argparse.Namespace) -> None:
    """Run the CAD to CSG decomposer and write the output models.

    Writes MCNP (and, if available, OpenMC) models, the decomposition
    parameters, debugging STEP files for slow or heavily split solids, the void
    octree (if requested) and an ADVANTG compatible MCNP model.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments of the ``decompose`` sub-command.
    """

    # set debugging level
    if args.debug:
        logger.setLevel(LOGGER_LEVELS.DEBUG)

    # set up default decompose parameters
    decom_params = DecompositionParameters()

    # write decom params file
    if args.write_decompose_parameters:
        decom_params.write(args.write_decompose_parameters)
        exit()

    # read decompose params from json file
    if args.read_decompose_parameters:
        decom_params = DecompositionParameters.read(args.read_decompose_parameters)

    # write the formatting parameters file
    if args.write_formatting:
        formatting.write(args.write_formatting)
        sys.exit(0)

    # read the formatting parameters into the shared instance, which cell.py and
    # the other writers already hold
    if args.read_formatting:
        new_formatting = Formatting.read(args.read_formatting)
        for field in dataclasses.fields(Formatting):
            setattr(formatting, field.name, getattr(new_formatting, field.name))

    # where the output goes: each path not given follows --output_dir
    output_dir = args.output_dir or "output"
    output_mcnp = args.output_mcnp or os.path.join(output_dir, "model_mcnp.i")
    output_openmc = args.output_openmc or os.path.join(output_dir, "model_openmc")
    # the parameters and voids go next to the mcnp model
    output_folder = os.path.dirname(output_mcnp) or "."

    # record time taken
    time_start = time.time()

    decomposer = mcio.decompose.Decomposer(
        step_file_paths=args.input,
        materials_file_path=args.materials if args.materials else None,
        decompose_parameters=decom_params,
        surface_number_min=args.surface_number_minimum,
        cell_number_min=args.cell_number_minimum,
    )

    # set single core mode if a small number of bodies detected
    decomposer.run(
        cores=args.cores if args.cores else (8 if len(decomposer.decomposition_solids) > 50 else 1),
        debug=args.debug)

    # apply tallies from json if provided
    if args.tallies:
        decomposer.tallies_from_json(args.tallies)

    # write output files for mcnp
    decomposer.model._mcnp._prdmp_intervals = 100
    decomposer.model._mcnp._void = True

    if args.xsdir:
        decomposer.model._mcnp.xsdir = args.xsdir

    # write the mcnp model
    decomposer.model.write_mcnp(output_mcnp)

    # save decompose params
    decomposer.decom_params.write(
        os.path.join(output_folder, "decompose_parameters.json")
    )

    # write output files for openmc if available
    try:
        import openmc
    except ModuleNotFoundError:
        pass

    # check if openmc loaded, if so, write openmc output file
    if importlib.util.find_spec("openmc") is not None:
        decomposer.model.write_openmc(output_openmc)

    # debugging
    if logger.level <= 10:
        for i, decomposition_solid in enumerate(decomposer.decomposition_solids, start=1):
            n_split_solids = len(decomposition_solid.split_solids)
            if n_split_solids > decomposer.decom_params.debug_large_number_of_split_solids:
                step_file_writer = STEPFileWriter(decomposer.decom_params)
                step_file_writer.add_solids(
                    [decomposition_solid.original_solid], "original_solid"
                )
                step_file_writer.add_solids(
                    [
                        split_solid.split_solid
                        for split_solid in decomposition_solid.split_solids
                    ],
                    "split_solids",
                )
                output_path = step_file_writer.write(
                    os.path.join(
                        decomposer.decom_params.debug_large_number_of_split_solids_directory,
                        f"solid_{i}_split_solids_{n_split_solids}.stp",
                    )
                )
                logger.info(
                    f"solid_{i} produced {n_split_solids} split solids - see {output_path}"
                )

            if (
                decomposition_solid.profile_time_decomposition
                > decomposer.decom_params.debug_long_conversion_time
            ):
                step_file_writer = STEPFileWriter(decomposer.decom_params)
                step_file_writer.add_solids(
                    [decomposition_solid.original_solid], "original_solid"
                )
                step_file_writer.add_solids(
                    [
                        split_solid.split_solid
                        for split_solid in decomposition_solid.split_solids
                    ],
                    "split_solids",
                )
                output_path = step_file_writer.write(
                    os.path.join(
                        decomposer.decom_params.debug_long_conversion_time_directory,
                        f"solid_{i}_time_{decomposition_solid.profile_time_decomposition:.2e}.stp",
                    )
                )
                logger.info(
                    f"solid_{i} produced {n_split_solids} split solids - see {output_path}"
                )

            output_path = decomposition_solid.save(
                os.path.join(
                    decomposer.decom_params.debug_save_solid, f"decomposed_solid_{i}.stp"
                )
            )

    # save void octree
    if args.save_voids:
        all_voids = decomposer._void_octree.voids
        start_index = len(decomposer.decomposition_solids) + 1

        desc_stage = "[Saving void octree]"
        desc = f"[cyan]{desc_stage: <30}[/cyan]"
        progress = Progress(
            TextColumn(desc),
            BarColumn(),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
        )

        with progress:
            task_id = progress.add_task("saving_voids", total=len(all_voids))

            for i, void_octree in enumerate(all_voids, start=start_index):
                void_octree.save(
                    os.path.join(output_folder, "voids", f"void_octree_{i}.stp")
                )
                progress.advance(task_id)

    # write alternative mcnp output for advantg removing mising isotopes
    if args.output_mcnp_advantg:
        ADVANTG_MISSING_ISOTOPES = [
            "C13",
            "O18",
            "Pt190",
            "Pt192",
            "Pt194",
            "Pt195",
            "Pt196",
            "Pt196",
            "Pt198",
            "Tl203",
            "Tl205",
        ]

        for cell in decomposer.model.cells:
            if cell.material:
                cell.material.strip_isotopes(ADVANTG_MISSING_ISOTOPES)

        # keep the xsdir of the main model unless one is given for advantg
        if args.xsdir_advantg:
            decomposer.model._mcnp.xsdir = args.xsdir_advantg
        decomposer.model.write_mcnp(args.output_mcnp_advantg)

    print(f'total time taken: {time.time() - time_start:.1f} seconds')

def lost_particle(args: argparse.Namespace) -> None:
    """Convert lost particles from an MCNP output file to CAD.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments of the ``lost_particles`` sub-command.
    """

    lost_particles_from_mcnp_run(
        input_file_path=args.input,
        output_file_path=args.output,
        max_particles=args.max_particles,
        vector_length=args.vector_length,
        radius=args.radius,
    )


def run_analysis(args: argparse.Namespace) -> None:
    """Print a summary and per-body analysis of the input CAD.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments of the ``analysis`` sub-command.
    """
    decomposer = Decomposer(args.input)
    print(decomposer.analysis)


def run_gui(args: argparse.Namespace) -> None:
    """Open the STEP files in the MCIO GUI, as one model, with the materials of
    a json if one is given.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments of the ``mcio_gui`` sub-command.
    """
    missing = [path for path in args.input if not os.path.exists(path)]
    if missing:
        raise SystemExit("STEP file not found: " + ", ".join(missing))
    if args.materials and not os.path.exists(args.materials):
        raise SystemExit(f"materials json not found: {args.materials}")
    try:
        from .gui.app import main as gui_main
    except ModuleNotFoundError as e:
        raise SystemExit(
            f"the MCIO GUI needs {e.name}, install the GUI packages with "
            + "pip install mcio[gui]"
        ) from e
    raise SystemExit(gui_main(args.input, args.materials))


def stochastic_mcnp(args: argparse.Namespace) -> None:
    """Plot MCNP stochastic volume check results (not yet implemented).

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments of the ``stochastic_mcnp`` sub-command.
    """


def stochastic_openmc(args: argparse.Namespace) -> None:
    """Plot OpenMC stochastic volume check results (not yet implemented).

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line arguments.
    """


def main() -> argparse.Namespace | None:
    """Build the command line parser and parse the arguments.

    Help is printed when no command, or the ``help`` command, is given.

    Returns
    -------
    argparse.Namespace or None
        Parsed arguments, or None if help was printed.
    """
    parser = argparse.ArgumentParser(description="MCIO command-line interface")

    subparsers = parser.add_subparsers(title="commands", dest="command")

    # help - allow sub parser printing of parameters
    help_parser = subparsers.add_parser("help", help="Show help for a command")
    help_parser.add_argument("topic", nargs="?")

    # sub_parser - decompose
    decomp_help_msg = (
        "run cad to csg decomposer, e.g. "
        + "python -m mcio decompose -i model.stp model_2.stp -c 12"
    )
    decomp = subparsers.add_parser("decompose", help=decomp_help_msg)
    decomp.add_argument("--input", "-i", nargs="+", help="list of step files")

    decomp.add_argument(
        "--output_dir",
        "-od",
        default=None,
        help="folder for the output (default: output); the mcnp and openmc "
        "models, decompose_parameters.json and the voids go here unless "
        "their own paths are given",
    )
    
    decomp.add_argument(
        "--output_mcnp",
        "-om",
        default=None,
        help="output folder path for mcnp model (default: <output_dir>/model_mcnp.i)",
    )

    decomp.add_argument(
        "--output_openmc",
        "-oo",
        default=None,
        help="output folder path for openmc model (default: <output_dir>/model_openmc)",
    )

    decomp.add_argument(
        "--output_mcnp_advantg",
        "-oa",
        default=None,
        help="output path for a model without missing advantg isotopes",
    )
    decomp.add_argument(
        "--cores",
        "-c",
        default=None,
        type=int,
        help="number of cores to apply multiprocess (default = 8 or 1 if fewer than 50 bodies)",
    )
    decomp.add_argument(
        "--materials",
        "-m",
        default=None,
        type=str,
        help="assign materials from json file, either rgb or _Mn_ labels",
    )
    decomp.add_argument(
        "--write_decompose_parameters",
        "-wdp",
        nargs="?",
        type=str,
        default=None,
        const="decompose_parameters.json",
    )
    decomp.add_argument(
        "--read_decompose_parameters",
        "-rdp",
        nargs="?",
        type=str,
        default=None,
        const="decompose_parameters.json",
    )
    
    decomp.add_argument(
        "--write_formatting",
        "-wf",
        nargs="?",
        type=str,
        default=None,
        const="mcnp_formatting.json",
        help="write the default formatting parameters to a json file and exit",
    )
    decomp.add_argument(
        "--read_formatting",
        "-rf",
        nargs="?",
        type=str,
        default=None,
        const="mcnp_formatting.json",
        help="read the formatting parameters from a json file",
    )
    
    decomp.add_argument(
        "--tallies", "-t", type=str, default=None, help="json tally file"
    )
    decomp.add_argument(
        "--xsdir",
        type=str,
        default=None,
        help="path to the MCNP xsdir file to write to the MCNP model",
    )
    decomp.add_argument(
        "--xsdir_advantg",
        type=str,
        default=None,
        help="path to the MCNP xsdir file to write to the ADVANTG model",
    )
    decomp.add_argument(
        "--debug",
        "-d",
        action="store_true",
        help="no debugging will allow fatal exceptions to be raised and "
        + "halt program if a problematic solid is found",
    )
    decomp.add_argument(
        "--save_voids",
        "-sv",
        action="store_true",
        help="save void octree with interseting solids to step files "
        + "(warning, can produce large volumes of files)",
    )
    decomp.add_argument(
        "--surface_number_minimum",
        "-snm",
        default=None,
        type=int,
        help="minimum surface number for mcnp surface decks",
    )
    decomp.add_argument(
        "--cell_number_minimum",
        "-cnm",
        default=None,
        type=int,
        help="minimum cell number for mcnp surface decks",
    )

    # sub_parser - lost_particles
    lp_help_msg = (
        "lost particles to cad, e.g. python -m mcio "
        + "lost_particles -i run1.o -o lost_particles.stp"
    )
    lp = subparsers.add_parser("lost_particles", help=lp_help_msg)
    lp.add_argument("--input", "-i", required=True, help="path to mcnp output")
    lp.add_argument(
        "--output",
        "-o",
        required=False,
        default="lost_particles.stp",
        help="output step file path",
    )
    lp.add_argument(
        "--vector_length",
        "-vl",
        type=float,
        default=50.0,
        help="length of vector lines",
    )
    lp.add_argument(
        "--max_particles",
        "-m",
        type=int,
        default=100,
        help="number of lost particles to extract",
    )
    lp.add_argument(
        "--radius",
        "-r",
        type=float,
        default=2.0,
        help="radius of sphere representing point particle is lost",
    )

    # sub_parser - analysis
    analysis_help_msg = (
        "analysis of input cad, e.g. python -m mcio analysis -i m1.stp m2.stp"
    )
    analysis = subparsers.add_parser("analysis", help=analysis_help_msg)
    analysis.add_argument(
        "--input", "-i", nargs="+", required=True, help="input step file"
    )

    # sub_parser - mcio_gui
    gui_help_msg = (
        "open step files in the gui, decompose them and check the csg, e.g. "
        + "python -m mcio mcio_gui -i model.stp added_component.stp "
        + "-m materials.json"
    )
    gui = subparsers.add_parser("mcio_gui", help=gui_help_msg)
    gui.add_argument(
        "--input",
        "-i",
        nargs="*",
        default=[],
        help="step files, opened together as one model",
    )
    gui.add_argument(
        "--materials",
        "-m",
        default=None,
        type=str,
        help="assign materials from a json file, by rgb or _Mn_ labels, as "
        + "decompose -m does",
    )

    # sub parser - MCNP stochastic volume checks
    stochastic_mcnp_vol_msg = (
        "plotting for stochastic volume check, e.g. --model model_1.i"
    )
    stochastic_mcnp_vol = subparsers.add_parser(
        "stochastic_mcnp", help=stochastic_mcnp_vol_msg
    )
    stochastic_mcnp_vol.add_argument(
        "--mctal",
        "--m",
        type=str,
        required=True,
        help="MCTAL output file from MCNP stochastic volume run",
    )
    stochastic_mcnp_vol.add_argument(
        "--volumes", "--v", type=str, required=False, help="volumes json file"
    )

    # Parse args
    args = parser.parse_args()

    # decompose needs step files, unless it only writes a parameters or formatting file
    if (
        args.command == "decompose"
        and not args.input
        and not args.write_decompose_parameters
        and not args.write_formatting
    ):
        decomp.error("the following arguments are required: --input/-i")

    # handle help for sub-parsers
    if (args.command == "help") or (args.command is None):
        if args.command is None:
            parser.print_help()
        elif args.command == "help" and (args.topic in subparsers.choices):
            subparsers.choices[args.topic].print_help()
        else:
            parser.print_help()
        return

    return args


if __name__ == "__main__":
    # get args form command line
    args = main()

    # help was printed: nothing to run
    if args is None:
        sys.exit(0)

    # store functions for command line methods
    METHODS = {
        "lost_particles": lost_particle,
        "analysis": run_analysis,
        "decompose": run_decompose,
        "mcio_gui": run_gui,
        "stochastic_mcnp": stochastic_mcnp,
    }

    # imports after parse of command line args, to avoid imoport of ocp as slow
    import importlib
    import importlib.util
    import dataclasses

    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )

    import mcio
    from mcio import logger

    from . import LOGGER_LEVELS
    from .decompose import Decomposer
    from .decomposeparams import DecompositionParameters
    from .diagnostic import lost_particles_from_mcnp_run
    from .formatting import Formatting, formatting
    from .ocp import STEPFileWriter

    if args.command in METHODS:
        METHODS[args.command](args)
