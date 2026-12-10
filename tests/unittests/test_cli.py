"""
unittest: command line parser - sub-command arguments, defaults and help.
"""

import contextlib
import io
import os
import unittest
from unittest import mock

import mcio.__main__ as main_module
from mcio.__main__ import main


def parse(*argv):
    """Run the parser on ``argv``, returning (args, printed output)."""
    output = io.StringIO()
    with mock.patch("sys.argv", ["mcio", *argv]), contextlib.redirect_stdout(output):
        args = main()
    return args, output.getvalue()


class MCIOUnitTestCLI(unittest.TestCase):
    def test_decompose_defaults(self):
        args, _ = parse("decompose", "-i", "model.stp")
        self.assertEqual(args.command, "decompose")
        self.assertEqual(args.input, ["model.stp"])
        # the defaults are worked out in run_decompose, from the number of bodies
        # and from the output folder
        self.assertIsNone(args.cores)
        self.assertIsNone(args.output_dir)
        self.assertIsNone(args.output_mcnp)
        self.assertIsNone(args.output_openmc)
        self.assertIsNone(args.materials)
        self.assertIsNone(args.tallies)
        self.assertIsNone(args.xsdir)
        self.assertIsNone(args.xsdir_advantg)
        self.assertFalse(args.debug)

    def test_decompose_options(self):
        args, _ = parse(
            "decompose",
            "-i",
            "a.stp",
            "b.stp",
            "-c",
            "8",
            "-m",
            "mats.json",
            "-t",
            "tallies.json",
            "--xsdir",
            "/data/xsdir",
            "-d",
        )
        self.assertEqual(args.input, ["a.stp", "b.stp"])
        self.assertEqual(args.cores, 8)
        self.assertEqual(args.materials, "mats.json")
        self.assertEqual(args.tallies, "tallies.json")
        self.assertEqual(args.xsdir, "/data/xsdir")
        self.assertTrue(args.debug)

    def test_decompose_parameter_files_default_name_when_flag_given_alone(self):
        args, _ = parse("decompose", "-i", "a.stp", "-rdp")
        self.assertEqual(args.read_decompose_parameters, "decompose_parameters.json")
        args, _ = parse("decompose", "-i", "a.stp", "-rdp", "mine.json")
        self.assertEqual(args.read_decompose_parameters, "mine.json")

    def test_lost_particles(self):
        args, _ = parse(
            "lost_particles", "-i", "run.o", "-m", "10", "-r", "0.5", "-vl", "200"
        )
        self.assertEqual(args.command, "lost_particles")
        self.assertEqual(args.input, "run.o")
        self.assertEqual(args.output, "lost_particles.stp")
        self.assertEqual(args.max_particles, 10)
        self.assertEqual(args.radius, 0.5)
        self.assertEqual(args.vector_length, 200.0)

    def test_analysis(self):
        args, _ = parse("analysis", "-i", "a.stp")
        self.assertEqual(args.command, "analysis")
        self.assertEqual(args.input, ["a.stp"])

    def test_no_command_prints_help(self):
        args, output = parse()
        self.assertIsNone(args)
        self.assertIn("decompose", output)

    def test_help_for_sub_command(self):
        args, output = parse("help", "decompose")
        self.assertIsNone(args)
        self.assertIn("--xsdir", output)

    def test_help_example_uses_valid_options(self):
        # the example in the decompose help text must itself parse
        _, output = parse("help")
        self.assertIn("-c 12", output)
        args, _ = parse("decompose", "-i", "model.stp", "model_2.stp", "-c", "12")
        self.assertEqual(args.cores, 12)

    def test_decompose_needs_input_unless_writing_parameters(self):
        with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(
            io.StringIO()
        ):
            parse("decompose")
        self.assertEqual(raised.exception.code, 2)
        args, _ = parse("decompose", "-wdp")
        self.assertEqual(args.write_decompose_parameters, "decompose_parameters.json")

    def test_unknown_option_exits(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parse("decompose", "-i", "a.stp", "-n", "12")


class MCIOUnitTestDecomposeCores(unittest.TestCase):
    """The number of cores run_decompose gives the decomposer, with the
    decomposer and the models replaced by mocks (no CAD is read)."""

    def run_decompose(self, n_solids, *argv):
        args, _ = parse("decompose", "-i", "model.stp", *argv)
        decomposer = mock.MagicMock()
        decomposer.decomposition_solids = [object()] * n_solids
        mcio_module = mock.MagicMock()
        mcio_module.decompose.Decomposer.return_value = decomposer
        logger = mock.MagicMock()
        logger.level = 20  # no debugging output
        with mock.patch.multiple(
            main_module,
            mcio=mcio_module,
            logger=logger,
            DecompositionParameters=mock.MagicMock(),
            importlib=mock.MagicMock(),
            create=True,
        ), contextlib.redirect_stdout(io.StringIO()):
            main_module.run_decompose(args)
        return decomposer.run.call_args.kwargs["cores"]

    def test_few_bodies_run_on_one_core(self):
        self.assertEqual(self.run_decompose(1), 1)
        self.assertEqual(self.run_decompose(50), 1)

    def test_many_bodies_run_on_eight_cores(self):
        self.assertEqual(self.run_decompose(51), 8)
        self.assertEqual(self.run_decompose(5000), 8)

    def test_cores_given_are_used_for_any_size(self):
        self.assertEqual(self.run_decompose(3, "-c", "4"), 4)
        self.assertEqual(self.run_decompose(500, "-c", "2"), 2)


if __name__ == "__main__":
    unittest.main()
