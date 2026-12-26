import fxmt
from fxmt.cli import main


def test_version() -> None:
    assert fxmt.__version__


def test_cli_help_without_command() -> None:
    assert main([]) == 1
