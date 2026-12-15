import pytest

from rag.cli import build_parser, cmd_ask, cmd_index, cmd_search, main


def test_each_command_is_wired_to_its_handler() -> None:
    parser = build_parser()
    assert parser.parse_args(["index"]).handler is cmd_index
    assert parser.parse_args(["search", "q"]).handler is cmd_search
    assert parser.parse_args(["ask", "q"]).handler is cmd_ask


def test_question_is_captured() -> None:
    assert build_parser().parse_args(["ask", "When is the deadline?"]).question == (
        "When is the deadline?"
    )


@pytest.mark.parametrize("argv", [[], ["unknown"], ["ask"], ["search"]])
def test_bad_usage_exits_with_code_2_before_touching_any_service(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2  # argparse's usage-error code, not our configuration error
