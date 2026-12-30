"""The calculator is the one place model-written text is interpreted, so it is tested hardest."""

import json

import pytest

from rag import calculator
from rag.calculator import CalculatorError, evaluate, run_tool_call


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1 + 2", "3"),
        ("(1234.5 - 1100) / 1100 * 100", "12.227272"),
        ("-3 + +5", "2"),
        ("2 ** 10", "1024"),
        ("7 % 4", "3"),
        ("0.1 + 0.2", "0.3"),  # no binary-float noise
        ("383285 - 394328", "-11043"),
        ("10 / 4", "2.5"),
        ("  42  ", "42"),
    ],
)
def test_arithmetic_is_exact(expression: str, expected: str) -> None:
    assert evaluate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('id')",
        "open('/etc/passwd').read()",
        "().__class__.__bases__",
        "[1, 2][0]",
        "'a' * 3",
        "True + 1",
        "abs(-1)",  # no function calls at all
        "x + 1",  # no names
        "1 if 1 else 2",
        "lambda: 1",
        "1; 2",
        "2 ** 11",  # exponent limit
        "2 ** 0.5",  # only whole exponents
        "1 / 0",
        "1 // 2",  # floor division is not offered
        "1 << 4",
        "1e999999",
        "9999999999 ** 10 * 9999999999 ** 10 * 9999999999 ** 10",  # result too large
        "",
        "   ",
        "1 +",
        "1" * 201,
        "1\x00 + 2",
    ],
)
def test_anything_but_plain_arithmetic_is_refused(expression: str) -> None:
    with pytest.raises(CalculatorError):
        evaluate(expression)


def test_the_longest_allowed_nesting_is_evaluated_without_a_crash() -> None:
    # the 200-character limit caps the depth well below Python's recursion limit
    assert evaluate("(" * 99 + "1" + ")" * 99) == "1"
    assert evaluate("-" * 199 + "1") == "-1"


def call(arguments: object) -> str:
    return run_tool_call(
        "calculate", arguments if isinstance(arguments, str) else json.dumps(arguments)
    )


def test_a_valid_call_returns_the_number() -> None:
    assert call({"expression": "3751 * 2"}) == "7502"


@pytest.mark.parametrize(
    "arguments",
    [
        "not json",
        "[]",
        "{}",
        '{"expression": 5}',
        '{"expression": ""}',
        '{"expression": "' + "1" * 300 + '"}',
    ],
)
def test_malformed_arguments_become_an_error_text_for_the_model(arguments: str) -> None:
    assert call(arguments).startswith("error:")


def test_a_refused_expression_becomes_an_error_text_for_the_model() -> None:
    assert call({"expression": "__import__('os')"}).startswith("error:")


def test_an_unknown_tool_name_is_refused() -> None:
    assert run_tool_call("delete_everything", "{}").startswith("error: unknown tool")


def test_the_tool_definition_is_a_strict_function_schema() -> None:
    definition = calculator.TOOL_DEFINITION
    assert definition["type"] == "function"
    assert definition["name"] == "calculate"
    parameters = definition["parameters"]
    assert isinstance(parameters, dict)
    assert parameters["required"] == ["expression"]
