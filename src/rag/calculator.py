"""The one tool the model may call: `calculate`, exact arithmetic on figures from the passages.

Models are unreliable at multi-digit arithmetic (the full run's generation errors include
sums, differences and percentages). The model writes an expression, this module evaluates it,
the model reads the result. The expression is untrusted text written by a model that has
read untrusted documents, so it is never passed to `eval`: it is parsed into a syntax tree
and only numbers, `+ - * / %`, `**` with a small exponent, unary signs and parentheses are
accepted. Anything else is an error that is handed back to the model as the tool result.
"""

import ast
import hashlib
import json
import operator
from collections.abc import Callable
from decimal import Decimal, InvalidOperation

from pydantic import BaseModel, Field, ValidationError

MAX_EXPRESSION_CHARS = 200
MAX_EXPONENT = 10
MAX_ABS_RESULT = Decimal(10) ** 30  # no figure in a filing is larger; stops runaway products

TOOL_NAME = "calculate"


class CalculateArgs(BaseModel):
    """The arguments the model must send (validated, not trusted)."""

    expression: str = Field(
        min_length=1,
        max_length=MAX_EXPRESSION_CHARS,
        description=(
            "An arithmetic expression using plain numbers with no thousands separators or "
            "units, for example '(1234.5 - 1100) / 1100 * 100'. Supports + - * / % ** and "
            "parentheses."
        ),
    )


# Sent to the model with the question. The description is part of the prompt.
TOOL_DEFINITION: dict[str, object] = {
    "type": "function",
    "name": TOOL_NAME,
    "description": (
        "Evaluate an arithmetic expression exactly. Use it for any sum, difference, ratio, "
        "percentage or growth rate over figures taken from the passages, instead of "
        "calculating in your head. It cannot look anything up."
    ),
    "parameters": CalculateArgs.model_json_schema(),
    "strict": False,
}


TOOL_SHA256 = hashlib.sha256(json.dumps(TOOL_DEFINITION, sort_keys=True).encode()).hexdigest()


class CalculatorError(ValueError):
    """The expression is not allowed or cannot be evaluated."""


_BINARY: dict[type[ast.operator], Callable[[Decimal, Decimal], Decimal]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
}


def _eval(node: ast.expr) -> Decimal:
    if isinstance(node, ast.Constant):
        # bool is a subclass of int: reject it explicitly, and strings/None/complex.
        if isinstance(node.value, bool) or not isinstance(node.value, int | float):
            raise CalculatorError("only numbers are allowed")
        return Decimal(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd):
        value = _eval(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow):
            if right != right.to_integral_value() or abs(right) > MAX_EXPONENT:
                raise CalculatorError(f"exponent must be a whole number up to {MAX_EXPONENT}")
            return left ** int(right)
        op = _BINARY.get(type(node.op))
        if op is None:
            raise CalculatorError("operator not allowed")
        return op(left, right)
    raise CalculatorError("only arithmetic on numbers is allowed")


def evaluate(expression: str) -> str:
    """The value of `expression` as a plain decimal string. Raises CalculatorError."""
    if not expression.strip() or len(expression) > MAX_EXPRESSION_CHARS:
        raise CalculatorError(f"expression must be 1 to {MAX_EXPRESSION_CHARS} characters")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError) as error:  # ValueError: null bytes
        raise CalculatorError("not a valid arithmetic expression") from error
    try:
        result = _eval(tree.body)
    except (ZeroDivisionError, InvalidOperation) as error:
        raise CalculatorError("division by zero or undefined result") from error
    except RecursionError as error:
        raise CalculatorError("expression is nested too deeply") from error
    if abs(result) > MAX_ABS_RESULT:
        raise CalculatorError("result is too large")
    # 12 significant digits are plenty for reported figures and hide binary-float noise.
    text = format(result.normalize(), "f")
    return text if "." not in text else _trim(text)


def _trim(text: str) -> str:
    whole, _, fraction = text.partition(".")
    return f"{whole}.{fraction[:6]}".rstrip("0").rstrip(".")


def run_tool_call(name: str, arguments: str) -> str:
    """The tool result for one model-requested call. Always a string, never raises: a bad
    call is reported to the model as text, so the single tool round cannot crash the run."""
    if name != TOOL_NAME:
        return f"error: unknown tool {name!r}"
    try:
        args = CalculateArgs.model_validate(json.loads(arguments))
    except (json.JSONDecodeError, ValidationError):
        return "error: arguments must be a JSON object with an 'expression' string"
    try:
        return evaluate(args.expression)
    except CalculatorError as error:
        return f"error: {error}"
