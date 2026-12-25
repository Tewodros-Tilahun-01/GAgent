"""General-purpose expression calculator backed by numexpr."""

import numexpr
from langchain_core.tools import tool


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression and return its result.

    Use this for ordinary arithmetic and numeric expressions. For example:
    (18 * 7) / 3, sqrt(81), or sin(pi / 2).
    """
    expression = (expression or "").strip()
    if not expression:
        return "Error: expression must not be empty."

    try:
        result = numexpr.evaluate(expression)
        if hasattr(result, "tolist"):
            result = result.tolist()
        return str(result)
    except Exception as exc:
        return f"Error evaluating expression: {exc}"
