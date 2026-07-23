"""Small, safe, prompt-oriented workflows."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any

from cyra.ai import AI
from cyra.exceptions import WorkflowError


@dataclass(frozen=True)
class PromptStep:
    """One prompt with an optional branch condition."""

    prompt: str
    condition: str | None = None
    expected: bool | None = None


class Workflow:
    """Fluent conditional workflow builder.

    Conditions are parsed with a restricted AST evaluator; Python ``eval`` is
    never used.
    """

    def __init__(self, ai: AI | None = None) -> None:
        self.ai = ai
        self.steps: list[PromptStep] = []
        self._condition: str | None = None
        self._expected: bool | None = None

    def prompt(self, text: str) -> Workflow:
        """Append a prompt step."""
        if not text.strip():
            raise WorkflowError("Workflow prompts must not be empty")
        self.steps.append(
            PromptStep(
                prompt=text,
                condition=self._condition,
                expected=self._expected,
            )
        )
        return self

    def if_(self, expression: str) -> Workflow:
        """Begin a conditional branch using the current ``result``."""
        _validate_expression(expression)
        self._condition = expression
        self._expected = True
        return self

    def else_(self) -> Workflow:
        """Switch to the false branch."""
        if self._condition is None:
            raise WorkflowError("else_() requires a preceding if_()")
        self._expected = False
        return self

    def end_if(self) -> Workflow:
        """End the active conditional branch."""
        self._condition = None
        self._expected = None
        return self

    def execute(
        self,
        initial: str = "",
        *,
        ai: AI | None = None,
        variables: dict[str, Any] | None = None,
        **ask_options: Any,
    ) -> str:
        """Execute steps synchronously and return the last result."""
        engine = ai or self.ai or AI()
        result = initial
        context = dict(variables or {})
        for step in self.steps:
            if not _should_run(step, result, context):
                continue
            rendered = step.prompt.format(**{**context, "result": result})
            result = engine.ask(rendered, **ask_options)
            context["result"] = result
        return result

    async def execute_async(
        self,
        initial: str = "",
        *,
        ai: AI | None = None,
        variables: dict[str, Any] | None = None,
        **ask_options: Any,
    ) -> str:
        """Execute steps asynchronously."""
        engine = ai or self.ai or AI()
        result = initial
        context = dict(variables or {})
        for step in self.steps:
            if not _should_run(step, result, context):
                continue
            rendered = step.prompt.format(**{**context, "result": result})
            result = await engine.ask_async(rendered, **ask_options)
            context["result"] = result
        return result


def _should_run(step: PromptStep, result: str, context: dict[str, Any]) -> bool:
    if step.condition is None:
        return True
    actual = bool(_evaluate(step.condition, {"result": result, **context}))
    return actual is step.expected


def _validate_expression(expression: str) -> None:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise WorkflowError(f"Invalid workflow condition: {exc}") from exc
    _evaluate_node(tree.body, {"result": ""}, validate_only=True)


def _evaluate(expression: str, variables: dict[str, Any]) -> Any:
    try:
        node = ast.parse(expression, mode="eval").body
    except SyntaxError as exc:
        raise WorkflowError(f"Invalid workflow condition: {exc}") from exc
    return _evaluate_node(node, variables)


def _evaluate_node(
    node: ast.AST,
    variables: dict[str, Any],
    *,
    validate_only: bool = False,
) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in variables and not validate_only:
            raise WorkflowError(f"Unknown condition variable {node.id!r}")
        return variables.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _evaluate_node(node.operand, variables, validate_only=validate_only)
    if isinstance(node, ast.BoolOp):
        values = [
            bool(_evaluate_node(value, variables, validate_only=validate_only))
            for value in node.values
        ]
        return all(values) if isinstance(node.op, ast.And) else any(values)
    if isinstance(node, ast.Compare):
        left = _evaluate_node(node.left, variables, validate_only=validate_only)
        for operator, comparator in zip(node.ops, node.comparators, strict=True):
            right = _evaluate_node(comparator, variables, validate_only=validate_only)
            if isinstance(operator, ast.Eq):
                outcome = left == right
            elif isinstance(operator, ast.NotEq):
                outcome = left != right
            elif isinstance(operator, ast.In):
                outcome = left in right
            elif isinstance(operator, ast.NotIn):
                outcome = left not in right
            elif isinstance(operator, ast.Gt):
                outcome = left > right
            elif isinstance(operator, ast.GtE):
                outcome = left >= right
            elif isinstance(operator, ast.Lt):
                outcome = left < right
            elif isinstance(operator, ast.LtE):
                outcome = left <= right
            else:
                raise WorkflowError(f"Operator {type(operator).__name__} is not allowed")
            if validate_only:
                outcome = True
            if not outcome:
                return False
            left = right
        return True
    raise WorkflowError(f"Expression element {type(node).__name__} is not allowed in workflows")
