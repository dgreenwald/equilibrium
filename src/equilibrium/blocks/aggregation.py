"""
Aggregation across indexed copies of a variable (agents, sectors, regions, ...).
"""

from __future__ import annotations

import string
from collections.abc import Sequence

from equilibrium.model import ModelBlock

_FIELDS = {"var", "index"}


def _template_fields(template: str, arg: str) -> set[str]:
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError as exc:
        raise ValueError(f"Invalid {arg} template {template!r}: {exc}") from None
    fields = set()
    for _, field, spec, conversion in parsed:
        if field is None:
            continue
        if field not in _FIELDS or spec or conversion:
            raise ValueError(
                f"{arg} template {template!r} may only use {{var}} and {{index}}, "
                f"got {{{field}}}"
            )
        fields.add(field)
    return fields


def _atom(expr: str) -> str:
    """Parenthesize ``expr`` unless it is a plain name or number."""
    expr = expr.strip()
    if expr.isidentifier():
        return expr
    try:
        float(expr)
    except ValueError:
        return f"({expr})"
    return expr


def _as_list(value: str | Sequence[str], arg: str) -> list[str]:
    items = [value] if isinstance(value, str) else list(value)
    if not items:
        raise ValueError(f"{arg} must not be empty")
    for item in items:
        if not isinstance(item, str) or not item:
            raise TypeError(f"{arg} must contain non-empty strings, got {item!r}")
    if len(set(items)) != len(items):
        raise ValueError(f"{arg} contains duplicates: {items}")
    return items


def aggregate_block(
    vars: str | Sequence[str],
    over: str | Sequence[str],
    *,
    value: str = "{var}_{index}",
    weight: str | None = None,
) -> ModelBlock:
    """
    Block defining aggregates as (weighted) sums over indexed copies.

    For each name in ``vars``, adds the intermediate rule
    ``var = w_1 * (v_1) + w_2 * (v_2) + ...``, where ``v_i`` is ``value``
    and ``w_i`` is ``weight`` with ``{var}`` and ``{index}`` filled in.
    Weights and values that are not plain names or numbers are parenthesized.

    Parameters
    ----------
    vars : str or sequence of str
        Names of the aggregates to define.
    over : str or sequence of str
        Index values summed over, e.g. agent or sector names. Placeholders
        such as ``"AGENT"`` are kept as they are, so ``add_block(...,
        rename=...)`` still applies.
    value : str, default "{var}_{index}"
        Template for each term: a variable name or any expression. Without
        ``{var}`` it gives the same right-hand side to every aggregate, so it
        then requires a single name in ``vars``.
    weight : str, optional
        Template for each term's weight, e.g. ``"share_{index}"``. Default:
        an unweighted sum.

    Returns
    -------
    ModelBlock

    Examples
    --------
    >>> block = aggregate_block(["K", "inv"], ["U", "C"], weight="share_{index}")
    >>> block.rules["intermediate"]["K"]
    'share_U * K_U + share_C * K_C'
    >>> aggregate_block("L", ["U", "C"], value="lab_{index}").rules["intermediate"]["L"]
    'lab_U + lab_C'
    """
    var_list = _as_list(vars, "vars")
    index_list = _as_list(over, "over")

    value_fields = _template_fields(value, "value")
    if "var" not in value_fields and len(var_list) > 1:
        raise ValueError(
            f"value template {value!r} has no {{var}}, so every aggregate in "
            f"{var_list} would get the same right-hand side; pass one name"
        )
    if weight is not None:
        if not isinstance(weight, str) or not weight:
            raise TypeError(
                f"weight must be a non-empty string or None, got {weight!r}"
            )
        _template_fields(weight, "weight")

    def term(var: str, index: str) -> str:
        v = value.format(var=var, index=index)
        if weight is None:
            return v
        w = weight.format(var=var, index=index)
        return f"{_atom(w)} * {_atom(v)}"

    block = ModelBlock()
    block.rules["intermediate"] += [
        (var, " + ".join(term(var, index) for index in index_list)) for var in var_list
    ]
    return block
