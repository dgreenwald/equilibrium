#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model feature specification and labeling utilities.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import List, Union

FeatureInput = Union["ModSpec", str, Iterable[str], None]


def get_mod_str(mod) -> str:
    """Return the canonical label for a model feature specification."""
    return ModSpec.coerce(mod).label


def _flatten_features(items: Iterable[FeatureInput]) -> List[str]:
    """Flatten feature arguments (str, ModSpec, iterables, None) into a list."""
    out: List[str] = []
    for item in items:
        out.extend(ModSpec.coerce(item).features)
    return out


class ModSpec:
    """
    Normalize a model "feature" specification into a canonical label.

    Parameters
    ----------
    base_mod : None, str, sequence of str, or ModSpec
        - None      -> no features, empty label
        - "foo"     -> features = ["foo"], label = "foo"
        - ["a","b"] -> features = ["a","b"], label = "a_b"
        - ModSpec   -> copy of its features

    Notes
    -----
    Features keep the order given, so ``ModSpec(["a", "b"])`` and
    ``ModSpec(["b", "a"])`` have different labels and compare unequal.

    ``ModSpec`` objects are treated as immutable: ``+``/``-`` and the
    ``plus``/``without`` methods return new instances.

    Examples
    --------
    >>> base = ModSpec(["baseline", "no_mtm"])
    >>> (base + "labor").label
    'baseline_no_mtm_labor'
    >>> (base - "no_mtm").label
    'baseline'
    >>> ["baseline"] + ModSpec("labor") == ModSpec(["baseline", "labor"])
    True
    """

    def __init__(self, base_mod: FeatureInput = None) -> None:
        if base_mod is None:
            features: List[str] = []
        elif isinstance(base_mod, ModSpec):
            features = list(base_mod.features)
        elif isinstance(base_mod, str):
            features = [base_mod]
        elif isinstance(base_mod, Sequence):
            # Coerce each element to string explicitly
            features = [str(f) for f in base_mod]
        else:
            # Fallback: single feature from stringified object
            features = [str(base_mod)]

        self.features = features
        self.label = "_".join(self.features)

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def coerce(cls, spec: FeatureInput) -> "ModSpec":
        """Return ``spec`` unchanged if it is a ``ModSpec``, else wrap it.

        Use this wherever a function accepts a str, list of str or ModSpec.
        """
        return spec if isinstance(spec, ModSpec) else cls(spec)

    def plus(self, *features: FeatureInput) -> "ModSpec":
        """Return a new spec with ``features`` appended.

        Each argument may be a feature name, an iterable of names, or a
        ``ModSpec``. Features already present are not duplicated.

        ``spec.plus("a", "b")`` is equivalent to ``spec + ["a", "b"]``.
        """
        new = list(self.features)
        for feature in _flatten_features(features):
            if feature not in new:
                new.append(feature)
        return type(self)(new)

    def without(self, *features: FeatureInput) -> "ModSpec":
        """Return a new spec with ``features`` removed.

        Each argument may be a feature name, an iterable of names, or a
        ``ModSpec``. Features that are not present are ignored.

        ``spec.without("a")`` is equivalent to ``spec - "a"``.
        """
        drop = set(_flatten_features(features))
        return type(self)([f for f in self.features if f not in drop])

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def __contains__(self, key: str) -> bool:
        """Return True if `key` is one of the features."""
        return key in self.features

    def has_any(self, *features: str) -> bool:
        """Return True if at least one of ``features`` is present."""
        return any(f in self.features for f in features)

    def has_all(self, *features: str) -> bool:
        """Return True if every one of ``features`` is present."""
        return all(f in self.features for f in features)

    def only_one_of(self, *features: str) -> str | None:
        """Return the single feature from ``features`` that is present.

        Returns None if none is present. Raises ``ValueError`` if more than one
        is present, which makes mutually exclusive options easy to enforce::

            source = mod_spec.only_one_of("from_ac", "from_static")
        """
        present = [f for f in features if f in self.features]
        if len(present) > 1:
            raise ValueError(
                f"Features {present} are mutually exclusive "
                f"(found together in {self.label!r})."
            )
        return present[0] if present else None

    # ------------------------------------------------------------------
    # Operators
    # ------------------------------------------------------------------

    def __add__(self, other: FeatureInput) -> "ModSpec":
        return self.plus(other)

    def __radd__(self, other: FeatureInput) -> "ModSpec":
        # Supports ["baseline"] + spec and "baseline" + spec.
        return type(self)(other).plus(self)

    def __sub__(self, other: FeatureInput) -> "ModSpec":
        return self.without(other)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ModSpec):
            return self.features == other.features
        return NotImplemented

    def __hash__(self) -> int:
        return hash(tuple(self.features))

    def __str__(self) -> str:
        return self.label

    def __repr__(self) -> str:
        return f"ModSpec(features={self.features!r}, label={self.label!r})"
