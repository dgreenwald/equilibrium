#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for ModSpec and RunItem normalization utilities.
"""

import pytest

from equilibrium import ModSpec, RunItem


class TestModSpec:
    def test_string_input(self):
        spec = ModSpec("baseline")
        assert spec.features == ["baseline"]
        assert spec.label == "baseline"

    def test_sequence_input(self):
        spec = ModSpec(["baseline", "housing"])
        assert spec.features == ["baseline", "housing"]
        assert spec.label == "baseline_housing"

    def test_none_input(self):
        spec = ModSpec(None)
        assert spec.features == []
        assert spec.label == ""

    def test_contains(self):
        spec = ModSpec(["baseline", "housing"])
        assert "housing" in spec
        assert "pti_only" not in spec

    def test_modspec_input_copies_features(self):
        base = ModSpec(["baseline", "housing"])
        copy = ModSpec(base)
        assert copy.features == ["baseline", "housing"]
        assert copy is not base

    def test_coerce(self):
        base = ModSpec("baseline")
        assert ModSpec.coerce(base) is base
        assert ModSpec.coerce(["a", "b"]).label == "a_b"
        assert ModSpec.coerce(None).features == []


class TestModSpecArithmetic:
    def test_plus_and_add(self):
        base = ModSpec(["baseline", "no_mtm"])
        assert (base + "labor").label == "baseline_no_mtm_labor"
        assert (base + ["labor", "high_gam"]).features == [
            "baseline",
            "no_mtm",
            "labor",
            "high_gam",
        ]
        assert base.plus("labor", ["high_gam"]) == base + ["labor", "high_gam"]
        assert base + ModSpec("labor") == base + "labor"

    def test_plus_skips_existing_features(self):
        base = ModSpec(["baseline", "labor"])
        assert (base + "labor").features == ["baseline", "labor"]

    def test_without_and_sub(self):
        base = ModSpec(["baseline", "no_mtm", "labor"])
        assert (base - "no_mtm").label == "baseline_labor"
        assert base.without("no_mtm", "labor").label == "baseline"
        assert base - ["no_mtm", "labor"] == ModSpec("baseline")
        assert base - "missing" == base

    def test_radd(self):
        assert ["baseline"] + ModSpec("labor") == ModSpec(["baseline", "labor"])
        assert "baseline" + ModSpec("labor") == ModSpec(["baseline", "labor"])

    def test_operations_do_not_mutate(self):
        base = ModSpec(["baseline"])
        _ = base + "labor"
        _ = base - "baseline"
        assert base.features == ["baseline"]
        assert base.label == "baseline"

    def test_none_and_empty(self):
        base = ModSpec("baseline")
        assert base + None == base
        assert (ModSpec(None) + "a").label == "a"
        assert (base - "baseline").label == ""


class TestModSpecQueries:
    def test_has_any_and_has_all(self):
        spec = ModSpec(["baseline", "no_mtm"])
        assert spec.has_any("no_mtm", "all_mtm")
        assert not spec.has_any("all_mtm", "labor")
        assert spec.has_all("baseline", "no_mtm")
        assert not spec.has_all("baseline", "labor")

    def test_only_one_of(self):
        spec = ModSpec(["baseline", "from_ac"])
        assert spec.only_one_of("from_ac", "from_static") == "from_ac"
        assert spec.only_one_of("x", "y") is None
        both = spec + "from_static"
        with pytest.raises(ValueError, match="mutually exclusive"):
            both.only_one_of("from_ac", "from_static")


class TestModSpecEquality:
    def test_equality_and_hash(self):
        a = ModSpec(["baseline", "labor"])
        b = ModSpec(["baseline", "labor"])
        assert a == b
        assert hash(a) == hash(b)
        assert len({a, b}) == 1
        assert {a: 1}[b] == 1

    def test_order_matters(self):
        assert ModSpec(["a", "b"]) != ModSpec(["b", "a"])

    def test_not_equal_to_other_types(self):
        assert ModSpec("baseline") != "baseline"
        assert ModSpec(["a"]) != ["a"]

    def test_run_items_compare_by_value(self):
        assert RunItem(["baseline"], ["tfp"]) == RunItem("baseline", [["tfp"]])


class TestRunItem:
    def test_normalizes_model_spec(self):
        run = RunItem(["baseline", "housing"])
        assert isinstance(run.mod_spec, ModSpec)
        assert run.mod_spec.features == ["baseline", "housing"]
        assert run.label == "baseline_housing"
        assert run.experiments == ()

    def test_normalizes_experiments(self):
        run = RunItem(
            "baseline",
            experiments=[["low_rates", "boom"], "stress"],
        )
        assert run.label == "baseline"
        assert len(run.experiments) == 2
        assert run.experiment_labels == ("low_rates_boom", "stress")

    def test_preserves_existing_modspec_instances(self):
        base = ModSpec("baseline")
        exper = ModSpec(["low_rates", "boom"])
        run = RunItem(base, experiments=[exper])
        assert run.mod_spec is base
        assert run.experiments == (exper,)

    def test_with_experiments_returns_new_item(self):
        run = RunItem("baseline")
        updated = run.with_experiments([["low_rates"]])
        assert updated is not run
        assert updated.label == "baseline"
        assert updated.experiment_labels == ("low_rates",)
        assert run.experiments == ()
