"""Tests for equilibrium.blocks.aggregate_block and Model.aggregate."""

import numpy as np
import pytest

from equilibrium import Model
from equilibrium.blocks import aggregate_block


def _rule(block, name):
    return block.rules["intermediate"][name]


# -- aggregate_block ---------------------------------------------------------


def test_unweighted_sum_default():
    block = aggregate_block(["K", "inv"], ["U", "C"])
    assert _rule(block, "K") == "K_U + K_C"
    assert _rule(block, "inv") == "inv_U + inv_C"
    assert list(block.rules["intermediate"]) == ["K", "inv"]


def test_weight_template():
    block = aggregate_block("K", ["U", "C"], weight="share_{index}")
    assert _rule(block, "K") == "share_U * K_U + share_C * K_C"
    block = aggregate_block("K", ["U", "C"], weight="share_{var}_{index}")
    assert _rule(block, "K") == "share_K_U * K_U + share_K_C * K_C"
    # No {index}: the same weight for every term.
    block = aggregate_block("K", ["U", "C"], weight="w")
    assert _rule(block, "K") == "w * K_U + w * K_C"


def test_compound_terms_are_parenthesized():
    block = aggregate_block(
        "L", ["U", "C"], value="w_{index} * lab_{index}", weight="1.0 - s_{index}"
    )
    assert _rule(block, "L") == (
        "(1.0 - s_U) * (w_U * lab_U) + (1.0 - s_C) * (w_C * lab_C)"
    )
    block = aggregate_block("K", ["U", "C"], weight="0.5")
    assert _rule(block, "K") == "0.5 * K_U + 0.5 * K_C"
    # Unweighted sums need no parentheses.
    block = aggregate_block("K", ["U"], value="np.exp(log_K_{index})")
    assert _rule(block, "K") == "np.exp(log_K_U)"


def test_value_without_var_names_one_aggregate():
    block = aggregate_block("L", ["U", "C"], value="lab_{index}")
    assert _rule(block, "L") == "lab_U + lab_C"
    with pytest.raises(ValueError, match="same right-hand side"):
        aggregate_block(["L", "N"], ["U", "C"], value="lab_{index}")


def test_validation():
    with pytest.raises(ValueError, match="over must not be empty"):
        aggregate_block("K", [])
    with pytest.raises(ValueError, match="vars must not be empty"):
        aggregate_block([], ["U"])
    with pytest.raises(ValueError, match="duplicates"):
        aggregate_block("K", ["U", "U"])
    with pytest.raises(ValueError, match=r"\{agent\}"):
        aggregate_block("K", ["U"], value="{var}_{agent}")
    with pytest.raises(ValueError, match="weight template"):
        aggregate_block("K", ["U"], weight="share_{i}")
    with pytest.raises(TypeError, match="weight must be"):
        aggregate_block("K", ["U"], weight=0.5)


def test_placeholders_survive_for_rename():
    model = Model()
    model.add_block(
        aggregate_block("D", ["AGENT", "BANK"], weight="share_{index}"),
        rename={"AGENT": "C1", "BANK": "bank_C1"},
    )
    assert model.rules["intermediate"]["D"] == (
        "share_C1 * D_C1 + share_bank_C1 * D_bank_C1"
    )


# -- Model.aggregate ---------------------------------------------------------


def _model():
    mod = Model(label="test_aggregation")
    mod.params.update(
        {
            "alp": 0.6,
            "bet": 0.95,
            "delta": 0.1,
            "gam": 2.0,
            "Z_bar": 0.5,
            "w_c": 0.25,
            "w_I": 2.0,
        }
    )
    mod.steady_guess.update({"I": 0.5, "log_K": np.log(6.0)})
    mod.rules["intermediate"] += [
        ("K_new", "I + (1.0 - delta) * K"),
        ("Z", "Z_bar + Z_til"),
        ("fk", "alp * Z * (K ** (alp - 1.0))"),
        ("y", "Z * (K ** alp)"),
        ("c", "y - I"),
        ("uc", "c ** (-gam)"),
        ("K", "np.exp(log_K)"),
    ]
    mod.rules["expectations"] += [
        ("E_Om_K", "bet * (uc_NEXT / uc) * (fk_NEXT + (1.0 - delta))"),
    ]
    mod.rules["transition"] += [("log_K", "np.log(K_new)")]
    mod.rules["optimality"] += [("I", "E_Om_K - 1.0")]
    mod.add_exog("Z_til", pers=0.95, vol=0.1)
    return mod


def test_model_aggregate_solves():
    mod = _model()
    mod.aggregate("spend", ["c", "I"], value="{index}", weight="w_{index}")
    mod.finalize()
    mod.solve_steady(calibrate=False, display=False)
    st = mod.steady_dict
    expected = 0.25 * float(st["c"]) + 2.0 * float(st["I"])
    assert np.isclose(float(st["spend"]), expected)


def test_model_aggregate_rejects_existing_rule():
    mod = _model()
    with pytest.raises(ValueError, match=r"y \(intermediate\)"):
        mod.aggregate("y", ["U", "C"])
    with pytest.raises(ValueError, match=r"I \(optimality\)"):
        mod.aggregate("I", ["U", "C"])
    mod.aggregate("y", ["c", "I"], value="{index}", overwrite=True)
    assert mod.rules["intermediate"]["y"] == "c + I"
