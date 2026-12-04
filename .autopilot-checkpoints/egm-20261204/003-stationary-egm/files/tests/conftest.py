import numpy as np
import pytest

from equilibrium.settings import get_settings


@pytest.fixture(autouse=True)
def _isolate_equilibrium_paths(tmp_path_factory, monkeypatch):
    base_dir = tmp_path_factory.mktemp("equilibrium_data")
    monkeypatch.setenv("EQUILIBRIUM_PATHS__DATA_DIR", str(base_dir))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def stochastic_growth():
    """Brock–Mirman calibration of the existing RBC equations, no data artifact."""
    from equilibrium import Model

    model = Model(label="collocation_growth")
    alpha, beta = 0.3, 0.95
    capital = (alpha * beta) ** (1 / (1 - alpha))
    model.params.update(alp=alpha, bet=beta, delta=1.0, gam=1.0, Z_bar=1.0)
    model.steady_guess.update(I=capital, log_K=np.log(capital))
    model.rules["intermediate"] += [
        ("K_new", "I + (1.0 - delta) * K"),
        ("K", "np.exp(log_K)"),
        ("Z", "Z_bar + Z_til"),
        ("fk", "alp * Z * (K ** (alp - 1.0))"),
        ("y", "Z * (K ** alp)"),
        ("c", "y - I"),
        ("uc", "c ** (-gam)"),
    ]
    model.rules["expectations"] += [
        ("E_Om_K", "bet * (uc_NEXT / uc) * (fk_NEXT + (1.0 - delta))")
    ]
    model.rules["transition"] += [("log_K", "np.log(K_new)")]
    model.rules["optimality"] += [("I", "E_Om_K - 1.0")]
    model.add_exog("Z_til", pers=0.8, vol=0.005)
    model.finalize()
    assert model.solve_steady(calibrate=False, display=False).success
    return model
