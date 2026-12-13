"""Classificação da Fase 9 com dados sintéticos (sem o dataset)."""

import numpy as np
import pandas as pd
import pytest

from pdi_defeitos import classify as C

CFG = {"inner_folds": 3, "svm": {"C": [1, 10], "gamma": ["scale"]},
       "rf": {"n_estimators": 30, "max_depth": [None], "min_samples_leaf": [1]}}


def test_select_columns_prefixo_e_nome_exato():
    cols = ["pre_a", "pre_b", "geo_area", "geo_area_total", "int_x"]
    assert C.select_columns(cols, ["pre_"]) == ["pre_a", "pre_b"]
    assert C.select_columns(cols, ["geo_area_total"]) == ["geo_area_total"]
    assert C.select_columns(cols, ["pre_", "int_", "pre_a"]) == ["pre_a", "pre_b", "int_x"]
    with pytest.raises(KeyError):
        C.select_columns(cols, ["tex_"])
    with pytest.raises(KeyError):
        C.select_columns(cols, ["geo_inexistente"])


@pytest.mark.parametrize("nome", C.CLASSIFIERS)
def test_modelos_separam_classes_separaveis(nome):
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (40, 3)), rng.normal(4, 1, (40, 3))]
    y = np.r_[np.zeros(40, int), np.ones(40, int)]
    m = C.make_model(nome, CFG, seed=0).fit(X, y)
    r = C.metrics(y, m.predict(X), C.scores(m, X), [0, 1])
    assert r["balanced_accuracy"] > 0.95 and r["roc_auc"] > 0.95 and r["f1"] > 0.95


@pytest.mark.parametrize("nome", C.CLASSIFIERS)
def test_multiclasse_tem_auc_macro(nome):
    rng = np.random.default_rng(1)
    X = np.r_[rng.normal(0, 1, (20, 2)), rng.normal(5, 1, (20, 2)), rng.normal(-5, 1, (20, 2))]
    y = np.repeat(np.array(["a", "b", "c"]), 20)
    m = C.make_model(nome, CFG, seed=0).fit(X, y)
    r = C.metrics(y, m.predict(X), C.scores(m, X), ["a", "b", "c"])
    assert r["roc_auc"] > 0.95 and r["f1"] > 0.9


def test_scaler_dentro_do_pipeline_do_svm():
    m = C.make_model("svm", CFG, seed=0)
    assert list(m.estimator.named_steps) == ["scale", "clf"]


def _summary(rows):
    return pd.DataFrame(rows, columns=["grupo", "classificador", "n_colunas", "ba_media", "ba_desvio"])


def test_decide_empate_vence_o_mais_simples():
    s = _summary([("todos", "svm", 30, 0.90, 0.05), ("geo", "svm", 13, 0.88, 0.05),
                  ("geo", "rf", 13, 0.87, 0.04), ("int", "rf", 7, 0.70, 0.05)])
    win, tied = C.decide(s)
    assert set(tied.grupo + tied.classificador) == {"todossvm", "geosvm", "georf"}
    assert (win.grupo, win.classificador) == ("geo", "rf")    # menos colunas; RF antes de SVM


def test_decide_sem_empate_fica_o_melhor():
    s = _summary([("todos", "svm", 30, 0.95, 0.01), ("geo", "rf", 13, 0.80, 0.02)])
    assert C.decide(s)[0].grupo == "todos"


def test_beats_reference_pareado():
    idx = pd.Index(range(10))
    ref = pd.Series(np.full(10, 0.90), idx)
    assert C.beats_reference(pd.Series(np.linspace(0.94, 0.96, 10), idx), ref)[0]
    assert not C.beats_reference(pd.Series(np.r_[np.full(5, 0.99), np.full(5, 0.84)], idx), ref)[0]


def test_summarize_ordena_pela_ba():
    runs = pd.DataFrame({"grupo": ["a", "a", "b", "b"], "classificador": "rf", "n_colunas": [1, 1, 2, 2],
                         "balanced_accuracy": [0.6, 0.7, 0.9, 0.8], "f1": 0.5, "roc_auc": 0.5})
    s = C.summarize(runs)
    assert list(s.grupo) == ["b", "a"] and s.ba_media.iloc[0] == pytest.approx(0.85)
