"""Classificação (Fase 9): validação cruzada com os folds da Fase 2 e a regra de decisão do config.

Tudo que aprende fica dentro de cada rodada: o StandardScaler mora no Pipeline do SVM (senão a média
e o desvio do fold de teste vazariam) e os hiperparâmetros saem de um GridSearchCV só no treino.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

CLASSIFIERS = ("rf", "svm")


def select_columns(columns: list[str], spec: list[str]) -> list[str]:
    """Colunas de um grupo: item terminado em "_" é um prefixo (pre_, geo_...); senão, nome exato."""
    out = []
    for item in spec:
        hit = [c for c in columns if c.startswith(item)] if item.endswith("_") else [item]
        missing = [c for c in hit if c not in columns]
        if not hit or missing:
            raise KeyError(f"grupo sem coluna correspondente: {item}")
        out += [c for c in hit if c not in out]
    return out


def make_model(name: str, cfg: dict, seed: int) -> GridSearchCV:
    """SVM RBF ou Random Forest, com a grade do config e o GridSearchCV interno (só no treino)."""
    inner = StratifiedKFold(cfg["inner_folds"], shuffle=True, random_state=seed)
    if name == "svm":
        est = Pipeline([("scale", StandardScaler()),
                        ("clf", SVC(kernel="rbf", class_weight="balanced", random_state=seed))])
        grid = {"clf__C": cfg["svm"]["C"], "clf__gamma": cfg["svm"]["gamma"]}
    elif name == "rf":
        est = RandomForestClassifier(n_estimators=cfg["rf"]["n_estimators"], class_weight="balanced",
                                     random_state=seed, n_jobs=1)
        grid = {"max_depth": cfg["rf"]["max_depth"], "min_samples_leaf": cfg["rf"]["min_samples_leaf"]}
    else:
        raise ValueError(name)
    return GridSearchCV(est, grid, cv=inner, scoring="balanced_accuracy", n_jobs=-1)   # paraleliza a grade


def scores(model, X: np.ndarray) -> np.ndarray:
    """Pontuação para a ROC-AUC: decision_function no SVM, predict_proba na RF. No binário, uma
    coluna (a da classe 1); no multiclasse, uma coluna por classe (um-contra-todos)."""
    best = model.best_estimator_ if hasattr(model, "best_estimator_") else model
    s = best.decision_function(X) if isinstance(best, Pipeline) else best.predict_proba(X)
    if s.ndim == 2 and s.shape[1] == 2:
        return s[:, 1]
    return s


def metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray | None, labels: list) -> dict[str, float]:
    """F1 (positiva = 1 no binário; macro no multiclasse), balanced accuracy e ROC-AUC."""
    binary = len(labels) == 2
    out = {"balanced_accuracy": balanced_accuracy_score(y, pred),
           "f1": f1_score(y, pred, average="binary" if binary else "macro", labels=labels, zero_division=0)}
    if score is None or len(np.unique(y)) < 2:
        out["roc_auc"] = np.nan
    elif binary:
        out["roc_auc"] = roc_auc_score(y, score)
    else:
        # macro um-contra-todos: média, entre as classes presentes, da AUC da coluna de cada classe
        # (mesma definição do multi_class="ovr" do scikit-learn, sem exigir probabilidades)
        aucs = [roc_auc_score(y == c, score[:, i]) for i, c in enumerate(labels) if 0 < (y == c).sum() < len(y)]
        out["roc_auc"] = float(np.mean(aucs)) if aucs else np.nan
    return out


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Média e desvio por (grupo, classificador) nas rodadas, com o nº de colunas."""
    agg = runs.groupby(["grupo", "classificador"]).agg(
        n_colunas=("n_colunas", "first"),
        ba_media=("balanced_accuracy", "mean"), ba_desvio=("balanced_accuracy", "std"),
        f1_media=("f1", "mean"), f1_desvio=("f1", "std"),
        auc_media=("roc_auc", "mean"), auc_desvio=("roc_auc", "std")).reset_index()
    return agg.sort_values("ba_media", ascending=False).reset_index(drop=True)


def decide(summary: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Regra do config: melhor média de BA; empatam os que ficam a menos de um desvio (o do melhor);
    entre os empatados, menos colunas e depois RF antes de SVM. Devolve o vencedor e os empatados."""
    best = summary.loc[summary.ba_media.idxmax()]
    tied = summary[summary.ba_media > best.ba_media - best.ba_desvio].copy()
    tied["ordem_clf"] = tied.classificador.map({"rf": 0, "svm": 1}).fillna(2)
    tied = tied.sort_values(["n_colunas", "ordem_clf", "ba_media"], ascending=[True, True, False])
    return tied.iloc[0].drop("ordem_clf"), tied.drop(columns="ordem_clf")


def beats_reference(model_ba: pd.Series, ref_ba: pd.Series) -> tuple[bool, float, float]:
    """Diferença pareada rodada a rodada (mesmo índice): adota se a média passa do próprio desvio."""
    d = (model_ba - ref_ba.reindex(model_ba.index)).dropna()
    return bool(d.mean() > d.std()), float(d.mean()), float(d.std())


def confusion(y: np.ndarray, pred: np.ndarray, labels: list) -> np.ndarray:
    return confusion_matrix(y, pred, labels=labels)


def permutation(model, X: np.ndarray, y: np.ndarray, repeats: int, seed: int) -> np.ndarray:
    """Queda média de balanced accuracy ao embaralhar cada coluna no fold de teste."""
    r = permutation_importance(model, X, y, scoring="balanced_accuracy", n_repeats=repeats,
                               random_state=seed, n_jobs=1)
    return r.importances_mean


def cross_validate(task: str, data: pd.DataFrame, folds: pd.DataFrame, cfg: dict, labels: list,
                   imp_group: str | None = None, groups: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Todas as rodadas de uma tarefa com os folds da Fase 2 (formato longo: sample_id, seed, fold).

    data: uma linha por imagem (índice = sample_id), com a coluna y e os atributos. Só as imagens
    de `data` entram (na tarefa tipo, só as defeituosas detectadas). groups: {nome: [prefixos ou
    colunas]}; por padrão, cfg["task_groups"][task]. A importância por permutação é medida na RF do
    grupo `imp_group`, no fold de teste. Devolve (métricas por rodada, predições, importância).
    """
    spec = groups if groups is not None else cfg["task_groups"][task]
    groups = {g: select_columns(list(data.columns), sp) for g, sp in spec.items()}
    runs, preds, imps = [], [], []
    rounds = list(folds.groupby(["seed", "fold"]))
    for (seed, k), part in tqdm(rounds, desc=task):
        test_ids = part.sample_id[part.sample_id.isin(data.index)]
        train_ids = folds[(folds.seed == seed) & (folds.fold != k) & folds.sample_id.isin(data.index)].sample_id
        tr, te = data.loc[train_ids], data.loc[test_ids]
        for g, cols in groups.items():
            for name in CLASSIFIERS:
                model = make_model(name, cfg, seed).fit(tr[cols].to_numpy(), tr.y.to_numpy())
                assert list(model.best_estimator_.classes_) == labels
                X = te[cols].to_numpy()
                pred = model.predict(X)
                runs.append({"tarefa": task, "grupo": g, "classificador": name, "n_colunas": len(cols),
                             "seed": seed, "fold": k, **metrics(te.y.to_numpy(), pred, scores(model, X), labels),
                             "melhores_params": str(model.best_params_)})
                preds += [{"tarefa": task, "grupo": g, "classificador": name, "seed": seed, "sample_id": s,
                           "real": r, "previsto": p} for s, r, p in zip(te.index, te.y, pred)]
                if name == "rf" and g == imp_group:
                    imp = permutation(model, X, te.y.to_numpy(), cfg["permutation_repeats"], seed)
                    imps += [{"tarefa": task, "seed": seed, "fold": k, "atributo": c, "queda_ba": v}
                             for c, v in zip(cols, imp)]
    return pd.DataFrame(runs), pd.DataFrame(preds), pd.DataFrame(imps)
