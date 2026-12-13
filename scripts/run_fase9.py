"""Fase 9 — classificação: Experimentos 3 (grupos de atributos) e 4 (SVM × Random Forest).

Uso (da raiz do repositório, com o ambiente do lock ativado; precisa de results/fase8/atributos.csv
e results/fase2/folds.csv). Leva alguns minutos:

    python scripts/run_fase9.py

A regra de decisão está no config.yaml, seção `classification`, e foi commitada antes deste script
rodar. Só o papel "evaluation" é usado, com os folds da Fase 2 (5 folds × 5 sementes = 25 rodadas).

Duas tarefas:
  binario  boa × defeituosa, nas 133 imagens. Referência: a regra trivial "defeituosa se a máscara
           final não está vazia" (o pipeline de PDI sozinho). O classificador vê todas as imagens,
           inclusive as de máscara vazia, e pode recuperar defeitos que a limpeza apagou.
  tipo     broken_large × broken_small × contamination, só nas defeituosas com máscara final não
           vazia (duas etapas: a segmentação decide boa × defeituosa, o classificador decide o tipo).

Saídas em results/fase9/: rodadas.csv (métricas por rodada), resumo.csv (média ± desvio),
predicoes.csv (predição de cada imagem em cada rodada), importancia.csv (permutação, RF com todos os
atributos), matriz_confusao_tipo.csv, casos_dificeis.csv, decisao.txt, resumo.png
"""

from __future__ import annotations

import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from pdi_defeitos import classify as C
from pdi_defeitos.config import load_config

TYPES = ["broken_large", "broken_small", "contamination"]


def trivial_runs(data: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """A regra "defeituosa se a máscara final não está vazia", medida nos mesmos folds de teste."""
    rows = []
    for (seed, k), part in folds.groupby(["seed", "fold"]):
        d = data.loc[part.sample_id]
        pred = 1 - d.geo_mascara_vazia.to_numpy().astype(int)
        m = C.metrics(d.y.to_numpy(), pred, pred.astype(float), [0, 1])
        rows.append({"tarefa": "binario", "grupo": "trivial", "classificador": "regra", "n_colunas": 1,
                     "seed": seed, "fold": k, **m})
    return pd.DataFrame(rows)


def run_task(task: str, data: pd.DataFrame, folds: pd.DataFrame, cfg: dict, labels: list,
             imp_group: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Todas as rodadas de uma tarefa: (métricas por rodada, predições por imagem, importância)."""
    groups = {g: C.select_columns(list(data.columns), spec) for g, spec in cfg["task_groups"][task].items()}
    runs, preds, imps = [], [], []
    rounds = list(folds.groupby(["seed", "fold"]))
    for (seed, k), part in tqdm(rounds, desc=task):
        test_ids = part.sample_id[part.sample_id.isin(data.index)]
        train_ids = folds[(folds.seed == seed) & (folds.fold != k) & folds.sample_id.isin(data.index)].sample_id
        tr, te = data.loc[train_ids], data.loc[test_ids]
        for g, cols in groups.items():
            for name in C.CLASSIFIERS:
                model = C.make_model(name, cfg, seed).fit(tr[cols].to_numpy(), tr.y.to_numpy())
                assert list(model.best_estimator_.classes_) == labels
                X = te[cols].to_numpy()
                pred = model.predict(X)
                runs.append({"tarefa": task, "grupo": g, "classificador": name, "n_colunas": len(cols),
                             "seed": seed, "fold": k, **C.metrics(te.y.to_numpy(), pred, C.scores(model, X), labels),
                             "melhores_params": str(model.best_params_)})
                preds += [{"tarefa": task, "grupo": g, "classificador": name, "seed": seed, "sample_id": s,
                           "real": r, "previsto": p} for s, r, p in zip(te.index, te.y, pred)]
                if name == "rf" and g == imp_group:
                    imp = C.permutation(model, X, te.y.to_numpy(), cfg["permutation_repeats"], seed)
                    imps += [{"tarefa": task, "seed": seed, "fold": k, "atributo": c, "queda_ba": v}
                             for c, v in zip(cols, imp)]
    return pd.DataFrame(runs), pd.DataFrame(preds), pd.DataFrame(imps)


def fmt(r) -> str:
    return (f"{r.grupo}/{r.classificador} ({int(r.n_colunas)} col.): BA {r.ba_media:.3f} ± {r.ba_desvio:.3f}, "
            f"F1 {r.f1_media:.3f} ± {r.f1_desvio:.3f}, AUC {r.auc_media:.3f} ± {r.auc_desvio:.3f}")


def main() -> int:
    warnings.filterwarnings("ignore", category=UserWarning)
    cfg_all = load_config()
    cfg = cfg_all["classification"]
    root = cfg_all["root"]
    out_dir = root / "results" / "fase9"
    out_dir.mkdir(parents=True, exist_ok=True)

    feats = pd.read_csv(root / "results" / "fase8" / "atributos.csv")
    feats = feats[feats.role == "evaluation"].set_index("sample_id")
    folds = pd.read_csv(root / "results" / "fase2" / "folds.csv")
    if set(folds.sample_id) != set(feats.index):
        raise RuntimeError("os folds da Fase 2 não cobrem exatamente as 133 imagens de avaliação")

    # --- Binário ------------------------------------------------------------------------------
    binario = feats.assign(y=feats.label.astype(int))          # label: 0 = boa, 1 = defeituosa
    runs_b, preds_b, imp_b = run_task("binario", binario, folds, cfg, [0, 1], "todos")
    triv = trivial_runs(binario, folds)
    # --- Tipo (duas etapas: só as defeituosas detectadas) ---------------------------------------
    tipo = feats[(feats.label == 1) & (feats.geo_mascara_vazia == 0)].assign(y=lambda d: d.defect_type)
    runs_t, preds_t, imp_t = run_task("tipo", tipo, folds, cfg, TYPES, "todos")

    runs = pd.concat([triv, runs_b, runs_t], ignore_index=True)
    runs.to_csv(out_dir / "rodadas.csv", index=False, float_format="%.5f", lineterminator="\n")
    preds = pd.concat([preds_b, preds_t], ignore_index=True)
    preds.to_csv(out_dir / "predicoes.csv", index=False, lineterminator="\n")
    imp = pd.concat([imp_b, imp_t], ignore_index=True)
    imp_sum = (imp.groupby(["tarefa", "atributo"]).queda_ba.agg(["mean", "std"]).reset_index()
               .rename(columns={"mean": "queda_ba_media", "std": "queda_ba_desvio"})
               .sort_values(["tarefa", "queda_ba_media"], ascending=[True, False]))
    imp_sum.to_csv(out_dir / "importancia.csv", index=False, float_format="%.4f", lineterminator="\n")

    # --- Resumo e decisão -----------------------------------------------------------------------
    summaries, lines = [], ["Fase 9 — classificação (regra em config.yaml, seção classification)",
                            "25 rodadas (folds da Fase 2), só a avaliação. Média ± desvio entre rodadas.", ""]
    key = ["seed", "fold"]
    for task in ["binario", "tipo"]:
        r = runs[runs.tarefa == task]
        s = C.summarize(r).assign(tarefa=task)
        summaries.append(s)
        win, tied = C.decide(s[s.classificador != "regra"])
        lines += [f"== Tarefa: {task} ==", *[fmt(x) for x in s.itertuples()], "",
                  "Empatados com o melhor (a menos de um desvio): "
                  + ", ".join(f"{t.grupo}/{t.classificador}" for t in tied.itertuples()),
                  f"Vencedor pela regra (menos colunas, depois RF): {win.grupo}/{win.classificador}"]
        if task == "binario":
            wr = r[(r.grupo == win.grupo) & (r.classificador == win.classificador)].set_index(key).balanced_accuracy
            tr = r[r.grupo == "trivial"].set_index(key).balanced_accuracy
            ok, mean, sd = C.beats_reference(wr, tr)
            lines.append(f"Contra a regra trivial (pareado): diferença de BA {mean:+.3f} ± {sd:.3f} -> "
                         + ("ADOTA o classificador." if ok else
                            "fica a REGRA TRIVIAL: a segmentação já resolve o binário."))
            final_b = (win.grupo, win.classificador)
        else:
            final_t = (win.grupo, win.classificador)
        lines.append("")
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(out_dir / "resumo.csv", index=False, float_format="%.4f", lineterminator="\n")

    # Matriz de confusão do tipo (vencedor, somada nas 5 sementes: cada imagem aparece 5 vezes)
    pt = preds_t[(preds_t.grupo == final_t[0]) & (preds_t.classificador == final_t[1])]
    cm = pd.DataFrame(C.confusion(pt.real.to_numpy(), pt.previsto.to_numpy(), TYPES),
                      index=[f"real_{t}" for t in TYPES], columns=[f"prev_{t}" for t in TYPES])
    cm.to_csv(out_dir / "matriz_confusao_tipo.csv", lineterminator="\n")
    lines += [f"Matriz de confusão do tipo ({final_t[0]}/{final_t[1]}, 5 sementes somadas):", cm.to_string(), ""]

    # Casos difíceis do binário: os que a regra trivial erra, e quantas vezes o classificador acerta
    hard = binario[((binario.y == 1) & (binario.geo_mascara_vazia == 1)) |
                   ((binario.y == 0) & (binario.geo_mascara_vazia == 0))]
    rows = []
    for s in hard.index:
        row = {"sample_id": s, "real": "defeituosa" if binario.y[s] else "boa",
               "trivial_acerta": False}
        for g, c in {("todos", "rf"), ("todos", "svm"), ("pre", "rf"), final_b}:
            p = preds_b[(preds_b.sample_id == s) & (preds_b.grupo == g) & (preds_b.classificador == c)]
            row[f"acertos_{g}_{c}"] = f"{int((p.real == p.previsto).sum())}/{len(p)}"
        rows.append(row)
    hard_df = pd.DataFrame(rows).sort_values("sample_id")
    hard_df.to_csv(out_dir / "casos_dificeis.csv", index=False, lineterminator="\n")
    lines += ["Casos que a regra trivial erra (acertos do classificador nas 5 sementes):", hard_df.to_string(index=False), ""]
    top = imp_sum.groupby("tarefa").head(8)
    lines += ["Importância por permutação (RF com todos os atributos; queda média de BA):", top.to_string(index=False)]
    (out_dir / "decisao.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Figura: BA por grupo e classificador
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, task in zip(axes, ["binario", "tipo"]):
        s = summary[summary.tarefa == task].sort_values("ba_media")
        names = s.grupo + "/" + s.classificador
        ax.barh(names, s.ba_media, xerr=s.ba_desvio, color=np.where(s.classificador == "rf", "#4C78A8",
                np.where(s.classificador == "svm", "#F58518", "#999999")))
        ax.set_xlim(0.3 if task == "tipo" else 0.5, 1.0)
        ax.set_xlabel("balanced accuracy (média ± desvio, 25 rodadas)")
        ax.set_title("boa × defeituosa" if task == "binario" else "tipo de defeito (detectadas)")
    fig.tight_layout()
    fig.savefig(out_dir / "resumo.png", dpi=110)

    print("\n".join(lines))
    print(f"\nSaídas em {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
