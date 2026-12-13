"""Fase 10 — análise de erros e gargalos (Experimento 5): onde e por que o pipeline erra.

Uso (da raiz do repositório, com o ambiente do lock ativado; precisa das saídas das Fases 1, 2, 5a,
6c, 8 e 9). Leva uns 15 minutos (a ablação refaz o pipeline 10 vezes; o oráculo refaz a validação
cruzada):

    python scripts/run_fase10.py

Só MEDE, na avaliação, como registro (config.yaml, seção `analysis`). Quatro partes:
  1. por tipo de defeito: Dice, IoU, precisão, recall e taxa de detecção da máscara final, cruzados
     com área, contraste e posição medidos na máscara verdadeira (Fase 1); boas do treino × do teste;
  2. galeria de erros: imagem, mapa z, máscara depois da histerese, depois da morfologia, final e GT;
  3. ablação: retira uma etapa por vez (limiares recalibrados) -> Δ Dice e Δ da regra trivial;
  4. oráculo e rastreio: atributos na máscara verdadeira com o protocolo da Fase 9; para cada erro,
     se ele nasce na segmentação ou na classificação.

Saídas em results/fase10/: por_imagem.csv, por_tipo.csv, ablacao.csv, oraculo_rodadas.csv,
oraculo_resumo.csv, rastreio_tipo.csv, galeria_erros.png, ablacao.png, resumo.txt
"""

from __future__ import annotations

import copy
import dataclasses
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from tqdm import tqdm

from pdi_defeitos import classify as C
from pdi_defeitos import features as F
from pdi_defeitos import metrics, viz
from pdi_defeitos.config import load_config
from pdi_defeitos.pipeline import anomaly_maps, final_masks, load_dataset
from pdi_defeitos.reference import zone_map

TYPES = ["broken_large", "broken_small", "contamination"]


def load_zones(ds, cfg):
    zt = pd.read_csv(cfg["root"] / "results" / "fase5a" / "zonas.csv")
    return zone_map(ds.roi.shape, ds.target, zt.r_fim_px.iloc[:-1].tolist())


def per_image(ds, final: dict, ids: list[str]) -> pd.DataFrame:
    part = ds.part.set_index("sample_id")
    rows = []
    for s in ids:
        m = metrics.image_metrics(final[s], ds.aligned_gt(s), ds.roi)
        rows.append({"sample_id": s, "defect_type": part.loc[s, "defect_type"], "split": part.loc[s, "split"],
                     "label": int(part.loc[s, "label"]), "marcada": int(final[s].any()), **m})
    return pd.DataFrame(rows)


def trivial_scores(df: pd.DataFrame) -> dict[str, float]:
    """A regra "defeituosa se a máscara final não está vazia" na avaliação inteira (não aprende nada)."""
    r = C.metrics(df.label.to_numpy(), df.marcada.to_numpy(), df.marcada.to_numpy().astype(float), [0, 1])
    return {"ba_trivial": r["balanced_accuracy"], "f1_trivial": r["f1"]}


def ablation_row(name: str, ds, cfg, ids: list[str], **opts) -> dict:
    """Refaz o pipeline inteiro com uma etapa a menos e mede a avaliação."""
    zones = load_zones(ds, cfg)
    cal = ds.ids("calibration")
    am = anomaly_maps(ds, cfg, cal + ids, use_denoise=opts.get("use_denoise", True),
                      use_edges=opts.get("use_edges", True))
    _, final = final_masks(ds, cfg, {s: am.z[s] for s in ids}, [am.z[s] for s in cal],
                           None if opts.get("no_zones") else zones, percentiles=opts.get("percentiles"),
                           use_hysteresis=opts.get("use_hysteresis", True),
                           use_morphology=opts.get("use_morphology", True),
                           use_thin_arcs=opts.get("use_thin_arcs", True))
    df = per_image(ds, final, ids)
    bad, good = df[df.label == 1], df[df.label == 0]
    roi_px = (ds.roi > 0).sum()
    return {"variante": name, "dice": bad.dice.mean(),
            **{f"dice_{t}": bad[bad.defect_type == t].dice.mean() for t in TYPES},
            "boas_limpas": int((good.marcada == 0).sum()), "defeituosas_vazias": int((bad.marcada == 0).sum()),
            "fp_pixels_boas_pct": 100 * good.fp.sum() / (len(good) * roi_px), **trivial_scores(df)}


def oracle_features(ds, cfg, am, pre, ids: list[str], seed: int) -> pd.DataFrame:
    """Atributos da Fase 8 na máscara VERDADEIRA. Nas boas, a máscara de uma defeituosa sorteada
    (na mesma posição da garrafa): a pergunta é se intensidade e textura reconhecem o defeito
    quando a localização é perfeita."""
    fc, pl = cfg["features"], cfg["pipeline"]
    q = tuple(cfg["thin_arc_filter"]["quantiles"])
    zones = load_zones(ds, cfg)
    part = ds.part.set_index("sample_id", drop=False)
    bad = [s for s in ids if part.loc[s, "label"] == 1]
    rng = np.random.default_rng(seed)
    donor = {s: (s if part.loc[s, "label"] == 1 else bad[rng.integers(len(bad))]) for s in ids}
    size, sigma = cfg["image"]["size"], pl["denoise"]["sigma"]
    ref_ab = [F.lab_ab(ds, part.loc[s], size, sigma) for s in ds.ids("reference")]
    mu_a, mu_b = np.mean([a for a, _ in ref_ab], axis=0), np.mean([b for _, b in ref_ab], axis=0)
    rows = []
    for s in tqdm(ids, desc="oráculo: atributos"):
        a, b = F.lab_ab(ds, part.loc[s], size, sigma)
        raw = np.clip(np.round(ds.aligned(ds.gray[s], s)), 0, 255).astype(np.uint8)
        gt = (ds.aligned_gt(donor[s]) > 0) & (ds.roi > 0)
        f = F.image_features(gt, pre[s], am.z[s], diff=am.images[s] - am.model.mean, da=a - mu_a, db=b - mu_b,
                             raw=raw, grad_diff=am.grads[s] - am.gmodel.mean, roi=ds.roi, zones=zones,
                             center=ds.target, radius=ds.radius, q=q, fc=fc)
        rows.append({"sample_id": s, "label": int(part.loc[s, "label"]), "defect_type": part.loc[s, "defect_type"],
                     "mascara_de": donor[s], **f})
    return pd.DataFrame(rows).set_index("sample_id")


def main() -> int:
    warnings.filterwarnings("ignore", category=UserWarning)
    cfg = load_config()
    ac, root = cfg["analysis"], cfg["root"]
    out_dir = root / "results" / "fase10"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["Fase 10 — análise de erros e gargalos (só a avaliação, como registro)", ""]

    ds = load_dataset(cfg)
    zones = load_zones(ds, cfg)
    ev, cal = ds.ids("evaluation"), ds.ids("calibration")
    am = anomaly_maps(ds, cfg, cal + ev)
    z, cz = {s: am.z[s] for s in ev}, [am.z[s] for s in cal]
    pre, final = final_masks(ds, cfg, z, cz, zones)
    _, morph = final_masks(ds, cfg, z, cz, zones, use_thin_arcs=False)

    # --- 1. Por tipo -----------------------------------------------------------------------------
    df = per_image(ds, final, ev)
    ref6c = pd.read_csv(root / "results" / "fase6c" / "metricas_por_imagem.csv")
    ref6c = ref6c[(ref6c.variante == "Fase 6c") & ref6c.sample_id.isin(ev)].set_index("sample_id")
    if not (df.set_index("sample_id").loc[ref6c.index, ["tp", "fp", "fn"]].to_numpy() ==
            ref6c[["tp", "fp", "fn"]].to_numpy()).all():
        raise RuntimeError("máscara final diferente da Fase 6c")
    f1 = pd.read_csv(root / "results" / "fase1" / "amostras.csv").set_index("sample_id")
    df = df.join(f1[["area_px", "radial_pos", "dL", "dab"]], on="sample_id")
    df["pre_z_max"] = [float(am.z[s][pre[s] > 0].max()) if pre[s].any() else 0.0 for s in df.sample_id]
    df["delta_brilho"] = [float((am.images[s] - am.model.mean)[ds.roi > 0].mean()) for s in df.sample_id]
    df.to_csv(out_dir / "por_imagem.csv", index=False, float_format="%.4f", lineterminator="\n")
    bad = df[df.label == 1].copy()
    bad["detectada"] = (bad.tp > 0).astype(int)
    by_type = bad.groupby("defect_type").agg(
        n=("sample_id", "size"), dice=("dice", "mean"), iou=("iou", "mean"), precisao=("precision", "mean"),
        recall=("recall", "mean"), deteccao=("detectada", "mean"), vazias=("marcada", lambda m: int((m == 0).sum())),
        area_gt_mediana=("area_px", "median"), contraste_dL_mediano=("dL", "median"))
    by_type.loc["todas"] = [len(bad), bad.dice.mean(), bad.iou.mean(), bad.precision.mean(), bad.recall.mean(),
                            bad.detectada.mean(), int((bad.marcada == 0).sum()), bad.area_px.median(), bad.dL.median()]
    by_type.to_csv(out_dir / "por_tipo.csv", float_format="%.4f", lineterminator="\n")
    lines += ["1. Por tipo de defeito (máscara final da 6c, 54 defeituosas)", by_type.round(3).to_string(), ""]
    for col, nome in [("area_px", "área da GT"), ("dL", "contraste ΔL"), ("radial_pos", "posição radial")]:
        rho, p = spearmanr(bad[col], bad.dice)
        lines.append(f"  Spearman Dice × {nome}: {rho:+.2f} (p = {p:.3f})")
    bad["faixa_area"] = pd.qcut(bad.area_px, 3, labels=["pequena", "média", "grande"])
    lines += ["  Dice por terço de área: " + ", ".join(f"{k} {v:.2f}" for k, v in
                                                     bad.groupby("faixa_area", observed=True).dice.mean().items()), ""]
    good = df[df.label == 0]
    roi_px = (ds.roi > 0).sum()
    lines.append("  Boas por sessão de fotos (split do MVTec):")
    for sp, g in good.groupby("split"):
        lines.append(f"    {sp}: {len(g)} boas, {int(g.marcada.sum())} marcadas, pixels marcados "
                     f"{100 * g.fp.sum() / (len(g) * roi_px):.2f}%, brilho médio − garrafa média "
                     f"{g.delta_brilho.mean():+.2f} níveis, z máx. antes da limpeza (mediana) {g.pre_z_max.median():.2f}")
    lines.append("")

    # --- 2. Galeria -----------------------------------------------------------------------------
    fn = bad[bad.marcada == 0].sample_id.tolist()
    fp = good[good.marcada == 1].sample_id.tolist()
    dark = (bad[(bad.defect_type == "broken_large") & (bad.detectada == 1)]
            .nsmallest(ac["gallery_dark_part"], "recall").sample_id.tolist())
    cases = [(s, "FN") for s in fn] + [(s, "FP") for s in fp] + [(s, "parte escura") for s in dark]
    rows, titles = [], []
    for s, kind in cases:
        rows.append([am.images[s], am.z[s], pre[s], morph[s], final[s], ds.aligned_gt(s)])
        r = df.set_index("sample_id").loc[s]
        titles.append(f"{s.split('/', 1)[1]} — {kind}\nz máx. {r.pre_z_max:.1f}"
                      + (f", recall {r.recall:.2f}" if r.label == 1 else ""))
    fig = viz.panel_grid(rows, titles, ["imagem alinhada", "mapa z", "depois da histerese",
                                        "depois da morfologia", "final (6c)", "máscara verdadeira"],
                         cmaps=["gray", "magma", "gray", "gray", "gray", "gray"], vmax=[255, 15, 1, 1, 1, 1])
    fig.savefig(out_dir / "galeria_erros.png", dpi=80)
    lines += ["2. Galeria (galeria_erros.png):", f"  FN (máscara final vazia): {fn}", f"  FP (boas marcadas): {fp}",
              f"  Parte escura (quebras grandes detectadas com menor recall): {dark}", ""]
    for s, kind in cases:
        r = df.set_index("sample_id").loc[s]
        extra = (f"recall {r.recall:.2f}, precisão {r.precision:.2f}, área GT {r.area_px:.0f} px, ΔL {r.dL:+.1f}"
                 if r.label == 1 else f"{int(r.fp)} px marcados, brilho {r.delta_brilho:+.1f}")
        lines.append(f"  {s} ({kind}): z máx. antes da limpeza {r.pre_z_max:.2f}; "
                     f"histerese {int(pre[s].sum())} px -> morfologia {int(morph[s].sum())} px -> final "
                     f"{int(final[s].sum())} px; {extra}")
    lines.append("")

    # --- 3. Ablação -----------------------------------------------------------------------------
    variants = {"atual": {}, "sem_gaussiano": {"use_denoise": False}, "sem_sobel": {"use_edges": False},
                "sem_zonas": {"no_zones": True, "percentiles": {"high": 99.5, "low": 98.0}},
                "percentis_unicos": {"percentiles": {"high": 99.5, "low": 98.0}},
                "sem_histerese": {"use_hysteresis": False}, "sem_morfologia": {"use_morphology": False},
                "sem_filtro_arcos": {"use_thin_arcs": False},
                "sem_limpeza": {"use_morphology": False, "use_thin_arcs": False}}
    abl = []
    for name, opts in tqdm(variants.items(), desc="ablação"):
        abl.append(ablation_row(name, ds, cfg, ev, **opts))
    ds_na = dataclasses.replace(ds, shift={s: (0.0, 0.0) for s in ds.shift})
    abl.append(ablation_row("sem_alinhamento", ds_na, cfg, ev))
    cfg_otsu = copy.deepcopy(cfg)
    cfg_otsu["pipeline"]["center"] = "otsu"
    abl.append(ablation_row("centro_otsu", load_dataset(cfg_otsu), cfg_otsu, ev))
    abl = pd.DataFrame(abl).set_index("variante")
    base = abl.loc["atual"]
    for c in ["dice", "ba_trivial", "f1_trivial"]:
        abl[f"delta_{c}"] = abl[c] - base[c]
    order = ["atual"] + list(ac["ablation"])
    abl = abl.loc[order]
    abl.insert(0, "o_que_muda", ["pipeline atual (Fase 6c)"] + [ac["ablation"][k] for k in order[1:]])
    abl.to_csv(out_dir / "ablacao.csv", float_format="%.4f", lineterminator="\n")
    show = ["dice", "delta_dice", "boas_limpas", "defeituosas_vazias", "fp_pixels_boas_pct", "ba_trivial",
            "delta_ba_trivial", "f1_trivial"]
    lines += ["3. Ablação (uma etapa a menos por vez; avaliação: 54 defeituosas, 79 boas)",
              abl[show].round(3).to_string(), ""]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    a = abl.drop("atual")
    for ax, col, title in [(axes[0], "delta_dice", "Δ Dice nas defeituosas"),
                           (axes[1], "delta_ba_trivial", "Δ balanced accuracy (boa × defeituosa)")]:
        ax.barh(a.index, a[col], color=np.where(a[col] < 0, "#E45756", "#54A24B"))
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(title + "\nao retirar cada etapa")
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_dir / "ablacao.png", dpi=110)

    # --- 4. Oráculo e rastreio ------------------------------------------------------------------
    folds = pd.read_csv(root / "results" / "fase2" / "folds.csv")
    orc = oracle_features(ds, cfg, am, pre, ev, ac["oracle_seed"])
    runs = []
    data_b = orc.assign(y=orc.label)
    rb, _, _ = C.cross_validate("binario", data_b, folds, cfg["classification"], [0, 1],
                                groups=ac["oracle_groups"]["binario"])
    data_t = orc[orc.label == 1].assign(y=lambda d: d.defect_type)
    rt, _, _ = C.cross_validate("tipo", data_t, folds, cfg["classification"], TYPES,
                                groups=ac["oracle_groups"]["tipo"])
    runs = pd.concat([rb, rt], ignore_index=True)
    runs.to_csv(out_dir / "oraculo_rodadas.csv", index=False, float_format="%.5f", lineterminator="\n")
    f9 = pd.read_csv(root / "results" / "fase9" / "resumo.csv")
    summ = []
    for task in ["binario", "tipo"]:
        s = C.summarize(runs[runs.tarefa == task]).assign(tarefa=task)
        s = s.merge(f9[f9.tarefa == task][["grupo", "classificador", "ba_media", "ba_desvio"]]
                    .rename(columns={"ba_media": "ba_fase9", "ba_desvio": "ba_desvio_fase9"}),
                    on=["grupo", "classificador"], how="left")
        summ.append(s)
    summ = pd.concat(summ, ignore_index=True)
    summ.to_csv(out_dir / "oraculo_resumo.csv", index=False, float_format="%.4f", lineterminator="\n")
    lines += ["4. Oráculo (atributos na máscara verdadeira; protocolo da Fase 9; tipo: todas as 54 defeituosas)",
              summ[["tarefa", "grupo", "classificador", "ba_media", "ba_desvio", "ba_fase9", "ba_desvio_fase9"]]
              .round(3).to_string(index=False), ""]

    # Rastreio dos erros de tipo do modelo adotado na Fase 9 (área + posição, RF)
    p9 = pd.read_csv(root / "results" / "fase9" / "predicoes.csv")
    p9 = p9[(p9.tarefa == "tipo") & (p9.grupo == "area_posicao") & (p9.classificador == "rf")]
    err = (p9.assign(erro=p9.real != p9.previsto).groupby("sample_id")
           .agg(real=("real", "first"), erros=("erro", "sum"),
                previsto_mais_comum=("previsto", lambda x: x.mode().iloc[0])))
    err = err[err.erros >= 3].join(df.set_index("sample_id")[["dice", "recall", "precision", "area_px"]])
    err["origem"] = np.where(err.recall < 0.5, "segmentação (recall < 0,5)", "classificação (bem segmentada)")
    err.to_csv(out_dir / "rastreio_tipo.csv", float_format="%.3f", lineterminator="\n")
    lines += ["Rastreio: binário — os FN da regra trivial são todos de segmentação (máscara final vazia): "
              f"{fn}.", "Rastreio: tipo — imagens que o modelo adotado (área + posição, RF) erra em 3 ou mais "
              "das 5 sementes:", err.round(2).to_string(), ""]

    (out_dir / "resumo.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaídas em {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
