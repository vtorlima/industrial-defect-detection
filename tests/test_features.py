"""Atributos da Fase 8 em máscaras sintéticas de geometria conhecida (sem o dataset)."""

import cv2
import numpy as np
import pytest

from pdi_defeitos import features as F

SIZE, C, RAD = 128, (64.0, 64.0), 50.0
Q = (10, 90)


def disk_mask(cx, cy, r):
    m = np.zeros((SIZE, SIZE), np.uint8)
    cv2.circle(m, (int(cx), int(cy)), int(r), 1, -1)
    return m > 0


def annular_sector(r0, r1, a0_deg, a1_deg):
    """Pedaço de anel entre os raios r0 e r1 e os ângulos a0 e a1 (graus, a partir de +x)."""
    yy, xx = np.mgrid[:SIZE, :SIZE]
    r = np.hypot(xx - C[0], yy - C[1])
    a = np.degrees(np.arctan2(yy - C[1], xx - C[0])) % 360
    return (r >= r0) & (r <= r1) & (a >= a0_deg) & (a <= a1_deg)


def rect_mask(x0, y0, x1, y1):
    m = np.zeros((SIZE, SIZE), bool)
    m[y0:y1, x0:x1] = True
    return m


ZONES = np.zeros((SIZE, SIZE), np.int8)
ROI = disk_mask(*C, 55)


def geo(m):
    return F.geometry(m, C, RAD, ZONES, Q, 72)


def test_disco_central_comeca_no_centro_e_cobre_a_volta_toda():
    g = geo(disk_mask(*C, 20))
    assert g["geo_r_int"] < 0.15                     # começa perto do centro (contaminação no fundo)
    assert g["geo_r_centroide"] < 0.02
    assert g["geo_ext_angular"] == pytest.approx(1.0)
    assert g["geo_solidez"] > 0.95
    assert g["geo_excentricidade"] < 0.1


def test_crescente_apoiado_no_anel():
    m = annular_sector(25, 40, 0, 180)                # meia volta entre os raios 25 e 40
    g = geo(m)
    assert g["geo_r_int"] == pytest.approx(25 / RAD, abs=0.04)
    assert g["geo_r_ext"] == pytest.approx(40 / RAD, abs=0.04)
    assert g["geo_espessura"] == pytest.approx(g["geo_r_ext"] - g["geo_r_int"])
    assert g["geo_ext_angular"] == pytest.approx(0.5, abs=0.03)
    assert g["geo_solidez"] < 0.75                   # côncavo, como a quebra grande
    assert g["geo_ori_radial"] > 80                  # eixo maior tangencial


@pytest.mark.parametrize("angulo", [0, 45, 90, 135, 200, 300])
def test_orientacao_relativa_ao_raio_nao_depende_da_posicao(angulo):
    """Um bastão tangencial dá ~90° e um radial dá ~0° em qualquer ângulo da garrafa."""
    t = np.radians(angulo)
    u = np.array([np.cos(t), np.sin(t)])             # direção radial
    v = np.array([-np.sin(t), np.cos(t)])            # direção tangencial
    p = np.array(C) + 35 * u
    for direcao, esperado in ((v, 90), (u, 0)):
        m = np.zeros((SIZE, SIZE), np.uint8)
        a, b = p - 12 * direcao, p + 12 * direcao
        cv2.line(m, tuple(map(int, np.round(a))), tuple(map(int, np.round(b))), 1, 3)
        assert geo(m > 0)["geo_ori_radial"] == pytest.approx(esperado, abs=12)


def test_mascara_vazia_zera_a_geometria_e_marca_a_coluna():
    g = geo(np.zeros((SIZE, SIZE), bool))
    assert set(g) == set(F.GEO_KEYS)
    assert g["geo_mascara_vazia"] == 1.0
    assert all(v == 0.0 for k, v in g.items() if k != "geo_mascara_vazia")


def test_maior_componente_e_contagens():
    m = disk_mask(40, 64, 10) | disk_mask(90, 64, 5)
    g = geo(m)
    assert g["geo_n_comp"] == 2
    assert g["geo_area"] == disk_mask(40, 64, 10).sum()
    assert g["geo_area_total"] == m.sum()


def test_zona_do_centroide():
    zones = np.digitize(np.hypot(*(np.mgrid[:SIZE, :SIZE][::-1] - np.array(C)[:, None, None])), [20, 40]
                          ).astype(np.int8)
    assert F.geometry(disk_mask(*C, 8), C, RAD, zones, Q, 72)["geo_zona"] == 0
    assert F.geometry(disk_mask(64 + 30, 64, 4), C, RAD, zones, Q, 72)["geo_zona"] == 1


def test_pre_agrega_pelo_componente_de_z_mais_alto():
    pre = disk_mask(40, 64, 3) | annular_sector(30, 45, 300, 340)
    z = np.ones((SIZE, SIZE))
    z[annular_sector(30, 45, 300, 340)] = 20.0       # o componente grande e grosso tem o z mais alto
    p = F.pre_features(pre, z, C, Q)
    assert p["pre_z_max"] == 20.0
    assert p["pre_area_topz"] == annular_sector(30, 45, 300, 340).sum()
    assert p["pre_area_total"] == pre.sum()
    assert p["pre_esp_topz"] > 10
    vazio = F.pre_features(np.zeros((SIZE, SIZE), bool), z, C, Q)
    assert all(v == 0.0 for v in vazio.values())


def test_janela_no_maior_z_quando_a_mascara_sai_vazia():
    z = np.zeros((SIZE, SIZE))
    z[30, 70] = 9.0
    w = F.window_at_max(z, ROI, 10)
    assert w[30, 70] and w.sum() == pytest.approx(np.pi * 100, rel=0.1)


def test_intensidade_relativa_e_contraste_com_o_anel():
    region = disk_mask(*C, 10)
    ring = F.ring_around(region, 6, ROI)
    assert not (ring & region).any() and ring.any()
    diff = np.zeros((SIZE, SIZE))
    diff[region] = 50.0
    z = np.where(region, 12.0, 1.0)
    zero = np.zeros((SIZE, SIZE))
    i = F.intensity(region, ring, diff, zero, zero, z, bright_delta=40)
    assert i["int_dI_media"] == 50 and i["int_contraste_anel"] == 50
    assert i["int_frac_claros"] == 1.0 and i["int_z_max"] == 12.0 and i["int_dI_desvio"] == 0


def test_textura_lisa_tem_entropia_e_contraste_zero():
    raw = np.full((SIZE, SIZE), 120, np.uint8)
    region = disk_mask(*C, 15)
    lbp = F.lbp_image(raw, 8, 1)
    t = F.texture(region, raw, lbp, np.zeros((SIZE, SIZE)), 8, {"levels": 16, "distance": 1,
                                                                 "angles_deg": [0, 45, 90, 135]})
    assert t["tex_lbp_entropia"] == 0.0
    assert t["tex_glcm_contraste"] == 0.0
    assert t["tex_glcm_homogeneidade"] == pytest.approx(1.0)


def test_glcm_ignora_o_que_esta_fora_da_regiao():
    """Fora da região a imagem é um xadrez de alto contraste; dentro, lisa. A GLCM só vê dentro."""
    raw = ((np.indices((SIZE, SIZE)).sum(0) % 2) * 255).astype(np.uint8)
    region = disk_mask(*C, 15)
    raw[region] = 100
    g = F.glcm_masked(raw, region, 16, 1, [0, 45, 90, 135])
    assert g["tex_glcm_contraste"] == 0.0


def test_textura_com_fratura_tem_mais_entropia():
    rng = np.random.default_rng(0)
    region = disk_mask(*C, 15)
    liso = np.full((SIZE, SIZE), 120, np.uint8)
    fratura = rng.integers(0, 256, (SIZE, SIZE)).astype(np.uint8)
    e = [F.lbp_entropy(F.lbp_image(im, 8, 1), region, 8) for im in (liso, fratura)]
    assert e[1] > e[0] + 1


def test_hu_invariante_a_rotacao_e_vazio_zero():
    m = annular_sector(20, 35, 10, 120).astype(np.uint8)
    rot = cv2.warpAffine(m, cv2.getRotationMatrix2D(C, 90, 1.0), (SIZE, SIZE), flags=cv2.INTER_NEAREST)
    a, b = F.hu_moments(m > 0), F.hu_moments(rot > 0)
    assert set(a) == set(F.CNT_KEYS)
    for k in ["cnt_hu1", "cnt_hu2", "cnt_hu3"]:
        assert a[k] == pytest.approx(b[k], rel=0.02)
    assert all(v == 0.0 for v in F.hu_moments(np.zeros((SIZE, SIZE), bool)).values())


def test_linha_completa_sem_valor_ausente_com_e_sem_mascara():
    fc = {"angular_bins": 72, "empty_window_r": 10, "ring_px": 6, "bright_delta": 40,
          "lbp": {"P": 8, "R": 1}, "glcm": {"levels": 16, "distance": 1, "angles_deg": [0, 45, 90, 135]}}
    rng = np.random.default_rng(1)
    raw = rng.integers(60, 140, (SIZE, SIZE)).astype(np.uint8)
    z = rng.random((SIZE, SIZE)) * 3
    arrays = dict(z=z, diff=rng.normal(0, 5, (SIZE, SIZE)), da=np.zeros((SIZE, SIZE)),
                  db=np.zeros((SIZE, SIZE)), raw=raw, grad_diff=np.zeros((SIZE, SIZE)))
    linhas = []
    for final in (annular_sector(25, 40, 0, 90), np.zeros((SIZE, SIZE), bool)):
        linhas.append(F.image_features(final, final, roi=ROI, zones=ZONES, center=C, radius=RAD, q=Q, fc=fc,
                                       **arrays))
    assert linhas[0].keys() == linhas[1].keys()
    assert all(np.isfinite(v) for linha in linhas for v in linha.values())
    assert linhas[1]["geo_mascara_vazia"] == 1 and linhas[0]["geo_mascara_vazia"] == 0
    prefixes = {k.split("_")[0] for k in linhas[0]}
    assert prefixes == {"pre", "geo", "int", "tex", "cnt"}
