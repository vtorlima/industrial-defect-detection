"""Pipeline clássico de PDI para detecção e classificação de defeitos (MVTec AD).

Cada etapa do pipeline vira um módulo deste pacote quando a fase correspondente
começa. Módulos atuais:

  config  leitura do config.yaml
  io      listagem do dataset, imagens e máscaras
  stats   medidas da exploração (ruído, posição, tamanho e contraste dos defeitos)
  viz     galerias e mapas de variabilidade
  split   partição supervisionada própria e folds da validação cruzada
  metrics Dice, IoU, precisão e recall pixel a pixel; falsos positivos nas boas
  reference centro (Otsu ou Hough), alinhamento, média e desvio por pixel, mapa z, Otsu
  preprocess denoising, Sobel (à mão e OpenCV) e bordas novas do Canny
  pipeline carregamento alinhado e protocolo único de avaliação de mapas e máscaras
  segment limiar único ou por zona, histerese e K-means (segmentação, Fase 5)
"""

__version__ = "0.1.0"
