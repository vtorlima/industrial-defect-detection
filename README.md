# Detecção de Defeitos Industriais com PDI Clássico (MVTec AD · `bottle`)

Projeto 4 da disciplina de Processamento Digital de Imagens (DC/UFSCar, Prof. Dr. Ricardo J. Ferrari).
O objetivo é localizar, descrever e classificar defeitos em garrafas do dataset **MVTec AD** usando apenas
PDI clássico e atributos interpretáveis. Nenhuma etapa usa rede neural.

| Integrante | RA |
|---|---|
| Danilo Djovano Selli Junior | 842868 |
| Vitor Lima dos Santos | 845564 |

## Pergunta do projeto

> É possível localizar e classificar defeitos na categoria `bottle` do MVTec AD usando apenas PDI clássico e atributos interpretáveis?

O sistema tem duas saídas, avaliadas separadamente:

- **Localização:** máscara binária do defeito, comparada com a máscara ground truth (Dice, IoU, precisão e recall pixel a pixel).
- **Decisão:** normal × defeituosa (e, como extensão, o tipo de defeito), avaliada por F1, balanced accuracy e ROC-AUC.

O projeto é bem-sucedido quando responde à pergunta com números e aponta, com testes objetivos, qual etapa do
pipeline mais limita o desempenho. Um resultado negativo bem explicado também conta como resposta.

**Regra de método (vale para todas as fases):** antes de testar alternativas, definimos (1) o objetivo da etapa,
(2) a hipótese sobre qual técnica deve funcionar e por quê e (3) a métrica que decide. Só então as alternativas
são comparadas, uma mudança por vez, contra um baseline fixo.

## Dataset

- **Fonte:** [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), categoria `bottle` (900×900 RGB, garrafas vistas de cima sobre fundo branco)
- **Licença:** CC BY-NC-SA 4.0 (uso não comercial)

| Pasta | Imagens |
|---|---|
| `train/good` | 209 |
| `test/good` | 20 |
| `test/broken_large` | 20 |
| `test/broken_small` | 22 |
| `test/contamination` | 21 |
| **Total** | **292** (63 defeituosas, todas com máscara) |

## O que os dados mostram (Fase 1)

A exploração veio antes de qualquer escolha de técnica. Cada medida respondeu a uma pergunta feita antes de olhar o
resultado. Os números são a 256×256, exceto o ruído, que foi medido a 900×900.

| Tipo | n | Menor área (px) | Área mediana (px) | Posição radial mediana (0 = centro, 1 = borda) | ΔL vs. vizinhança (mediana) | Δab (mediana) |
|---|---|---|---|---|---|---|
| `broken_large` | 20 | 2.682 | 7.781 | 0,44 (anel interno) | +10,9 | 1,4 |
| `broken_small` | 22 | 582 | 1.597 | 0,60 (anel do gargalo) | +25,6 | 3,2 |
| `contamination` | 21 | 378 | 4.754 | 0,11 (fundo) | +2,0 | 3,8 |

ΔL é o brilho do defeito menos o de um anel de 6 px ao redor dele. Δab é a mudança de cor no plano (a, b) do Lab, sem contar o brilho.

1. **O ruído de sensor é desprezível:** σ ≈ 0,6 nível de cinza (0,58 a 0,72, estimador de Immerkær). O denoising serve para tolerar desalinhamento e reflexo, não para tirar ruído.
2. **A garrafa quase não se desloca, mas o pouco que se desloca já gera falsos positivos:** o centro tem desvio de 0,6 px e amplitude de ~3,4 px. Nas bordas nítidas dos anéis, isso basta para gerar diferenças.
3. **A garrafa boa varia de 5 a 10 vezes mais nos anéis que no fundo:** o desvio mediano entre boas é de 1,4 a 2,9 níveis no fundo e de 9,1 a 16,7 nos anéis, e passa de 50 nos pontos de reflexo.
4. **Cada tipo de defeito tem uma assinatura própria:** as quebras ficam nos anéis e são mais claras, e as contaminações ficam no fundo e mudam pouco o brilho. A cor muda pouco em todos os tipos, e a posição radial quase sozinha separa os três (0,11 × 0,44 × 0,60).
5. **O menor defeito tem 378 px** (diâmetro equivalente ≈ 22 px). Esse valor é o teto para σ dos filtros, para o elemento estruturante e para a área mínima de componente.

Hipóteses registradas na Fase 1, a confirmar ou refutar no relatório:

1. `contamination` será o tipo mais fácil de localizar, porque fica na região estável da garrafa.
2. `broken_small` será o mais difícil de detectar, por ser pequeno e estar no anel mais variável.
3. A geometria (área e posição) basta para separar normal × defeituosa e quebra × contaminação. A textura só será necessária nas contaminações sutis.

## Partição supervisionada própria (Fase 2)

No MVTec AD as defeituosas só existem no teste, porque o protocolo oficial é não supervisionado. Seguindo a
especificação da disciplina, usamos uma partição própria com semente 0, em que **cada imagem tem um único papel**:

| Papel | Boas | broken_large | broken_small | contamination | Total | Para que serve |
|---|---|---|---|---|---|---|
| Referência | 120 | 0 | 0 | 0 | 120 | Estimar média μ(x,y) e desvio σ(x,y) por pixel |
| Calibração | 30 | 0 | 0 | 0 | 30 | Fixar limiares só com peças boas |
| Desenvolvimento | 0 | 3 | 3 | 3 | 9 | Escolher filtros, métodos e parâmetros; fora das métricas finais |
| Avaliação | 79 (59 treino + 20 teste) | 17 | 19 | 18 | 133 | Todas as métricas e a validação cruzada |

Regras do protocolo:

- Validação cruzada estratificada por tipo, **5 folds × 5 sementes** (25 rodadas). Cada fold de teste tem 3 ou 4 imagens de cada defeito e 15 ou 16 boas. Os resultados são reportados em média ± desvio, e diferenças menores que o desvio não contam como ganho.
- Hiperparâmetros escolhidos só nos folds de treino (`GridSearchCV` dentro de cada fold), com o `StandardScaler` dentro do `Pipeline`.
- `check_partition` recusa a partição se alguma imagem aparecer em dois papéis ou se uma defeituosa cair na referência. Um teste provoca esse vazamento de propósito para confirmar que ele é detectado.
- As fases seguintes leem `results/fase2/particao.csv` e nunca sorteiam de novo. Rodar o script outra vez gera arquivos idênticos.
- O desenvolvimento (3 imagens por tipo) só mostra direção. As decisões usam a **AUROC de pixel** (~330 mil pixels, independente do limiar). Diferenças menores que **0,01** contam como empate, e no empate vence a opção mais simples.
- As boas do teste são ≈ 2 níveis de cinza mais claras que as do treino, provavelmente de outra sessão de fotos. Por isso os falsos positivos são reportados separadamente para boas do treino e do teste.

> **Aviso:** os números deste projeto vêm de um experimento didático com partição própria e **não são comparáveis ao benchmark oficial do MVTec AD**.

## Pipeline

```
Imagem (256×256, cinza e Lab)
  → Gaussiano σ=2
  → Alinhamento por translação (centro por Hough + ajuste fino do círculo, Fase 5c; antes, centroide do Otsu) + ROI (disco com 95% do raio)
  → Zonas fixas pelos anéis da garrafa média: fundo | transição | gargalo | boca
  → Mapa de anomalia: z de intensidade  |  max(z intensidade, z gradiente Sobel)
  → Segmentação — Método A: limiar calibrado, único ou por zona (+ histerese)  |  Método B: K-means intra-imagem
    (Fase 6b: percentis alto/baixo próprios de cada zona; no fundo, sem histerese)
  → Morfologia: abertura (disco r = 2), fechamento (r = 10), remoção de componentes < 300 px (Fase 6b; na Fase 6, r = 3 e < 200 px)
  → Filtro de arcos finos: apaga componentes com espessura radial < 15 px, os reflexos que seguem um anel (Fase 6c)
  → Atributos na máscara prevista (geometria, intensidade/cor, textura, contorno/HOG)
  → Classificação (SVM RBF | Random Forest)
```

Mapa de anomalia por pixel, calculado em relação ao modelo do normal:

```
z(x,y) = |I(x,y) − μ(x,y)| / (σ(x,y) + ε),   ε = 2
```

Dividir por σ dá automaticamente menos peso aos anéis, que variam naturalmente. O ε = 2 evita que pixels quase
constantes gerem z enorme. Os dois mapas de anomalia (só intensidade e máximo com Sobel) seguem até a Fase 6, e a
morfologia decide entre eles.

### Fases, decisões e justificativas

| Fase | Etapa | Decisão | Por quê |
|---|---|---|---|
| 0 | Estrutura | Pacote `pdi_defeitos`, `config.yaml` central, testes automáticos | Uma fonte única de parâmetros e resultados reproduzíveis nas duas máquinas |
| 1 | Exploração | Medir ruído, posição, variabilidade e defeitos antes de escolher técnicas | Cada escolha seguinte sai com hipótese e faixa permitida |
| 2 | Partição | Partição própria com semente fixa e validação cruzada 5×5 | Sem protocolo fixo, nenhuma comparação é confiável |
| 3 | Referência e baseline | Alinhar por translação até o centro médio (127,77; 127,96); μ e σ das 120 de referência; limiar = percentil 99,5 de z nas 30 de calibração (2,63) | O alinhamento reduz em 10% a variação nos anéis e melhora Dice, AUROC e fragmentação. O **Otsu por imagem foi descartado**: ele marca ~25% da garrafa boa, porque sem um modelo do normal o limiar não sabe quando não há defeito |
| 3 (7) | Métricas de segmentação | Dice, IoU, precisão e recall feitos à mão em NumPy, só dentro da ROI, por imagem e agregados | A média por imagem e a agregada respondem perguntas diferentes (em `contamination`, 0,57 × 0,78). Nas boas medem-se pixels FP e componentes espúrios |
| 4 | Denoising | **Gaussiano σ=2** (testados: nenhum, Gaussiano σ∈{1,2,3}, mediana 5×5, bilateral) | Mediana e bilateral preservam as bordas dos anéis, que são a fonte de erro. σ=3 empata (diferença de 0,005), e σ=2 tem menos risco para defeitos pequenos |
| 4 | Normalização de brilho | **Não usar** | Piora a AUROC (−0,014) e não reduz os FP extras das boas do teste. A causa é local, não o brilho médio |
| 4 | Bordas | **Sobel:** z da magnitude do gradiente, combinado pelo máximo com o z de intensidade. **Canny descartado** | Pela regra pré-definida (ganho > 0,01 na média das quebras sem perder > 0,01 em contamination), o máximo foi aprovado: +0,024 em `broken_large`. Custa ~3× mais componentes espúrios. No Canny, 82 a 85% das bordas novas ficam fora dos defeitos |
| 5a | Centro e zonas (orientação do professor) | **Centro continua pelo Otsu** (revisto na Fase 5c): o Hough de círculos foi testado e reprovado. **Zonas** fixas pelos trechos calmos do perfil radial do gradiente de μ: fundo (r < 52 px), transição (52 a 64,5), gargalo (64,5 a 80,5) e boca (80,5 até a ROI) | Pelo critério da Fase 3, o Hough piora o σ mediano nos anéis (10,71 a 256 px e 10,29 na resolução original × 9,81), acima da margem de empate de 2%, e só ganha do Otsu em 30 a 35% das imagens. O passo do acumulador (1 px) é maior que o movimento da garrafa (0,6 px). As zonas saem iguais com o limiar do trecho calmo entre 8 e 15; em cada garrafa sozinha, só 27 de 120 repetem as fronteiras, o que confirma que elas devem vir da média |
| 5 | Segmentação (Exp. 1) | **Método A**: limiar calibrado **por zona** (venceu o único) + **histerese** com limiar baixo no percentil 98 da calibração. B (K-means sobre L, a, b, desvio local 5×5 e raio normalizado) fica muito atrás; o k escolhido é instável (6 com o centro do Otsu, 3 com o do Hough) | Pergunta: é preciso um modelo do normal, ou o defeito se destaca dentro da própria imagem? Como o recall está baixo (0,53) e a precisão alta, a histerese deve recuperar a parte do defeito que o limiar perde. Com o limiar único, a boca tem 0,70% dos pixels de calibração acima dele e a transição 0,09% (o esperado seria 0,5% em cada zona). Resultado: o limiar por zona sobe o Dice em 0,012 a 0,016, e a histerese em mais 0,03, com custo de 3× pixels falsos nas boas. O K-means não acha a parte que não destoa da própria imagem (Dice ≈ 0 em `broken_large`): **o modelo do normal é necessário** |
| 5b | Versão simplificada (sugestão do professor) | **Mantido o mapa z** (desvio por pixel). Testada a diferença D = \|I − μ\| julgada só pela variação de cada zona: percentil por zona, média + 3 desvios por zona e Otsu por zona | Com o mesmo limiar por zona e a mesma histerese, o Dice no desenvolvimento cai de 0,687 para 0,646, quase tudo nas quebras (broken_large 0,555 → 0,461); contaminação empata. Dentro de uma zona o desvio por pixel varia muito (boca: mediana 7,4, p95 12,0), e um desvio só para a zona fica frouxo entre os anéis. O Otsu por zona marca 27% das garrafas boas |
| 5c | Centro por Hough (decisão do projeto) | **Hough na imagem original + ajuste fino do círculo** (mínimos quadrados sobre as bordas do Canny a até 8 px do círculo do Hough). Parâmetros em `center.adotado`; o raio da ROI continua o do Otsu | Pedido do projeto, seguindo a sugestão do professor. Ajustado só nas 120 de referência e conferido nas 30 de calibração: σ mediano nos anéis 9,81 → 9,57 (referência) e 9,53 → 9,42 (calibração); alinha melhor que o Otsu em 86% das imagens fora da avaliação. O Hough puro ajustado não se sustenta na calibração (9,64). As Fases 3 a 5b foram rodadas de novo: nenhuma decisão mudou, e o Método A ficou praticamente igual (Dice na avaliação 0,558 → 0,560) |
| 6 | Morfologia (Exp. 2) | **Mapa máximo, histerese mantida** (confirmado pelo professor), **abertura com disco r = 2, fechamento r = 3 e remoção de componentes < 200 px** | Regra fixada antes: no máximo 0,5% de pixels marcados nas boas de calibração, maior Dice no desenvolvimento, empate para o mais simples. Das 128 combinações, 33 respeitam a restrição. A abertura tira os arcos finos e o fechamento junta os pedaços das quebras; a remoção apaga os pontos soltos. Desenvolvimento: Dice 0,680 → 0,700 e pixels marcados nas boas 1,4% → 0,5%. Avaliação: boas sem nada marcado 4 → 56 de 79; Dice nas defeituosas 0,554 → 0,541, pela perda em `broken_large` (0,51 → 0,45) |
| 6b | Morfologia ampliada e percentis por zona | **Abertura r = 2, fechamento r = 10, remoção < 300 px** e **percentis (alto/baixo) por zona**: fundo 99,5/99,5 (sem histerese), transição 99,9/97, gargalo 99,9/98, boca 99,5/97,5 | Refaz, com regra escrita antes e no ambiente do lock, uma exploração fora do protocolo. **Etapa 1** (108 combinações, mesma regra da Fase 6): o fechamento grande une os pedaços das quebras; Dice no desenvolvimento 0,700 → 0,746, com 0,47% marcado nas boas de calibração. A curva do fechamento estabiliza entre r = 12 e 15 (0,754), e o r = 10 vence pelo empate para o mais simples. **Etapa 2** (só calibração): cada zona usa o orçamento de 0,5% dos falsos positivos; o fundo, que estava com 0,98% da zona, sobe o limiar baixo até o alto. Adotada por pouco: Dice 0,746 → 0,756 (+0,0104 para um mínimo de 0,01), sem nenhum tipo cair |
| 6c | Filtro de arcos finos | **Apagar componentes com espessura radial < 15 px** (percentil 90 − percentil 10 da distância dos pixels ao centro) | Os falsos positivos das boas são, na maioria, reflexos que seguem um anel (reunião de 08/12). Diagnóstico só com calibração, referência ("deixa um de fora") e desenvolvimento: espessura mediana 6 px nos falsos × 24 px nos defeitos (mínimo 20,8). "Estar perto de um anel" não separa: as quebras ficam em cima dos anéis. Os 4 limiares candidatos (8 a 15 px) foram elegíveis; 15 remove 80% dos componentes falsos (28 de 35), sem tocar nenhum defeito do desenvolvimento |
| 8 | Atributos | Calculados sobre a **máscara prevista**, nunca sobre a GT (exceto no teste do oráculo) | Usar a GT esconderia os erros da segmentação |
| 9 | Classificação (Exp. 3 e 4) | SVM RBF × Random Forest, `class_weight="balanced"`; regra trivial "máscara não vazia" como referência | Mede quanto o classificador acrescenta à segmentação. A regra trivial só faz sentido depois da morfologia, porque no baseline nenhuma imagem sai com máscara vazia |

### Atributos (Fase 8)

| Grupo | Atributos | O que deve separar |
|---|---|---|
| Geometria | Área, perímetro, extensão, compacidade P²/A, solidez, excentricidade, **posição radial do centroide**, orientação relativa ao raio | Normal × defeito (área); quebra × contaminação (raio) |
| Intensidade/cor | Média e desvio de L, a, b; contraste região × anel externo; histograma de 8 faixas; percentil 99 de z | Quebra × contaminação; normal × defeito |
| Textura | LBP uniforme (P=8, R=1); GLCM (contraste, homogeneidade, energia, correlação) | Contaminação × normal |
| Contorno/HOG | Curvatura, concavidades, momentos de Hu, HOG reduzido (região 32×32, células 16×16) | `broken_large` × `broken_small` |

Com máscara vazia, a geometria é 0, o indicador `mascara_vazia = 1` é ativado e intensidade e textura são medidas numa
janela em torno do pixel de maior z. Com vários componentes, a geometria e o contorno vêm do maior componente, e o
número de componentes e a área total entram como atributos extras.

## Experimentos

| # | Experimento | Pergunta |
|---|---|---|
| 1 | Método A × Método B | O modelo do normal é necessário para localizar o defeito? |
| 2 | Efeito da morfologia | Quanto cada operação reduz os falsos positivos e quanto custa em recall? (curva precisão × recall, escolha no joelho) |
| 3 | Grupos de atributos | Geometria × textura × todos (extensão: atributos locais × globais) |
| 4 | Classificadores | SVM × Random Forest na mesma partição |
| 5 | Resultados por tipo | Qual tipo é mais difícil, e o motivo é tamanho, contraste ou posição? |

A classificação em 4 classes (good + 3 tipos, F1 macro e matriz de confusão) é extensão. Com 17 a 19 exemplos por tipo na avaliação, a variância é alta.

### Análise de gargalos (Fase 10)

| Teste | Como | O que conclui |
|---|---|---|
| Oráculo de segmentação | Classificar com atributos calculados na máscara GT | Se o F1 sobe muito, o gargalo é a segmentação |
| Rastreio de falsos negativos | O defeito foi perdido na segmentação (Dice ≈ 0) ou foi segmentado e mal classificado? | Separa erro da segmentação de erro do classificador |
| Ablação por etapa | Retirar alinhamento, denoising, bordas e morfologia, um por vez | Tabela etapa → ΔDice, ΔF1 |
| Troca de classificador | SVM × RF com os mesmos atributos | Se empatam, o classificador não é o gargalo |

A fase inclui também uma galeria de falsos positivos e falsos negativos, com a causa provável anotada. Ela deve
explicar por que as boas do teste geram o dobro de falsos positivos.

## Estado atual

As Fases 0 a 6 estão concluídas (com a 5a, 5b, 5c, 6b e 6c). Desde a Fase 5c, todos os resultados em `results/` usam o centro do Hough; os textos das Fases 3 a 5b acima citam os números da época (centro do Otsu), que diferem na segunda ou terceira casa. Resultados dos mapas no conjunto de desenvolvimento:

| | Baseline (Fase 3) | + Gaussiano σ=2 | + Sobel (máximo) |
|---|---|---|---|
| AUROC de pixel | 0,83 | 0,89 | 0,90 |
| Dice | 0,52 | 0,64 | 0,63 |
| Recall | 0,40 | 0,53 | 0,53 |
| Componentes espúrios por garrafa boa (calibração) | 18,4 | 5,1 | 11,5 |

Baseline por tipo, no desenvolvimento: Dice de 0,28 em `broken_large`, 0,58 em `broken_small` e 0,71 em `contamination`.
A precisão é alta (0,76 a 0,93) e o recall é baixo (0,18 a 0,59), com 30 a 40 componentes por imagem.

Segmentação (Fase 5, Experimento 1), média por imagem nas defeituosas:

| | A · intensidade | A · máximo | B · K-means |
|---|---|---|---|
| Dice no desenvolvimento (9) | 0,69 | 0,68 | 0,17 |
| Dice na avaliação (54) | 0,56 | 0,55 | 0,15 |
| Precisão / recall na avaliação | 0,64 / 0,55 | 0,63 / 0,54 | 0,14 / 0,22 |
| Pixels FP nas boas da avaliação (treino / teste) | 1,3% / 2,7% | 1,5% / 2,6% | 0,0% / 0,4% |

A queda do desenvolvimento para a avaliação vem sobretudo de `broken_small` (0,77 → 0,52): o desenvolvimento tem só 3 por tipo.

- **O Sobel e a histerese ficaram.** A morfologia da Fase 6 absorveu o custo dos dois: com o mapa máximo e a histerese, os pixels marcados nas boas de calibração voltaram a 0,5%.
- **Maior risco:** a parte escura das quebras grandes. Nem a histerese nem o fechamento a recuperam, e a morfologia ainda tirou um pouco de `broken_large` (0,51 → 0,45 na avaliação). Vai para o relatório como limitação da abordagem por referência.
- **Zonas (Fase 5a):** fronteiras e limiares por zona em `results/fase5a/zonas.csv`. Pela posição radial medida na Fase 1, `contamination` (0,11) cai no fundo, `broken_large` (0,44) no fim do fundo, perto da transição (0,46), e `broken_small` (0,60) no gargalo.
- **Versão simplificada (Fase 5b):** julgar só a diferença para a média pela variação de cada zona perde 0,05 de Dice, mas marca um pouco menos as boas do teste (2,1% × 2,7% com histerese). O desvio por pixel continua.
- **Reprodutibilidade:** os números oficiais são os commitados em `results/`. Execuções em ambientes diferentes variam na terceira casa decimal por causa da interpolação do OpenCV. Por isso Dice, IoU e AUROC são reportados com duas casas.

Morfologia (Fase 6, Experimento 2), na avaliação, com o mapa máximo:

| | Antes (histerese) | Depois (morfologia) |
|---|---|---|
| Dice nas defeituosas (54) | 0,55 | 0,54 |
| `broken_large` / `broken_small` / `contamination` | 0,51 / 0,52 / 0,63 | 0,45 / 0,52 / 0,64 |
| Pixels marcados nas boas (treino / teste) | 1,5% / 2,6% | 0,4% / 0,9% |
| Boas sem nada marcado | 4 de 79 | 56 de 79 |
| Componentes por defeituosa | 9,6 | 2,1 |

Morfologia ampliada e percentis por zona (Fase 6b), contra a Fase 6:

| | Fase 6 | Fase 6b |
|---|---|---|
| Dice no desenvolvimento (9) | 0,70 | 0,76 |
| Pixels marcados nas boas de calibração | 0,48% | 0,38% |
| **Avaliação:** Dice nas defeituosas (54) | 0,54 | 0,63 |
| `broken_large` / `broken_small` / `contamination` | 0,45 / 0,52 / 0,64 | 0,64 / 0,65 / 0,61 |
| Pixels marcados nas boas (treino / teste) | 0,4% / 0,9% | 0,4% / 0,8% |
| Boas sem nada marcado | 56 de 79 | 63 de 79 |
| Componentes por defeituosa | 2,1 | 1,4 |
| Contaminações sem nada marcado | 2 de 18 | 2 de 18 |

A Fase 6b resolve boa parte da perda de `broken_large`. Na avaliação, `contamination` cai 0,03: o risco previsto
(84% dos pixels delas ficam no fundo, onde o limiar subiu) apareceu, mas pequeno. A avaliação é só registro e não
mudou nenhuma escolha.

Filtro de arcos finos (Fase 6c), contra a Fase 6b:

| | Fase 6b | Fase 6c |
|---|---|---|
| Boas limpas: calibração / referência ("deixa um de fora") | 24 de 30 / 95 de 120 | 30 de 30 / 113 de 120 |
| Dice no desenvolvimento (9) | 0,76 | 0,76 (nenhum defeito tocado) |
| **Avaliação:** Dice nas defeituosas (54) | 0,63 | 0,64 |
| `broken_large` / `broken_small` / `contamination` | 0,64 / 0,65 / 0,61 | 0,63 / 0,68 / 0,61 |
| Pixels marcados nas boas (treino / teste) | 0,4% / 0,8% | 0,0% / 0,5% |
| Boas sem nada marcado | 63 de 79 | 77 de 79 |
| Defeituosas sem nada marcado | 2 de 54 | 4 de 54 |

O filtro limpa quase todas as boas e apaga pedaços finos soltos das quebras, o que sobe a precisão. O custo é 1
defeito real perdido (`contamination/003`, pequeno e fino). A outra defeituosa que passou a sair vazia
(`contamination/004`) só tinha um falso positivo fora do defeito (Dice 0 nas duas fases). A avaliação é só registro.

Conferência antes da Fase 8 (`scripts/conferencia_fase8.py`, só calibração, referência e desenvolvimento): na
máscara depois da histerese e antes da limpeza, o z máximo e a área e a espessura do componente de z mais alto
separam as 150 boas das 9 defeituosas (AUC 1,00), mas a margem do z sozinho é mínima (11,27 na pior boa × 11,35
no defeito mais fraco). As 7 boas que ainda saem marcadas depois da Fase 6c têm z máximo de 3,8 a 11,0. Por isso
o classificador da Fase 9 vê todas as imagens, com um bloco `pre_` (antes da limpeza) além dos atributos da
máscara final, e a regra "máscara vazia → boa" vira a referência a superar.

Atributos (Fase 8, `scripts/run_fase8.py`): uma linha por imagem em `results/fase8/atributos.csv`, para as 133 de
avaliação, as 9 de desenvolvimento e as 30 de calibração, com 37 colunas em 5 grupos. A fase só mede; quem compara é a
Fase 9. O motivo de cada grupo está no `config.yaml`, seção `features`.

| Grupo | Máscara | Colunas | Pergunta |
|---|---|---|---|
| `pre_` (6) | depois da histerese, antes da limpeza | z máximo, área e espessura do componente de z mais alto, áreas, maior espessura | boa × defeituosa: reflexo ou defeito? |
| `geo_` (13) | final (6c), maior componente | raio interno e externo, espessura, extensão angular, orientação relativa ao raio, zona, solidez, excentricidade, áreas, nº de componentes, máscara vazia | onde está e que forma tem (tipo) |
| `int_` (7) | idem | I − μ (média, desvio, contraste com o anel, fração muito clara), a e b relativos, z máximo | do que é feito |
| `tex_` (4) | idem, cinza sem o Gaussiano | gradiente relativo ao normal, entropia do LBP, contraste e homogeneidade da GLCM | superfície fraturada × lisa |
| `cnt_` (7) | idem | momentos de Hu (log) | formato invariante |

A máscara final usada é conferida pixel a pixel contra a da Fase 6c. Máscara final vazia: geometria e contorno = 0,
`geo_mascara_vazia` = 1, e intensidade e textura num disco em volta do pixel de maior z. HOG ficou de fora: geraria
dezenas de colunas para 133 imagens, e a borda da máscara está arredondada pelo fechamento r = 10.

Classificação (Fase 9, `scripts/run_fase9.py`; regra no `config.yaml`, seção `classification`, commitada antes de
rodar). Folds 5×5 da Fase 2, só a avaliação; média ± desvio de balanced accuracy (BA) nas 25 rodadas.

| Tarefa | Melhor média | Referência | Decisão pela regra |
|---|---|---|---|
| boa × defeituosa (133) | 0,950 ± 0,047 (vários grupos; AUC até 0,98) | regra "máscara final não vazia": 0,950 ± 0,047 | fica a **regra trivial** (diferença pareada −0,009 ± 0,024) |
| tipo, só defeituosas detectadas (50) | geometria (`geo_`) + SVM: 0,83 ± 0,12 | área + posição: 0,77 a 0,79 | empate dentro de um desvio → área + posição com RF (2 colunas) |

Leitura: no binário, nenhum grupo de atributos acrescenta algo à máscara final; o pipeline de PDI já resolve. O bloco
`pre_` não recupera as 4 contaminações perdidas: o z máximo delas (4,9 a 6,1) cai no meio das boas (até 9,2), então o
gargalo é a evidência fraca no mapa z, não a limpeza. No tipo, a geometria fica à frente da área + posição em 14 de 19
rodadas não empatadas (+0,05 em média), mas com ~10 imagens por fold de teste o desvio (0,12 a 0,15) não permite
concluir. A confusão é quase toda entre quebra grande e pequena; contaminação separa bem. Intensidade e contorno (Hu)
ajudam pouco no tipo; textura sozinha empata com a geometria no tipo, mas é a pior no binário.

Análise de erros e gargalos (Fase 10, `scripts/run_fase10.py`; só a avaliação, como registro).

Por tipo (máscara final da 6c): as quebras são todas detectadas (Dice 0,63 grande, 0,68 pequena); a contaminação tem
Dice 0,61 e 4 de 18 perdidas. O Dice cresce com o contraste (Spearman +0,31) e com a área (+0,26): no terço de
defeitos maiores, 0,76; nos dois menores, 0,57 a 0,59. As boas do teste do MVTec (outra sessão de fotos) são ~1,7 nível
mais claras que as do treino; as 2 boas marcadas na avaliação são dessa sessão.

Galeria (`galeria_erros.png`), causa de cada erro:

| Imagem | Erro | Causa |
|---|---|---|
| contamination/003 | FN | contraste baixo (z máx. 5,8); o que sobra é um arco fino na borda do defeito, apagado pelo filtro de arcos |
| contamination/004 | FN | contraste baixo (5,8); a histerese marca reflexos, não o defeito |
| contamination/014 | FN | defeito mais fino que a abertura (r = 2): um "fio" radial, apagado pela morfologia |
| contamination/019 | FN | contraste baixo (4,9); só fragmentos, apagados pela morfologia |
| good/012, good/019 (teste) | FP | vários reflexos finos e paralelos que o fechamento r = 10 junta num componente grosso, que passa no filtro de arcos |
| broken_large/011, 012 | recall 0,26 a 0,29 | só a parte clara da quebra aparece no mapa z; o corpo escuro do crescente não aparece no mapa z |

Ablação (retira uma etapa por vez e refaz tudo, limiares recalibrados; `ablacao.png`):

| Etapa retirada | Δ Dice | Δ BA (boa × defeituosa) | O que acontece |
|---|---|---|---|
| Gaussiano (Fase 4) | −0,20 | −0,04 | 8 defeituosas vazias; é a etapa que mais pesa na segmentação |
| morfologia (Fases 6, 6b) | −0,16 | −0,03 | as quebras ficam em pedaços; 9 defeituosas vazias depois do filtro de arcos |
| histerese (Fase 5) | −0,15 | −0,00 | recall cai; o binário quase não muda |
| filtro de arcos (Fase 6c) | −0,01 | −0,07 | 16 boas marcadas em vez de 2 |
| morfologia e filtro de arcos | −0,08 | −0,39 | 70 de 79 boas marcadas: a limpeza é o que torna o binário possível |
| Sobel (Fase 4) | +0,01 | −0,03 | 7 boas marcadas: o Sobel ajuda mais a não errar boas do que a contornar defeitos |
| percentis por zona (Fase 6b) | −0,01 | −0,03 | 6 boas marcadas |
| zonas (Fase 5a) | −0,01 | −0,01 | |
| alinhamento | −0,01 | 0,00 | a garrafa quase não se move (0,6 px); o Gaussiano já absorve |
| centro Otsu em vez do Hough | 0,00 | 0,00 | a troca da Fase 5c não muda o resultado final |

Oráculo (atributos na máscara verdadeira, protocolo da Fase 9): o binário não melhora (BA 0,94 a 0,95 com intensidade
ou com tudo, contra 0,95 da regra trivial); o tipo sobe pouco (todos os atributos 0,85 × 0,80; geometria 0,84 × 0,83),
dentro do desvio. Leitura: o gargalo do binário é o contraste das contaminações fracas, que nem na região certa se
distinguem de uma garrafa boa, e não a forma da máscara; no tipo, as classes se sobrepõem (quebra grande × pequena)
mesmo com a segmentação perfeita. Dos 11 erros de tipo recorrentes, 6 vêm da segmentação (recall < 0,5: a parte
escura) e 5 de imagens bem segmentadas mas atípicas (contaminações perto da borda, quebras pequenas grandes).

**Próximo:** relatório final.

## Estrutura do repositório

```
industrial-defect-detection/
├── config.yaml              parâmetros de todas as fases + seção `pipeline` com as escolhas feitas
├── requirements.txt
├── requirements-lock.txt    versões exatas testadas, para reproduzir os números de results/
├── pyproject.toml           permite `pip install -e .`
├── data/                    dataset (baixado localmente, fora do Git)
├── notebooks/
│   ├── 00_verificacao_ambiente.ipynb
│   └── 01_exploracao.ipynb  interpretação da Fase 1
├── scripts/
│   ├── download_data.py     extrai e confere o dataset
│   ├── check_env.py         verifica se o ambiente está pronto
│   ├── run_fase{1..10}.py    um script por fase (e a 5a, 5b, 6b e 6c); grava em results/faseN/
│   ├── ajuste_hough.py      Fase 5c: ajuste do Hough (referência) e conferência (calibração)
│   ├── conferencia_fase8.py antes da Fase 8: a máscara de antes da limpeza separa boa × defeituosa?
│   └── figuras_fase4.py     figuras da apresentação, só a partir dos CSVs de results/
├── src/pdi_defeitos/
│   ├── config.py            leitura do config.yaml
│   ├── io.py                listagem do dataset, imagens e máscaras
│   ├── stats.py             medidas da exploração (ruído, disco da garrafa, geometria dos defeitos)
│   ├── split.py             partição supervisionada, folds e verificação contra vazamento
│   ├── reference.py         centro (Otsu ou Hough), alinhamento, ROI, zonas, modelo de referência, Otsu à mão
│   ├── preprocess.py        filtros, Sobel por convolução em NumPy, bordas novas do Canny
│   ├── metrics.py           Dice, IoU, precisão, recall, componentes
│   ├── features.py          atributos da Fase 8 (pre_, geo_, int_, tex_, cnt_), funções puras por grupo
│   ├── classify.py          Fase 9: SVM e RF com GridSearchCV interno, métricas e regra de decisão
│   ├── pipeline.py          carregamento alinhado, protocolo de avaliação, mapa z e máscaras pre/final (`final_masks`)
│   ├── segment.py           limiares (único, por zona), histerese, morfologia (`clean_mask`) e K-means
│   └── viz.py               galerias, painéis de figuras e gráficos de resultados
├── results/faseN/           CSVs e figuras de cada fase
└── tests/                   testes automáticos (rodam sem o dataset)
```

Os parâmetros ficam no `config.yaml`. Cada fase registra na seção `pipeline` o que decidiu, com a justificativa em
comentário, e as fases seguintes leem dali. Cada fase tem também um relatório próprio com a justificativa de cada escolha.

## Configurar o ambiente (uma vez por computador)

### 1. Instalar os programas

| Programa | Observação |
| --- | --- |
| Git | No Windows, aceite as opções padrão do instalador. |
| Python **3.11 ou 3.12** | No Windows, **marque "Add python.exe to PATH"**. No Fedora, o `python3` padrão pode ser mais novo: instale com `sudo dnf install python3.12` e use `python3.12` no passo 3. |
| VS Code | Ao abrir o repositório ele sugere as extensões Python e Jupyter: aceite. |

### 2. Clonar

```
git clone https://github.com/vtorlima/industrial-defect-detection.git
cd industrial-defect-detection
```

### 3. Criar e ativar o ambiente virtual

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Se aparecer erro de "execução de scripts desabilitada", rode uma vez
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` e tente de novo.

**macOS / Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Com o ambiente ativo, o terminal mostra `(.venv)` no começo da linha. **Ative sempre antes de trabalhar.**

### 4. Instalar as dependências

```
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
nbstripout --install
```

- Para reproduzir exatamente os números de `results/`, use `pip install -r requirements-lock.txt` no lugar de `pip install -r requirements.txt`: ele fixa as versões testadas das dependências.
- `pip install -e .` instala o pacote `pdi_defeitos` em modo editável: mudanças em `src/` valem na hora.
- `nbstripout --install` faz o Git ignorar as saídas dos notebooks. Confira com `nbstripout --status`. Se recriar o `.venv`, rode de novo, porque o filtro aponta para o Python do ambiente.

### 5. Obter o dataset (~150 MB)

O download exige um formulário na página oficial. Em
[mvtec.com › MVTec AD › Downloads](https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads),
baixe só a categoria `bottle` e rode:

```
python scripts/download_data.py --archive CAMINHO/PARA/bottle.tar.xz
```

Resultado: `data/raw/mvtec/bottle/{train,test,ground_truth}/`. O script confere as contagens esperadas.

### 6. Verificar

```
python scripts/check_env.py     # deve terminar com TUDO OK
pytest                          # todos os testes passando
```

## Reproduzir os resultados

Rode da raiz, com o ambiente ativo e nesta ordem, porque cada fase lê o que a anterior gravou:

```
python scripts/run_fase1.py     # exploração            → results/fase1/
python scripts/run_fase2.py     # partição e folds      → results/fase2/
python scripts/run_fase3.py     # referência e baseline → results/fase3/
python scripts/run_fase4.py     # denoising e bordas    → results/fase4/
python scripts/run_fase5a.py    # centro: Hough × Otsu  → results/fase5a/
python scripts/run_fase5.py     # segmentação A × B     → results/fase5/
python scripts/run_fase5b.py    # versão simplificada   → results/fase5b/
python scripts/ajuste_hough.py  # ajuste do Hough       → results/fase5c/
python scripts/run_fase6.py     # morfologia            → results/fase6/
python scripts/run_fase6b.py    # morfologia ampliada   → results/fase6b/
python scripts/run_fase6c.py    # filtro de arcos finos → results/fase6c/
python scripts/conferencia_fase8.py  # conferência: atributos de antes da limpeza → results/fase8/
python scripts/run_fase8.py     # atributos             → results/fase8/
python scripts/run_fase9.py     # classificação (~15 min) → results/fase9/
python scripts/run_fase10.py    # análise de erros e gargalos (~10 min) → results/fase10/
```

## Como trabalhamos com o Git

Regra geral: **`main` sempre funciona**. Cada fase é desenvolvida numa branch (`faseN-nome`) e entra na `main` por
Pull Request, revisado pelo outro integrante.

```
git checkout main && git pull
git checkout -b fase5-segmentacao
# ... trabalhar ...
git add . && git commit -m "Fase 5: K-means intra-imagem"
git push -u origin fase5-segmentacao
```

Combinados:

- Código reaproveitável vai para `src/pdi_defeitos/`. Notebooks e scripts só chamam funções e mostram resultados.
- Parâmetros ficam no `config.yaml`, nunca espalhados no código.
- Nunca suba o dataset (o `.gitignore` já bloqueia).
- Rode `pytest` antes de abrir um Pull Request.
- Se um `.ipynb` aparecer como modificado sem você ter mexido, é o filtro do `nbstripout`: `git add --renormalize notebooks/` e commit.

## Problemas comuns

| Sintoma | Solução |
| --- | --- |
| `python` não é reconhecido (Windows) | Reinstale o Python marcando "Add to PATH", ou use `py` no lugar de `python`. |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `ModuleNotFoundError: pdi_defeitos` | Ambiente não ativado ou faltou `pip install -e .` |
| Notebook não acha as bibliotecas | No VS Code, selecione o kernel `.venv` |
| `cv2.imread` devolve `None` | Caminho com acento no Windows; use `pdi_defeitos.io.load_image`, que já trata isso |
| `download_data.py` dá HTTP 404 | O link direto mudou; baixe pelo formulário (passo 5) e use `--archive` |
| `git checkout` reclama de notebooks modificados | Filtro do `nbstripout`; veja o último item dos combinados acima |

## Cronograma

Semanas relativas; o prazo final da disciplina ainda precisa ser confirmado.

| Semana | Fases | Marco | Status |
|---|---|---|---|
| 1 | 0–2: estrutura, exploração, partição | Partição salva com semente | ✅ |
| 2 | 3: referência, baseline e métricas | **M0:** baseline com Dice e FP medidos | ✅ |
| 3 | Pipeline mínimo de ponta a ponta (geometria + RF) | **M1:** primeira tabela de F1, mesmo ruim | ⏳ |
| 4 | 4: denoising e bordas | Filtro e variante de bordas escolhidos com critério | ✅ |
| 5 | 5a: centro por Hough e zonas (orientação do professor) | Hough testado e reprovado; zonas salvas | ✅ |
| 6 | 5–6: segmentação e morfologia | **M2:** Experimentos 1 e 2 | ✅ |
| 7–8 | 8–9: atributos completos e os dois classificadores | **M3:** Experimentos 3 e 4 | — |
| 9 | 10: resultados por tipo, galeria, testes de gargalo | Experimento 5 e análise de gargalos | — |
| 10 | 11: relatório | **M4:** relatório revisado | — |

A Fase 5a ocupou a semana de folga. Se faltar tempo, cortamos nesta ordem: HOG, classificação por tipo, extensão global × local.

## Referências

- Bergmann, P. et al. *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* CVPR, 2019.
- Bergmann, P. et al. *The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* IJCV, 2021.
- Immerkær, J. *Fast Noise Variance Estimation.* Computer Vision and Image Understanding, 1996.
- Documentação do [OpenCV](https://docs.opencv.org/), [scikit-image](https://scikit-image.org/docs/stable/) e [scikit-learn](https://scikit-learn.org/stable/).