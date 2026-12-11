<p align="center">
  <a href="./imgs/video.mp4"><img src="./imgs/readme/demo-preview.gif" width="100%" alt="Abertura animada do classificador Galaxy Zoo II, com a galáxia Messier 101 ao fundo"></a>
</p>

<div align="center">

# 🌌 Galaxy Soft · Rótulos Suaves no Galaxy Zoo 2

### 🪐 *Quando oito observadores enxergam braços espirais em uma galáxia e dois discordam, que sinal a rede neural deve aprender?* 🪐

*Projeto de **Tópicos Avançados em Sistemas Inteligentes** (Visão Computacional) · UESB · Ciência da Computação · 2026.2*

<br/>

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-0d2229?style=for-the-badge&logo=python&logoColor=8ee8ff)
![PyTorch CNN](https://img.shields.io/badge/PyTorch-SpiralCNN-1c2338?style=for-the-badge&logo=pytorch&logoColor=cc8bff)
![Galaxy Zoo 2](https://img.shields.io/badge/Galaxy_Zoo_2-15.642_Gal%C3%A1xias-132b24?style=for-the-badge&logo=apachearrow&logoColor=c4f2d3)
![Kaggle T4](https://img.shields.io/badge/Kaggle-GPU_Tesla_T4-111923?style=for-the-badge&logo=kaggle&logoColor=8ee8ff)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Pesos_%26_Modelo-f6d39a?style=for-the-badge&logo=huggingface&logoColor=0b1114)](https://huggingface.co/aitalo/galaxy-soft)

<br/>

<a href="https://italosleao.github.io/galaxy-zoo-classifier/"><img src="./imgs/readme/ver-demo.svg" height="30" alt="Ver a demo"></a>
<a href="#-resultados-experimentais"><img src="./imgs/readme/resultados.svg" height="30" alt="Resultados do teste"></a>
<a href="#-execução-local"><img src="./imgs/readme/executar-localmente.svg" height="30" alt="Executar localmente"></a>
<a href="https://italosleao.github.io/galaxy-zoo-classifier/"><img src="https://img.shields.io/badge/Holocron_ao_Vivo-Classifique_uma_Gal%C3%A1xia_no_Navegador-261b3a?style=for-the-badge&logo=starship&logoColor=cc8bff" height="30" alt="Abrir classificador ao vivo"></a>

<br/><br/>

| 🌀 **`soft` · Fração de votos** | ⚖ **`hard` · Maioria binária** | 🌫 **`smooth` · Suavização pareada** | 🧬 **5.601 parâmetros · 15 modelos** | 🔭 **10.522 galáxias no teste** |
|:---:|:---:|:---:|:---:|:---:|

</div>

---

## 🧭 Sumário

- [🌌 Sobre o projeto](#-sobre-o-projeto)
- [🚀 Autor](#-autor)
- [🪐 Etapas da missão](#-etapas-da-missão)
- [🛸 Arquitetura e fluxo experimental](#-arquitetura-e-fluxo-experimental)
- [🔭 Dataset e partições estelares](#-dataset-e-partições-estelares)
- [🧬 Pré-processamento e a rede SpiralCNN](#-pré-processamento-e-a-rede-spiralcnn)
- [📊 Resultados experimentais](#-resultados-experimentais)
- [🔬 Diagnóstico por votação e calibração](#-diagnóstico-por-votação-e-calibração)
- [🎮 Holocron interativo e inferência no navegador](#-holocron-interativo-e-inferência-no-navegador)
- [📚 Conteúdos de TASI no projeto](#-conteúdos-de-tasi-no-projeto)
- [🔧 Tecnologias](#-tecnologias)
- [⚡ Execução local](#-execução-local)
- [🔒 Cuidados para um resultado honesto](#-cuidados-para-um-resultado-honesto)
- [📜 Créditos e avisos](#-créditos-e-avisos)

---

## 🌌 Sobre o projeto

No catálogo astronômico **Galaxy Zoo 2 (GZ2)**, dezenas de voluntários inspecionam cada recorte telescópico e respondem a uma árvore morfológica sobre a estrutura da galáxia. Quando o pipeline tradicional converte esses votos em um rótulo binário (`0` ou `1`), uma galáxia espiral com **8 votos favoráveis em 10** recebe exatamente o mesmo alvo que outra com **unanimidade de 10 em 10** — descartando a ambiguidade visual registrada pelos observadores humanos.

Este projeto investiga se preservar essa incerteza coletiva durante o treinamento melhora a detecção de **braços espirais** (`has-spiral-arms-gz2`). Para isolar unicamente o efeito do sinal de supervisão, a mesma rede convolucional enxuta ([`SpiralCNN`](src/galaxy_soft/model.py), com **5.601 parâmetros**) foi treinada sob **três regimes pareados**, partindo dos mesmos pesos iniciais e percorrendo os mesmos lotes em cinco sementes independentes (`42` a `46`):

1. **`soft` (Rótulos suaves por galáxia):** treina diretamente com a fração empírica de votos $p_i = y_{\text{sim}} / n_{\text{total}}$ de cada imagem;
2. **`hard` (Rótulos duros):** treina com a classe majoritária binária $\{0, 1\}$;
3. **`smooth` (*Label smoothing* uniforme pareado):** aproxima a classe majoritária de $0{,}5$ por uma constante $\alpha = 0{,}3680$ calculada apenas no treino, igualando o afastamento médio do regime `soft` sem usar a votação individual de cada galáxia.

> [!NOTE]
> **Pergunta de pesquisa:** treinar uma CNN com a **fração real de votos de cada galáxia (`soft`)** supera não apenas o rótulo majoritário binário (`hard`), mas também uma **suavização uniforme de mesma intensidade média (`smooth`)**?

| Regime | Alvo de supervisão no treino | Galáxia com 8/10 votos “sim” | Galáxia com 10/10 votos “sim” | Papel no desenho experimental |
|:---:|---|:---:|:---:|---|
| 🌀 **`soft`** | Fração individual de votos $p_i \in [0, 1]$ | `0,800` | `1,000` | **Hipótese principal:** preserva a dificuldade morfológica de cada imagem |
| ⚖ **`hard`** | Classe majoritária $\mathbb{I}(p_i > 0{,}5)$ | `1,000` | `1,000` | **Linha de base clássica:** descarta a proporção de discordância |
| 🌫 **`smooth`** | $(1 - \alpha)\,y_i + 0{,}5\,\alpha$, com $\alpha = 0{,}3680$ | `0,816` | `0,816` | **Controle de regularização:** testa se o ganho vem só de encolher logits |

**Hipótese:** se `soft` batesse apenas `hard`, o ganho poderia vir simplesmente da regularização dos logits (efeito clássico de *label smoothing*). Superar `smooth` — que aplica exatamente o mesmo recuo médio em direção a $0{,}5$ — demonstra que **a fração de votos por galáxia carrega informação morfológica útil**. No teste oficial com **10.522 galáxias**, o regime `soft` venceu os dois controles nas **5 de 5 sementes**.

---

## 🚀 Autor

<div align="center">
<table>
<tr>
<td align="center">
<a href="https://github.com/ItaloSLeao">
<img src="https://github.com/ItaloSLeao.png" width="90" alt="Ítalo Leão"/><br/>
<sub><b>Ítalo Leão</b></sub><br/>
<sub>Ciência da Computação · UESB</sub>
</a>
</td>
</tr>
</table>
</div>

---

## 🪐 Etapas da missão

| Etapa | Descrição | Código / Artefato | Notebook registrado |
|:---:|---|---|---|
| **0** | Extração e auditoria das contagens de votos do GZ2 | [`labels.py`](src/galaxy_soft/labels.py), [`cli.py`](src/galaxy_soft/cli.py) | — |
| **1** | Particionamento estratificado e materialização do subconjunto fixo (`5.120` imagens) | [`splits.py`](src/galaxy_soft/splits.py), [`prepare_subset.py`](src/galaxy_soft/prepare_subset.py) | — |
| **2** | Reprodução piloto em CPU (`160` galáxias) e validação do pipeline em CUDA | [`dataset.py`](src/galaxy_soft/dataset.py), [`model.py`](src/galaxy_soft/model.py) | [`01_reproducao_piloto`](notebooks/01_reproducao_piloto_galaxy_zoo.ipynb), [`02_validacao_cuda`](notebooks/02_validacao_cuda_galaxy_zoo.ipynb) |
| **3** | Estudo comparativo intermediário em GPU (`2.560` galáxias · 5 sementes) | [`training.py`](src/galaxy_soft/training.py), [`experiment.py`](src/galaxy_soft/experiment.py) | [`03_comparacao_rotulos`](notebooks/03_comparacao_rotulos_galaxy_zoo.ipynb) |
| **4** | Treino final pareado em GPU Tesla T4 (`4.096` treino / `1.024` validação · 15 modelos) | [`experiment.py`](src/galaxy_soft/experiment.py), [`artifacts/checkpoints/`](artifacts/checkpoints/) | [`04_treino_final`](notebooks/04_treino_final_galaxy_zoo.ipynb) |
| **5** | Avaliação única no teste oficial (`10.522` galáxias), bootstrap, calibração e figuras | [`final_test.py`](src/galaxy_soft/final_test.py), [`artifacts/avaliacao/`](artifacts/avaliacao/) | [`05_avaliacao_reprodutivel`](notebooks/05_avaliacao_reprodutivel_galaxy_zoo.ipynb) |
| **6** | Servidor local, empacotamento binário dos 15 modelos e demo *sci-fi* no navegador | [`demo.py`](src/galaxy_soft/demo.py), [`pages.py`](src/galaxy_soft/pages.py), [`demo/galaxy-zoo/`](demo/galaxy-zoo/) | [GitHub Pages](https://italosleao.github.io/galaxy-zoo-classifier/) |

---

## 🛸 Arquitetura e fluxo experimental

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#0f1c24','primaryTextColor':'#eef0e8','primaryBorderColor':'#4fd1c5','lineColor':'#8ee8ff','secondaryColor':'#1b1930','tertiaryColor':'#231d12','fontFamily':'Trebuchet MS, Verdana, sans-serif'}}}%%
flowchart LR
    A["🔭 Galaxy Zoo 2\nParquets Hugging Face\nrev. 7d1040d"] --> B["🧹 Filtro de elegibilidade\nmín. 5 votos\nmaioria estrita"]
    B --> C["✂ Partições congeladas\n4.096 treino · 1.024 val\n10.522 teste oficial"]
    C --> D["🖼 Pré-processamento\nRGB 128x128 bilinear\nescala 0 a 1"]
    D --> E1["🌀 Regime soft\nfração p_i de votos"]
    D --> E2["⚖ Regime hard\nalvo binário 0 ou 1"]
    D --> E3["🌫 Regime smooth\nsuavização alfa = 0,368"]
    E1 --> F["🧬 SpiralCNN · 5.601 params\n5 sementes x 3 regimes\nmesmos pesos e lotes"]
    E2 --> F
    E3 --> F
    F --> G["🎯 Teste oficial único\n10.522 galáxias\nbootstrap 2.000x"]
    G --> H["🛰 Holocron Web e CAM 64x64\ninferência JS e servidor local"]
```

### Estrutura do repositório

```text
galaxy-soft/
├── requirements.txt                # dependências do projeto + instalação editável (-e .)
├── pyproject.toml                  # metadados do pacote Python e script de linha de comando
├── src/galaxy_soft/
│   ├── labels.py                   # validação e extração das colunas de votos de braços espirais
│   ├── cli.py                      # interface CLI para exportação de rótulos (galaxy-soft)
│   ├── splits.py                   # divisão estratificada determinística (seed 42) do split de treino
│   ├── prepare_subset.py           # download dos Parquets (rev. 7d1040d) e extração atômica das imagens
│   ├── dataset.py                  # GalaxySpiralDataset: conversão RGB, bilinear 128×128 e tensor [0, 1]
│   ├── model.py                    # arquitetura SpiralCNN (5.601 parâmetros treináveis)
│   ├── training.py                 # laço de época com BCEWithLogitsLoss para alvos soft, hard e smooth
│   ├── evaluation.py               # avaliação em modo inferência, matriz de confusão 2×2 e F1-macro
│   ├── experiment.py               # treino pareado dos 3 regimes com pesos iniciais e lotes idênticos
│   ├── evaluate_checkpoint.py      # reavaliação isolada de checkpoints .pt salvos
│   ├── final_test.py               # auditoria de commit e avaliação dos 15 modelos no teste oficial
│   ├── study.py                    # leitura verificada (SHA-256) das métricas, estratos e calibração
│   ├── demo.py                     # servidor HTTP local em Python para classificação e consulta do estudo
│   └── pages.py                    # exportador estático (weights.bin + results.json) para GitHub Pages
├── notebooks/                      # 5 notebooks executados do piloto em CPU à auditoria final do teste
├── artifacts/
│   ├── checkpoints/                # 5 ZIPs de treino final (sementes 42–46) + previsões de validação
│   ├── gz2_test_final/             # ZIP oficial com logits e classes previstas nas 10.522 galáxias
│   └── avaliacao/                  # 9 figuras (PNG/SVG), 27 tabelas CSV, planilha XLSX e manifesto SHA-256
├── demo/galaxy-zoo/                # interface sci-fi (Star Wars / Messier 101), CAM 64×64 e motor JS puro
├── hf-model/                       # artefato publicado no Hugging Face Hub (model.safetensors + model.py)
└── imgs/                           # prévia animada, vídeo da demo, botões SVG e capturas numeradas
```

---

## 🔭 Dataset e partições estelares

Os dados provêm da distribuição pública [`mwalmsley/gz2`](https://huggingface.co/datasets/mwalmsley/gz2) no Hugging Face Hub, fixada na revisão imutável [`7d1040d`](https://huggingface.co/datasets/mwalmsley/gz2/commit/7d1040db6ae5da099c710e3a6114349d846481d4), derivada da árvore de classificação morfológica de [Willett et al. (2013)](https://doi.org/10.1093/mnras/stt1458).

**Critério de inclusão.** Nem toda galáxia do catálogo passa pela pergunta de braços espirais com votos suficientes. Entram no estudo apenas registros que satisfazem simultaneamente:
- **Mínimo de 5 votos válidos** na pergunta `has-spiral-arms-gz2` (`yes + no == total_votes >= 5`);
- **Maioria estrita** a favor ou contra a presença de braços (`yes != no`, eliminando empates exatos em `0,50` para que a classe majoritária de referência no teste seja inequívoca).

| Partição | Origem no GZ2 | Galáxias | Classe `0` (Sem espiral) | Classe `1` (Com espiral) | Proporção positiva | Votos por galáxia (mediana · IIQ) |
|---|---|---:|---:|---:|---:|:---:|
| 🏋 **Treino** | Subconjunto estratificado de `train` | **4.096** | 2.235 | 1.861 | 45,4% | ≥ 5 votos |
| 🧪 **Validação** | Subconjunto estratificado de `train` | **1.024** | 541 | 483 | 47,2% | 14 (7 – 28) |
| 🎯 **Teste Oficial** | Split oficial `test` completo elegível | **10.522** | 5.888 | 4.634 | 44,0% | 13 (7 – 27) |
| **Total no estudo** | **Revisão `7d1040d`** | **15.642** | **8.664** | **6.978** | **44,6%** | — |

<div align="center">
  <img src="./artifacts/avaliacao/figuras/01_perfil_das_votacoes.png" width="90%" alt="Distribuição das frações de votos e volume de votos por galáxia nas partições de validação e teste"/>
  <br/>
  <sub><i>Perfil das votações dos voluntários: distribuição bimodal das frações de votos “sim” e relação entre volume de votos e consenso morfológico.</i></sub>
</div>

<br/>

**Estrutura dos estratos de votação no teste oficial (`10.522` galáxias):**
- **Por margem em relação ao empate ($|p_i - 0{,}50|$):** **1.423** galáxias em votação apertada (`até 0,10`), **2.262** em concordância moderada (`0,10–0,25`) e **6.837** em consenso amplo (`acima de 0,25`).
- **Por quantidade de observadores ($n_i$):** **4.318** galáxias com `5–9` votos, **2.344** com `10–19` votos e **3.860** com `20 ou mais` votos (onde se concentra a maior fração de espirais visíveis, pois a pergunta de braços espirais fica num ramo intermediário da árvore do GZ2).

---

## 🧬 Pré-processamento e a rede SpiralCNN

### 1. Padronização das imagens (`src/galaxy_soft/dataset.py`)

O pré-processamento é determinístico, idêntico nos três regimes e **livre de estatísticas ajustadas no dataset** (evitando qualquer risco de vazamento entre partições):
- Conversão explícita de qualquer imagem de entrada para **3 canais RGB**;
- Redimensionamento para **`128 × 128` pixels** com **interpolação bilinear** (`Image.Resampling.BILINEAR`);
- Reordenação para tensor `CHW` (`3 × 128 × 128`) em `float32` e reescalonamento linear de `[0, 255]` para **`[0, 1]`** (`div(255)`), sem *data augmentation* aleatória para manter os pixels vistos por `soft`, `hard` e `smooth` rigorosamente idênticos lote a lote.

### 2. Arquitetura enxuta (`src/galaxy_soft/model.py`)

Para evitar sobreparametrização e manter o foco experimental na função de supervisão (e ainda viabilizar inferência instantânea de 15 modelos direto no navegador), a **`SpiralCNN`** possui apenas **5.601 parâmetros**:

```text
Entrada RGB: 3 × 128 × 128  (valores em [0, 1])
  ├── Conv2d(3 → 16, kernel 3×3, padding 1) + ReLU      [432 pesos + 16 vieses   =   448 params]
  ├── MaxPool2d(2×2)                                    [mapa 16 × 64 × 64]
  ├── Conv2d(16 → 32, kernel 3×3, padding 1) + ReLU     [4.608 pesos + 32 vieses = 4.640 params]
  ├── AdaptiveAvgPool2d(4×4)                            [mapa 32 × 4 × 4 → vetor de 512 features]
  └── Linear(512 → 1)                                   [512 pesos + 1 viés      =   513 params]
Saída escalar: 1 logit por galáxia  (score = σ(logit), classe 1 se logit ≥ 0 / score ≥ 0,50)
```

| Hiperparâmetro | Valor fixado no protocolo | Motivo metodológico |
|---|---|---|
| **Otimizador** | `Adam` (`lr = 0,001`, $\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$) | Convergência estável sem agendamento dependente de validação |
| **Função de perda** | `BCEWithLogitsLoss` | Aceita tanto alvos binários $\{0, 1\}$ quanto probabilidades contínuas $[0, 1]$ |
| **Épocas e lote** | `20 épocas` fixas · `batch_size = 32` | Usa sempre o checkpoint da **última época**, sem *early stopping* na validação |
| **Limiar de decisão** | `logit ≥ 0` (`score ≥ 0,50`) | Limiar canônico pré-fixado, sem ajuste oportunista pós-treino |
| **Sementes** | `42`, `43`, `44`, `45`, `46` | 5 inicializações × 3 regimes = **15 modelos** avaliados de forma pareada |

<details open>
<summary><b>🌀 Detalhamento matemático dos três regimes e do pareamento de suavização</b></summary>

<br/>

Em cada semente $s \in \{42, 43, 44, 45, 46\}$, `experiment.py` instancia um único `initial_model = SpiralCNN()` após `torch.manual_seed(s)` e clona seus pesos exatos (`deepcopy`) para os três regimes, além de reiniciar o embaralhador `torch.Generator().manual_seed(s)` do `DataLoader`. Assim, na época $t$ e passo $k$, os três modelos recebem **exatamente as mesmas 32 galáxias na mesma ordem**, mudando apenas o alvo $y_i^*$ entregue à `BCEWithLogitsLoss`:

- **Regime `soft`:** $y_i^{\text{soft}} = p_i = \dfrac{\text{votos sim}_i}{\text{total de votos}_i}$
- **Regime `hard`:** $y_i^{\text{hard}} = \mathbb{I}(p_i \ge 0{,}5) \in \{0, 1\}$
- **Regime `smooth`:** $y_i^{\text{smooth}} = (1 - \alpha)\,y_i^{\text{hard}} + 0{,}5\,\alpha$, onde $\alpha$ é calibrado **exclusivamente nas $N = 4.096$ galáxias de treino**:

$$\alpha = \frac{2}{N}\sum_{i=1}^{N} \min(p_i,\, 1 - p_i) = 0{,}3680$$

Com essa definição, o afastamento médio $|y_i^{\text{smooth}} - y_i^{\text{hard}}| = 0{,}5\,\alpha = 0{,}1840$ coincide exatamente com o afastamento médio $|y_i^{\text{soft}} - y_i^{\text{hard}}|$ no conjunto de treino — fixando os alvos suavizados em **`0,816`** para a classe positiva e **`0,184`** para a classe negativa.

</details>

---

## 📊 Resultados experimentais

> [!IMPORTANT]
> Todos os modelos foram treinados uma única vez por semente nas **4.096** galáxias de treino (commit congelado [`c6d1355`](https://github.com/ItaloSLeao/galaxy-zoo-classifier/commit/c6d1355207ebeebcf7ee119dc7da0a9600d3ff88)) e avaliados nos checkpoints finais da 20ª época sobre o **teste oficial de 10.522 galáxias**, sem reajuste de pesos, época ou limiar.

### Desempenho por semente no teste oficial (`F1-macro`)

Na semente `42`, preservar a votação individual de cada galáxia rendeu **+2,33 pontos percentuais** de F1-macro sobre a suavização uniforme. Na semente `44`, a vantagem foi de **+0,16 p.p.** O regime `soft` superou `smooth` e `hard` **nas cinco repetições**:

| Semente | ⚖ `hard` | 🌫 `smooth` | 🌀 `soft` | Ganho `soft − smooth` | Ganho `soft − hard` |
|:---:|---:|---:|---:|---:|---:|
| **42** | 0,7121 | 0,7075 | **0,7307** | +2,33 p.p. | +1,86 p.p. |
| **43** | 0,7384 | 0,7392 | **0,7431** | +0,40 p.p. | +0,47 p.p. |
| **44** | 0,7273 | 0,7354 | **0,7370** | +0,16 p.p. | +0,97 p.p. |
| **45** | 0,7389 | 0,7410 | **0,7451** | +0,40 p.p. | +0,62 p.p. |
| **46** | 0,7115 | 0,7178 | **0,7274** | +0,96 p.p. | +1,60 p.p. |
| **Média ± DP** | **0,7256 ± 0,0135** | **0,7282 ± 0,0148** | **0,7367 ± 0,0076** | **+0,85 p.p.** | **+1,10 p.p.** |

<div align="center">
  <img src="./artifacts/avaliacao/figuras/03_validacao_teste.png" width="90%" alt="Comparação de F1-macro entre validação e teste oficial nos três regimes e cinco sementes"/>
  <br/>
  <sub><i>Consistência entre validação (1.024 galáxias) e teste oficial (10.522 galáxias): o regime soft lidera em todas as sementes e reduz pela metade o desvio-padrão entre inicializações (0,0076 contra 0,0148 em smooth).</i></sub>
</div>

<br/>

### Comparação multimétrica (média das 5 sementes no teste oficial)

| Métrica | ⚖ `hard` | 🌫 `smooth` | 🌀 `soft` | Melhor regime |
|---|---:|---:|---:|:---:|
| **F1-macro (métrica primária)** | 0,7256 | 0,7282 | **0,7367** | 🌀 `soft` |
| **Acurácia** | 73,08% | 73,31% | **73,97%** | 🌀 `soft` |
| **Acurácia balanceada** | 72,72% | 72,95% | **73,87%** | 🌀 `soft` |
| **ROC-AUC** | 0,8071 | 0,8092 | **0,8136** | 🌀 `soft` |
| **Average Precision (PR-AUC)** | 0,7138 | 0,7212 | **0,7277** | 🌀 `soft` |
| **Recall · Com braços espirais (classe 1)** | 69,71% | 69,95% | **73,06%** | 🌀 `soft` |
| **Recall · Sem braços espirais (classe 0)** | 75,73% | **75,95%** | 74,68% | 🌫 `smooth` |
| **Brier Score (contra maioria)** ↓ | 0,1799 | 0,1881 | **0,1782** | 🌀 `soft` |
| **MSE (contra fração de votos)** ↓ | 0,0861 | 0,0825 | **0,0780** | 🌀 `soft` |
| **ECE · Erro de calibração (fração de votos)** ↓ | 0,0724 | 0,0608 | **0,0338** | 🌀 `soft` |

### Contrastes pareados por bootstrap estratificado (`2.000` reamostragens)

| Contraste avaliado | Diferença média ($\Delta$ F1-macro) | IC 95% pareado | IC ajustado (Bonferroni) | Sementes com ganho |
|---|---:|:---:|:---:|:---:|
| **🌀 `soft` − 🌫 `smooth`** *(comparação principal)* | **+0,85 p.p.** | `[+0,62 ; +1,07 p.p.]` | `[+0,57 ; +1,13 p.p.]` | **5 de 5** |
| **🌀 `soft` − ⚖ `hard`** | **+1,10 p.p.** | `[+0,86 ; +1,35 p.p.]` | `[+0,81 ; +1,39 p.p.]` | **5 de 5** |
| **🌫 `smooth` − ⚖ `hard`** | **+0,25 p.p.** | `[+0,10 ; +0,41 p.p.]` | `[+0,06 ; +0,44 p.p.]` | 4 de 5 |

<div align="center">
  <img src="./artifacts/avaliacao/figuras/06_ganhos_pareados_f1_macro.png" width="88%" alt="Diferenças pareadas de F1-macro com intervalos de confiança via bootstrap"/>
  <br/>
  <sub><i>Ganhos pareados de F1-macro no teste oficial: os intervalos de confiança de 95% (individual e corrigido por Bonferroni) de soft − smooth e soft − hard permanecem inteiramente acima de zero.</i></sub>
</div>

---

## 🔬 Diagnóstico por votação e calibração

### 🔍 O que o experimento revelou

- 🌀 **Mais braços espirais recuperados (+3,11 p.p. de sensibilidade):** o ganho do `soft` veio sobretudo da recuperação de galáxias espirais reais — o recall médio da classe positiva subiu de **69,95%** (`smooth`) e **69,71%** (`hard`) para **73,06%** (`soft`), trocando uma pequena fração de especificidade na classe negativa (`75,95%` → `74,68%`) por um equilíbrio macro superior.
- ⚖ **Menor variância entre sementes:** o desvio-padrão do F1-macro caiu quase pela metade em `soft` (**0,0076**, contra **0,0148** em `smooth` e **0,0135** em `hard`). A supervisão contínua estabiliza o ponto de operação da rede entre inicializações distintas.
- 🎯 **Onde aparecem os acertos líquidos:** na decomposição exploratória por margem de votos, todas as três abordagens enfrentam dificuldade natural perto do empate (`margem ≤ 0,10`, F1-macro ~0,57). Já a maior vantagem líquida de acertos de `soft` sobre `smooth` surge nas galáxias **mais distantes do empate (`margem > 0,25`, 6.837 imagens)** — porque `smooth` força um teto artificial de `0,816` mesmo em espirais unânimes (`1,000`), comprimindo excessivamente os escores positivos, enquanto `soft` aplica suavização apenas onde os voluntários realmente divergiram.
- 📐 **Calibração fiel aos observadores humanos:** ao comparar a probabilidade prevista $\sigma(\text{logit})$ diretamente com a fração empírica de votos das galáxias, o Erro Esperado de Calibração (ECE) cai de **0,0724** (`hard`) e **0,0608** (`smooth`) para **0,0338** (`soft`). Além de classificar melhor a maioria, a rede aprende a estimar o grau de consenso humano.
- 🎚 **Ganho não depende de sintonia fina de limiar:** a varredura de limiares na validação mostra que `0,50` (`logit ≥ 0`) já opera próximo ao pico da curva de F1-macro do regime `soft`, enquanto `hard` e `smooth` oscilam mais entre sementes.

<details>
<summary><b>📈 Abrir galeria completa de curvas de treino, ROC/PR, matrizes de confusão e calibração</b></summary>

<br/>

<div align="center">

**1. Evolução da perda no treino (20 épocas · 5 sementes)**

<img src="./artifacts/avaliacao/figuras/02_curvas_de_treino.png" width="88%" alt="Curvas de loss de treino por época nos três regimes"/>

<br/><br/>

**2. Curvas ROC e Precisão-Revocação no teste oficial**

<img src="./artifacts/avaliacao/figuras/04_curvas_roc_pr_teste.png" width="88%" alt="Curvas ROC e Precision-Recall dos três regimes no teste oficial"/>

<br/><br/>

**3. Matrizes de confusão médias no teste oficial (`10.522` galáxias)**

<img src="./artifacts/avaliacao/figuras/05_confusao_media_por_semente.png" width="90%" alt="Matrizes de confusão médias por regime no teste oficial"/>

<br/><br/>

**4. Curvas de calibração contra a maioria binária e contra a fração de votos**

<img src="./artifacts/avaliacao/figuras/07_calibracao_duas_referencias.png" width="88%" alt="Calibração dos três regimes contra classe majoritária e fração de votos"/>

<br/><br/>

**5. Saldo pareado de acertos por margem e faixa de votos & sensibilidade ao limiar**

<img src="./artifacts/avaliacao/figuras/08_erros_pareados_por_votacao.png" width="88%" alt="Erros e ganhos pareados por estrato de votação"/>

<br/><br/>

<img src="./artifacts/avaliacao/figuras/09_sensibilidade_limiar_validacao.png" width="82%" alt="Sensibilidade do F1-macro ao limiar de decisão na validação"/>

</div>

</details>

---

## 🎮 Holocron interativo e inferência no navegador

🌐 **Acesse ao vivo:** **[italosleao.github.io/galaxy-zoo-classifier](https://italosleao.github.io/galaxy-zoo-classifier/)**

A interface web foi projetada como uma estação de observação *sci-fi* inspirada em **Star Wars** e **astronomia de campo profundo** — combinando a galáxia espiral **Messier 101** e o campo estelar do **ESO** com tipografia *Star Jedi*, abertura em perspectiva estilo *opening crawl*, silhuetas vetoriais animadas (*Millennium Falcon*, *Star Destroyer*, *Estrela da Morte* e saltos no hiperespaço) e paisagem sonora opcional com tema espacial e bipes esporádicos do *R2-D2*.

| Recurso da interface | O que faz na estação de classificação |
|---|---|
| **📤 Escolher / arrastar imagem** | Classifica qualquer foto `JPG`, `PNG` ou `WebP` (até 12 MB) localmente, sem enviar bytes a servidores externos |
| **🎲 Seletor de semente (`42`–`46`)** | Alterna em tempo real entre os trios pareados (`soft`, `hard`, `smooth`) das 5 rodadas experimentais |
| **🔥 Regiões analisadas (CAM `64 × 64`)** | Projeta sobre a galáxia o mapa de ativação de classe da 2ª camada convolucional para cada regime individualmente |
| **🪐 Galáxias do estudo & Teste oficial** | Compara lado a lado os escores dos 3 modelos com o placar real de votos dos voluntários do Galaxy Zoo 2 |
| **✨ Controles de cabine (`II` e Áudio)** | O emblema `II` no topo pausa/retoma os voos espaciais; o botão de som controla a trilha sonora e o *R2-D2* |

### Como os 15 modelos rodam direto no navegador

- No deploy estático ([`pages.py`](src/galaxy_soft/pages.py)), um desempacotador restrito valida o `code_commit.txt` de cada ZIP e extrai os **5.601 pesos `float32`** dos 15 checkpoints (`5 sementes × 3 regimes = 84.015 floats`, apenas **~336 KB** em `data/weights.bin`).
- No cliente ([`inference.js`](demo/galaxy-zoo/inference.js)), o pipeline reproduz em JavaScript puro — sem WebAssembly nem bibliotecas externas — **o exato filtro bilinear em ponto fixo do Pillow**, seguido de `Conv2d 3×3 + ReLU`, `MaxPool2d`, `AdaptiveAvgPool2d 4×4`, camada `Linear` e o mapa CAM `64 × 64`.
- A auditoria automatizada em [`24_inferencia_resumo.csv`](artifacts/avaliacao/tabelas/24_inferencia_resumo.csv) confirma **paridade numérica exata ($\Delta\text{logit}_{\max} = 0{,}0$ e $100\%$ de concordância)** entre a inferência da demo e o PyTorch.

<div align="center">

| **01. Cabine de entrada da demo** | **04. Painel de resultados do teste oficial** |
|:---:|:---:|
| <img src="./imgs/01-capa-galaxy-zoo-ii.png" width="100%" alt="Capa do Galaxy Zoo II com os atalhos para escolher uma imagem e consultar o teste"/> | <img src="./imgs/04-resultados-do-teste-oficial.png" width="100%" alt="Painel com o desempenho dos regimes por semente e a matriz de confusão"/> |

</div>

<details>
<summary><b>🖼 Ver todas as capturas da demo (classificação e comparação com voluntários)</b></summary>

<br/>

<div align="center">

| **02. Maioria dos modelos detecta braços espirais** | **03. Maioria indica ausência de braços** |
|:---:|:---:|
| <img src="./imgs/02-classificador-tem-espiral.png" width="100%" alt="Classificador exibindo a imagem enviada, os três escores e o veredito Tem espiral"/> | <img src="./imgs/03-classificador-nao-tem-espiral.png" width="100%" alt="Classificador exibindo os escores e o veredito Não tem espiral"/> |

| **05. Galáxia com consenso pró-espiral** | **06. Galáxia com votação apertada** | **07. Galáxia com consenso sem braços** |
|:---:|:---:|:---:|
| <img src="./imgs/05-exemplo-maioria-com-bracos.png" width="100%" alt="Votos dos voluntários e previsões dos modelos para o exemplo com maioria a favor de braços"/> | <img src="./imgs/06-exemplo-votacao-apertada.png" width="100%" alt="Comparação entre os modelos e os votos dos voluntários em uma galáxia com pouca concordância"/> | <img src="./imgs/07-exemplo-maioria-sem-bracos.png" width="100%" alt="Votos dos voluntários e previsões dos modelos para o exemplo com maioria sem braços"/> |

</div>

</details>

> [!WARNING]
> **Domínio astronômico:** a `SpiralCNN` sempre emite um escore sigmoide para a pergunta sobre braços espirais. Fotografias fora do domínio do Galaxy Zoo 2 — inclusive objetos cotidianos que não sejam galáxias — podem receber escores altos. Os escores exibidos não constituem probabilidades calibradas para imagens externas ao levantamento telescópico.

---

## 📚 Conteúdos de TASI no projeto

| Eixo da disciplina | Conceito aplicado | Onde aparece no repositório |
|---|---|---|
| **Processamento digital de imagens** | Conversão de espaço de cor (`RGB`) e quantização `[0, 1]` | [`dataset.py`](src/galaxy_soft/dataset.py) e [`inference.js`](demo/galaxy-zoo/inference.js) |
| | Filtragem espacial e reamostragem bilinear (`128 × 128`) com núcleo triangular antialiasing | `Image.Resampling.BILINEAR` e implementação em ponto fixo no navegador |
| **Supervisão, métricas e avaliação** | Rótulos suaves (*soft labels*), rótulos duros e *label smoothing* controlado | [`training.py`](src/galaxy_soft/training.py) e [`experiment.py`](src/galaxy_soft/experiment.py) |
| | Particionamento estratificado, matriz de confusão `2 × 2`, F1-macro, ROC-AUC e PR-AUC | [`splits.py`](src/galaxy_soft/splits.py), [`evaluation.py`](src/galaxy_soft/evaluation.py) e [`study.py`](src/galaxy_soft/study.py) |
| | Calibração probabilística (Brier Score, MSE de votos e ECE) e bootstrap estratificado pareado | [`05_avaliacao_reprodutivel`](notebooks/05_avaliacao_reprodutivel_galaxy_zoo.ipynb) e [`artifacts/avaliacao/`](artifacts/avaliacao/) |
| **Redes neurais e visão computacional** | Convolução 2D (`3×3`), ativação não linear (`ReLU`), `MaxPool2d` e `AdaptiveAvgPool2d` | [`model.py`](src/galaxy_soft/model.py) (`SpiralCNN`, 5.601 parâmetros) |
| | Retropropagação com `BCEWithLogitsLoss`, otimização `Adam` e análise treino × validação × teste | [`training.py`](src/galaxy_soft/training.py) e [`13_treino_val_teste.csv`](artifacts/avaliacao/tabelas/13_treino_val_teste.csv) |
| | Interpretabilidade visual via Mapa de Ativação de Classe (CAM `64 × 64`) | Seletor *Regiões analisadas* em [`demo/galaxy-zoo/`](demo/galaxy-zoo/) |

---

## 🔧 Tecnologias

<div align="center">

![Python](https://img.shields.io/badge/Python_3.11%2B-0d2229?style=flat-square&logo=python&logoColor=8ee8ff)
![PyTorch](https://img.shields.io/badge/PyTorch-1c2338?style=flat-square&logo=pytorch&logoColor=cc8bff)
![Pillow](https://img.shields.io/badge/Pillow-16353b?style=flat-square&logo=python&logoColor=c4f2d3)
![Hugging Face Hub](https://img.shields.io/badge/Hugging_Face_Hub-2b2313?style=flat-square&logo=huggingface&logoColor=f6d39a)
![PyArrow](https://img.shields.io/badge/PyArrow_Parquet-132b24?style=flat-square&logo=apachearrow&logoColor=c4f2d3)
![NumPy](https://img.shields.io/badge/NumPy-152232?style=flat-square&logo=numpy&logoColor=8ee8ff)
![SciPy](https://img.shields.io/badge/SciPy-1a253a?style=flat-square&logo=scipy&logoColor=b6b9ec)
![scikit-learn](https://img.shields.io/badge/scikit--learn-241d33?style=flat-square&logo=scikitlearn&logoColor=cc8bff)
![pandas](https://img.shields.io/badge/pandas-191e30?style=flat-square&logo=pandas&logoColor=8ee8ff)
![Matplotlib](https://img.shields.io/badge/Matplotlib-162b28?style=flat-square&logo=python&logoColor=c4f2d3)
![Jupyter](https://img.shields.io/badge/Jupyter_%26_Kaggle_T4-261d14?style=flat-square&logo=jupyter&logoColor=f6d39a)
![JavaScript](https://img.shields.io/badge/JavaScript_ES2022-262312?style=flat-square&logo=javascript&logoColor=f6d39a)
![HTML5](https://img.shields.io/badge/HTML5-1c182b?style=flat-square&logo=html5&logoColor=cc8bff)
![CSS3](https://img.shields.io/badge/CSS3-182334?style=flat-square&logo=css&logoColor=8ee8ff)
![GitHub Actions](https://img.shields.io/badge/GitHub_Pages_CI%2FCD-111923?style=flat-square&logo=githubactions&logoColor=8ee8ff)

</div>

| Camada | Ferramentas | Papel no projeto |
|---|---|---|
| **Catálogo e Parquets** | `huggingface-hub`, `pyarrow` | Download reprodutível dos Parquets do GZ2 (`rev. 7d1040d`) e leitura em lotes das imagens e votos |
| **Rede neural e imagens** | `torch`, `Pillow` | Reamostragem RGB bilinear `128 × 128`, treino pareado da `SpiralCNN` e avaliação dos 15 checkpoints |
| **Análise estatística** | `numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib` | Bootstrap estratificado (`2.000` réplicas), curvas ROC/PR, ECE de calibração, tabelas CSV/XLSX e figuras SVG/PNG |
| **Interface e inferência web** | `HTML5`, `CSS3`, `JavaScript` puro, `http.server` | Estação interativa *sci-fi*, CAM `64 × 64`, inferência neural no navegador (`weights.bin`) e servidor Python local |
| **Infraestrutura e publicação** | Kaggle (`GPU Tesla T4`), GitHub Actions, Hugging Face | Execução dos treinos em CUDA, deploy estático contínuo no GitHub Pages e distribuição dos pesos em `safetensors` |

---

## ⚡ Execução local

Com **Python 3.11 ou superior**, crie o ambiente virtual na raiz do projeto e instale as dependências pelo [`requirements.txt`](requirements.txt):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

A demo local utiliza os cinco ZIPs de treino final (um por semente) e o ZIP com as previsões do teste oficial, já incluídos no repositório nesta estrutura padrão:

```text
artifacts/
├── checkpoints/
│   ├── gz2_treino_final_seed_42.zip
│   ├── gz2_treino_final_seed_43.zip
│   ├── gz2_treino_final_seed_44.zip
│   ├── gz2_treino_final_seed_45.zip
│   └── gz2_treino_final_seed_46.zip
└── gz2_test_final/
    └── gz2_resultados_teste_42_46.zip
```

Inicie o servidor local:

```bash
python -m galaxy_soft.demo
```

Abra [`http://127.0.0.1:8000`](http://127.0.0.1:8000) no navegador. Se os artefatos estiverem em outros caminhos, informe `--checkpoints-dir` e `--results-zip`. Para gerar o pacote estático idêntico ao publicado no GitHub Pages, execute `python -m galaxy_soft.pages --output _site`.

### Roteiro dos notebooks registrados

| Notebook | O que executa | Ambiente | Tempo aproximado |
|---|---|:---:|:---:|
| [`01_reproducao_piloto_galaxy_zoo.ipynb`](notebooks/01_reproducao_piloto_galaxy_zoo.ipynb) | Validação funcional fim a fim do treino pareado no subconjunto piloto | CPU | ~1 min |
| [`02_validacao_cuda_galaxy_zoo.ipynb`](notebooks/02_validacao_cuda_galaxy_zoo.ipynb) | Verificação de determinismo e execução em acelerador CUDA | GPU Tesla T4 | < 1 min |
| [`03_comparacao_rotulos_galaxy_zoo.ipynb`](notebooks/03_comparacao_rotulos_galaxy_zoo.ipynb) | Estudo intermediário nos 3 regimes × 5 sementes (`2.560` galáxias) | GPU Tesla T4 | ~25 min |
| [`04_treino_final_galaxy_zoo.ipynb`](notebooks/04_treino_final_galaxy_zoo.ipynb) | Treino oficial congelado (`4.096` treino / `1.024` val) gerando os 15 checkpoints | GPU Tesla T4 | ~16 min / semente |
| [`05_avaliacao_reprodutivel_galaxy_zoo.ipynb`](notebooks/05_avaliacao_reprodutivel_galaxy_zoo.ipynb) | Auditoria SHA-256, avaliação nas `10.522` galáxias de teste, bootstrap e 9 figuras | CPU | ~3 min |

<details>
<summary><b>🛠 Comandos de preparação dos Parquets, treino completo e reavaliação do teste oficial</b></summary>

<br/>

Execute os comandos na raiz do repositório. Ajuste `DATA_DIR` para a pasta onde está o arquivo `gz2_train_votes.csv` extraído dos cinco Parquets de treino (revisão [`7d1040d`](https://huggingface.co/datasets/mwalmsley/gz2/commit/7d1040db6ae5da099c710e3a6114349d846481d4)), contendo `id_str` e as três colunas de contagem definidas em [`labels.py`](src/galaxy_soft/labels.py).

#### 1. Preparação das partições e treino das 5 sementes

```bash
DATA_DIR="$HOME/galaxy-zoo-data"

python -m galaxy_soft.splits "$DATA_DIR/gz2_train_votes.csv" "$DATA_DIR/gz2_split_v1"
python -m galaxy_soft.prepare_subset "$DATA_DIR" "$DATA_DIR/gz2_t4_5120"

for seed in 42 43 44 45 46; do
  python -m galaxy_soft.experiment "$DATA_DIR/gz2_t4_5120" \
    --epochs 20 --batch-size 32 --seed "$seed" --device cuda \
    --predictions-dir "$DATA_DIR/validation" \
    --checkpoints-dir "$DATA_DIR/model-weights"
done
```

Em máquinas sem GPU NVIDIA, substitua `--device cuda` por `--device cpu`.

#### 2. Avaliação direta no teste oficial (`10.522` galáxias)

Para reproduzir a avaliação oficial usando os 15 modelos já publicados em `artifacts/checkpoints/` sem repetir o treinamento:

```bash
python -m galaxy_soft.final_test "$DATA_DIR" artifacts/checkpoints
```

A rotina confere o `code_commit.txt` de cada pacote ZIP, garante interseção vazia entre os IDs de treino e do split `test-00000-of-00001.parquet` e grava o arquivo `gz2_resultados_teste_42_46.zip`.

</details>

---

## 🔒 Cuidados para um resultado honesto

- 🧊 **Fonte de dados fixada por hash:** tanto a preparação do treino quanto a avaliação final baixam o Galaxy Zoo 2 preso ao commit [`7d1040d`](https://huggingface.co/datasets/mwalmsley/gz2/commit/7d1040db6ae5da099c710e3a6114349d846481d4), registrando os hashes `SHA-256` de `train.csv`, `val.csv` e `test.csv`.
- 🚫 **Zero vazamento entre partições:** [`experiment.py`](src/galaxy_soft/experiment.py) aborta se houver qualquer `id_str` repetido ou compartilhado entre treino e validação, e [`final_test.py`](src/galaxy_soft/final_test.py) verifica que nenhuma das `10.522` galáxias do teste aparece no catálogo de treino.
- ⚖ **Pareamento estrito de pesos e lotes:** para cada semente, `soft`, `hard` e `smooth` partem de uma cópia exata dos mesmos pesos iniciais (`deepcopy`) e percorrem exatamente a mesma sequência de lotes embaralhados. Qualquer diferença final provém exclusivamente dos alvos de supervisão.
- 🧪 **Controle `smooth` sem olhar validação ou teste:** a intensidade de suavização uniforme ($\alpha = 0{,}3680$) é computada apenas a partir das frações de votos das `4.096` imagens de treino.
- ⏱ **Sem *early stopping* nem ajuste de limiar:** todas as execuções treinam por **20 épocas fixas** e avaliam o checkpoint da última época com o limiar canônico `logit ≥ 0` (`score ≥ 0,50`), impedindo seleção oportunista na validação.
- 🔐 **Proveniência auditada criptograficamente:** cada pacote de pesos carrega o hash do commit de treino (`c6d1355`), validado antes da inferência; todos os hashes de entrada e saída estão documentados em [`artifacts/avaliacao/manifesto.json`](artifacts/avaliacao/manifesto.json).

---

## 📜 Créditos e avisos

- Projeto **acadêmico** desenvolvido para a disciplina **Tópicos Avançados em Sistemas Inteligentes (Visão Computacional)** do curso de Ciência da Computação da **Universidade Estadual do Sudoeste da Bahia (UESB)**.
- **Dados astronômicos:** imagens e contagens de votos do levantamento [Galaxy Zoo 2](https://huggingface.co/datasets/mwalmsley/gz2), distribuídos sob a licença [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). A árvore morfológica e o protocolo de coleta cidadã estão descritos em [Willett et al. (2013), *MNRAS*, 435(4), 2835–2860](https://doi.org/10.1093/mnras/stt1458).
- **Ambientação visual da demo:** mosaico telescópico da galáxia espiral *Messier 101* e campo estelar profundo do *European Southern Observatory (ESO)*; referências visuais e sonoras inspiradas em *Star Wars* utilizadas exclusivamente para fins educacionais e demonstrativos, sem fins comerciais.

<div align="center">

<br/>

🌌 *“Em uma galáxia muito, muito distante... até a discordância entre observadores ilumina os braços espirais.”* 🪐

<sub><b>Galaxy Soft · UESB · Ciência da Computação · TASI 2026.2</b></sub>

</div>
