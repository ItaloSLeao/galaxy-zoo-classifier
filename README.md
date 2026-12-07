<p align="center">
  <a href="./imgs/video.mp4"><img src="./imgs/readme/demo-preview.gif" width="100%" alt="Abertura animada do classificador Galaxy Zoo II, com a galáxia Messier 101 ao fundo"></a>
</p>

# Galaxy Soft 🌌

Se oito pessoas enxergam braços espirais em uma galáxia e duas discordam, que número a rede deveria aprender? No Galaxy Zoo 2, essa imagem recebe a mesma classe majoritária que outra com dez votos a favor. Foi essa diferença entre **oito de dez** e **dez de dez** que me levou a treinar a mesma rede de três maneiras.

Construí uma pequena rede convolucional em PyTorch e uma demo para colocar as previsões ao lado dos votos. No teste com **10.522 galáxias**, treinar com a fração de votos de cada imagem deu o melhor F1-macro nas cinco sementes.

<p>
  <a href="https://italosleao.github.io/galaxy-zoo-classifier/"><img src="./imgs/readme/ver-demo.svg" alt="Ver a demo"></a>
  <a href="#resultados"><img src="./imgs/readme/resultados.svg" alt="Resultados do teste"></a>
  <a href="#execução-local"><img src="./imgs/readme/executar-localmente.svg" alt="Executar localmente"></a>
  <a href="https://huggingface.co/aitalo/galaxy-soft"><img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&amp;logo=huggingface&amp;logoColor=111827" height="30" alt="Ver o modelo no Hugging Face"></a>
</p>

## Demo

A demo interativa pode ser aberta diretamente no navegador pelo [GitHub Pages](https://italosleao.github.io/galaxy-zoo-classifier/).

Em `Classificar`, escolha uma imagem JPG, PNG ou WebP e uma semente. Os três modelos avaliam a mesma foto. Cada barra mostra o escore de um modelo, e o veredito abaixo resume a maioria das três previsões. Em `Resultados do teste`, dá para escolher uma galáxia e comparar esse placar com os votos de quem a classificou.


**01. Entrada da demo**

![Capa do Galaxy Zoo II com os atalhos para escolher uma imagem e consultar o teste](./imgs/01-capa-galaxy-zoo-ii.png)

**02. Quando a maioria dos modelos vê braços**

![Classificador exibindo a imagem enviada, os três escores e o veredito Tem espiral](./imgs/02-classificador-tem-espiral.png)

**03. Quando a maioria dos modelos indica ausência de braços**

![Classificador exibindo os escores e o veredito Não tem espiral](./imgs/03-classificador-nao-tem-espiral.png)

**04. O teste oficial**

![Painel com o desempenho dos regimes por semente e a matriz de confusão](./imgs/04-resultados-do-teste-oficial.png)

**05. Uma galáxia em que a maioria dos voluntários viu braços**

![Votos dos voluntários e previsões dos modelos para o exemplo com maioria a favor de braços](./imgs/05-exemplo-maioria-com-bracos.png)

**06. Uma votação apertada**

![Comparação entre os modelos e os votos dos voluntários em uma galáxia com pouca concordância](./imgs/06-exemplo-votacao-apertada.png)

**07. Uma galáxia em que a maioria dos voluntários votou pela ausência de braços**

![Votos dos voluntários e previsões dos modelos para o exemplo com maioria sem braços](./imgs/07-exemplo-maioria-sem-bracos.png)

## Tecnologias

| Etapa | Ferramentas | Uso no projeto |
| --- | --- | --- |
| Imagens e votos | ![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=flat-square&logo=huggingface&logoColor=222222) ![PyArrow](https://img.shields.io/badge/PyArrow-293B45?style=flat-square&logo=apachearrow&logoColor=white) | O Hugging Face Hub fornece os arquivos do GZ2. O PyArrow lê as imagens e as contagens de votos nos arquivos Parquet. |
| Treino e inferência | ![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-B84327?style=flat-square&logo=pytorch&logoColor=white) ![Pillow](https://img.shields.io/badge/Pillow-384D63?style=flat-square) | O Pillow prepara as imagens RGB. O PyTorch treina a CNN e carrega os pesos para classificar novas imagens. |
| Experimentos | ![Jupyter](https://img.shields.io/badge/Jupyter-824321?style=flat-square&logo=jupyter&logoColor=white) | Os notebooks registram o piloto em CPU, a validação em CUDA e a comparação dos três regimes em GPU. |
| Interface da demo | ![HTML](https://img.shields.io/badge/HTML-B34727?style=flat-square&logo=html5&logoColor=white) ![CSS](https://img.shields.io/badge/CSS-4A4180?style=flat-square&logo=css&logoColor=white) ![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=flat-square&logo=javascript&logoColor=222222) | O navegador envia a imagem ao servidor Python local e apresenta as previsões, os gráficos e as matrizes de confusão. |

## Experimento

Os voluntários do Galaxy Zoo 2 respondem a uma árvore de perguntas sobre cada galáxia. Para este experimento, selecionei imagens com pelo menos cinco votos na pergunta sobre braços espirais e uma maioria estrita a favor ou contra. Essa maioria serve de referência no teste. [`Dados e votos do Galaxy Zoo 2`](https://huggingface.co/datasets/mwalmsley/gz2).

Das imagens da partição oficial de treino, usei **4.096 para treinar** e **1.024 para validar**. Reservei a partição oficial de teste para avaliar os 15 modelos ao fim do experimento.

### Três maneiras de treinar a mesma CNN

| Regime | Alvo usado no treino | Exemplo com 8 votos “sim” de 10 |
| :--- | :--- | :--- |
| `hard` | Classe majoritária, 0 ou 1 | `1,000` |
| `soft` | Fração de votos “sim” de cada imagem | `0,800` |
| `smooth` | Classe majoritária aproximada de 0,5 por uma intensidade uniforme | `0,816` |

No regime `smooth`, tanto a galáxia com oito votos favoráveis em dez quanto a que teve votação unânime recebem o alvo **0,816**. Toda imagem de maioria negativa recebe **0,184**. Calculei esses valores apenas com os dados de treino, usando uma intensidade de suavização de aproximadamente 0,368. Assim, `soft` e `smooth` se afastam da classe majoritária na mesma medida **em média**. A diferença é que, em `soft`, o alvo acompanha a votação de cada galáxia.

### Dos pixels ao logit

A [`SpiralCNN`](src/galaxy_soft/model.py) tem **5.601 parâmetros**. Redimensionei as imagens para 128 × 128 com reamostragem bilinear e converti as intensidades para o intervalo de 0 a 1. A rede usa **Adam**, com taxa de aprendizado de **0,001**, e `BCEWithLogitsLoss`, em **20 épocas** com lotes de **32**.

Para cada semente de **42 a 46**, os três regimes partiram dos mesmos pesos iniciais, receberam as mesmas imagens e seguiram a mesma ordem de lotes. O treino e a validação foram selecionados de partições estratificadas e fixas do split oficial `train`. A avaliação final carregou os checkpoints das últimas épocas e usou o split oficial `test`, com **5.888 imagens da classe 0** e **4.634 da classe 1**. As previsões são alinhadas por `id_str` e semente.

## Resultados

Na semente 42, preservar a votação de cada imagem rendeu 2,33 pontos percentuais de F1-macro sobre a suavização uniforme. Na semente 44, a diferença foi de apenas 0,16 ponto. A tabela mostra as cinco repetições do mesmo teste.

| Semente | `hard` | `smooth` | `soft` | `soft − smooth` |
| :---: | ---: | ---: | ---: | ---: |
| 42 | 0,7121 | 0,7075 | **0,7307** | +2,33 p.p. |
| 43 | 0,7384 | 0,7392 | **0,7431** | +0,40 p.p. |
| 44 | 0,7273 | 0,7354 | **0,7370** | +0,16 p.p. |
| 45 | 0,7389 | 0,7410 | **0,7451** | +0,40 p.p. |
| 46 | 0,7115 | 0,7178 | **0,7274** | +0,96 p.p. |
| **F1-macro médio** | **0,7256** | **0,7282** | **0,7367** | **+0,85 p.p.** |

O `soft` teve F1-macro maior que o dos dois controles nas cinco sementes. O ganho médio foi de **+0,85 p.p. sobre `smooth`** e **+1,10 p.p. sobre `hard`**. Para a comparação principal, o **IC de 95% foi de +0,62 a +1,08 p.p.**, por bootstrap pareado das galáxias e estratificado por classe, com os cinco modelos de cada regime fixos.

### Onde o ganho apareceu

| Recall médio | `smooth` | `soft` |
| :--- | ---: | ---: |
| Com braços espirais | 70,0% | **73,1%** |
| Sem braços espirais | **76,0%** | 74,7% |

O `soft` recuperou mais galáxias com braços espirais, com uma queda de recall da classe negativa. A análise exploratória por fração de votos encontrou a maior diferença líquida de acertos nas votações **mais distantes do empate**. O resultado se aplica à revisão do GZ2 e aos critérios de inclusão usados neste estudo.

> [!NOTE]
> O classificador sempre produz um escore para a pergunta sobre braços espirais. Uma foto fora do domínio de treino, inclusive uma imagem que não seja de uma galáxia, também pode receber um escore alto. Os escores exibidos pela demo não foram validados como probabilidades calibradas para fotos externas.

## Execução local

Com **Python 3.11 ou superior**, crie o ambiente na raiz do projeto.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train,data]'
```

A demo usa os cinco ZIPs de treino final, um por semente, e o ZIP com as previsões do teste oficial. O servidor procura os arquivos nesta estrutura por padrão.

```text
/artifacts/
├── checkpoints/
│   ├── gz2_treino_final_seed_42.zip
│   ├── gz2_treino_final_seed_43.zip
│   ├── gz2_treino_final_seed_44.zip
│   ├── gz2_treino_final_seed_45.zip
│   └── gz2_treino_final_seed_46.zip
└── gz2_test_final/
    └── gz2_resultados_teste_42_46.zip
```

```bash
python -m galaxy_soft.demo
```

Abra [`http://127.0.0.1:8000`](http://127.0.0.1:8000). Se os arquivos estiverem em outras pastas, use `--checkpoints-dir` e `--results-zip`. O código, as capturas e o vídeo estão no repositório. Os pesos, os ZIPs de resultados e a base extraída estão no projeto.

<details>
<summary>Comandos de preparação, treino e avaliação</summary>

Execute os comandos na raiz do repositório. Ajuste `DATA_DIR` para a pasta em que você guardou o `gz2_train_votes.csv`.

A preparação usa a revisão [`7d1040d`](https://huggingface.co/datasets/mwalmsley/gz2/commit/7d1040db6ae5da099c710e3a6114349d846481d4) do Galaxy Zoo 2. O ponto de entrada das partições é `gz2_train_votes.csv`, extraído dos cinco Parquets de treino, com `id_str` e as três colunas de contagem de votos para a pergunta sobre braços espirais. As constantes em [`labels.py`](src/galaxy_soft/labels.py) registram os nomes exatos.

### Preparação e treino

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

Use `--device cpu` em uma instalação sem CUDA.

### Avaliação no teste oficial

Depois de gerar as partições, você pode avaliar os 15 modelos publicados sem repetir o treino.

```bash
python -m galaxy_soft.final_test "$DATA_DIR" artifacts/checkpoints
```

O primeiro argumento aponta para a pasta de dados. O segundo aponta para os cinco ZIPs da rodada registrada. Cada ZIP contém `code_commit.txt` e os três arquivos `<regime>_seed_<semente>.pt`. A rotina verifica a procedência dos pesos e a ausência de IDs de treino no teste oficial.

</details>

## Código e notebooks

| Parte | Arquivos |
| :--- | :--- |
| Votos e partições | [`labels.py`](src/galaxy_soft/labels.py), [`splits.py`](src/galaxy_soft/splits.py) e [`prepare_subset.py`](src/galaxy_soft/prepare_subset.py) |
| CNN e carregamento | [`model.py`](src/galaxy_soft/model.py) e [`dataset.py`](src/galaxy_soft/dataset.py) |
| Treino e comparação | [`training.py`](src/galaxy_soft/training.py), [`experiment.py`](src/galaxy_soft/experiment.py) e [`evaluation.py`](src/galaxy_soft/evaluation.py) |
| Avaliação e inferência | [`final_test.py`](src/galaxy_soft/final_test.py), [`demo.py`](src/galaxy_soft/demo.py) e [interface](demo/galaxy-zoo/) |
| Execuções registradas | [Piloto em CPU](notebooks/01_reproducao_piloto_galaxy_zoo.ipynb), [validação CUDA](notebooks/02_validacao_cuda_galaxy_zoo.ipynb) e [comparação em GPU](notebooks/03_comparacao_rotulos_galaxy_zoo.ipynb) |

## Créditos

### Ítalo Leão

Ciência da Computação na Universidade Estadual do Sudoeste da Bahia (UESB).

- Dados e imagens de exemplo do [Galaxy Zoo 2](https://huggingface.co/datasets/mwalmsley/gz2), sob a licença indicada na distribuição, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). A árvore de classificação está descrita em [Willett et al. (2013)](https://doi.org/10.1093/mnras/stt1458).
