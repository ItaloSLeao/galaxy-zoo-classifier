<p align="center">
  <img src="imgs/readme/galaxy-soft-banner.webp" alt="Galaxy Soft — pesquisa sobre braços espirais em galáxias. Uma galáxia cobre e violeta sobre fundo escuro." width="100%">
</p>

# Galaxy Soft

**Visão computacional · Galaxy Zoo 2 · UESB**

Uma CNN classifica a presença de braços espirais em imagens de galáxias. O experimento compara três formas de usar os votos dos voluntários no treinamento e mede se **a fração de votos de cada galáxia** melhora a previsão em relação à maioria simples e à suavização uniforme.

[Ver a demo](#demo) · [Ler o experimento](#experimento) · [Conferir os resultados](#resultados) · [Executar localmente](#execução-local) · [Abrir os notebooks](notebooks/)

| 4.096 imagens de treino | 10.522 galáxias no teste | 15 checkpoints |
| :--- | :--- | :--- |
| 1.024 adicionais para validação | Mesmo conjunto para os três regimes | Três regimes pareados em cinco sementes |

## Demo

[![Prévia animada da abertura da demo Galaxy Soft](imgs/readme/demo-preview.gif)](https://github.com/ItaloSLeao/galaxy-zoo-classifier/blob/main/imgs/video.mp4)

[**Assistir à gravação original (MP4)**](https://github.com/ItaloSLeao/galaxy-zoo-classifier/blob/main/imgs/video.mp4) · [Baixar o vídeo](imgs/video.mp4?raw=true) · [Código da interface](demo/galaxy-zoo/)

Envie um JPG, PNG ou WebP para comparar os três modelos na mesma semente. O painel exibe os escores sigmoidais, as classes previstas e o placar dos três modelos selecionados. A aba de resultados mostra F1-macro, recall por classe e matrizes de confusão do teste oficial. A inferência usa PyTorch em um servidor local.

<details>
<summary>Ver capturas do classificador, do dashboard e dos exemplos</summary>

| Classificador · maioria indica braços | Classificador · maioria indica ausência de braços |
| :---: | :---: |
| [![Resultado positivo no classificador](imgs/02-classificador-tem-espiral.png)](imgs/02-classificador-tem-espiral.png) | [![Resultado negativo no classificador](imgs/03-classificador-nao-tem-espiral.png)](imgs/03-classificador-nao-tem-espiral.png) |

[![Dashboard com métricas por semente e matriz de confusão](imgs/04-resultados-do-teste-oficial.png)](imgs/04-resultados-do-teste-oficial.png)

[Entrada da demo](imgs/01-capa-galaxy-zoo-ii.png) · Exemplos do teste com [maioria positiva](imgs/05-exemplo-maioria-com-bracos.png), [votação apertada](imgs/06-exemplo-votacao-apertada.png) e [maioria negativa](imgs/07-exemplo-maioria-sem-bracos.png).

</details>

## Experimento

O [Galaxy Zoo 2](https://huggingface.co/datasets/mwalmsley/gz2) registra votos em uma árvore de perguntas sobre morfologia. Usamos as respostas para a pergunta sobre **presença de braços espirais**. Cada exemplo elegível recebeu pelo menos **cinco votos nessa pergunta** e teve maioria estrita. A classe de referência para a avaliação segue essa maioria.

### Três maneiras de treinar a mesma CNN

| Regime | Alvo usado no treino | Exemplo com 8 votos “sim” de 10 |
| :--- | :--- | :--- |
| `hard` | Classe majoritária, 0 ou 1 | `1,000` |
| `soft` | Fração de votos “sim” de cada imagem | `0,800` |
| `smooth` | Classe majoritária aproximada de 0,5 por uma intensidade uniforme | `0,816` |

No controle `smooth`, a intensidade foi calculada somente sobre o subconjunto efetivo de treino e igualou o afastamento médio dos alvos `soft` em relação à classe majoritária. Na rodada final, a intensidade foi de aproximadamente **0,368**, gerando os alvos **0,184** e **0,816**. A comparação principal, `soft − smooth`, mede o ganho associado a preservar a concordância **por imagem** mesmo com um controle que já suaviza os alvos.

### Dos pixels ao logit

```mermaid
flowchart LR
    A["Imagem RGB 128 × 128"] --> B["16 filtros 3 × 3 e max pooling"]
    B --> C["32 filtros 3 × 3 e média espacial"]
    C --> D["512 ativações e camada linear"]
    D --> E["Logit, sigmoide e limiar 0,50"]
```

A [SpiralCNN](src/galaxy_soft/model.py) tem **5.601 parâmetros**. Redimensionamos as imagens para 128 × 128 com reamostragem bilinear e escalamos as intensidades para o intervalo de 0 a 1. A rede usa **Adam**, com taxa de aprendizado de **0,001**, e `BCEWithLogitsLoss`, em **20 épocas** com lotes de **32**.

Para cada semente de **42 a 46**, os três regimes partiram dos mesmos pesos iniciais, receberam as mesmas imagens e seguiram a mesma ordem de lotes. O treino e a validação foram selecionados de partições estratificadas e fixas do split oficial `train`. A avaliação final carregou os checkpoints das últimas épocas e usou o split oficial `test`, com **5.888 imagens da classe 0** e **4.634 da classe 1**. As previsões são alinhadas por `id_str` e semente.

## Resultados

[![Diferenças pareadas de F1-macro entre soft e smooth nas cinco sementes. Ganho médio de 0,85 ponto percentual.](imgs/readme/teste-pareado.webp)](imgs/readme/teste-pareado.webp)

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

Requer **Python 3.11 ou superior**. Na raiz do projeto:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train,data]'
```

A demo usa os cinco ZIPs de treino final, um por semente, e o ZIP com as previsões do teste oficial. Organize os artefatos fora do repositório:

```text
~/galaxy-zoo-data/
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

Abra [http://127.0.0.1:8000](http://127.0.0.1:8000). Se os arquivos estiverem em outras pastas, use `--checkpoints-dir` e `--results-zip`. O código, as capturas e o vídeo estão no repositório. Os pesos, os ZIPs de resultados e a base extraída são artefatos externos.

<details>
<summary>Comandos de preparação, treino e avaliação</summary>

A preparação usa a revisão [`7d1040d`](https://huggingface.co/datasets/mwalmsley/gz2/commit/7d1040db6ae5da099c710e3a6114349d846481d4). O ponto de entrada das partições é `gz2_train_votes.csv`, extraído dos cinco Parquets de treino, com `id_str` e as três colunas de contagem exportadas para a pergunta sobre braços espirais. As constantes em [`labels.py`](src/galaxy_soft/labels.py) registram os nomes exatos.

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

python -m galaxy_soft.final_test "$DATA_DIR" "$DATA_DIR/checkpoints"
```

Use `--device cpu` em uma instalação sem CUDA. A rotina `final_test` espera os ZIPs da rodada registrada, cada um contendo `code_commit.txt` e os três arquivos `<regime>_seed_<semente>.pt`. Esses ZIPs são distintos da pasta de pesos `.pt` gerada pelo comando de treino. O módulo verifica a procedência dos pesos e a ausência de IDs de treino no teste oficial.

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

**Ítalo Leão** · Ciência da Computação · Universidade Estadual do Sudoeste da Bahia (UESB).

- Dados e imagens de exemplo do [Galaxy Zoo 2](https://huggingface.co/datasets/mwalmsley/gz2), sob a licença indicada na distribuição, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). A árvore de classificação está descrita em [Willett et al. (2013)](https://doi.org/10.1093/mnras/stt1458).
- A imagem de Messier 101 da interface tem seus créditos no [rodapé da demo](demo/galaxy-zoo/index.html). A ilustração da capa deste README foi gerada para o projeto.
