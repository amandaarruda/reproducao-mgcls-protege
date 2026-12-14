# Reprodução do Astronomaly Protege

Este repositório reúne o código legível e os resultados compactos da reprodução
do trabalho *Astronomaly Protege: Discovery Through Human--Machine
Collaboration* aplicada aos dados do MeerKAT Galaxy Cluster Legacy Survey
(MGCLS).

O experimento reproduzido ordena 1.031 fontes avaliadas depois de 100
consultas de aprendizado ativo. As primeiras 100 posições contêm 43 das 86
fontes classificadas como de alto interesse (`recall@100 = 50%`). O artigo
original reporta 48 de 86 fontes.

## Como executar

Há dois caminhos, com finalidades diferentes.

### Verificação rápida

Este caminho não treina o BYOL e não exige GPU nem download de imagens. Ele
confere os resultados fornecidos, recalcula as métricas e repete a etapa do
Protege a partir das características PCA já salvas.

Para o pacote de reprodução, utilize Python 3.10 a 3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

python -m mgcls_protege check
python -m mgcls_protege metrics
python -m mgcls_protege replay
```

O comando `check` verifica dimensões, rótulos, ordenação e consistência das
métricas. `metrics` recalcula os valores publicados a partir do ranking final.
`replay` repete a etapa de aprendizado ativo do Protege usando as características
PCA fornecidas e compara o resultado com o ranking congelado.

Quando o replay informa que o resultado é equivalente, isso significa que o
conjunto das 100 primeiras fontes, a sequência de consultas, a matriz de
confusão e os escores, dentro da tolerância numérica, estão de acordo com o
resultado fornecido. Pequenas diferenças de ponto flutuante são aceitáveis;
equivalência não exige que todas as casas decimais sejam idênticas.

### Análises adicionais

O repositório também inclui as análises complementares da segunda etapa do
trabalho. Elas usam os mesmos arquivos congelados, não treinam novamente o
BYOL nem ajustam outro PCA, e não exigem imagens nem GPU:

```bash
python experiments/run.py
python experiments/plot_results.py
```

As saídas são gravadas em `results/additional/`: comparação entre dimensões
PCA, whitening, Isolation Forest, replay ativo com duas dimensões e dois valores
de `epsilon`, e um SVM RBF auxiliar. O primeiro comando não sobrescreve uma
pasta de saída existente; use `--output-dir /caminho/novo` para outra execução.
Para gerar as figuras, instale `python -m pip install -e '.[experiments]'` e
execute o segundo comando. Instruções e detalhes estão em
[`experiments/README.md`](experiments/README.md).

### Análises da versão final do artigo

A pasta [`analysis/`](analysis/README.md) contém os resultados publicados e os
scripts da versão final revisada. As análises incluem as 100 sessões de
aprendizado ativo, os testes de vizinhança e bootstrap, a sensibilidade do GP
e a seleção da dimensão da SVM pela validação cruzada. O ambiente de análise
CPU é independente do pacote original de treinamento e aceita Python 3.13.

```bash
python -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r analysis/requirements-cpu.txt
python analysis/experimentos_finais.py --repo . --out runs/politicas
python analysis/representacao_local.py --repo . --out runs/representacao
python analysis/revisao_sensibilidade.py --repo . --out runs/revisao
python analysis/figuras_revisao.py --repo . --paper . --out runs/figuras
```

Os diretórios de saída devem ser novos, preservando os CSVs publicados. Os
recortes selecionados em `assets/gallery/` permitem reproduzir a figura
qualitativa. Consulte [`analysis/README.md`](analysis/README.md) para detalhes.

### Reprodução completa

O experimento completo pode ser executado a partir do catálogo e dos recortes
de imagem publicados pelos autores, em uma máquina com CUDA. Essa etapa treina
o BYOL na GPU, ajusta o PCA às características de todas as fontes e executa a
avaliação do Protege. Os dados devem permanecer fora deste repositório.

Na reprodução apresentada neste trabalho, o treinamento BYOL foi executado em
uma GPU NVIDIA A100 de 80 GB. Uma GPU NVIDIA compatível com CUDA e memória
suficiente pode ser usada em uma nova execução, mas os resultados numéricos
fornecidos aqui correspondem à execução documentada no paper.

Instale as dependências opcionais da etapa com GPU e o pacote:

```bash
python -m pip install -r requirements/full-cu121.txt
python -m pip install -e .
```

Depois, execute:

```bash
python -m mgcls_protege full \
  --catalogue /caminho/para/protege_catalogue.csv \
  --image-dir /caminho/para/images \
  --output-dir /caminho/para/resultados
```

O comando verifica a disponibilidade de CUDA antes de iniciar o treinamento.
Os valores padrão correspondem à reprodução: 100 épocas de BYOL, lote de 32,
taxa de aprendizado `5e-4`, oito workers e semente 42. O caminho completo
precisa dos recortes de imagem e de uma GPU NVIDIA compatível; a verificação
rápida não precisa desses recursos.

Para executar os testes:

```bash
python -m pip install -e ".[dev]"
pytest -q
```

## Estrutura do repositório

```text
mgcls_protege/        reprodução completa, replay do Protege e validações
experiments/          análises complementares e geração de figuras
analysis/             scripts e resultados da versão final revisada
figures/              figuras geradas para o artigo
assets/gallery/       recortes selecionados e manifesto da galeria
results/final/        resultados compactos da reprodução principal
results/replay/       estado salvo após cada rodada de aprendizado ativo
results/additional/   tabelas e rankings das análises complementares
tests/                testes unitários e de regressão
docs/                 método e resultados
requirements/         dependências opcionais da etapa com GPU
```

O experimento completo treinou o BYOL em uma GPU NVIDIA A100 de 80 GB. Depois
da extração das características, PCA e Protege foram executados como etapas
subsequentes. O caminho rápido começa nessa etapa posterior e pode ser
executado em uma CPU comum. O caminho completo é a versão portátil do
treinamento e da avaliação; o conjunto de imagens deve ser fornecido
separadamente. Scripts específicos de cluster não fazem parte deste
repositório.

As configurações experimentais estão descritas em
[`docs/METODO.md`](docs/METODO.md), e os arquivos fornecidos são apresentados
em [`docs/RESULTADOS.md`](docs/RESULTADOS.md).

## Dados

O catálogo, os rótulos e os recortes de imagem foram publicados pelos autores
do estudo original. O conjunto integral de imagens não é redistribuído aqui. O pacote inclui tabelas
compactas e recortes selecionados em `assets/gallery/` para reproduzir a figura
qualitativa, com atribuição aos autores originais. Os dados de
origem e seus termos de uso estão no
[repositório original](https://github.com/MichelleLochner/mgcls.protege).

## Referência

M. Lochner e L. Rudnick, “Astronomaly Protege: Discovery Through Human--Machine
Collaboration”, *The Astronomical Journal*, vol. 169, n. 3, 2025. DOI:
[10.3847/1538-3881/ada14c](https://doi.org/10.3847/1538-3881/ada14c).
