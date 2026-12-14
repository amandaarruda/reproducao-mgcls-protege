# Versão final revisada — MGCLS

**Aprendizado Autossupervisionado para Descoberta de Fontes de Rádio em Galáxias: Uma Análise Experimental do Astronomaly Protege**

Este diretório integra o repositório de código e resultados. O projeto LaTeX do artigo é distribuído separadamente.

## Dados e resultados

As análises usam o repositório https://github.com/amandaarruda/reproducao-mgcls-protege, revisão `27830b0d399cbba1d6c1bb9c88692672943679f1`, e os resultados congelados da reprodução. O controle reproduz 43 acertos no ranking completo, 37 nas consultas e 17 nas recomendações restritas. O catálogo de tamanhos deriva do blob Git `ea49e5f8cfc0d4983620d5ff5f0cc58ede7ed44b` dos autores originais.

- `analysis/experimentos_finais.py`: 100 sessões (20 sementes pareadas por política), métricas de ranking e fusão exploratória com SVM PCA-20.
- `analysis/representacao_local.py`: 2.000 permutações de rótulos em estratos de tamanho por projeção e comparação com o GP de tamanho.
- `analysis/revisao_sensibilidade.py`: escolha da dimensão da SVM pela AP da validação cruzada nos 100 exemplos consultados, comparação das fusões com PCA-20 e PCA-30, sensibilidade do GP à normalização e aos reinícios, 2.000 reamostragens bootstrap e identificação de vizinhos do exemplo qualitativo.
- `analysis/figuras_revisao.py`: figuras revisadas, incluindo a galeria a partir dos recortes e do manifesto disponíveis em `assets/gallery/`.

Os resultados completos estão nos CSVs da pasta `analysis/`. A união com SVM PCA-30 é a comparação baseada na escolha por validação cruzada; a comparação com SVM PCA-20 é exploratória. A análise bootstrap compara rankings congelados, não treina novamente a representação nem simula outras sessões. Na reamostragem da união, o orçamento é recalculado em cada amostra. O código registra a versão de dependências e os arquivos de entrada.

## Reproduzir as análises CPU

Crie um ambiente separado do pacote de treinamento. O pacote original mantém sua faixa de Python 3.10 a 3.12; os scripts de análise não exigem a instalação do pacote e foram executados com Python 3.13.5, scikit-learn 1.8.0 e o CSV equivalente ao parquet de PCA. A leitura padrão utiliza o parquet com pyarrow. `--pca-csv` aceita a exportação do parquet com `objid` como índice. As dependências estão em `analysis/requirements-cpu.txt`.

```bash
python -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r analysis/requirements-cpu.txt

REPO=.
python analysis/experimentos_finais.py --repo "$REPO" --out runs/politicas
python analysis/representacao_local.py --repo "$REPO" --out runs/representacao
python analysis/revisao_sensibilidade.py --repo "$REPO" --out runs/revisao
python analysis/figuras_revisao.py --repo "$REPO" --paper . --out runs/figuras
```

Cada comando exige um diretório de saída novo. Os CSVs publicados permanecem preservados. A figura usa os resultados publicados de `analysis/` e os recortes selecionados; para gerar figuras a partir de resultados reexecutados, use uma cópia do pacote com os respectivos CSVs atualizados. Os scripts históricos do Draft 3 estão preservados para auditoria, não são necessários para o fluxo acima.

## Escopo da revisão

Os testes de normalização do GP, a escolha da SVM por validação cruzada, as comparações de fusão e os intervalos bootstrap foram efetivamente calculados. Os scripts de políticas e representação foram reformatados, com verificação do controle e uma execução curta após a alteração. Os 100 replays anteriores e as permutações permanecem como resultados publicados. A comparação com EfficientNet-B0 sem BYOL depende dos 6.161 recortes originais e dos pesos pré-treinados, que não estavam disponíveis no ambiente local; a versão final não atribui ao trabalho resultados desse experimento. A documentação distingue a avaliação da representação aprendida da ablação do treinamento do encoder. O artigo tem oito páginas e 19 referências.
