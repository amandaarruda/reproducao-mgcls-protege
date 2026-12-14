# Análises da versão final do artigo

As análises utilizam as características PCA e os rankings da reprodução (commit `27830b0d399cbba1d6c1bb9c88692672943679f1`). Os resultados publicados estão nos CSVs desta pasta. O arquivo `validacao_final.json` registra as sementes, versões e hashes dos dados de entrada.

## Execução

A partir da raiz do repositório, em ambiente Python compatível com o projeto:

```bash
python -m pip install -e '.[experiments]'
python analysis/experimentos_finais.py --repo . --out analysis
python analysis/representacao_local.py --repo . --out analysis
```

Os experimentos numéricos utilizam CPU; não precisam de novos recortes nem de retreinar BYOL. Os comandos acima regravaram os CSVs de saída no diretório `analysis/` quando executados. Para preservar os resultados publicados, copie `tamanhos_catalogo_original.csv` para um diretório de saída novo e informe esse diretório em `--out`. O parâmetro `--pca-csv` permite utilizar a exportação CSV do parquet, indexada por `objid`. A execução documentada utilizou Python 3.13.5 e scikit-learn 1.8.0; para repetir exatamente esse ambiente, utilize as versões registradas em `validacao_final.json` (o pacote principal declara Python abaixo de 3.13; os scripts independentes podem ser executados sem instalar o pacote em si).

## Análises anteriores

```bash
python analysis/analise_draft3.py results/additional
python analysis/analise_parecer.py results
```

As figuras são gravadas em `figures/`. Para a galeria de recomendações complementares, forneça o diretório extraído do ZIP final do Overleaf, que contém os recortes e o manifesto:

```bash
python analysis/galeria_complementar.py --repo . --paper /caminho/artigo
```

## Resultados

- `politicas_repeticoes.csv` e `politicas_resumo.csv`: 100 sessões, 20 inicializações comuns a cada política; as médias e desvios padrão descrevem a variação entre essas sessões.
- `controle_replay.csv`: controle determinístico que recuperou 43 fontes no ranking completo, 37 consultas relevantes e 17 recomendações relevantes inéditas para a sessão.
- `vizinhos.csv`: 2.000 permutações por projeção, estratificadas pelo tamanho dos recortes.
- `fusao_ndcg.csv`, `uniao.csv`: comparação de rankings, fusões e NDCG@100.
- `gp_tamanho.csv`, `auc_estratos.csv`: referências baseadas no tamanho e avaliação estratificada.

Os tamanhos das 1.031 fontes de avaliação foram extraídos do catálogo público de Michelle Lochner e Ludmilla Rudnick (`catalogue/protege_catalogue.csv`, blob `ea49e5f8cfc0d4983620d5ff5f0cc58ede7ed44b`).
