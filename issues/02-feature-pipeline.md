# Issue SQA-02: Pipeline de Features e Fatores Alpha

## Descrição
Construção e expansão do pipeline de engenharia de features, incluindo indicadores técnicos, momentos estatísticos, métricas de volume/volatilidade e modelagem de regime de mercado.

## Escopo Técnico
- **Fatores técnicos e estatísticos:** `src/features/technical.py`, calculando 32 features derivadas (momentum, volatilidade, volume, momentos estatísticos).
- **Estacionariedade:** `src/features/stationarity.py` para testes e transformação.
- **Regime HMM:** `src/features/regime_hmm.py` para detecção de regimes de mercado via Hidden Markov Models.
- **Armazenamento de Features:** `src/features/storage.py` e pipeline de geração (`src/features/pipeline.py`, `scripts/generate_features.py`).

## Critérios de Aceite
- [ ] Geração consistente de 32+ features a partir de dados brutos OHLCV.
- [ ] Persistência correta em arquivos Parquet (`data/features/*.parquet`).
- [ ] Testes automatizados para expansão de features e estacionariedade (`tests/test_features.py`, `tests/test_features_expansion.py`).
