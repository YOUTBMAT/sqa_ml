# Issue SQA-01: Ingestão de Dados Resiliente e Conectores

## Descrição
Garantir a coleta robusta, contínua e validada de dados históricos e em tempo real (OHLCV) para ativos suportados, mantendo paridade de schema e persistência atômica.

## Escopo Técnico
- **Conectores:** Implementação em `src/data/collectors/crypto.py`, `stocks.py`, herdando de `base.py`.
- **Armazenamento:** Persistência em banco de dados (`src/data/database.py`, `storage.py`, `dataset.py`).
- **Validação:** Checagem de integridade de dados OHLCV em `src/data/validator.py` e modelos Pydantic em `src/data/models.py`.
- **Pipeline de Ingestão:** Orquestração via `src/data/pipeline.py` e script `scripts/run_collector.py`.

## Critérios de Aceite
- [ ] Coleta OHLCV resiliente com tratamento de falhas de rede.
- [ ] Persistência atômica com salvamento de backups e validação de schema.
- [ ] Testes unitários cobrindo coletores e validadores (`tests/test_collectors.py`).
