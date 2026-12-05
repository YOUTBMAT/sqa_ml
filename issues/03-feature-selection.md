# Issue SQA-03: Seleção de Features e Validação MDA

## Descrição
Implementar e executar algoritmos de seleção de features por Mean Decrease Accuracy (MDA), filtrando o conjunto ideal de variáveis preditivas para os modelos.

## Escopo Técnico
- **Seleção MDA:** `src/features/selection.py` avaliando importância de features via MDA médio positivo.
- **Script de Seleção:** `scripts/select_features.py` para rodar a seleção e persistir o resultado em `config/selected_features.json`.
- **Sensibilidade de Barreiras:** `scripts/test_barrier_sensitivity.py` para comparar janelas temporais (12h, 24h, 48h).

## Critérios de Aceite
- [ ] Identificação e seleção bem-sucedida das 13 features aprovadas com MDA positivo.
- [ ] Salvamento e carregamento dinâmico de `config/selected_features.json`.
- [ ] Testes de seleção de features cobrindo casos limites (`tests/test_feature_selection.py`).
