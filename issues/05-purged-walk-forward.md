# Issue SQA-05: Validação Temporal Purged Walk-Forward

## Descrição
Garantir validação estatística rigorosa sem vazamento de dados futuros, utilizando Purged Walk-Forward Cross-Validation com embargo temporal e validação OOS (Out-of-Sample) com holdout separado.

## Escopo Técnico
- **Cross-Validation:** `src/validation/cross_validation.py` com lógica de purge e embargo.
- **Trainer e Armazenamento de Modelos:** `src/models/trainer.py` e `src/models/storage.py`.
- **Scripts de Verificação:** `scripts/verify_phase4.py` para checagem de paridade de validação.

## Critérios de Aceite
- [ ] Implementação de Purged K-Fold CV com embargo configurado.
- [ ] Separação estrita do conjunto de holdout temporal final (excluindo da seleção de features e treino primário).
- [ ] Testes de validação cruzada e métricas OOS sem data leakage.
