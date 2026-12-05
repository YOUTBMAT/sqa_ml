# Issue SQA-10: Monitoramento PSI de Data Drift

## Descrição
Implementar o cálculo do Population Stability Index (PSI) para detectar desvio de distribuição estatística (data drift) entre as features em tempo de inferência e a referência de treino.

## Escopo Técnico
- **PSI Drift Detection:** `src/validation/drift.py` calculando PSI por feature.
- **Integração:** Pausa automática de novas entradas no runner quando PSI $> 0.25$ ou referência ausente.
- **Testes:** `tests/test_drift.py`.

## Critérios de Aceite
- [ ] Cálculo correto do PSI para todas as features ativas.
- [ ] Ativação do modo protetor e recusa de novas entradas quando PSI $> 0.25$.
- [ ] Testes unitários para o detector de drift (`tests/test_drift.py`).
