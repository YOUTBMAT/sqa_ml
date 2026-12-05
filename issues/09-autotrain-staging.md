# Issue SQA-09: Pipeline de Autotreino, Staging e Locks

## Descrição
Automatizar o pipeline de retreino, calibração, testes em staging e verificação de critérios de promoção com salvaguarda por safety lock.

## Escopo Técnico
- **Autotrain:** `scripts/autotrain.py` encadeando ingestão, features, dataset, MDA, treino e calibração.
- **Salvaguardas:** Gestão de artefatos em staging e arquivo de bloqueio `models/saved/autotrain_safety_lock.json`.
- **Testes:** `tests/test_autotrain.py`.

## Critérios de Aceite
- [ ] Execução automatizada do pipeline de retreino com salvamento em staging.
- [ ] Validação rigorosa dos critérios de promoção (PF $\ge 1.0$ com $\ge 20$ trades e holdout positivo).
- [ ] Manutenção do lock de segurança em caso de reprovação na calibração (`tests/test_autotrain.py`).
