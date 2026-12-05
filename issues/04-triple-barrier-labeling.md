# Issue SQA-04: Rotulagem Triple Barrier e Pesos

## Descrição
Implementar o método de Triple Barrier para rotulagem de eventos de negociação financeira, associando barreiras de lucro (TP), stop-loss (SL) e tempo limite (vertical barrier), além de ponderação de amostras.

## Escopo Técnico
- **Rotulagem:** `src/labeling/barriers.py` e `src/labeling/triple_barrier.py`.
- **Ponderação:** `src/labeling/sample_weights.py` para cálculo de pesos baseados na exclusividade e duração dos eventos.
- **Testes:** `tests/test_barriers.py`.

## Critérios de Aceite
- [ ] Rotulagem correta de eventos baseada em volatilidade e barreiras dinâmicas.
- [ ] Cálculo adequado de sample weights para evitar viés de sobreposição temporal.
- [ ] Testes unitários para validação de barreiras e pesos (`tests/test_barriers.py`).
