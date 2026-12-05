# Issue SQA-08: Motor de Simulação e Métricas

## Descrição
Construir o motor de backtest barra a barra e as métricas de avaliação de desempenho financeiro (Profit Factor, Sharpe, Drawdown, retorno acumulado).

## Escopo Técnico
- **Motor de Backtest:** `src/backtest/engine.py` simulando execução barra a barra com custos de transação, slippage e barreiras.
- **Métricas:** `src/backtest/metrics.py` calculando estatísticas de performance.
- **Script de Backtest:** `scripts/run_backtest.py`.
- **Testes:** `tests/test_backtest.py`.

## Critérios de Aceite
- [ ] Simulação barra a barra reproduzindo custos e restrições de ordens.
- [ ] Cálculo preciso de Profit Factor, Sharpe e métricas de risco.
- [ ] Testes automatizados para o engine de backtest (`tests/test_backtest.py`).
