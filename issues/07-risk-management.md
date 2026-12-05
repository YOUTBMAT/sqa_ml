# Issue SQA-07: Gestão de Risco e Circuit Breakers

## Descrição
Implementar o módulo de gestão de risco de portfólio, dimensionamento de posições (Kelly fracionado com ajuste de volatilidade ATR) e circuit breakers de proteção.

## Escopo Técnico
- **Portfolio & Risk:** `src/risk/portfolio.py` integrando dimensionamento Kelly ($f^*$), limite de drawdown diário (3%), DD global (15%), exposição máxima (20%) e bloqueio por ATR/preço ($\ge 10\%$).
- **Testes:** `tests/test_portfolio.py`.

## Critérios de Aceite
- [ ] Dimensionamento correto de posição usando Kelly fracionado e restrições de volatilidade.
- [ ] Ativação imediata de circuit breakers ao atingir limites de drawdown ou volatilidade.
- [ ] Testes unitários robustos para o módulo de risco (`tests/test_portfolio.py`).
