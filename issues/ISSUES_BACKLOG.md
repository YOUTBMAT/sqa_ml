# Backlog de Issues - SQA-ML v2.0

Este documento agrupa e lista o índice de issues granulares divididas a partir do roadmap e arquitetura do projeto **SQA-ML**, com o objetivo de otimizar a organização, rastreabilidade e performance de desenvolvimento futuro, preservando 100% do conteúdo técnico e salvaguardas.

## Índice de Issues

| ID | Título da Issue | Descrição Resiliente / Componentes |
|---|---|---|
| [SQA-01](./01-data-ingestion.md) | Ingestão de Dados Resiliente e Conectores | Conectores OHLCV (`crypto.py`, `stocks.py`), validação de banco (`database.py`, `validator.py`), persistência atômica. |
| [SQA-02](./02-feature-pipeline.md) | Pipeline de Features e Fatores Alpha | 32 features derivadas (`technical.py`, `pipeline.py`), momentos estatísticos, volume, volatilidade, momentum, HMM de regime. |
| [SQA-03](./03-feature-selection.md) | Seleção de Features e Validação MDA | `selection.py`, seleção por MDA médio positivo, persistência em `selected_features.json`, testes de sensibilidade de barreira. |
| [SQA-04](./04-triple-barrier-labeling.md) | Rotulagem Triple Barrier e Pesos | Rotulagem temporal (`barriers.py`, `triple_barrier.py`), sensibilidade temporal (12h/24h/48h), sample weights. |
| [SQA-05](./05-purged-walk-forward.md) | Validação Temporal Purged Walk-Forward | Validação cruzada com embargo (`cross_validation.py`), calibração out-of-sample (OOS) com holdout temporal separado. |
| [SQA-06](./06-fsm-execution.md) | FSM de Ordens e Execução Paper | Máquina de estados finitos (`fsm.py`), transições válidas/terminais, integração `paper.py` e `engine.py`, bloqueio absoluto de LIVE. |
| [SQA-07](./07-risk-management.md) | Gestão de Risco e Circuit Breakers | `portfolio.py`, Kelly fracionado ($f^*$), DD diário (3%), DD global (15%), exposição (20%), ATR/preço ($\ge 10\%$). |
| [SQA-08](./08-backtest-engine.md) | Motor de Simulação e Métricas | Backtest barra a barra (`backtest/engine.py`), métricas de performance (`metrics.py`), custos e slippage. |
| [SQA-09](./09-autotrain-staging.md) | Pipeline de Autotreino, Staging e Locks | `autotrain.py`, treino em staging, critérios de promoção (PF $\ge 1.0$, $\ge 20$ trades), safety lock (`autotrain_safety_lock.json`). |
| [SQA-10](./10-psi-data-drift.md) | Monitoramento PSI de Data Drift | `drift.py`, cálculo de Population Stability Index por feature, ativação de modo protetor (PSI $> 0.25$). |
| [SQA-11](./11-rl-exit-management.md) | Reforço de Aprendizado para Saídas | Ambiente de RL (`exit_env.py`, `train_ppo.py`), otimização de saídas de posições. |
| [SQA-12](./12-infrastructure-healthcheck.md) | Infraestrutura, Healthcheck e Alertas | `healthcheck.py`, notificações Telegram, systemd timers/services, docker-compose. |
