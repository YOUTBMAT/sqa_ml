# Issue SQA-11: Reforço de Aprendizado para Saídas

## Descrição
Implementar ambiente e treinamento de Reinforcement Learning (RL) com PPO para otimização de estratégia de saída de posições abertas.

## Escopo Técnico
- **Ambiente RL:** `src/rl/exit_env.py` modelando o ambiente de saída.
- **Treinamento PPO:** `src/rl/train_ppo.py`.
- **Scripts e Testes:** `scripts/smoke_test_exit_env.py`, `tests/test_rl_exit.py`.

## Critérios de Aceite
- [ ] Implementação do ambiente OpenAI Gym para saída de posições.
- [ ] Treinamento funcional via PPO com smoke tests bem-sucedidos.
- [ ] Testes automatizados cobrindo a lógica de saída por RL (`tests/test_rl_exit.py`).
