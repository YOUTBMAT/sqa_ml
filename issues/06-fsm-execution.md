# Issue SQA-06: FSM de Ordens e Execução Paper

## Descrição
Desenvolver a Máquina de Estados Finitos (FSM) para gerenciamento do ciclo de vida de ordens, integrando exclusivamente com o modo PAPER e bloqueando permanentemente qualquer execução real (LIVE/CCXT).

## Escopo Técnico
- **FSM:** `src/execution/fsm.py` definindo estados (pendente, preenchida, rejeitada, cancelada) e transições terminais válidas.
- **Paper Trader:** `src/execution/paper.py` para simulação de preenchimento de ordens.
- **Engine e Runner:** `src/execution/engine.py` e `src/execution/runner.py`.
- **Testes:** `tests/test_fsm.py`, `tests/test_execution.py`, `tests/test_runner.py`.

## Critérios de Aceite
- [ ] Rejeição estrita de transições de estado inválidas na FSM.
- [ ] Bloqueio absoluto do modo LIVE e remoção de dependência de execução via CCXT.
- [ ] Testes unitários e de integração cobrindo a FSM e o Paper Trader (`tests/test_fsm.py`).
