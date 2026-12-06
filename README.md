# SQA-ML v2.0

Framework de pesquisa e execução sistemática para criptoativos, com foco atual em ETH/USDT no timeframe de 5m (`settings.DEFAULT_TIMEFRAME`; scripts e runner seguem esse valor). A versão 2.0 reúne validação temporal purged, engenharia de fatores, seleção MDA, controle de drift e sizing com risco de portfólio. **LIVE permanece desativado**; os resultados atuais não comprovam edge sustentável e não devem ser interpretados como recomendação de operação.

## Arquitetura

O fluxo de pesquisa é:

1. Coleta de candles OHLCV via CCXT e cálculo de features em `src/features/`.
2. Rotulagem Meta-Labeling / Triple Barrier em `src/labeling/`, com TP = 1,5 ATR, SL = 1 ATR e barreira temporal de 36 barras (3h em 5m; `TBM_NUM_BARS`). A volatilidade usa janela de 60 barras (`TBM_VOLATILITY_WINDOW`) e o filtro de eventos exige |Z| >= 1,5 do fluxo de agressão em janela de 60 barras (`EVENT_FILTER_Z_THRESHOLD`, `EVENT_FILTER_WINDOW`).
3. Pesos por unicidade e eventos concorrentes.
4. Seleção de features por **Purged MDA** nos folds temporais OOS.
5. Treino LightGBM e avaliação por Purged Walk-Forward.
6. Calibração de thresholds em simulação contínua, separando calibração e holdout.

Na execução PAPER, o runner compara populações de features não condicionadas a eventos, consulta o modelo e delega sizing, stops e limites ao `PortfolioManager`. O `ExecutionEngine` e o `PaperTrader` aceitam somente PAPER e aplicam limites de portfólio; fechamentos parciais contabilizam apenas a quantidade encerrada.

## Componentes v2.0

### Ciclo de vida de ordens — `src/execution/fsm.py`

`OrderFSM` aplica transições válidas entre `PENDING_SUBMIT`, `OPEN`, `PARTIALLY_FILLED`, `FILLED`, `CANCELING`, `CANCELED`, `EXPIRED`, `REJECTED` e `FAILED`; `CANCELING` leva a `CANCELED`, que é terminal. Registra histórico e rejeita mudanças ilegais. O engine PAPER encaminha ordens ao `PaperTrader`, que usa a FSM em ordens de abertura, encerramento e rejeição. A integração de execução LIVE/CCXT foi removida: `ExecutionEngine` lança `RuntimeError` para qualquer modo diferente de `PAPER` e não há parâmetro para sobrescrever isso (nenhum `is_paper` ou equivalente).

### Data drift por PSI — `src/validation/drift.py`

`DataDriftDetector` compara distribuições de features de treino e live usando Population Stability Index. O runner observa `vol_parkinson`, `frac_diff_close`, `vwap_dist` e `rsi_adaptive`; PSI > 0,25 ou referência indisponível ativa o modo protetor, que impede novas entradas.

| PSI | Interpretação | Ação |
|---:|---|---|
| < 0,10 | Estável | Normal |
| 0,10–0,25 | Alerta | Monitorar |
| > 0,25 | Severo | Pausar entradas |

### Seleção de features — `src/features/selection.py`

`PurgedFeatureSelector` calcula Mean Decrease Accuracy como a queda da ROC AUC OOS após permutar uma feature, em folds do `PurgedGroupTimeSeriesSplit`. `scripts/select_features.py` mantém features com MDA médio positivo e grava a lista em `config/selected_features.json`. Por padrão, a seleção exclui o período final reservado para holdout, evitando usar rótulos de holdout para escolher features. Cada novo treino recalcula a seleção em staging antes de qualquer promoção.

### Gestão de portfólio — `src/risk/portfolio.py`

`PortfolioManager` transforma probabilidade e payoff em fração de Kelly, aplica um fator fracionado de segurança e normaliza por ATR/preço. Também aplica limite de exposição total, drawdown diário/global, stops ATR e circuit breaker de volatilidade. O simulador contínuo usa as probabilidades OOS para o mesmo sizing e os mesmos limites de exposição. Configuração padrão: Kelly 0,25, drawdown diário 3%, drawdown global 15%, exposição aberta máxima 20% e bloqueio quando ATR/preço atinge 10%.

Equações principais:

\[
f^* = \frac{p b - (1-p)}{b}, \qquad
f_{\mathrm{frac}} = \max(0, f^*) \cdot 0{,}25
\]

\[
s_{\mathrm{ATR}} = \min\left(1,\frac{2\%}{ATR/\text{preço}}\right), \qquad
\text{notional} = \min(\text{saldo}\cdot f_{\mathrm{frac}}\cdot s_{\mathrm{ATR}}, \text{exposição restante})
\]

O runner limita `p` ao win rate observado antes de calcular Kelly; probabilidades estimadas não calibradas não podem aumentar o risco acima dessa taxa.

### Automação segura — `scripts/autotrain.py`

Executa coleta OHLCV, engenharia de features, rebuild do dataset, Purged MDA, treino e calibração/holdout em sequência. O modelo, metadata e features selecionadas são produzidos em staging. O script mantém `models/saved/autotrain_safety_lock.json` ativo durante o processo e em caso de falha; a promoção e remoção do lock só ocorrem conforme os [critérios de promoção](#critérios-de-promoção-aplicados-no-código). Um advisory lock do kernel evita execução concorrente e é liberado automaticamente se o processo terminar abruptamente.

## Critérios de promoção aplicados no código

Implementados em `scripts/calibrate_thresholds.py` e `scripts/autotrain.py`:

- Threshold elegível na calibração: PF >= 1,0 com pelo menos 20 trades (`MIN_CALIBRATION_TRADES`).
- O holdout é executado uma única vez, só depois de existir threshold elegível; sem elegível, o resultado é `rejected` com `holdout_status = not_executed` e o holdout nunca é pontuado.
- Aprovação exige no holdout PF > 1,0 e retorno > 0. `holdout_status` assume `not_executed`, `executed_failed` ou `executed_passed`; `validate_for_promotion` só aceita `executed_passed` com `status = approved`.
- Em qualquer outro caso nada é promovido e `models/saved/autotrain_safety_lock.json` permanece ativo.

Ainda NÃO é exigido (trabalho em aberto, ver [ROADMAP.md](ROADMAP.md)): intervalos de confiança de PF/retorno, robustez por subperíodo ou regime, sensibilidade a taxas e slippage e número mínimo de trades no holdout. Os critérios acima são um gate mínimo, não prova de edge.

## Status de validação

Os números abaixo vêm de experimentos anteriores e não foram reexecutados com a configuração 5m atual.

- Seleção MDA de ETH/USDT: ROC AUC walk-forward OOS 0,5334 no experimento reportado.
- A calibração de 24h selecionou threshold 0,50, mas o holdout ficou em PF 0,60 e retorno -12,07%; não aprovada para operação.
- Na análise 12h/24h/48h, 12h teve PF OOS 1,2897 e retorno holdout +0,34%, mas PF holdout 1,1173. Não atingiu o critério mais rigoroso de PF > 1,20 também no holdout.
- Não há evidência atual de edge robusto. Modo PAPER apenas; o modo LIVE segue explicitamente desabilitado.

Consulte [ROADMAP.md](ROADMAP.md) para o histórico das fases de auditoria e etapas v2.0.

## Instalação e comandos (checkout limpo)

```bash
python3 -m venv venv            # Python 3.12
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # preencha os placeholders <required>; nunca versione .env
export PYTHONPATH=src:config:.
```

Os scripts carregam `config/settings.py`, que exige `POSTGRES_*` e `DATABASE_URL` (ver `.env.example`). Para pesquisa offline basta preencher valores de placeholder; o conjunto de testes já define placeholders em `tests/conftest.py`. `data/` (candles, features, datasets, estado PAPER), `models/saved/*.joblib`, `*_lock.json` e `models/*.zip` estão no `.gitignore`: um checkout limpo não tem dados nem modelo e precisa gerá-los pelos comandos abaixo.

Pipeline manual (ETH/USDT, timeframe padrão 5m; `--timeframe` aceita outros valores):

```bash
python scripts/run_collector.py --symbols ETH/USDT --timeframe 5m --days 365 --exchange binance
python scripts/generate_features.py --symbols ETH/USDT --timeframe 5m
python scripts/build_dataset.py --symbol ETH/USDT --timeframe 5m   # --pt-sl 1.5 1.0 --num-bars 36
python scripts/select_features.py --symbol ETH/USDT --timeframe 5m # --holdout 0.3 --output config/selected_features.json
python scripts/train_model.py --symbol ETH/USDT --timeframe 5m
python scripts/calibrate_thresholds.py --symbol ETH/USDT --timeframe 5m --result-json calibration.json --require-positive-holdout
python scripts/run_backtest.py --symbol ETH/USDT --timeframe 5m --mode walk-forward   # ou --mode standard; --fee-rate, --slippage, --export
```

`run_collector.py` e `autotrain.py` acessam a API pública da exchange (padrão `binance`, via CCXT) e precisam de rede; os demais comandos usam apenas os arquivos locais em `data/` e `models/`. Chaves de API não são necessárias para baixar candles públicos e nunca devem ser versionadas.

Automação completa (requer exchange acessível; usa `fcntl`, portanto só roda em Linux/macOS):

```bash
python scripts/autotrain.py --symbol ETH/USDT --timeframe 5m --days 365 --exchange binance
```

Runner PAPER (único modo aceito):

```bash
python scripts/run_live_bot.py --symbols ETH/USDT --timeframe 5m --mode PAPER
```

Testes:

```bash
python -m pytest                                                # suíte completa
python -m pytest --ignore=tests/test_autotrain.py               # sem o teste de lock (Windows)
```

O teste do lock exclusivo do autotrain depende de `fcntl` e só passa em Linux. Verificações adicionais: `scripts/verify_phase1.py`, `scripts/verify_phase2_3.py` e `scripts/verify_phase4.py`; esses scripts usam BTC/USDT e, nas fases 1 e 4, arquivos 1h, e não refletem o padrão ETH/USDT 5m.

## Estrutura do repositório

```text
config/                 Configuração e features selecionadas
data/                   Candles, features, datasets e estado PAPER
models/saved/           Modelo, metadata e lock de segurança do autotrain
scripts/                Coleta, features, seleção, treino, calibração e pesquisa
src/data/               Coletores e construção de datasets
src/features/           Pipeline, fatores, armazenamento e Purged MDA
src/labeling/           Triple Barrier e pesos de amostras
src/models/              LightGBM, validação e persistência
src/backtest/            Simulador contínuo e métricas
src/execution/           Runner, engine, PaperTrader e FSM
src/risk/                PortfolioManager e limites de risco
src/rl/                 EXPERIMENTAL: ambiente de saída e PPO; fora do backtest e do runner (saídas ativas = Triple Barrier). Pesos (models/*.zip) não são versionados
src/validation/          Purged CV e detector PSI
tests/                   Testes unitários e de regressão
```
