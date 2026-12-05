# Issue SQA-12: Infraestrutura, Healthcheck e Alertas

## Descrição
Configurar ferramentas de infraestrutura, verificações de saúde do sistema (healthcheck), notificações via Telegram e arquivos de serviço systemd/Docker.

## Escopo Técnico
- **Healthcheck & Notificações:** `src/utils/healthcheck.py`, `src/utils/notifications.py`, `scripts/send_telegram_status.py`, `scripts/send_daily_report.py`.
- **Deployment:** `docker-compose.yml`, `sqa_ml_bot.service`, e diretório `deploy/systemd/`.
- **Testes:** `tests/test_healthcheck.py`, `tests/test_telegram.py`, `tests/test_telegram_status.py`.

## Critérios de Aceite
- [ ] Verificações de saúde operacionais com relatórios e alertas via Telegram.
- [ ] Arquivos de configuração systemd e docker-compose prontos para implantação.
- [ ] Testes cobrindo healthcheck e integração com Telegram (`tests/test_healthcheck.py`).
