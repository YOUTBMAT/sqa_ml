"""Placeholder settings so the suite imports on a clean checkout without a .env."""

import os

for _key, _value in {
    "POSTGRES_USER": "test",
    "POSTGRES_PASSWORD": "test",
    "POSTGRES_HOST": "localhost",
    "POSTGRES_PORT": "5432",
    "POSTGRES_DB": "test",
    "DATABASE_URL": "postgresql://test:test@localhost:5432/test",
}.items():
    os.environ.setdefault(_key, _value)
