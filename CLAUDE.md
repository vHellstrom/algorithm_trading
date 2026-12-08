# algorithm_trading

Local backtesting app. Viktor is a professional Python/SQL developer: skip basics, explain design choices.

- `core/` is vendored from finance_hub (`core/VENDORED.md`). Never edit it here.
- Strategies return target weights only; `algo/engine.py` is the only code that trades. Keep fills at the next close.
- Every change comes with offline tests on synthetic data (`python -m pytest -q`). Live Yahoo tests are marked `network`.
- Never read or commit anything under `data/` (price store, run store).
- Every printed report ends with: *Personal research tool, not financial advice.* Never place orders.
