# Результаты прогонов

Сгенерировано `python scripts/run_compendium.py`.

| Конфиг | Стратегия | Тикер | TF | Сделок | Сделок OOS | Sharpe IS | Sharpe OOS | Доходность OOS | Просадка OOS |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| box_breakout_T_5m | scalp_box_breakout | T | 5m | 188 | 39 | -4.27 | -6.11 | -0.67% | -0.69% |
| bb_squeeze_T_5m | scalp_bb_squeeze_breakout | T | 5m | 834 | 153 | -8.70 | -6.30 | -2.00% | -2.04% |
| bb_reversal_T_5m | scalp_bb_reversal | T | 5m | 165 | 37 | -4.80 | -4.14 | -0.64% | -0.70% |
| liquidation_sweep_T_5m | scalp_liquidation_sweep | T | 5m | 433 | 91 | -8.44 | -4.53 | -1.28% | -1.31% |
| level_consolidation_T_5m | scalp_level_consolidation_impulse | T | 5m | 69 | 11 | -3.34 | -1.82 | -0.08% | -0.08% |
| band_cross_consolidation_T_5m | scalp_band_cross_consolidation_impulse | T | 5m | 145 | 23 | -3.60 | -2.33 | -0.29% | -0.38% |

Sharpe и доходность — не доказательство преимущества. Это один
предварительно зафиксированный прогон на отложенном периоде;
издержки, проскальзывание и устойчивость к смене режима важнее
самой таблицы.
