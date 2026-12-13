# MOEX Intraday Scalping Compendium

Пять базовых внутридневных правил и одно комбинированное — для
**высоковолатильных** инструментов Московской биржи: пробой боковика, выход из
Bollinger squeeze, возврат после прокола полосы, срыв стопов/ликвидаций за
свингом, импульс из консолидации у уровня и «пересечение полосы + консолидация
+ импульс».

Это исследовательский код, а не торговый робот и не инвестиционная
рекомендация. Все правила проверяются на исторических данных с явными
издержками, задержкой исполнения и разделением in-sample / out-of-sample.

## Что внутри

| Правило | Событие | Вход | Выход |
|---|---|---|---|
| [`scalp_box_breakout`](docs/STRATEGIES.md#1-scalp_box_breakout--пробой-боковика) | сжатый боковик пробит | по закрытию за границей коробки | стоп в ATR, цель 2R, time stop |
| [`scalp_bb_squeeze_breakout`](docs/STRATEGIES.md#2-scalp_bb_squeeze_breakout--выход-из-bollinger-squeeze) | BandWidth в нижних 20% | по закрытию за полосой после squeeze | стоп на средней полосе, цель 2R |
| [`scalp_bb_reversal`](docs/STRATEGIES.md#3-scalp_bb_reversal--прокол-полосы-и-возврат) | прокол полосы + возврат | по закрытию внутри полосы | стоп за экстремумом, цель 1.5R |
| [`scalp_liquidation_sweep`](docs/STRATEGIES.md#4-scalp_liquidation_sweep--срыв-стоповликвидаций-за-свингом) | срыв кластера за свингом | по закрытию обратно внутри уровня | стоп за проколом, цель 2R |
| [`scalp_level_consolidation_impulse`](docs/STRATEGIES.md#5-scalp_level_consolidation_impulse--консолидация-у-уровня--импульс) | консолидация у полосы/свинга | по импульсу из консолидации | стоп за консолидацией, цель 2R |
| [`scalp_band_cross_consolidation_impulse`](docs/STRATEGIES.md#6-scalp_band_cross_consolidation_impulse--пересечение-полосы--консолидация--импульс) | полоса пересечена, у неё консолидация | по импульсу из консолидации | стоп за консолидацией, цель 2R |

Исходный сборник — [`sbornik.md`](sbornik.md): стратегии S-01…S-19, скрин
MOEX по обороту/ATR/тику, профиль торгового дня и риск-лимиты. Код
формализует шесть из них:

| Код | S-ID в сборнике |
|---|---|
| `scalp_box_breakout` | S-05 (ORB), S-12 |
| `scalp_bb_squeeze_breakout` | S-12 |
| `scalp_bb_reversal` | S-07, S-09 |
| `scalp_liquidation_sweep` | S-07, S-01 |
| `scalp_level_consolidation_impulse` | S-12, S-06 |
| `scalp_band_cross_consolidation_impulse` | S-07, S-09, S-12 |

Подробный разбор источников и логики отбора — в
[`docs/COMPENDIUM.md`](docs/COMPENDIUM.md). Точные формулы, параметры и
режимы отказа — в [`docs/STRATEGIES.md`](docs/STRATEGIES.md).

Карта уровней по пяти высоковолатильным активам (SMLT, VKCO, OZON, GAZP,
PLZL) на 1h — в [`docs/CHART_PLAYBOOK.md`](docs/CHART_PLAYBOOK.md) и
[`docs/chart_playbook.html`](docs/chart_playbook.html).

## Быстрый старт

Нужен Python 3.11+ и [uv](https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/pnizai8642-hue/moex-scalping-compendium.git
cd moex-scalping-compendium
uv sync --extra dev
```

Скачать бесплатные 5m-свечи MOEX ISS:

```powershell
python scripts/fetch_data.py --ticker T --timeframe 5m `
  --start 2025-01-01 --end 2026-12-11
```

Запустить один конфиг:

```powershell
python scripts/run_backtest.py --config configs/01_box_breakout_T_5m.yaml
```

Запустить весь сборник и собрать `results/SUMMARY.md`:

```powershell
python scripts/run_compendium.py
```

Проверки:

```powershell
pytest -q
ruff check .
```

## Данные и доступ

- Свечи — публичный `iss.moex.com`, **ключ не нужен**.
- Платный Algopack (`tradestats`, `obstats`, `orderstats`, `futoi`, `hi2`,
  `alerts`) для этих правил не обязателен. Если вы его используете, ключ
  берётся только из окружения (`APIKEY`, `ALGOPACK_API_KEY`,
  `MOEX_ALGOPACK_KEY`) и никогда не коммитится.
- На машине с VPN к MOEX может не отвечать `apim.moex.com`; фетчер умеет
  привязывать сокет к физическому LAN-адресу (`FW_DIRECT_IP`).
- Подробности: [`docs/DATA.md`](docs/DATA.md).

## Важная оговорка про «цены ликвидации»

MOEX не публикует heatmap ликвидаций. В `scalp_liquidation_sweep` уровень
ликвидации моделируется как свинг-экстремум плюс ATR-буфер, где скапливаются
стопы и маржинальные заявки. Это **прокси**, а не биржевые данные. Логика
входа не меняется, если заменить прокси на брокерскую карту маржинальных
уровней.

## Результаты

Первый зафиксированный прогон: T (TQBR), 5m, 2025-01-03 — 2026-12-10,
OOS с 2026-06-01, издержки `base` (5 б.п. комиссия + 3 б.п. полуспред +
2 б.п. слиппедж), вход на следующем открытии.

| Правило | Сделок | Сделок OOS | Sharpe IS | Sharpe OOS | Доходность OOS |
|---|---:|---:|---:|---:|---:|
| `scalp_box_breakout` | 188 | 39 | -4.27 | -6.11 | -0.67% |
| `scalp_bb_squeeze_breakout` | 834 | 153 | -8.70 | -6.30 | -2.00% |
| `scalp_bb_reversal` | 165 | 37 | -4.80 | -4.14 | -0.64% |
| `scalp_liquidation_sweep` | 433 | 91 | -8.44 | -4.53 | -1.28% |
| `scalp_level_consolidation_impulse` | 69 | 11 | -3.34 | -1.82 | -0.08% |
| `scalp_band_cross_consolidation_impulse` | 145 | 23 | -3.60 | -2.33 | -0.29% |

**Вердикт: на T 5m ни одно правило не покрывает издержки.** Это ожидаемый
отрицательный результат для формализации популярных сетапов: win rate 6–35%
при цели 1.5–2 R, profit factor 0.15–0.40. EMA-фильтр направления сокращает
потери `bb_reversal` с -8.3% до -0.6% OOS, но не создаёт преимущества.
Комбинированное правило даёт лучший win rate (34.8%), но всё равно -0.29% OOS:
сделок мало, средний убыток больше среднего выигрыша. Подробный разбор и
ablation — в [`docs/BACKTEST.md`](docs/BACKTEST.md).

Методика прогонов и оговорки: [`docs/BACKTEST.md`](docs/BACKTEST.md).

## Структура

```
src/moex_scalping/
  strategies.py   шесть правил + причинно-следственные помощники
  data.py         загрузка ISS, кэш parquet
  runner.py       издержки, бэктест, in-sample / out-of-sample
configs/          по одному YAML на правило (T, 5m)
scripts/          fetch / run / весь сборник
docs/             сборник, правила, данные, методика, chart playbook
docs/charts/      аннотированные 1h-графики и levels.json
tests/            причинность, сессия, крафтовые сетапы
results/          SUMMARY.md и метрики прогонов
```

## Лицензия

MIT. Исторический бэктест не является гарантией будущей доходности. Скальпинг
на волатильных бумагах может привести к потере капитала быстрее, чем кажется:
издержки и проскальзывание — часть стратегии, а не досадная помеха.
