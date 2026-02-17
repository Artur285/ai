# AI Manufacturing Planner (MVP)

Этот проект — минимальный «AI для производства товаров».

Он делает 2 вещи:
- прогнозирует спрос на следующий период по историческим данным;
- строит план выпуска продукции с учетом ограничений ресурсов (труд, станки, материалы).

## Что внутри

- `manufacturing_ai.py` — CLI-скрипт для прогноза и планирования;
- `data/sample_factory.json` — пример входных данных фабрики.

## Требования

- Python 3.10+ (внешние библиотеки не нужны).

## Быстрый старт

```bash
python3 manufacturing_ai.py --input data/sample_factory.json --output plan.json
```

После запуска скрипт:
- печатает прогноз спроса;
- печатает производственный план;
- сохраняет результат в `plan.json` (если указан `--output`).

## Формат входного JSON

```json
{
	"products": [
		{
			"name": "widget",
			"unit_price": 120,
			"unit_cost": 70,
			"max_production": 500,
			"labor_hours": 2.0,
			"machine_hours": 1.0,
			"material_units": 3.0
		}
	],
	"resources": {
		"labor_hours": 1000,
		"machine_hours": 600,
		"material_units": 1300
	},
	"history": [
		{ "period": 1, "demand": { "widget": 200 } },
		{ "period": 2, "demand": { "widget": 230 } }
	]
}
```

## Примечание

Это MVP-планировщик бизнес-уровня (сколько произвести и чего), а не система управления роботами на линии.