# ПР 15-16. Перевірка статистичних гіпотез, критерій Пірсона χ², кореляційний та регресійний аналіз

Ковальов Володимир, група ЗІПЗ-25-1. Варіант 13: Блок 2 — варіант 2 (QuickSort vs MergeSort), Блок 4 — варіант 4 (регресія RAM від кількості користувачів).

## Що робить програма
| Блок | Файл | Зміст |
|---|---|---|
| 1 | `PythonApplication1.py` | Критерій Пірсона χ² для нормальності затримок API (k = 8, df = 5), χ²крит і p-value |
| 2 | `block2_variants.py` | t-тест QuickSort vs MergeSort, Cohen's d, парна регресія часу від розміру масиву, r і R² |
| 3 | `PythonApplication1.py` | Множинна регресія Y = β₀ + β₁X₁ + β₂X₂ (n = 100), R², R²_adj, ANOVA і F-критерій, графіки Y vs Ŷ і залишків |
| 4 | `PythonApplication1.py` | Регресія RAM = β₀ + β₁·Users (n = 50), R², прогноз для 10 000 користувачів |

## Запуск
```
pip install -r requirements.txt
cd PythonApplication1
python PythonApplication1.py
```
Результати виводяться в консоль, графіки зберігаються в `PythonApplication1/graphics/`.

## Структура
```
├── PythonApplication1.sln
├── PythonApplication1/
│   ├── PythonApplication1.py
│   ├── block2_variants.py
│   └── graphics/
├── report/
│   └── PR15-16_Report_Kovalov_Volodymyr.pdf
├── README.md
├── requirements.txt
└── .gitignore
```
