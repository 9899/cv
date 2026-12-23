Компьютерное зрение

Поиск видимых дефектов на поверхности детали

В тесте 10 кадров с дефектом и 62 без видимого дефекта  
Пороги выбраны на validation при лимите ложных тревог 10 процентов

| Метод | Найдено | Пропущено | Ложные тревоги | AP |
|---|---:|---:|---:|---:|
| Частый класс | 0 | 10 | 0 | 0.139 |
| HOG и SVM | 0 | 10 | 1 | 0.195 |
| CNN | 9 | 1 | 6 | 0.912 |

CNN пропустила тонкую линию на детали 39  
На детали 3 сеть приняла текстуру за дефект  
Маска показывает место осмотра  
Точности границ недостаточно для измерения трещины

[Пример проверки](reports/defects/inspection.png)  
[Обучение](reports/defects/learning_curves.png)  
[Сравнение моделей](reports/defects/comparison.png)  
[Примеры ошибок](reports/defects/localization_examples.png)  
[Метрики и время работы](reports/defects/metrics.json)

Запуск из корня проекта на Python 3.12

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

Проверка одного кадра

```bash
PYTHONPATH=src python -m cv.defects inspect data/raw/kolektor/kos02/Part6.png
```

Проверка данных и повторное обучение

```bash
PYTHONPATH=src python -m cv.defect_data
PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -m cv.defects train
```

Для обновления графиков повторно выполните ЛР5 и ЛР6

