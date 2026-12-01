# BreaKHis 400×: CNN, ConvNeXt, Swin

Один ноутбук с сохранёнными графиками, код финального эксперимента, проверенные прогнозы и три обученные модели. Данные и веса доступны в [Release final-v1](https://github.com/MelArt9/breakhis-course/releases/tag/final-v1), скачиваются скриптом и не хранятся в Git. Отчёт и архивные эксперименты не входят в репозиторий.

## Результаты

Пять групповых фолдов, seed 42, 1670 кадров после удаления 23 точных RGB-дубликатов, 70 предполагаемых групп материала. Порог 0,5; group-прогноз — средняя вероятность кадров группы.

| Модель | OOF image macro-F1 | OOF group macro-F1 |
|---|---:|---:|
| CNN | 0,780847 | 0,813034 |
| ConvNeXt B | 0,776966 | 0,915152 |
| Swin B | 0,787346 | 0,891271 |

Это объединённые прогнозы пяти фолдов. Три выпущенных checkpoint отдельных фолдов выбраны по validation, а не test; они позволяют применять модели, но не заменяют все 25 весов исходной серии. Swin выше по кадрам, ConvNeXt — по группам. Ограничения: один seed, только 400×, предполагаемые группы не являются подтверждёнными ID пациентов; в предыдущих экспериментах проекта test уже использовался. Это исследовательский результат без внешней клинической валидации.

## Быстрый запуск

Нужен **Python 3.13**. Команды выполняются из корня клона. Ноутбук `baseline_breakhis.ipynb` можно сразу читать на GitHub или открыть локально с сохранёнными выводами, без загрузки данных и без Run All.

```console
git clone https://github.com/MelArt9/breakhis-course.git
cd breakhis-course
python -m venv .venv
```

Активация на Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Далее в активированном окружении:

```console
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name breakhis-course --display-name "BreaKHis (Python 3.13)"
python scripts/download_assets.py --data --models
python -m jupyter lab baseline_breakhis.ipynb
```

Выберите ядро **BreaKHis (Python 3.13)** и Run All. По умолчанию `REBUILD=False`: на CPU выполняются проверка происхождения, EDA, пересчёт метрик и графики; обучение не запускается. Для автоматического выполнения:

```console
python -m jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.kernel_name=breakhis-course baseline_breakhis.ipynb
```

Скрипт загрузит **4 ресурса**: исходный ZIP 841 973 442 байта и три checkpoint суммарно 223 295 181 байт. Проверяются точный размер и SHA-256 из `release_assets.json`; новый файл заменяет целевой только после успешной проверки. Повторный запуск проверяет уже загруженные файлы. ZIP используется напрямую, распаковка не нужна. Для одного инференса достаточно `python scripts/download_assets.py --models`.

## Что именно проверяет Run All

Проверяются хеши включённых таблиц, прогнозов, карт NPZ, конфигурации, manifest, истории обучения и provenance. Для **всех 25** замороженных выборов проверяется согласованность metadata SHA-256 с frozen selections, selected scores и исходным инвентарём. Побайтово проверяются **только 3 выбранных checkpoint**, которые скачиваются из Release. **Остальные 22 архивных checkpoint не включены; их байты не проверяются.** Таблица проверки явно показывает это число. Метрики пересчитываются из проверенных сохранённых прогнозов; новый инференс всех 25 сетей не выполняется.

Исходный runtime `scripts/final_image_protocol.py` и скрипт анализа сохранены побайтно. `source_inventory.json` фиксирует исходные SHA-256 и изменения упаковки. В ноутбук добавлены пояснения запуска и границ проверки; аналитические ячейки сохранены. В reader изменена семантика проверки недоступных архивных весов. Сохранённые выводы обновлены для этой комплектации.

## Три обученные модели

`selected_models.json` содержит исходные fold/epoch, правило выбора, пути и SHA-256. Загрузка проверяет SHA-256 и строгий `state_dict`, создаёт архитектуры с `weights=None`, применяет исходный RGB letterbox 160×160 и ImageNet-нормализацию.

```console
python load_models.py --device cpu
python load_models.py --device cpu --image path/to/image.png
```

```python
from PIL import Image
from load_models import predict_image
result = predict_image("Swin", Image.open("image.png"))
```

Семейства: `CNN`, `ConvNeXt`, `Swin`. Результат содержит `p_malignant` и `label` при пороге 0,5. Для CUDA установите совместимые с драйвером сборки torch/torchvision; CPU достаточно для просмотра и инференса.

## Необязательное новое обучение

`REBUILD=True` требует CUDA и дополнительных **исходных ImageNet-инициализаций**, а не трёх обученных моделей из Release:

```console
python scripts/download_assets.py --training
```

Скрипт скачивает две оригинальные torchvision-инициализации с download.pytorch.org и проверяет полный SHA-256 по сохранённому provenance. Минимальные исходные `manifest.csv`, `provenance.json`, `experiment.py` для этого входа сохранены в `artifacts/partial_image_selection/`. Затем явно установите `REBUILD=True`: runtime создаст новую серию в новом каталоге. Это новое обучение; выводы ноутбука остаются привязаны к указанному финальному RUN. Повторное обучение и его GPU-метрики не являются частью стандартного Run All и не гарантируют побайтовое восстановление архивных checkpoint.
