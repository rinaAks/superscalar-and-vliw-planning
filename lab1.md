# Лабораторная работа 1: планирование для SuperScalar и VLIW

## Цель
Реализовать два подхода планирования инструкций для многоконвейерного процессора:
- динамическое планирование (`SuperScalar`) с ограниченным окном видимости;
- статическая компиляция в длинные инструкции (`VLIW`) с полным видением программы.

## Что уже дано
В проекте уже есть:
- модель процессора с настраиваемым числом конвейеров;
- стадии `EX`, `MEM`, `WB` (у каждого конвейера обязательно есть `WB`);
- проверка корректности относительно одноконвейерной эталонной модели;
- детектор конфликтов (структурные, RAW/WAW, ограничения по памяти);
- расчет метрик (`latency`, `throughput/IPC`, `stall cycles`, количество конфликтов);
- интерактивный пошаговый просмотр исполнения (`--interactive`).
- пример конфигурации конвейеров `pipeline_config.default.json`.

## Что должен реализовать студент
Изменять нужно только 2 файла:
- `SuperScalarScheduler.py` (`class SuperScalarScheduler`, метод `decide`)
- `VLIWCompiler.py` (`class VLIWCompiler`, метод `compile`)

### 1) SuperScalar
Метод `decide(ctx)` получает:
- окно инструкций (`ctx.window`) фиксированной ширины;
- занятость голов конвейеров (`ctx.head_free`);
- регистры с незавершенной записью (`ctx.pending_writes`);
- ближайшую разрешенную memory-инструкцию (`ctx.next_mem_pc`).

Нужно вернуть список решений по конвейерам:
- `pc` инструкции для выдачи;
- `None` если в конвейер не выдаем;
- `-1` если хотим явно выдать `NOP`.

### 2) VLIW
Метод `compile(program, pipelines)` должен превратить обычную программу в набор long-instruction bundle'ов:
- ширина bundle = число конвейеров;
- каждый слот содержит инструкцию или `NOP`.

Компилятор видит всю программу сразу и может делать глобальное расписание.

## Базовая стартовая реализация
Сейчас в обоих файлах стоит простейшая стратегия:
- `SuperScalar`: все в первый конвейер;
- `VLIW`: инструкция в первый слот, остальные слоты `NOP`.

Это корректно, но медленно.

## Референсные реализации
Для примера есть `reference_impl.py`:
- `ReferenceSuperScalarScheduler`
- `ReferenceVLIWCompiler`

Их можно запускать через флаги CLI (`--scheduler reference`, `--compiler reference`).

## Формат входной программы
Текстовый `.asm`, по инструкции в строке:
- `ADD rD, rA, rB`
- `SUB rD, rA, rB`
- `MUL rD, rA, rB`
- `DIV rD, rA, rB`
- `LOAD rD, [addr]`
- `STORE [addr], rS`
- `NOP`

Комментарии: `#` или `;`.

## Как запускать
### Подготовка окружения (mamba)
```bash
mamba env create -f environment.yml
mamba activate tmo
```

Если `python=3.14` недоступен в вашем канале, используйте 3.13 или 3.12 (минимум 3.11).

### Проверка SuperScalar
```bash
python simulation.py --mode superscalar --program programs/sample3_mixed.asm --scheduler student --window 12
python simulation.py --mode superscalar --program programs/sample3_mixed.asm --scheduler student --window 12 --config pipeline_config.default.json
```

### Проверка VLIW
```bash
python simulation.py --mode vliw --program programs/sample3_mixed.asm --compiler student
```

### Сравнение с референсом
```bash
python simulation.py --mode superscalar --program programs/sample3_mixed.asm --scheduler reference --window 12
python simulation.py --mode vliw --program programs/sample3_mixed.asm --compiler reference
```

### Пошаговый интерактивный режим
```bash
python simulation.py --mode superscalar --program programs/sample2_memory.asm --interactive
```
Команды в интерактиве:
- `n` - следующий цикл
- `p` - предыдущий цикл
- `g N` - перейти к циклу `N`
- `q` - выход

## Что проверяет симулятор
- корректность конечных регистров и памяти относительно эталона;
- конфликты планирования;
- метрики производительности.

Если расписание некорректно, симулятор покажет конфликт(ы) и различия состояния.

## Что сдавать
- измененные `SuperScalarScheduler.py` и `VLIWCompiler.py`;
- краткий отчет:
  - идея алгоритмов;
  - результаты на минимум 3 программах;
  - сравнение метрик с базовой и референсной версиями.
