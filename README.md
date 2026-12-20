# Gemma 4 E4B / E2B Q4 — Портативный офлайн-чат для флешки (Windows + Linux)

Готовый локальный AI-комплект для запуска **Gemma 4 E4B Q4_0** и облегчённой **Gemma 4 E2B Q4_0** прямо с USB-флешки — **без интернета, без Python, без облачных API и без обязательной видеокарты**.

Работает на ПК с видеокартами **NVIDIA, AMD, Intel (Vulkan)** с автоматическим откатом на **CPU** (включая старые процессоры без AVX2).

---

## Возможности

- **Две модели в одном комплекте:**
  - **Gemma 4 E4B Q4_0** (`4.87 ГБ`) — основная качественная модель + поддержка изображений (`mmproj`).
  - **Gemma 4 E2B Q4_0** (`3.15 ГБ`) — облегчённая версия для слабых ПК (~2.5 ГБ ОЗУ).
  - Ручное переключение **`Модель: E4B / E2B`** в шапке и **автоматический откат E4B → E2B**, если на слабом ПК E4B не смогла запуститься на CPU.
- **Универсальное железо:**
  - **GPU (Vulkan)** для NVIDIA / AMD / Intel с автопереключением **`GPU (Vulkan)` ↔ `CPU`**.
  - **Оптимизации под слабые ПК:** `-np 1`, `-fa auto`, `-ctk q8_0 -ctv q8_0`, `-b 512 -ub 256`, подбор потоков для 2–4-ядерных CPU, авто-`ctx` (`1024 / 2048 / 4096`) и увеличенный таймаут загрузки (**600 с**) для медленных USB 2.0.
- **Встроенный офлайн веб-чат (`web/index.html`):**
  - Потоковый вывод (**SSE streaming**) + кнопка **«Стоп»**.
  - Живая скорость генерации (`т/с`), токены и время ответа **под каждым сообщением** (в стиле LM Studio).
  - **Панель телеметрии:** прогресс загрузки, ОЗУ модели, ОЗУ системы, CPU% и **шкала заполнения контекста (`Контекст`)**.
  - Кнопка **«Зрение: ВЫКЛ / ВКЛ»** — загружает `mmproj` (`~945 МБ`) только по требованию (только для E4B).
  - Кнопка **«Мышление: ВЫКЛ / ВКЛ»** — включает `enable_thinking` и выводит рассуждения в сворачиваемом блоке.
  - **Скрепка + вставка `Ctrl+V`** для скриншотов/картинок (автосжатие до `1280px` JPEG) и текстовых/кодовых файлов (`.txt`, `.md`, `.csv`, `.json`, `.py`, `.js`, `.ts`, `.sql`, `.log` и др.).
  - Кнопки **«Выгрузить / Загрузить»** и **«Остановить»** (полное освобождение ОЗУ и чистый выход).
- **Надёжность и автоисправление:**
  - Windows **Job Object** / Linux `PR_SET_PDEATHSIG` — при закрытии хаба дочерний `llama-server` завершается автоматически (без «зомби» в ОЗУ).
  - Скрипты самодиагностики и автоисправления: **`repair.bat`** (Windows) и **`repair.sh`** (Linux).
  - Защита локальных управляющих эндпоинтов (`Host`/`Origin` CSRF, HTTP `413` при превышении 24 МиБ), лог `build/llama-server.log`, UTF-16 пути Windows (кириллица, пробелы).

---

## Требования к ПК

| ОЗУ ПК | Рекомендуемый скрипт | Модель | Контекст |
|---|---|---|---|
| **4–6 ГБ** | `start_lite_e2b.bat` / `.sh` | Gemma 4 E2B Q4_0 (~2.5 ГБ ОЗУ) | `1024–2048` |
| **8 ГБ** | `start_lite_e2b` или `start_cpu_safe` | E2B (или E4B без зрения) | `2048` |
| **12–16+ ГБ** | `start_web.bat` / `.sh` | Gemma 4 E4B Q4_0 (~5 ГБ ОЗУ, +945 МБ со зрением) | `4096` |

- **ОС:** Windows 10/11 x64 или Linux x64 (`GLIBC >= 2.34` для готовых бинарников `llama.cpp b13523`).
- **Флешка:** отформатировать в **exFAT** (FAT32 не поддерживает файлы > 4 ГБ). Полный комплект с обеими моделями, `mmproj` и рантаймами занимает **~9.22 ГиБ (9.90 ГБ)** — свободно помещается на **16 ГБ**.

---

## Сборка и подготовка флешки с нуля

В Git-репозитории хранится только исходный код, веб-чат, скрипты и документация (тяжёлые `.gguf` модели и готовые бинарники исключены в `.gitignore`).

### 1. Клонировать репозиторий
```bash
git clone https://github.com/GiF1y/gemma4-e4b-asm.git
cd gemma4-e4b-asm
```

### 2. Скачать модели в папку `models/`
- Основная модель: `google_gemma-4-E4B-it-Q4_0.gguf` (`4.87 ГБ`) из `bartowski/google_gemma-4-E4B-it-GGUF`
- Визуальный модуль (для E4B): `mmproj-google_gemma-4-E4B-it-f16.gguf` (`944.5 МБ`) из `bartowski/google_gemma-4-E4B-it-GGUF`
- Облегчённая модель: `google_gemma-4-E2B-it-Q4_0.gguf` (`3.15 ГБ`) из `bartowski/google_gemma-4-E2B-it-GGUF`

### 3. Скачать портативные рантаймы `llama.cpp`
Из релизов [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/releases) (проверено на **`b13523`**):
- Windows CPU → `runtime/win/` (`bin-win-cpu-x64.zip`)
- Windows GPU Vulkan → `runtime/win-vulkan/` (`bin-win-vulkan-x64.zip`)
- Linux CPU → `runtime/linux/` (`bin-ubuntu-x64.tar.gz`)
- Linux GPU Vulkan → `runtime/linux-vulkan/` (`bin-ubuntu-vulkan-x64.tar.gz`)

> **Важно для Windows:** на чистых ПК положите рядом с `llama-server.exe` файлы `vcruntime140.dll`, `vcruntime140_1.dll`, `msvcp140.dll` (из VC++ 2015–2022 Redistributable x64).
>
> **Важно для exFAT (Linux):** замените все `.so`-симлинки в `runtime/linux*` реальными копиями файлов (это умеет делать `./repair.sh`).

### 4. Собрать диспетчер `gemma4-hub`
- **Windows (MinGW64):**
  ```bash
  gcc -O2 -Wall -Wextra -static -s src/gemma4_hub.c -o build/gemma4-hub.exe -lws2_32 -lpsapi
  ```
- **Linux:**
  ```bash
  gcc -O2 -Wall -Wextra src/gemma4_hub.c -o build/gemma4-hub -lpthread
  ```

### 5. Итоговая структура папки на флешке
```text
gemma4-e4b-asm/
├── start_web.bat / start_web.sh             # основной запуск (GPU Vulkan auto -> CPU)
├── start_cpu_safe.bat / start_cpu_safe.sh   # безопасный CPU-режим (ctx=2048)
├── start_lite_e2b.bat / start_lite_e2b.sh   # лёгкая Gemma 4 E2B (~2.5 ГБ ОЗУ)
├── start_terminal.bat / start_terminal.sh   # запуск в терминале без браузера
├── repair.bat / repair.sh                   # автодиагностика и самовосстановление
├── build/
│   └── gemma4-hub(.exe)
├── web/
│   └── index.html
├── models/
│   ├── google_gemma-4-E4B-it-Q4_0.gguf
│   ├── google_gemma-4-E2B-it-Q4_0.gguf
│   └── mmproj-google_gemma-4-E4B-it-f16.gguf
└── runtime/
    ├── win/
    ├── win-vulkan/
    ├── linux/
    └── linux-vulkan/
```

---

## Запуск

### Windows (двойной клик)
- **`start_web.bat`** — основной веб-чат (`http://127.0.0.1:8080`, авто GPU Vulkan → CPU, обе модели `E4B`/`E2B`).
- **`start_cpu_safe.bat`** — если на ПК сбоит драйвер видеокарты (CPU, `ctx=2048`).
- **`start_lite_e2b.bat`** — для очень слабых ПК (сразу `Gemma 4 E2B`, ~2.5 ГБ ОЗУ).
- **`start_terminal.bat`** — консольный чат без браузера.

### Linux
```bash
sh start_web.sh         # основной веб-чат
sh start_cpu_safe.sh    # безопасный CPU-режим
sh start_lite_e2b.sh    # лёгкая Gemma 4 E2B
sh start_terminal.sh    # консольный чат
```

### Корректный выход
Нажмите кнопку **«Остановить»** в правом верхнем углу веб-чата (или закройте окно консоли) — модель и процесс `llama-server` корректно завершатся и освободят ОЗУ.

---

## Частые вопросы

- **Нужно ли перезапускать модель при изменении `Ответ (ток.)`?**
  Нет. Это `max_tokens` (максимальная длина **одного ответа**), он передаётся на каждый запрос. Перезапуск нужен только для изменения размера контекстного окна (`ctx`).
- **Windows SmartScreen / антивирус ругается на `.exe`?**
  Портативные бинарники не имеют платной цифровой подписи. Запустите `repair.bat` (он снимает `Zone.Identifier`) и при необходимости нажмите *Подробнее → Выполнить в любом случае*.
- **Что делать, если что-то перестало запускаться?**
  Запустите **`repair.bat`** (Windows) или **`./repair.sh`** (Linux) — скрипт сам убьёт зависшие процессы, проверит модели `GGUF`, восстановит недостающие VC++ DLL, поправит CRLF/LF и права, обрежет разросшийся лог и подскажет подходящий режим под ОЗУ ПК.
- **Ошибки запуска модели?**
  Смотрите `build/llama-server.log`.

---

## HTTP API `gemma4-hub`

| Метод и путь | Назначение |
|---|---|
| `GET /` | Офлайн веб-интерфейс (`web/index.html`) |
| `GET /api/status` | Статус, `ready`, `loading`, `device`, `active_model`, ОЗУ, CPU%, `warning`, `error` |
| `POST /api/vision` | `{"enable": true\|false}` — включить/выключить `mmproj` (для E4B) |
| `POST /api/device` | `{"device": "gpu"\|"cpu"\|"auto"}` — переключить Vulkan GPU / CPU |
| `POST /api/model/select` | `{"model": "e4b"\|"e2b"}` — переключить модель |
| `POST /api/model/load` / `unload` | Загрузить или выгрузить модель из ОЗУ |
| `POST /api/quit` | Корректно остановить хаб и `llama-server` |
| `POST /v1/chat/completions` | Прокси в `llama-server` (включая SSE `stream: true`, `image_url`, `chat_template_kwargs`) |

---

## Экспериментальная C / NASM-ветка (`.g4bin`)

В репозитории также сохранена экспериментальная низкоуровневая ветка под формат **`.g4bin`**, вдохновлённая [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm):
- `include/gemma4.inc`, `src/gemma4_ops.asm`, `src/gemma4_transformer.asm`, `src/main.asm`, `src/gemma4_cli.c`, `shared/`, `tools/export_gemma4_q4.py`, `tools/gguf_to_g4bin.py`, `tests/test_gemma4_ref.py`.
- **Почему `.g4bin`, а не `.asmbin`:** заголовок `.asmbin` (`ASML`) из `llm.asm` рассчитан только на архитектуру Qwen и не содержит полей для **PLE**, разных `head_dim` (`256`/`512`), `KV sharing`, `Dual/p-RoPE`, `softcap` и pre-/post-norm RMSNorm. При этом сами блоки квантования `Q4_0` (18 байт / 32 веса с FP16-масштабом) оставлены совместимыми.
- **Статус:** эта ветка помечена как **WIP / эксперимент**; для реальной повседневной работы используются `.gguf`-модели и `gemma4-hub` + `llama.cpp`.

---

## Лицензии и благодарности

Подробные уведомления о лицензиях приведены в [NOTICE.md](NOTICE.md):
- Модели **Gemma 4** (Google DeepMind) — распространяются по условиям лицензии Gemma 4.
- Портативный движок **[llama.cpp](https://github.com/ggml-org/llama.cpp)** — MIT License.
- Базовые низкоуровневые файлы в `shared/` и архитектурное вдохновение — **[alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm)**.
