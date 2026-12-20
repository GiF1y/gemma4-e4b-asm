# Third-Party Notices & Licensing

This portable bundle combines the following components and licenses:

## 1. Google Gemma 4 Model Weights
- **Files:** `models/google_gemma-4-E4B-it-Q4_0.gguf`, `models/mmproj-google_gemma-4-E4B-it-f16.gguf`
- **Model Metadata:** `Gemma 4 E4B It` (`general.license = apache-2.0`)
- **License / Terms:** https://ai.google.dev/gemma/docs/gemma_4_license
- Model weights are redistributed separately from the launcher code; keep the official Gemma 4 license notice and link intact when redistributing.

## 2. llama.cpp Runtime
- **Directories:** `runtime/win/`, `runtime/linux/` (and optional Vulkan GPU builds `runtime/win-vulkan/`, `runtime/linux-vulkan/`)
- **Project:** https://github.com/ggml-org/llama.cpp (release `b13523`)
- **License:** MIT License (see `LICENSE` inside the `runtime/` directories where provided)

## 3. Microsoft Visual C++ Runtime DLLs (Windows)
- **Files (when bundled in `runtime/win*`):** `vcruntime140.dll`, `vcruntime140_1.dll`, `msvcp140.dll`
- **Publisher:** Microsoft Corporation
- Redistributed solely to enable portable execution of the bundled Windows `llama.cpp` binaries on PCs without the Visual C++ 2015–2022 x64 Redistributable preinstalled. Subject to Microsoft's Visual C++ Redistributable license terms.

## 4. LLVM OpenMP Runtime (Windows)
- **File:** `runtime/win/libomp.dll`
- **License:** Apache-2.0 WITH LLVM-exception (see `runtime/win/LICENSE-LLVM-OpenMP`).

## 5. alesha-pro/llm.asm Conventions
- The experimental `.g4bin` Q4_0 block format (`include/gemma4.inc`), reference constants, and experimental `shared/` / `src/*.asm` branch follow conventions from https://github.com/alesha-pro/llm.asm.

## 6. Project Code & WIP Disclaimer
- `src/gemma4_hub.c`, `web/index.html`, and launcher scripts (`start_*.bat`, `start_*.sh`) power the shipped portable web/terminal experience using `llama.cpp`.
- `src/gemma4_ops.asm`, `src/gemma4_transformer.asm`, `src/main.asm`, `shared/`, `src/gemma4_cli.c`, and `build/gemma4-e4b.exe` are **experimental WIP prototypes** and are **not** executed by the shipped USB launchers.
