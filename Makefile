CC     ?= gcc
NASM   ?= nasm
LD     ?= ld
ifeq ($(OS),Windows_NT)
PYTHON ?= python
else
PYTHON ?= python3
endif

STATIC ?= 0
ifeq ($(STATIC),1)
STATIC_FLAG := -static
else
STATIC_FLAG :=
endif

BUILD    := build
INC      := -Iinclude -Ishared
ASM_OBJS := $(BUILD)/main.o $(BUILD)/gemma4_ops.o $(BUILD)/gemma4_transformer.o

.PHONY: all win linux hub-win hub-linux asm synthetic test clean

ifeq ($(OS),Windows_NT)
all: hub-win win
else
all: hub-linux linux
endif

$(BUILD):
	mkdir -p $(BUILD)

# Shipped web hub / proxy (Windows .exe — static, links Winsock2 + PSAPI)
hub-win: | $(BUILD)
	$(CC) -O2 -Wall -Wextra -static -s src/gemma4_hub.c -o $(BUILD)/gemma4-hub.exe -lws2_32 -lpsapi

# Shipped web hub / proxy (Linux ELF64 — dynamic glibc by default; STATIC=1 for musl/static)
hub-linux: | $(BUILD)
	$(CC) -O2 -Wall -Wextra $(STATIC_FLAG) -s src/gemma4_hub.c -o $(BUILD)/gemma4-hub -lpthread

# Experimental standalone C99 CLI for .g4bin (Windows .exe)
win: | $(BUILD)
	$(CC) -O2 -Wall -Wextra -static -s src/gemma4_cli.c -o $(BUILD)/gemma4-e4b.exe -lm -lws2_32

# Experimental standalone C99 CLI for .g4bin (Linux ELF64; STATIC=1 for static)
linux: | $(BUILD)
	$(CC) -O2 -Wall -Wextra $(STATIC_FLAG) -s src/gemma4_cli.c -o $(BUILD)/gemma4-e4b -lm

# WIP experimental pure x86-64 NASM zero-libc Linux ELF64 smoke loader
$(BUILD)/%.o: src/%.asm include/gemma4.inc Makefile | $(BUILD)
	$(NASM) -f elf64 $(INC) $< -o $@

asm: $(ASM_OBJS)
	$(LD) -static -nostdlib -s $(ASM_OBJS) -o $(BUILD)/gemma4-e4b-asm

synthetic: | $(BUILD)
	$(PYTHON) tools/export_gemma4_q4.py --synthetic --out $(BUILD)/test_gemma4_q4.g4bin

test: synthetic
	$(PYTHON) tests/test_gemma4_ref.py $(BUILD)/test_gemma4_q4.g4bin

clean:
	rm -rf $(BUILD)
