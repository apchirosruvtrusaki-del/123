# Makefile for Simple LLM in Pascal

# Compiler settings
FPC = fpc
FPC_FLAGS = -O2 -Sg -gl

# Target executables
TARGET = simple_llm
TARGET_IMPROVED = improved_llm
TARGET_FINAL = final_llm

# Source files
SOURCE = simple_llm.pas
SOURCE_IMPROVED = improved_llm.pas
SOURCE_FINAL = final_llm.pas

# Default target
all: $(TARGET) $(TARGET_IMPROVED) $(TARGET_FINAL)

# Build the executables
$(TARGET): $(SOURCE)
	$(FPC) $(FPC_FLAGS) -o$(TARGET) $(SOURCE)

$(TARGET_IMPROVED): $(SOURCE_IMPROVED)
	$(FPC) $(FPC_FLAGS) -o$(TARGET_IMPROVED) $(SOURCE_IMPROVED)

$(TARGET_FINAL): $(SOURCE_FINAL)
	$(FPC) $(FPC_FLAGS) -o$(TARGET_FINAL) $(SOURCE_FINAL)

# Run the programs
run: $(TARGET)
	./$(TARGET)

run-improved: $(TARGET_IMPROVED)
	./$(TARGET_IMPROVED)

run-final: $(TARGET_FINAL)
	./$(TARGET_FINAL)

# Clean build artifacts
clean:
	rm -f $(TARGET) $(TARGET_IMPROVED) $(TARGET_FINAL) *.o *.ppu

# Install dependencies (if needed)
install-deps:
	@echo "Installing Free Pascal Compiler..."
	@if command -v apt-get >/dev/null 2>&1; then \
		sudo apt-get update && sudo apt-get install -y fpc; \
	elif command -v yum >/dev/null 2>&1; then \
		sudo yum install -y fpc; \
	elif command -v pacman >/dev/null 2>&1; then \
		sudo pacman -S --noconfirm fpc; \
	else \
		echo "Please install Free Pascal Compiler manually"; \
	fi

# Help target
help:
	@echo "Available targets:"
	@echo "  all          - Build the executable (default)"
	@echo "  run          - Build and run the program"
	@echo "  clean        - Remove build artifacts"
	@echo "  install-deps - Install Free Pascal Compiler"
	@echo "  help         - Show this help message"

.PHONY: all run clean install-deps help