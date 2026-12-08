.PHONY: install extract transform quality train predict all test

install:
	@echo "TODO: install project dependencies"

extract:
	@echo "TODO: extract raw CSVs into bronze tables"

transform:
	@echo "TODO: transform bronze data into silver and gold tables"

quality:
	@echo "TODO: run data-quality checks"

train:
	@echo "TODO: train and backtest GPA models"

predict:
	@echo "TODO: predict next-semester GPA"

all:
	@echo "TODO: run the complete pipeline"

test:
	pytest
