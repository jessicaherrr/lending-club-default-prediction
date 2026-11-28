# Run the data mining steps in order. Each step reads the previous step's files.
PY ?= python3

.PHONY: help all audit clean-data eda split train evaluate business test notebook clean

help:
	@echo "make all        run steps 01-07 in order (about 15-20 minutes on the full file)"
	@echo "make audit      01 load the raw file, quality report, leakage audit"
	@echo "make clean-data 02 parse formats, define target, keep matured loans"
	@echo "make eda        03 descriptive statistics and figures"
	@echo "make split      04 derived features and time split"
	@echo "make train      05 tune 5 models, select, calibrate"
	@echo "make evaluate   06 score the 2015 test year once"
	@echo "make business   07 profit curve and approval cutoff"
	@echo "make test       leakage and time-split tests"
	@echo "make notebook   execute notebooks/final_project.ipynb in place"

all: audit clean-data eda split train evaluate business

audit:
	$(PY) src/01_load_and_audit.py
clean-data:
	$(PY) src/02_clean_and_target.py
eda:
	$(PY) src/03_eda.py
split:
	$(PY) src/04_features_and_split.py
train:
	$(PY) src/05_train_models.py
evaluate:
	$(PY) src/06_evaluate.py
business:
	$(PY) src/07_business_decision.py

test:
	$(PY) -m pytest -q

notebook:   # needs: pip install nbconvert ipykernel
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/final_project.ipynb

clean:
	rm -rf data/processed models reports/figures reports/*.csv reports/*.json
