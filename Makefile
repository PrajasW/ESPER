PY=python
PACKAGE=esper_india
CONFIG=config/config.yml

.PHONY: setup download build run train lint clean

setup:
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

download:
	$(PY) scripts/fetch_kaggle.py

run:
	$(PY) -m $(PACKAGE).cli --config $(CONFIG) build

train: run

lint:
	$(PY) -m pyflakes src || true

clean:
	rm -f output/*.csv artifacts/*.csv
