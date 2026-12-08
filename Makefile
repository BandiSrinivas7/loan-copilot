.PHONY: setup data demo pipeline benchmark evaluate test serve monitor rollback
setup:
	pip install -r requirements-dev.txt
data:
	python -m data.samples
demo:        # synthetic stand-in data, no download needed
	python -m data.samples && python -m pipeline.run --demo --rows 20000 --trials 6
pipeline:    # needs datasets/Loan_default.csv
	python -m data.samples && python -m pipeline.run && python -m pipeline.benchmark && python -m app.evaluate
benchmark:
	python -m pipeline.benchmark
evaluate:
	python -m app.evaluate
test:
	ruff check . && pytest -q
serve:
	uvicorn app.api:app --reload
monitor:
	python -m pipeline.monitor
rollback:
	python -m pipeline.run --rollback
