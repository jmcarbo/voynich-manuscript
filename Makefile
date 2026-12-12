PYTHON ?= python3
.PHONY: test fetch verify paper
test:
	$(PYTHON) -m unittest discover -s tests -v
fetch:
	$(PYTHON) corpus.py
verify: fetch test
	mkdir -p build
	$(PYTHON) analysis.py > build/recomputed.json
	diff -u results.json build/recomputed.json
paper:
	mkdir -p build
	$(PYTHON) paper/tables.py > build/tables.tex
	SOURCE_DATE_EPOCH=1797033600 FORCE_SOURCE_DATE=1 TZ=UTC latexmk -pdf -g -halt-on-error -interaction=nonstopmode -outdir=build paper/manuscript.tex
	cp build/manuscript.pdf paper/manuscript.pdf
