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

.PHONY: visual verify-visual
visual: fetch
	$(PYTHON) -m visual.plates
	$(PYTHON) -m visual.tables > build/visual-tables.tex
	SOURCE_DATE_EPOCH=1797033600 FORCE_SOURCE_DATE=1 TZ=UTC latexmk -pdf -g -halt-on-error -interaction=nonstopmode -outdir=build visual/article.tex
	cp build/article.pdf visual/article.pdf

verify-visual: fetch test
	mkdir -p build
	$(PYTHON) retrieval.py > build/retrieval.json
	$(PYTHON) grounding.py > build/grounding-results.json
	diff -u grounding-results.json build/grounding-results.json
	$(PYTHON) -m visual.tables > build/visual-tables.tex
