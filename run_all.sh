#!/usr/bin/env bash
python src/data_prep.py
python src/inference.py
python src/eval.py
python src/topsis.py