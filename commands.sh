#!/bin/bash
# === QuantAV Command Launcher ===

# Navigate quickly
alias gotodata='cd data/bdd100k'
alias gotosrc='cd src'
alias gotoscripts='cd scripts'
alias gotomodels='cd src/models'

# Common run commands
alias runprep='python scripts/prepare_bdd100k.py'
alias rundownload='python scripts/download_sample.py'
alias rundaynight='python scripts/make_bdd100k_daynight.py'
alias runcnn='python src/models/cnn.py'
alias runqcnn='python src/models/qcnn.py'
alias runtrain='python src/train.py'

# Utility
alias listdata='ls data/bdd100k/images/100k'
alias activate='source .venv/Scripts/activate'
alias clearcache='find . -type d -name "__pycache__" -exec rm -rf {} +'

echo "QuantAV command shortcuts loaded!"
