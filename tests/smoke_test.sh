#!/usr/bin/env bash
# Offline smoke test of the whole pipeline on FAKE JDs and a tiny random model (no network, CPU, ~2 min).
# Numbers it prints are meaningless; it only proves the code runs end to end.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
W=$(mktemp -d); cd "$W"; mkdir data
export PYTHONPATH="$REPO"
python "$REPO/tests/fake_jds.py" data/jds.jsonl
python -m rozgar.gen_resumes --n 260
python -m rozgar.pairs && python -m rozgar.adversarial
python - <<'PY'
from tokenizers import BertWordPieceTokenizer
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
import os, json
from rozgar.io_utils import read_jsonl
open("corpus.txt","w").write("\n".join([j["text"] for j in read_jsonl("data/jds.jsonl")]))
t=BertWordPieceTokenizer(lowercase=True); t.train(["corpus.txt"], vocab_size=2000); os.makedirs("tiny",exist_ok=True); t.save_model("tiny")
tok=BertTokenizerFast("tiny/vocab.txt"); tok.save_pretrained("tiny")
BertForSequenceClassification(BertConfig(vocab_size=tok.vocab_size,hidden_size=32,num_hidden_layers=1,num_attention_heads=2,intermediate_size=64,num_labels=1)).save_pretrained("tiny")
PY
python -m rozgar.train_ce --base tiny --epochs 1 --folds 2 --bs 32
python -m rozgar.predict fit
python -m rozgar.leakage
python -m rozgar.evaluate --no-embed --boot 50
echo "SMOKE TEST OK ($W)"
