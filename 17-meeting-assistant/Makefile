.PHONY: install test models data asr-select asr-test vad diar-dev diar-test summary-dev summary-test figures app
install:
	pip install -e ".[app,dev]"
test:
	python -m pytest -q
models:          ## WeSpeaker (ONNX) + Whisper small
	bash scripts/get_models.sh
data:            ## audio AMI (parquets Hugging Face) + annotations officielles → FLAC + références JSON
	bash scripts/get_ami.sh && python -m meeting.prepare
asr-select:      ## choix du modèle Whisper sur des extraits de réunions de dev
	python -m meeting.eval_asr select
asr-test:        ## WER du modèle retenu sur les 16 réunions de test
	python -m meeting.eval_asr test
vad:             ## réglage de la détection de parole sur le dev
	python -m meeting.eval_diar vad
diar-dev:        ## empreintes vocales + réglage du seuil de regroupement sur le dev
	python -m meeting.eval_diar features --split dev && python -m meeting.eval_diar tune
diar-test:       ## DER et cpWER sur le test
	python -m meeting.eval_diar features --split test && python -m meeting.eval_diar test --asr-model small
summary-dev:     ## comptes rendus sur le dev (serveur LLM requis)
	python -m meeting.eval_summary dev --version v1
summary-test:
	python -m meeting.eval_summary test
figures:
	python -m meeting.figures
app:             ## http://127.0.0.1:7860
	meeting-app
