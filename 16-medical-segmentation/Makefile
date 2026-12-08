.PHONY: install data test train evaluate notebook
install:
	pip install -r requirements.txt && pip install -e ".[dev]"
data:            ## Kvasir-SEG (usage recherche / enseignement)
	bash scripts/get_data.sh
test:
	python -m pytest -q
train:           ## ≈ 1 h 30 (ResNet18-U-Net) + 2 h 20 (U-Net) sur 4 cœurs CPU
	python -m polyp.train --model resnet_unet --epochs 40
	python -m polyp.train --model unet --epochs 40
evaluate:        ## test à la résolution d'origine + figures
	python -m polyp.evaluate
notebook:        ## relit les résultats (quelques dizaines de secondes)
	jupyter nbconvert --to notebook --execute --inplace notebooks/analyse.ipynb
