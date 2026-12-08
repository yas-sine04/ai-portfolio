.PHONY: install data audit test train train-sans-aug evaluate predict
export YOLO_OFFLINE=1
install:
	pip install -r requirements.txt && pip install -e ".[dev]"
data:            ## jeu construction-safety (Roboflow 100, CC BY 4.0)
	bash scripts/get_data.sh
audit:           ## lacunes d'annotation + planche de vérification visuelle
	python -m ppe.audit
test:
	python -m pytest -q
train:           ## ≈ 1 h 50 sur 4 cœurs CPU
	python -m ppe.train --name yolo11n_aug --epochs 30
train-sans-aug:  ## ablation : aucune augmentation
	python -m ppe.train --name yolo11n_sans_aug --epochs 30 --sans-augmentation
evaluate:        ## test : détection, référence COCO, conformité, latence + figures
	python -m ppe.evaluate --weights runs/yolo11n_aug/weights/best.pt --compare runs/yolo11n_sans_aug/weights/best.pt
predict:
	ppe-detect $(SOURCE) --poids models/ppe_yolo11n.pt --sortie sorties
