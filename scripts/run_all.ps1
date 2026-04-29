python main.py --config configs/ood_cifar10.json
python main.py --config configs/mvtec_ad.json
python scripts/export_latex_tables.py `
  --ood_csv outputs/ood_cifar10/ood_results.csv `
  --mvtec_csv outputs/mvtec_ad/mvtec_image_level_results.csv `
  --out_tex paper/experiment_tables_auto.tex

