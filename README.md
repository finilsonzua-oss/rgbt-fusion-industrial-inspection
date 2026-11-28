# RGB-thermal fusion for equipment identification in industrial inspection

This repository holds the code of a study on the fusion of RGB and thermal images to identify
industrial equipment (cooling fan, motor, and reducer) with YOLO11n and to read the temperature
inside the detected box. We compare five models and a late-fusion baseline.

| Model | Input and fusion |
|---|---|
| M1 | RGB image only |
| M2 | thermal image only |
| M3 | RGB and thermal features, fixed weights (1/2 and 1/2) |
| M4 | RGB and thermal features, adaptive gate |
| M5 | early fusion: RGB and thermal images stacked into six channels |
| Late fusion | Weighted Boxes Fusion (WBF) of the M1 and M2 detections |

## Contents

- `fase_*.py`: one script per phase of the pipeline (see the table below).
- `rgbt_fusion.py`: the fusion models M3 and M4 on top of Ultralytics YOLO11.
- `rgbt_degrade.py`: the modality degradations used in training and evaluation.
- `data/`: the split plan, the class map, and the metadata of the generated motor pairs.
- `results/`: summary tables (CSV and TXT) written by phases 10 to 14.

## Data availability

This repository contains no images. The 100 fan pairs come from a public dataset
(https://github.com/lwang1224/industrial-infrared-and-visible-image-fusion-dataset).
The real motor and reducer pairs were acquired by the ANYmal robot in a field inspection and
cannot be shared. The generated motor pairs and the augmented reducer pairs are not distributed
either, and the code that generated them is not part of this repository: phases 4.6b and 4.6c
only import its output.

The folder `data/` lists how we split the pairs (`split_plan.csv`), the class map
(`mapa_classes.csv`), and the metadata of the generated motor pairs
(`metadata_sintetico_MOTOR_2.csv`).

## Requirements

We ran the experiments on Windows with Python 3.12.10, PyTorch 2.14.0 (CUDA 12.6), and
Ultralytics 8.4.216. The training scripts assume an NVIDIA GPU with CUDA. Install PyTorch first,
then the other packages:

    pip install torch==2.14.0 torchvision --index-url https://download.pytorch.org/whl/cu126
    pip install -r requirements.txt

Ultralytics downloads the initial YOLO11n weights (COCO) at first use.

## How to run

Keep all the scripts in one folder (the root of this repository) and run them from there, in
order. The scripts read and write folders next to them (for example, `01_DADOS_ORIGINAIS`,
`08_DATASET`, and `resultados_fase_NN`), and the first phases need the original images, which we
do not distribute. Each script describes its inputs, outputs, and options in its header.
`rgbt_fusion.py` and `rgbt_degrade.py` must stay in the same folder as the scripts that import
them. For example, once the dataset exists (phase 8):

    python fase_09_ambiente.py
    python fase_10_treino.py
    python fase_11_analise.py

## Pipeline

| Script | What it does |
|---|---|
| `fase_01_inventario_v3.py` | inventory of the original images (count, resolution, format, duplicates) |
| `fase_02_emparelhar.py` | pairs the RGB and thermal images by file name |
| `fase_03_amostras.py` | shows a sample of each set before choosing the crops |
| `fase_03_1_limpar.py` | cleans the thermal images (legend, black bars, circle, and markers) |
| `fase_04_1_registo.py` | checks whether the original RGB and thermal images are already registered |
| `fase_04_2_pontos.py` | measures the RGB-thermal registration error from rigid points |
| `fase_04_3_caixas.py` | corrects the RGB image with those points and draws the equipment box (YOLO label) |
| `fase_04_4_alinhar.py` | common RGB-thermal crop; saves the aligned pairs |
| `fase_04_5_ventilador.py` | inspects the fan pairs before alignment and boxes |
| `fase_04_6_inspecionar.py` | inspects a set of pairs (for example, the reducer) before alignment and boxes |
| `fase_04_6b_importar_redu.py` | imports the boxes that come with the reducer pairs |
| `fase_04_6c_importar_sint.py` | imports the boxes of the generated motor pairs |
| `fase_04_7_retirar_pares.py` | removes pairs from the paired set without deleting any file |
| `fase_05_temperatura.py` | per-pixel temperature from the palette color and the scale of the legend |
| `fase_06_redimensionar.py` | same size for all pairs (default 512 x 512) without distortion, with the box rescaled |
| `fase_07_rotulos.py` | YOLO label files and class map |
| `fase_08_dividir.py` | train, validation, and test split by source capture, repetition audit, and YOLO folders |
| `fase_09_ambiente.py` | checks Python, GPU, PyTorch, Ultralytics, and the dataset folder |
| `fase_09_2_teste_curto.py` | short training test of M1 and M2 |
| `fase_09_3_teste_fusao.py` | checks the fusion code and runs a short training of M3 and M4 |
| `fase_10_treino.py` | trains M1 to M4 under equal conditions with modality degradation and evaluates them on the test split |
| `fase_11_analise.py` | analysis of the trained models (cost, real pairs, shortcut tests, gate, and degradation curves) |
| `fase_12_deteccao_termica.py` | detection images and temperature reading inside the detected box |
| `fase_13_fusao_tardia.py` | late fusion of M1 and M2 |
| `fase_14_fusao_inicial.py` | early fusion (M5), compared with M1 to M4 |

## Language

Comments, console messages, and several folder and file names (for example, `resultados_fase_02`)
are in Portuguese.

## License

We release the code under the GNU AGPL-3.0 (see `LICENSE`), the license of Ultralytics YOLO11,
on which it builds.

## Citation

Citation details will be added after the review.
