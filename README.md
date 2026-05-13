# ProC‑Falcon: Prompt‑Calibrated Falcon for Open‑Vocabulary Remote Sensing Semantic Segmentation

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/pytorch-%3E%3D2.2-orange.svg)](https://pytorch.org/)

## Overview

![Method overview](Falcon-Perception/assets/main.png)

ProC‑Falcon is an extension of our previous ProC-SAM3 work, adapting the successful prompt-calibration approach to the Falcon-Perception framework for open-vocabulary semantic segmentation in remote sensing images. While ProC-SAM3 leveraged SAM 3 and Qwen-VL for multimodal understanding, ProC‑Falcon adapts the same core principles to the Falcon-Perception model architecture. Our approach addresses key challenges in remote sensing OVSS: (1) insufficient semantic coverage of single class-name prompts; (2) redundant online text encoding when using multiple prompts; and (3) propagation of noisy activations from multiple prompt responses. To address these issues, we propose ProC‑Falcon with: (1) an offline prompt pool constructed via a two-level convergence pipeline; (2) cached text embeddings to eliminate repeated encoding; and (3) Presence-Guided Residual Fusion (PGRF) to gate unreliable responses. Experiments demonstrate strong performance across multiple remote sensing datasets.

## Key Features

- **Multimodal prompting** – text + optional visual prompts  
- **Robust fusion** of multiple prompt expansions  
- **Training‑free** – works off‑the‑shelf with Falcon-Perception  
- **High accuracy** – achieves competitive performance across multiple datasets  

## Datasets

We evaluate ProC‑Falcon on diverse remote sensing benchmarks.  
All data preprocessing follows the instructions from [SegEarth‑OV](https://github.com/likyoo/SegEarth-OV/blob/main/dataset_prepare.md).

- LoveDA, Potsdam, Vaihingen, iSAID  
- OEM, UDD5, VDD, UAVid  

## Experimental Results

### Vaihingen Dataset Performance

We evaluated ProC‑Falcon on the Vaihingen dataset with the following results:

| Class              |   IoU |  Acc |
|--------------------|------:|-----:|
| impervious_surface | 52.53 | 55.62|
| building           | 71.76 | 75.10|
| low_vegetation     | 21.38 | 24.25|
| tree               | 31.29 | 32.50|
| car                | 17.54 | 20.66|
| clutter            |  1.53 | 77.37|
| **Mean**           | **32.67** | **47.58** |

Overall metrics:
- Overall Accuracy: 48.61%
- Mean IoU: 32.67%
- Mean Accuracy: 47.58%

![Visualization](falcon_output.png)

## Installation

1. **Clone the repository**  
   ```bash
   git clone https://github.com/YanghuiSong/ProC-Falcon.git
   cd ProC-Falcon
   ```

2. **Set up the environment**  
   Follow the official [Falcon-Perception installation guide](https://github.com/facebookresearch/Falcon-Perception) to prepare the environment.

3. **Download required models**  
   - [Qwen3‑VL‑8B‑Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)  
   - [Falcon-Perception checkpoint](https://huggingface.co/path/to/falcon-perception-model) (replace with actual path)

4. **Configure paths**  
   Update the model paths in [config.py](config.py) to point to your local checkpoints.

## Run Evaluation on Datasets

To run evaluation on Vaihingen dataset:

```bash
python eval_falcon.py ./configs/cfg_falcon_vaihingen.py --percent 100 --cfg-options test_dataloader.num_workers=0 model.max_image_size=512 model.flex_attn_safe=True
```

For other datasets, use similar commands:

```bash
python eval_falcon.py ./configs/cfg_falcon_[dataset_name].py --percent 100 --cfg-options test_dataloader.num_workers=0 model.max_image_size=512 model.flex_attn_safe=True
```

Replace `[dataset_name]` with the desired dataset name (e.g., `loveda`, `potsdam`, `uavid`, etc.).

## Configuration Files

Configuration files for different datasets are located in the [configs](configs/) directory:
- [cfg_falcon_iSAID.py](configs/cfg_falcon_iSAID.py)
- [cfg_falcon_loveda.py](configs/cfg_falcon_loveda.py)
- [cfg_falcon_openearthmap.py](configs/cfg_falcon_openearthmap.py)
- [cfg_falcon_potsdam.py](configs/cfg_falcon_potsdam.py)
- [cfg_falcon_uavid.py](configs/cfg_falcon_uavid.py)
- [cfg_falcon_udd5.py](configs/cfg_falcon_udd5.py)
- [cfg_falcon_vaihingen.py](configs/cfg_falcon_vaihingen.py)
- [cfg_falcon_vdd.py](configs/cfg_falcon_vdd.py)

## Visualization

To visualize segmentation results:

```bash
python visualize_segmentation.py --input-path images/ --output-dir results/
```

## Project Structure

```
ProC-Falcon/
├── Falcon-Perception/          # Core Falcon perception framework
├── configs/                    # Configuration files for different datasets
├── core/                       # Core modules for grounding, prompting, etc.
├── mmengine/                   # MMEngine framework components
├── mmseg/                      # Modified MMSegmentation components
├── sam3/                       # SAM3 components (legacy from ProC-SAM3)
├── results_falcon_vaihingen/   # Sample experimental results
├── results_falcon_vdd/         # Sample experimental results
├── config.py                   # Main configuration file
├── eval_falcon.py              # Main evaluation script for Falcon
├── falcon_perception_segmentor.py  # Falcon perception segmentor
├── README.md                   # This file
└── ...
```

## Citation

If you use ProC‑Falcon in your research, please cite the original ProC-SAM3 paper:

```
@article{song2024proc,
  title={ProC-SAM3: Prompt-Calibrated SAM 3 for Open-Vocabulary Remote Sensing Semantic Segmentation},
  author={Song, Yanghui et al.},
  journal={arXiv preprint arXiv:...},
  year={2024}
}
```

## Acknowledgments

This work builds upon our previous ProC-SAM3 approach and adapts its prompt-calibration methodology to the Falcon-Perception framework. We thank the authors of Falcon-Perception for their excellent open-source contributions.

## License

This project is released under the [MIT license](LICENSE).