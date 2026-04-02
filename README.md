# Lensed Supernova Multimodal Hackathon Repo

Repo for generating(hopefully, not exactly sure if its working, please help!!), training, and comparing multimodal models for lensed supernova detection.

This repo is designed to replace Andres original notebook to easily adapt to the complications of real alert data when it comes, so later we can replace the synthetic generator with better cutout simulations, real metadata, measured forced photometry, etc. The new packed schema is intentionally simple:
- images: `[N, T, C, H, W]`
- lightcurve: `[N, T, F]`
- metadata: `[N, M]`
- masks and feature names stored in the companion JSON

The architecture is also meant to be easy to extend with new models/modalities: add a new encoder, register it in `factory.py`, and pass its token stream to a fusion head without changing the model-training code.

For that, we need a clean split between:

1. data generation  
2. dataset packaging for ML  
3. model definition  
4. training / evaluation  

## 1. Data generation

`lensedsn/data/generator.py`

- build a DeepLenstronomy config
- run the simulator
- consolidate all per-configuration outputs into one per-system multimodal dataset
- package outputs into a stable schema

The generator is only one possible source of data. The training stack does not depend on it.

## 2. Dataset packaging for ML 

`lensedsn/data/packaging.py`  
`lensedsn/data/schema.py`  
`lensedsn/data/dataset.py`

- define the saved arrays
- define feature names
- keep dataset metadata in a companion JSON
- provide a dataset object and a collate function

Any future data source only needs to be packaged in the same schema in order to be ingested by the models.

## 3. Model zoo

`lensedsn/models/`

- modality-specific encoders
- fusion mechanisms
- config-driven model construction

Encoders produce:
- token sequence
- pooled representation
- modality mask

Fusion heads consume those outputs and stay independent of the original simulator.

## 4. Training engine

`lensedsn/training/`

- optimizer / scheduler integration
- mixed precision
- EMA
- checkpointing
- early stopping
- threshold tuning
- metrics and plots

## Data flow

```text
DeepLenstronomy or external data source
    -> packed dataset schema
    -> dataset / dataloader
    -> modality encoders
    -> fusion head
    -> binary classifier
    -> metrics / checkpoints / plots
```


## Implementation list:
- support for the NPZ storage structure from Andres' notebook
- packaging them into format expected for AppleCiDEr models 
- modality-specific encoders
  - Images:
    - CNN for single epoch 
    - ConvNeXT for single epoch 
    - Transformer for sequence
  - Light curves:
    - Transformer
    - TCN 
    - GRU
  - Metadata:
    - MLP
    - Mixture-of-Experts of different feature towers: coordinates, context, x-matches, real/bogus, ... (TODO)    
- fusion strategies:
  - concatenation
  - gated fusion
  - late fusion
  - intermediate/token fusion
  - intermediate/cross-attention fusion
  - PERCEIVER IO (TODO, check model and load pretrained weights from somewhere...)
- training:  
  - early stopping
  - mixed precision
  - EMA
  - cosine scheduling with warmup
  - class-imbalance handling
  - checkpointing
- evaluation:  
  - threshold tuning
  - metrics for imbalanced classification and plots

## Layout

```text
lensed_sn_multimodal_hackathon_repo/
├── configs/
│   ├── data/
│   ├── model/
│   └── train/
├── docs/
├── lensedsn/
│   ├── data/
│   ├── models/
│   ├── training/
│   └── utils/
├── notebooks/
└── scripts/
```

### Data side
- `scripts/generate_dataset.py`
  - generates synthetic multimodal data via DeepLenstronomy, written to mimic what Andres notebook was doing
- `scripts/convert_npz.py`
  - converts Andres' notebook output format (`X_img`, `X_lc`, `y`, etc.) into the new packed schema
- `lensedsn/data/generator.py`
  - simulation config builder + packager
- `lensedsn/data/dataset.py`
  - padded multimodal dataset and collate function for variable-length future data
- `lensedsn/data/packaging.py`
  - packed dataset format, for persistance later

### Model side
- `lensedsn/models/encoders.py`
  - image encoder
  - light-curve transformer / GRU / TCN encoders
  - metadata MLP encoder
- `lensedsn/models/fusion.py`
  - concat fusion
  - gated fusion
  - token/intermediate fusion transformer
  - cross-attention fusion
  - late fusion
- `lensedsn/models/perceiver_io.py`
  - Perceiver IO classification fusion (Needs some work)
- `lensedsn/models/factory.py`
  - config-driven model builder

### Training side
- `lensedsn/training/engine.py`
  - train / eval loop
- `lensedsn/training/callbacks.py`
  - early stopping, EMA, checkpointing
- `lensedsn/training/losses.py`
  - BCE and focal loss
- `lensedsn/training/metrics.py`
  - AUROC, AUPRC, F1, threshold tuning, confusion matrix

### Notebooks 
Use them to orchestrate/generate the CLI commands for the runs
- `notebooks/01_data_generation.ipynb`
- `notebooks/02_model_zoo.ipynb`

## Installation

Create and activate an environment, then:

```bash
pip install -r requirements.txt
```

If you want to generate synthetic data from scratch, you also need DeepLenstronomy:

```bash
pip install deeplenstronomy lenstronomy
```

If you only want to train on the data already generated, DeepLenstronomy is not required.

## Example runs

### Option A: convert Andres' notebook NPZ
Place the `multimodal_lensed_sn_dataset.npz` somewhere and run:

```bash
python scripts/convert_npz.py   --input /path/to/multimodal_lensed_sn_dataset.npz   --output-root runs/converted/dataset_from_notebook
```

This yields the new schema:
- `dataset_from_notebook.npz`
- `dataset_from_notebook_meta.json`

### Option B: generate synthetic data from scratch 
Not sure if this is working!
```bash
python scripts/generate_dataset.py   --config configs/data/default_deeplenstronomy.yaml   --outdir runs/data_default
```

This creates:
- a packed dataset NPZ
- a sidecar metadata JSON
- a CSV index
- a copy of the DeepLenstronomy YAML used

## Train a single model

Example: strong default cross-attention model

```bash
python scripts/train.py   --data runs/data_default/lensed_sn_packed.npz   --model-config configs/model/cross_attention.yaml   --train-config configs/train/default.yaml   --outdir runs/cross_attention_exp
```

## Compare model zoo

```bash
python scripts/compare_models.py   --data runs/data_default/lensed_sn_packed.npz   --train-config configs/train/default.yaml   --model-configs       configs/model/baseline_concat.yaml       configs/model/token_fusion.yaml       configs/model/cross_attention.yaml       configs/model/perceiver_io.yaml       configs/model/late_fusion.yaml   --outdir runs/model_sweep
```

This will:
- train each model
- save each run separately
- produce a summary CSV with metrics
- report the best model


