# ReAM: Reliability-Aware Geospatial Entity Matching

Reference implementation of **ReAM**, a reliability-aware fusion model for cross-source geospatial entity matching. ReAM separates evidence **availability** from candidate-pair-specific **reliability** and fuses independent text, spatial, and neighborhood decisions according to the estimated probability that each branch decision is correct.

## Method implemented here

The implementation uses the following configuration:

- three evidence branches: text, spatial, and neighborhood;
- `bert-base-uncased`, maximum sequence length 128, 128-dimensional branch representations;
- spatial features based on great-circle distance, local density, nearest-alternative margin, and category-specific spatial scale;
- neighborhood radius 500 m, at most 15 neighbors per side;
- character CNN for neighbor names with kernel widths 2/3/4/5, 32 channels each, 32-dimensional character embeddings;
- 16 radial basis functions for relative distance;
- bidirectional soft neighborhood correspondence with default `beta=0.2` and `T=1.0`;
- two-layer reliability heads with hidden size 64, GELU, dropout 0.1, and sigmoid output;
- availability-aware reliability normalization over available branches;
- five branch-only warm-up epochs followed by joint training;
- branch correctness threshold 0.5 and epoch-wise correctness-target refresh;
- final objective `L_match + 0.3 L_branch + 0.2 L_rel`;
- AdamW, text-encoder learning rate `2e-5`, other-module learning rate `1e-4`, weight decay 0.01;
- batch size 64, at most 25 epochs, patience 5, BF16 on supported CUDA hardware;
- controlled text masking, coordinate shift, neighborhood deletion, and attribute conflict;
- ECE (15 bins), Brier score, risk-coverage curve, AURC, and branch reliability calibration;
- reliability, attention, confidence, static-fusion, no-quality, no-reliability-supervision, and no-degradation variants.

## Reference experiment environment

The code runs in the following reference environment:

| Component | Reference configuration |
|---|---|
| Operating system | Ubuntu 22.04 LTS (64-bit) |
| Python | 3.10.14 |
| PyTorch | 2.3.1 |
| CUDA toolkit/runtime | 12.1 |
| Transformers | 4.41.2 |
| NumPy | 1.26.4 |
| scikit-learn | 1.5.0 |
| PyYAML | 6.0.1 |
| tqdm | 4.66.4 |
| GPU | 1 x NVIDIA RTX A6000, 48 GB |
| Mixed precision | BF16 |

For an exact Python dependency set, use `requirements-lock.txt`. A Conda-compatible environment specification is provided in `environment.yml`. A recent NVIDIA driver supporting CUDA 12.1 is required for GPU execution. CPU execution is supported for preprocessing, but full model training is designed for CUDA.

```bash
conda env create -f environment.yml
conda activate ream
```

Alternatively:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-lock.txt
pip install -e . --no-deps
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

A CUDA-enabled PyTorch installation is recommended for training.

## Data

The experiments use the public **Geo-ER** benchmark introduced by Balsebre et al. (WWW 2022). The official repository provides the eight OSM-Foursquare / OSM-Yelp tasks for Singapore, Edinburgh, Toronto, and Pittsburgh with fixed train/validation/test splits:

https://github.com/PasqualeTurin/Geo-ER

The benchmark is not redistributed in this repository; keep the original files outside it (for example under `data/`). The model code uses a canonical JSONL representation so that all three branches and their quality descriptors are explicit.

### Canonical JSONL schema

Each line is one candidate pair. The fields below are produced by the conversion step and are not written by hand:

```json
{
  "id": "singapore-osm_fsq-000001",
  "city": "singapore",
  "source_pair": "osm_fsq",
  "label": 1,
  "category_key": "cafe",
  "nearest_candidate_margin_m": 41.7,
  "left": {
    "entity_id": "osm-000123",
    "name": "Example Place",
    "address": "12 Main Street",
    "postal_code": "12345",
    "category": "cafe",
    "lat": 1.3000,
    "lon": 103.8000,
    "spatial_category": "cafe",
    "spatial_neighbor_count": 42,
    "neighbors": [
      {"entity_id": "osm-000124", "name": "Neighbor A", "category": "restaurant", "distance_m": 83.2}
    ]
  },
  "right": {"...": "same fields as left"}
}
```

- `neighbors`: same-source entities within 500 m of the record, excluding the record itself, sorted by distance and capped at 15. They are the input of the neighborhood branch.
- `spatial_neighbor_count`: number of same-source entities within 500 m. Divided by the area of the 500 m disk it gives the source-internal density of the spatial branch. It is stored separately from `neighbors`, so neighborhood deletion changes the neighborhood branch only.
- `spatial_category` and `category_key`: the category that selects the category-specific typical spatial scale. It is fixed before any text masking, so masking the `category` field leaves the spatial branch unchanged.
- `nearest_candidate_margin_m`: the smaller of the two sides' (nearest alternative candidate distance minus current candidate distance), computed inside the official split being converted. It is `null` when a coordinate is missing or no alternative candidate exists, and it is recomputed after a coordinate shift.
- A descriptor that cannot be observed is marked as missing through observation indicators given to the model.

`fit_statistics` derives typical spatial scales and normalization statistics from the rows it is given, so running it on training rows keeps validation and test data out of those statistics. In leave-one-city-out experiments it is run on the three training cities.

### Converting Geo-ER pair files

Geo-ER serializes a pair as `<entity1>\t<entity2>\t<label>`. Densities, neighbor lists and neighbor categories need the complete entity set of each source. Provide one inventory per side as JSONL rows with `entity_id`, `name`, `lat`, `lon` and an optional `category` for the whole city/source:

```bash
python scripts/prepare_geoer.py pairs \
  --input data/raw/train.txt \
  --output data/prepared/osm_fsq/singapore/train.jsonl \
  --city singapore \
  --source-pair osm_fsq \
  --left-inventory data/inventory/singapore_osm.jsonl \
  --right-inventory data/inventory/singapore_foursquare.jsonl
```

A pair record is joined to its inventory by `entity_id`, or by a unique name-and-coordinates match when the official files carry no identifier. Convert each official split separately, because alternative-candidate margins are computed within the split.

If no inventory is available, run the same command without the two `--*-inventory` options and then attach Geo-ER's neighbor JSON:

```bash
python scripts/prepare_geoer.py neighbors \
  --pairs data/prepared/train.jsonl \
  --neighbors data/raw/train_neighbors.json \
  --output data/prepared/train_with_neighbors.jsonl
```

The neighbor lists are filtered to 500 m and sorted by distance. In this case densities and neighbor categories are marked as unobserved unless the neighbor JSON provides `category1` and `category2` arrays.

## Training

```bash
python scripts/train.py \
  --train data/prepared/osm_fsq/singapore/train.jsonl \
  --valid data/prepared/osm_fsq/singapore/valid.jsonl \
  --output outputs/sin_osm_fsq/seed_13 \
  --seed 13
```

The eight standard tasks use the preset `beta = 0.2` and `T = 1.0`; `--beta` and `--temperature` override them for the grid search in leave-one-city-out experiments.

The best checkpoint is written to `outputs/.../best.pt`. It is selected by validation F1 over the joint-training epochs only; the branch warm-up epochs are never selected. The final decision threshold is selected on the validation set. The checkpoint stores the model weights, configuration, fusion variant, training statistics and threshold.

## Evaluation

```bash
python scripts/evaluate.py \
  --data data/prepared/osm_fsq/singapore/test.jsonl \
  --checkpoint outputs/sin_osm_fsq/seed_13/best.pt \
  --output outputs/sin_osm_fsq/seed_13/test_metrics.json
```

The evaluation script restores the model configuration, fusion variant and training statistics from the checkpoint, so an ablation model is always evaluated as it was trained. The output contains final F1, ECE, Brier score, AURC, final probabilities, branch probabilities, fusion weights and, for reliability fusion, estimated reliabilities and branch calibration bins.

## Controlled degradation

Generate the single-evidence test conditions used for robustness curves:

```bash
python scripts/degradation_eval.py --data data/prepared/test.jsonl --kind text_mask --output-dir data/degraded/text
python scripts/degradation_eval.py --data data/prepared/test.jsonl --kind coordinate_shift --output-dir data/degraded/spatial
python scripts/degradation_eval.py --data data/prepared/test.jsonl --kind neighborhood_delete --output-dir data/degraded/neighborhood
python scripts/degradation_eval.py --data data/prepared/test.jsonl --kind attribute_conflict --output-dir data/degraded/conflict
```

The compound condition uses 30% text masking and a 100 m coordinate shift:

```bash
python scripts/compound_eval.py \
  --data data/prepared/test.jsonl \
  --text-mask 0.30 \
  --coordinate-shift-m 100 \
  --output data/degraded/compound.jsonl
```

Controlled test degradation changes only the target evidence state. Candidate pairs and labels remain fixed.

## Ablations

```bash
bash scripts/run_ablation.sh data/prepared/train.jsonl data/prepared/valid.jsonl outputs/ablation
```

The script trains:

- full ReAM;
- static averaging without the reliability module;
- Attention+CD;
- Confidence+CD;
- ReAM without reliability supervision;
- ReAM without quality features;
- ReAM without controlled-degradation training.

## Leave-one-city-out evaluation

Arrange prepared data as:

```text
data/prepared/
  osm_fsq/{singapore,edinburgh,toronto,pittsburgh}/{train,valid,test}.jsonl
  osm_yelp/{singapore,edinburgh,toronto,pittsburgh}/{train,valid,test}.jsonl
```

Then run:

```bash
bash scripts/run_cross_city.sh data/prepared outputs/cross_city
bash scripts/run_cross_city.sh data/prepared outputs/cross_city_attention --fusion attention
```

The protocol has eight folds, one per source pair and held-out city. Each fold pools the training and validation partitions of the other three cities of the same source pair, grid-searches `beta` in {0.1, 0.2, 0.5, 1.0} and `T` in {0.5, 1.0, 2.0} on the pooled validation data, and evaluates the held-out city's test partition once with the selected setting. `summary.json` reports task F1, the equal-weight mean of the two tasks per city, and the four-city mean with sample standard deviation over seeds.

## Experimental protocol

### Eight benchmark tasks

The main evaluation uses the fixed Geo-ER splits for the following eight tasks:

- Singapore: OSM-Foursquare and OSM-Yelp;
- Edinburgh: OSM-Foursquare and OSM-Yelp;
- Toronto: OSM-Foursquare and OSM-Yelp;
- Pittsburgh: OSM-Foursquare and OSM-Yelp.

Each main-task result is reported from five runs. The data split is fixed; only model initialization, mini-batch order, and degradation random state change between runs. Seeds are `13, 29, 47, 71, 101`.

### Training schedule

- Maximum epochs: 25.
- Branch-only warm-up: first 5 epochs.
- Early stopping: validation F1, patience 5. Best-model selection and early stopping start after the warm-up.
- Batch size: 64.
- Text encoder learning rate: `2e-5`.
- Remaining modules learning rate: `1e-4`.
- AdamW weight decay: `0.01`.
- Dropout: `0.1`.
- Objective: `L_match + 0.3 L_branch + 0.2 L_rel`.
- Branch correctness threshold: `0.5`.
- Final matching threshold: selected on validation F1 only.
- Mixed precision: BF16 on supported CUDA hardware.

### Controlled-degradation mixture during training

Each batch holds 50% original-evidence samples and 50% degraded samples. Within the degraded half, 70% receive one degradation and 30% receive a two-evidence compound degradation, yielding the overall 50% / 35% / 15% original / single / compound proportions. A training view is a deterministic function of seed, epoch and row index, so the correctness-target refresh of a row uses the same degraded view as its next training epoch.

Single-evidence degradation ranges are:

- text masking probability: 0.10-0.40;
- coordinate shift: 20-200 m;
- neighborhood deletion ratio: 0.20-0.60;
- attribute conflict: donor-based replacement from the same city, source pair, and split while excluding the true match.

The compound condition is 30% text masking plus a 100 m coordinate shift.

### Metrics

F1 is the primary matching metric. Probability quality and selective prediction are evaluated with 15-bin ECE, Brier score, risk-coverage curves, and AURC. Branch reliability calibration uses 15 equal-width reliability bins.

## Evaluation constraints

- The official Geo-ER candidate sets and fixed splits are used unchanged.
- Five repeated runs differ only in model initialization, mini-batch order, and degradation RNG seed.
- No positive/negative resampling or class weighting is applied by ReAM.
- Branch correctness uses a fixed 0.5 threshold; the final matching threshold is selected independently on validation F1.
- Outside controlled robustness evaluation, inference does not inject degradation.
- Attribute-conflict donors are drawn from the current data partition and never from the true matching entity. `ControlledDegrader` accepts a `donor_lookup` hook; `PartitionDonorIndex` implements the partition-local donor index.
- Spatial scale and feature-standardization statistics are learned from the training partition only.
- Text masking, coordinate shifts, neighborhood deletion and attribute conflicts act on the target branch only. Candidate sets and ground-truth labels are never changed by degradation.

## Citation

If you use the Geo-ER benchmark, cite the original Geo-ER paper and repository.

## Repository layout

```text
configs/                 model/training configuration
scripts/                 data preparation, training, evaluation, robustness, ablation, cross-city entry points
src/ream/                ReAM model and core library
requirements.txt         minimum dependency ranges
requirements-lock.txt    pinned release environment
environment.yml          Conda-compatible reference environment
README.md                 English documentation
README_CN.md              Chinese documentation
```

## Expected outputs

Training writes a best checkpoint selected by validation F1 over the joint-training epochs. Evaluation JSON files contain the final threshold, F1, ECE, Brier score, AURC, final probabilities, branch probabilities and normalized fusion weights; reliability fusion additionally reports estimated reliabilities and branch-calibration bins. Robustness scripts emit one result file per degradation intensity, so robustness curves are reconstructed from model outputs without changing candidate sets or labels.
