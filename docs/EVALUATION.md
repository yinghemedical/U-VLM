# Evaluation

This page describes the public evaluation entry points. It covers report-level
F1, BLEU, classification, and segmentation.

Install the evaluation extras once:

```bash
pip install -e ".[evaluation]"
```

This adds the OpenAI client for the DeepSeek extractor and `pycocoevalcap` for
BLEU.

## Weights and prediction files

Report-generation weights:

- CT-RATE: [yinghemedical/U-VLM](https://huggingface.co/yinghemedical/U-VLM) —
  `Dataset1131_CT-RATE/nnUNetTrainer_UVLM__CTRATE_report_192x256x256_clsseg_bal_aug_ds_fr_narr__3d_fullres/fold_0/checkpoint_final.pth`
- AbdomenAtlas 3.0: [yinghemedical/U-VLM](https://huggingface.co/yinghemedical/U-VLM) —
  `Dataset1141_AbdomenAtlas3.0Mini/nnUNetTrainer_UVLM__ABDOMEN_report_192x256x256_clsseg_seg_coarse_lesion_bal_aug_ds_fr_struct__3d_fullres/fold_0/checkpoint_final.pth`

Stage weights:

- [yinghemedical/U-VLM](https://huggingface.co/yinghemedical/U-VLM)
  — `stages/ct_rate_segmentation_48class`, `stages/ct_rate_classification_18class`, `stages/abdomen_atlas_segmentation_15class`, `stages/abdomen_atlas_classification_3class`

Prediction files used by the examples below:

- [ct_rate_validation.csv](https://huggingface.co/yinghemedical/U-VLM/blob/main/inference_results/ct_rate_validation.csv)
- [abdomenatlas3_test.csv](https://huggingface.co/yinghemedical/U-VLM/blob/main/inference_results/abdomenatlas3_test.csv)

## Report generation

`uvlm_evaluate report` computes BLEU by default. Add `--f1-extractor` to also
compute report-level F1.

### CT-RATE (RadBERT, 18 classes)

```bash
uvlm_evaluate report \
    --gt-csv inference_results/ct_rate_validation.csv \
    --pred-csv inference_results/ct_rate_validation.csv \
    --id-col case \
    --gt-report-col ground_truth_report \
    --pred-report-col predicted_report \
    --f1-extractor radbert \
    --radbert-checkpoint /path/to/RadBertClassifier.pth \
    --radbert-base /path/to/roberta-base \
    --output-dir results/ct_rate
```

RadBERT extracts 18 abnormality labels from both GT and predicted reports at
threshold 0.5.

The classifier is the official CT-CLIP text-classifier checkpoint:

- Checkpoint: [ibrahimhamamci/CT-RATE/models/RadBertClassifier.pth](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE/blob/main/models/RadBertClassifier.pth) — SHA256 `3ce74736ea6900313c8ecb2e3d287c13186420ccc9c0b14e6978ffa2b38bc249`
- Base model: [zzxslp/RadBERT-RoBERTa-4m](https://huggingface.co/zzxslp/RadBERT-RoBERTa-4m) — SHA256 `ba5ff242a5cb6eb7459ca6dfc3c017e0619893ff9839f294e647007855649a5c`

Pass these as `--radbert-checkpoint` and `--radbert-base`.

### AbdomenAtlas 3.0 (DeepSeek, 3 classes)

```bash
export DEEPSEEK_API_KEY=...

uvlm_evaluate report \
    --gt-csv inference_results/abdomenatlas3_test.csv \
    --pred-csv inference_results/abdomenatlas3_test.csv \
    --id-col case \
    --gt-report-col ground_truth_report \
    --pred-report-col predicted_report \
    --f1-extractor deepseek \
    --llm-model deepseek-chat \
    --output-dir results/abdomen
```

The extractor asks for liver, kidney, and pancreas lesion labels using a fixed
yes/no/uncertain template at temperature 0. Labels marked `U` are treated as
negative when computing F1. The code does not store API credentials; set
`DEEPSEEK_API_KEY` and optionally `DEEPSEEK_BASE_URL`.

The paper used the official `deepseek-chat` endpoint. The API alias is a moving
target; pass `--llm-model` explicitly and record the evaluation date if exact
reproduction matters.

Tested on 2026-12-14: `deepseek-chat` is still accepted, but the API response
reports `deepseek-flash`; it no longer resolves to the paper-time V3.2
snapshot. `deepseek-flash` and `deepseek-v4-pro` also work for label
extraction. The current endpoints may emit reasoning tokens; the extractor
parses the final message content.

### Output

`metrics_report_f1.json` contains:

- macro F1, precision, recall
- per-class F1, precision, recall
- BLEU-1 through BLEU-4 and BLEU-mean
- extractor name, model name, threshold, and case count

## Classification

```bash
uvlm_evaluate cls \
    --gt-csv gt.csv \
    --pred-csv predictions.csv \
    --cls-columns "Medical material" "Arterial wall calcification" ... \
    --output-dir results/cls
```

Output: macro and per-class F1, precision, recall, specificity, and confusion
counts in `metrics_cls.json`.

## Segmentation

```bash
uvlm_evaluate seg \
    --gt-csv gt.csv \
    --predictions predictions.json \
    --num-classes 49 \
    --output-dir results/seg
```

`--num-classes` includes background: 49 for CT-RATE, 16 for AbdomenAtlas 3.0.
When omitted, the evaluator infers it from the maximum label present in each
case.

Output: `metrics_seg.json` with mean Dice and per-class Dice.
