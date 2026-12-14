"""Report-level F1 evaluation for U-VLM.

Two label extractors are supported:

- ``radbert``: official CT-RATE 18-class RadBERT classifier (threshold 0.5).
- ``deepseek``: AbdomenAtlas 3-class lesion extraction with the paper prompt.

The evaluator reports macro F1, precision, and recall. BLEU is computed with
the public NLG module when ``pycocoevalcap`` is available.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from uvlm.evaluation.extractors.radbert import CTRATE_CLS_COLS, RadBertExtractor
from uvlm.evaluation.extractors.deepseek_lesion import DeepSeekLesionExtractor
from uvlm.evaluation.metrics.nlg import calc_nlg_metrics

ABD_LABELS = ["Liver lesion", "Kidney lesion", "Pancreas lesion"]
DEEPSEEK_KEY_MAP = {
    "liver_lesion": "Liver lesion",
    "kidney_lesion": "Kidney lesion",
    "pancreas_lesion": "Pancreas lesion",
}


def _normalize_id(value) -> str:
    text = str(value)
    for suffix in (".nii.gz", ".nii"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    return text


def _align(gt_df: pd.DataFrame, pred_df: pd.DataFrame, id_col: str):
    gt = gt_df.copy()
    pred = pred_df.copy()
    gt[id_col] = gt[id_col].map(_normalize_id)
    pred[id_col] = pred[id_col].map(_normalize_id)
    return gt.set_index(id_col), pred.set_index(id_col)


def _macro_metrics(y_true, y_pred, labels):
    per_class = {}
    for idx, label in enumerate(labels):
        per_class[label] = {
            "f1": float(f1_score(y_true[:, idx], y_pred[:, idx], zero_division=0)),
            "precision": float(precision_score(y_true[:, idx], y_pred[:, idx], zero_division=0)),
            "recall": float(recall_score(y_true[:, idx], y_pred[:, idx], zero_division=0)),
        }
    return {
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class": per_class,
    }


def _deepseek_labels(gt_df: pd.DataFrame, pred_df: pd.DataFrame, id_col: str,
                     gt_col: str, pred_col: str, model: str,
                     base_url: Optional[str], temperature: float,
                     max_workers: int):
    extractor = DeepSeekLesionExtractor(
        model=model,
        base_url=base_url,
        temperature=temperature,
        max_workers=max_workers,
    )
    gt_labels = extractor.extract_batch(gt_df[gt_col].fillna("").tolist())
    pred_labels = extractor.extract_batch(pred_df[pred_col].fillna("").tolist())

    gt = pd.DataFrame(gt_labels, index=gt_df[id_col].map(_normalize_id).values)
    pred = pd.DataFrame(pred_labels, index=pred_df[id_col].map(_normalize_id).values)
    gt.index.name = id_col
    pred.index.name = id_col
    labels = list(DEEPSEEK_KEY_MAP.values())
    for source, target in DEEPSEEK_KEY_MAP.items():
        gt[target] = (gt[source] == 1).astype(int)
        pred[target] = (pred[source] == 1).astype(int)
    return gt, pred, labels


def _radbert_labels(gt_df: pd.DataFrame, pred_df: pd.DataFrame, id_col: str,
                    gt_col: str, pred_col: str, checkpoint: str,
                    base_model_dir: str, device: Optional[str],
                    threshold: float):
    extractor = RadBertExtractor(
        model_path=checkpoint,
        base_model_dir=base_model_dir,
        device=device,
    )
    gt_probs = extractor.extract(gt_df, id_col, gt_col).set_index(id_col)
    pred_probs = extractor.extract(pred_df, id_col, pred_col).set_index(id_col)
    gt = (gt_probs >= threshold).astype(int)
    pred = (pred_probs >= threshold).astype(int)
    return gt, pred, CTRATE_CLS_COLS


def evaluate_report_f1(
    gt_csv: str,
    pred_csv: str,
    output_dir: str,
    id_col: str = "case",
    gt_report_col: str = "ground_truth_report",
    pred_report_col: str = "predicted_report",
    extractor: str = "deepseek",
    threshold: float = 0.5,
    radbert_checkpoint: Optional[str] = None,
    radbert_base: Optional[str] = None,
    radbert_device: Optional[str] = None,
    llm_model: str = "deepseek-chat",
    llm_base_url: Optional[str] = None,
    llm_temperature: float = 0.0,
    max_workers: int = 8,
    compute_bleu: bool = True,
) -> Dict:
    gt_df = pd.read_csv(gt_csv, engine="python")
    pred_df = pd.read_csv(pred_csv, engine="python")
    gt_df = gt_df.drop_duplicates(id_col)
    pred_df = pred_df.drop_duplicates(id_col)

    if extractor == "deepseek":
        gt_labels, pred_labels, labels = _deepseek_labels(
            gt_df, pred_df, id_col, gt_report_col, pred_report_col,
            llm_model, llm_base_url, llm_temperature, max_workers,
        )
        model_name = llm_model
    elif extractor == "radbert":
        if not radbert_checkpoint or not radbert_base:
            raise ValueError("--radbert-checkpoint and --radbert-base are required")
        gt_labels, pred_labels, labels = _radbert_labels(
            gt_df, pred_df, id_col, gt_report_col, pred_report_col,
            radbert_checkpoint, radbert_base, radbert_device, threshold,
        )
        model_name = "radbert"
    else:
        raise ValueError(f"unknown extractor: {extractor}")

    gt_aligned, pred_aligned = _align(gt_labels.reset_index(), pred_labels.reset_index(), id_col)
    common = gt_aligned.index.intersection(pred_aligned.index)
    if len(common) == 0:
        raise ValueError("No common cases between GT and predictions")
    gt_aligned = gt_aligned.loc[common, labels]
    pred_aligned = pred_aligned.loc[common, labels]

    metrics = _macro_metrics(
        gt_aligned.values.astype(int),
        pred_aligned.values.astype(int),
        labels,
    )
    result = {
        "task": "report_f1",
        "extractor": extractor,
        "model": model_name,
        "threshold": threshold,
        "n": int(len(common)),
        **metrics,
    }

    if compute_bleu:
        try:
            bleu = calc_nlg_metrics(gt_df, pred_df, id_col, gt_report_col, pred_report_col)
            result["bleu"] = bleu
            result["bleu_mean"] = bleu["BLEU_mean"]
        except ImportError as exc:
            result["bleu_error"] = str(exc)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "metrics_report_f1.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved: {out_path}")
    return result
