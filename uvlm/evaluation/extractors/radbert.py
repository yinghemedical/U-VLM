"""RadBERT-based report-label extraction for CT-RATE evaluation.

RadBERT is the official CT-RATE 18-class report classifier. This module wraps
the classifier and exposes report -> probabilities / binary labels. Model
paths are explicit arguments; no local paths or credentials are embedded.

Example:
    extractor = RadBertExtractor(
        model_path="/path/to/RadBertClassifier.pth",
        base_model_dir="/path/to/roberta-base",
        device="cuda:0",
    )
    probs = extractor.extract(df, id_col="case", report_col="predicted_report")
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, SequentialSampler


CTRATE_CLS_COLS = [
    "Medical material",
    "Arterial wall calcification",
    "Cardiomegaly",
    "Pericardial effusion",
    "Coronary artery wall calcification",
    "Hiatal hernia",
    "Lymphadenopathy",
    "Emphysema",
    "Atelectasis",
    "Lung nodule",
    "Lung opacity",
    "Pulmonary fibrotic sequela",
    "Pleural effusion",
    "Mosaic attenuation pattern",
    "Peribronchial thickening",
    "Consolidation",
    "Bronchiectasis",
    "Interlobular septal thickening",
]


class ReportDataset(Dataset):
    def __init__(self, df: pd.DataFrame, id_col: str, report_col: str, tokenizer, max_length: int = 512):
        self.df = df.reset_index(drop=True)
        self.id_col = id_col
        self.report_col = report_col
        self.max_length = max_length
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        report = str(row[self.report_col]) if pd.notna(row[self.report_col]) else " "
        encoding = self.tokenizer(
            report,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "sample_id": str(row[self.id_col]),
        }


class RadBertClassifier(torch.nn.Module):
    def __init__(self, n_classes: int = 18, base_model_dir: str = None):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        model_dir = Path(base_model_dir).resolve()
        if not model_dir.exists():
            raise FileNotFoundError(f"RoBERTa base model not found: {model_dir}")
        self.config = AutoConfig.from_pretrained(model_dir)
        self.model = AutoModel.from_pretrained(model_dir, config=self.config)
        self.classifier = torch.nn.Linear(self.model.config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        output = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(output.pooler_output)


class RadBertExtractor:
    """Extract CT-RATE 18-class probabilities from reports."""

    def __init__(
        self,
        model_path: str,
        base_model_dir: str,
        cls_cols: Optional[List[str]] = None,
        device: Optional[str] = None,
        batch_size: int = 32,
        max_length: int = 512,
    ):
        self.model_path = model_path
        self.base_model_dir = base_model_dir
        self.cls_cols = cls_cols or CTRATE_CLS_COLS
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = torch.device(
            device if device else ("cuda:0" if torch.cuda.is_available() else "cpu")
        )

        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_dir, do_lower_case=True, local_files_only=True
        )
        self.model = self._load_model()

    def _load_model(self) -> RadBertClassifier:
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"RadBERT checkpoint not found: {self.model_path}")
        model = RadBertClassifier(n_classes=len(self.cls_cols), base_model_dir=self.base_model_dir)
        state_dict = torch.load(self.model_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=False)
        return model.to(self.device).eval()

    def extract(self, df: pd.DataFrame, id_col: str, report_col: str) -> pd.DataFrame:
        dataset = ReportDataset(df, id_col, report_col, self.tokenizer, self.max_length)
        loader = DataLoader(
            dataset,
            sampler=SequentialSampler(dataset),
            batch_size=self.batch_size,
            num_workers=0,
        )
        all_probs = []
        all_ids = []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                logits = self.model(input_ids, attention_mask)
                all_probs.append(torch.sigmoid(logits).cpu().numpy())
                all_ids.extend(batch["sample_id"])
        result = pd.DataFrame(np.vstack(all_probs), columns=self.cls_cols)
        result.insert(0, id_col, all_ids)
        return result

    def extract_binary(
        self,
        df: pd.DataFrame,
        id_col: str,
        report_col: str,
        threshold: float = 0.5,
    ) -> pd.DataFrame:
        result = self.extract(df, id_col, report_col)
        for col in self.cls_cols:
            result[col] = (result[col] >= threshold).astype(int)
        return result
