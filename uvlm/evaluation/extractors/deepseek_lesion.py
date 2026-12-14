"""DeepSeek-based lesion-label extraction for AbdomenAtlas report evaluation.

The extractor asks the model for three binary labels (liver, kidney, pancreas)
using the same yes/no/uncertain template as the paper evaluation. It reads the
API key and base URL from the environment; no credentials are stored in code.

Example:
    export DEEPSEEK_API_KEY=...
    extractor = DeepSeekLesionExtractor(model="deepseek-chat")
    labels = extractor.extract("Liver: hypodense lesion in segment VI...")
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterable, List, Optional

SYSTEM_PROMPT = (
    "You are a knowledgeable, efficient, and direct AI assistant, "
    "and an expert in radiology and radiology reports."
)

LESION_DETECTION_PROMPT_SIMPLE = """Instructions: Analyze a radiology report and determine if any lesions are present in the liver, pancreas, or kidneys.

For each organ, output a binary label:
- 1 = lesion present (including tumor, mass, cyst, nodule, or any abnormality)
- 0 = no lesion
- U = uncertain

Your answer should follow this exact template:
liver lesion=_; kidney lesion=_; pancreas lesion=_.

Consider that:
(a) 'unremarkable' or 'normal' means the organ has no lesion
(b) organs not mentioned in the report have no lesion
(c) lesions may be described as: tumor, mass, cyst, nodule, lesion, neoplasm, growth, hypodensity, hyperdensity, hypoattenuating, hyperattenuating
(d) consider any mass, hyperdensity, or hypodensity a lesion
(e) answer 'U' if abnormalities are mentioned but could not be characterized

Report to analyze:
{report}

Answer with only the template filled in:"""

LESION_DETECTION_PROMPT_COMPREHENSIVE = """Instructions: Analyze a radiology report and answer the following questions. I want you to provide answers by filling a template, and not answering anything beyond this template.

### Liver Questions:
1- Is any liver lesion present?
Template--substitute _ by yes, no or uncertain: liver lesion presence=_;
Consider that: (a) 'unremarkable' or 'normal' means that an organ has no lesion; (b) organs not mentioned in the report have no lesion; (c) lesions may be described with many words, such as tumor, mass, cyst, nodule, lesion, neoplasm, growth, hypodensity, hyperdensity, hypoattenuating mass, hyperattenuating mass; (d) consider any mass, hyperdensity or hypodensity a lesion; (e) answer uncertain if the report mentions abnormalities but says they could not be characterized.

### Pancreas Questions:
2- Is any pancreatic lesion present?
Template--substitute _ by yes, no or uncertain: pancreatic lesion presence=_;
Apply the same rules for identifying lesions in the pancreas.

### Kidney Questions:
3- Is any kidney lesion present?
Template--substitute _ by yes, no or uncertain: kidney lesion presence=_;
Apply the same rules for identifying lesions in the kidneys.

Report to analyze:
{report}

Answer with only the template filled in for each organ:"""

LABELS = ("liver_lesion", "kidney_lesion", "pancreas_lesion")


class DeepSeekLesionExtractor:
    """Extract liver/kidney/pancreas lesion labels from radiology reports."""

    def __init__(
        self,
        model: str = "deepseek-chat",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
        comprehensive: bool = False,
        max_workers: int = 8,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        self.base_url = base_url or os.environ.get(
            "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
        )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_workers = max_workers
        self.prompt_template = (
            LESION_DETECTION_PROMPT_COMPREHENSIVE
            if comprehensive
            else LESION_DETECTION_PROMPT_SIMPLE
        )
        self._client = None

    def _get_client(self):
        if self._client is None:
            if not self.api_key:
                raise RuntimeError(
                    "DEEPSEEK_API_KEY is not set. Export it before running "
                    "the DeepSeek evaluator."
                )
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError(
                    "The DeepSeek evaluator requires the 'openai' package."
                ) from exc
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def _parse_response(self, response: str) -> Dict[str, int]:
        result = {key: -1 for key in LABELS}
        if not response:
            return result
        text = response.lower()
        patterns = {
            "liver_lesion": r"liver\s*(?:tumor|lesion)?\s*(?:presence)?\s*[=:]\s*([01u]|yes|no|uncertain)",
            "kidney_lesion": r"kidney\s*(?:tumor|lesion)?\s*(?:presence)?\s*[=:]\s*([01u]|yes|no|uncertain)",
            "pancreas_lesion": r"pancrea(?:s|tic)\s*(?:tumor|lesion)?\s*(?:presence)?\s*[=:]\s*([01u]|yes|no|uncertain)",
        }
        for key, pattern in patterns.items():
            match = re.search(pattern, text)
            if not match:
                continue
            value = match.group(1).lower()
            if value in ("1", "yes"):
                result[key] = 1
            elif value in ("0", "no"):
                result[key] = 0
            else:
                result[key] = -1
        return result

    def extract(self, report: str) -> Dict[str, int]:
        """Return 1 (present), 0 (absent), or -1 (uncertain) per organ."""
        if report is None or str(report).strip() == "":
            return {key: -1 for key in LABELS}
        prompt = self.prompt_template.format(report=str(report))
        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return self._parse_response(response.choices[0].message.content or "")

    def extract_batch(self, reports: Iterable[str]) -> List[Dict[str, int]]:
        reports = list(reports)
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(self.extract, reports))
