"""Phase 3 — headline sentiment.

Primary: FinBERT (ProsusAI/finbert) via transformers, inference-only, batched on
CPU. The spec's ONNX-INT8 export is the production speed path; onnxruntime is not
installed here, so torch CPU is used and the ONNX step is documented as a
deferred optimisation. If the model can't be loaded (offline / not downloaded),
a finance lexicon fallback keeps the pipeline running — recorded in the report so
sentiment quality is never silently overstated.

Returns a signed score in [-1, 1] per headline (positive − negative probability).
"""

from __future__ import annotations

import numpy as np

_POS = {"surge", "jump", "rise", "gain", "profit", "growth", "beat", "record", "wins",
        "bags", "upgrade", "strong", "expansion", "high", "rally", "boost", "outperform",
        "dividend", "bonus", "approval", "order", "positive"}
_NEG = {"fall", "drop", "decline", "loss", "fraud", "probe", "downgrade", "weak", "cut",
        "default", "penalty", "slump", "plunge", "miss", "resign", "lawsuit", "raid",
        "insolvency", "crash", "warning", "negative", "concern", "scam"}


class Sentiment:
    def __init__(self):
        self.backend = "lexicon"
        self._pipe = None

    def try_load_finbert(self) -> bool:
        try:
            from transformers import (AutoModelForSequenceClassification,
                                      AutoTokenizer, pipeline)
            tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
            mdl = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
            self._pipe = pipeline("sentiment-analysis", model=mdl, tokenizer=tok,
                                  truncation=True, top_k=None)
            self.backend = "finbert"
            return True
        except Exception:  # noqa: BLE001 — any load failure -> lexicon fallback
            self.backend = "lexicon"
            return False

    def score(self, titles: list[str]) -> np.ndarray:
        if self.backend == "finbert" and self._pipe is not None:
            return self._finbert(titles)
        return np.array([self._lexicon(t) for t in titles], dtype=float)

    def _finbert(self, titles: list[str], batch: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(titles), batch):
            for row in self._pipe(titles[i:i + batch]):
                d = {r["label"].lower(): r["score"] for r in row}
                out.append(d.get("positive", 0) - d.get("negative", 0))
        return np.array(out, dtype=float)

    @staticmethod
    def _lexicon(title: str) -> float:
        w = title.lower().split()
        p = sum(t in _POS for t in w)
        n = sum(t in _NEG for t in w)
        return (p - n) / (p + n) if (p + n) else 0.0
