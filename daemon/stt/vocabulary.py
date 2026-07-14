"""Technical vocabulary hotwords and post-processing."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import yaml
from rapidfuzz import fuzz, process

logger = logging.getLogger(__name__)


class VocabularyProcessor:
    def __init__(self, vocabulary_file: str, root: Path, categories_file: str | None = None) -> None:
        self._vocab_path = self._resolve(vocabulary_file, root)
        self._categories_path = self._resolve(categories_file, root) if categories_file else None
        self._terms: list[str] = []
        self._aliases: dict[str, str] = {}
        self._load()

    @staticmethod
    def _resolve(relative: str, root: Path) -> Path:
        path = Path(relative)
        return path if path.is_absolute() else root / path

    def _load(self) -> None:
        if self._vocab_path.is_file():
            self._terms = [
                line.strip()
                for line in self._vocab_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")
            ]
        if self._categories_path and self._categories_path.is_file():
            data = yaml.safe_load(self._categories_path.read_text(encoding="utf-8")) or {}
            aliases = data.get("aliases", {}) or {}
            self._aliases = {str(k).lower(): str(v) for k, v in aliases.items()}

    def hotwords_prompt(self) -> str:
        if not self._terms:
            return ""
        return ", ".join(self._terms[:40])

    def initial_prompt(self) -> str:
        if not self._terms:
            return "فارسی، DevOps، Kubernetes، Helios، staging، production."
        sample = ", ".join(self._terms[:25])
        return f"فارسی با اصطلاحات فنی: {sample}"

    def post_process(self, text: str) -> str:
        if not text:
            return text
        result = text

        # Apply explicit aliases from categories.yaml
        for alias, canonical in sorted(self._aliases.items(), key=lambda x: -len(x[0])):
            pattern = re.compile(re.escape(alias), re.IGNORECASE)
            result = pattern.sub(canonical, result)

        # Fuzzy-match English technical terms
        words = re.findall(r"[A-Za-z][A-Za-z0-9/_-]*", result)
        english_terms = [t for t in self._terms if re.search(r"[A-Za-z]", t)]
        for word in set(words):
            match = process.extractOne(word, english_terms, scorer=fuzz.ratio)
            if match and match[1] >= 85 and match[0] != word:
                result = re.sub(rf"\b{re.escape(word)}\b", match[0], result, flags=re.IGNORECASE)
                logger.debug("Corrected %s -> %s", word, match[0])

        return result
