"""Technical vocabulary hotwords and post-processing."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import yaml
from rapidfuzz import fuzz, process

logger = logging.getLogger(__name__)

# Persian letters + English for tech tokens; includes ZWNJ
_TOKEN_RE = re.compile(r"[\u0600-\u06FF0-9A-Za-z\u200c]+|[،,./؟?]+|\s+")


def _normalize_persian_spacing(text: str) -> str:
    """Collapse ZWNJ / extra spaces so phonetic splits still match aliases."""
    text = text.replace("\u200c", " ")
    text = re.sub(r"[ ]+", " ", text)
    return text.strip()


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
            self._aliases = {}
            for k, v in aliases.items():
                key = str(k).strip()
                val = str(v).strip()
                if not key:
                    continue
                self._aliases[key] = val
                self._aliases[key.lower()] = val
                # Also index space-normalized form for matching
                norm = _normalize_persian_spacing(key).lower()
                self._aliases[norm] = val

    def hotwords_prompt(self) -> str:
        """Short English technical list for Whisper hotwords."""
        priority = [
            "MySQL", "MariaDB", "PostgreSQL", "MongoDB", "Redis", "Valkey",
            "Kafka", "Elasticsearch", "ELK", "ClickHouse", "Sentry",
            "Kubernetes", "Docker", "Airflow", "Spark", "Terraform",
            "GitLab", "Jenkins", "Prometheus", "Grafana", "Nginx",
        ]
        present = [t for t in priority if any(t.lower() == x.lower() for x in self._terms)]
        if not present:
            present = [t for t in self._terms if re.search(r"[A-Za-z]", t)][:20]
        return ", ".join(present[:20])

    def initial_prompt(self) -> str:
        return (
            "یادداشت کاری فارسی. نام نرم‌افزارها را انگلیسی بنویس: "
            "MySQL، MariaDB، PostgreSQL، MongoDB، Redis، Valkey، Kafka، "
            "Elasticsearch، ELK، ClickHouse، Sentry، Kubernetes."
        )

    def post_process(self, text: str) -> str:
        if not text:
            return text
        result = _normalize_persian_spacing(text)

        # Exact aliases — longest first
        for alias, canonical in sorted(self._aliases.items(), key=lambda x: -len(x[0])):
            if not alias or len(alias) < 2:
                continue
            pattern = re.compile(re.escape(alias), re.IGNORECASE)
            if pattern.search(result):
                result = pattern.sub(canonical, result)
                logger.debug("Alias %r -> %r", alias, canonical)

        # English token fuzzy (mysql → MySQL)
        words = re.findall(r"[A-Za-z][A-Za-z0-9/_-]*", result)
        english_terms = [t for t in self._terms if re.search(r"[A-Za-z]", t)]
        for word in set(words):
            match = process.extractOne(word, english_terms, scorer=fuzz.ratio)
            if match and match[1] >= 80 and match[0].lower() != word.lower():
                result = re.sub(rf"\b{re.escape(word)}\b", match[0], result, flags=re.IGNORECASE)
                logger.debug("Fuzzy EN %s -> %s (%s)", word, match[0], match[1])

        result = self._fuzzy_fix_aliases(result)
        return result

    def _fuzzy_fix_aliases(self, text: str) -> str:
        # Prefer multi-word phonetic phrases; single tokens need near-exact scores
        # so common words like «پیک» don't become «topic» via «تاپیک».
        multi = [
            k for k in self._aliases
            if re.search(r"[\u0600-\u06FF]", k) and " " in k.strip() and len(k.strip()) >= 4
        ]
        single = [
            k for k in self._aliases
            if re.search(r"[\u0600-\u06FF]", k) and " " not in k.strip() and len(k.strip()) >= 4
        ]
        if not multi and not single:
            return text

        tokens = _TOKEN_RE.findall(text)
        out: list[str] = []
        i = 0
        while i < len(tokens):
            matched = False
            for width in (4, 3, 2, 1):
                if i + width > len(tokens):
                    continue
                chunk_tokens = tokens[i : i + width]
                if any(re.fullmatch(r"\s+|[،,./؟?]+", t or "") for t in chunk_tokens):
                    continue
                if not all(re.search(r"[\u0600-\u06FFa-zA-Z]", t) for t in chunk_tokens):
                    continue
                phrase = _normalize_persian_spacing("".join(chunk_tokens))
                if len(phrase) < 3:
                    continue
                candidates = multi if width >= 2 else single
                if not candidates:
                    continue
                hit = process.extractOne(phrase, candidates, scorer=fuzz.WRatio)
                if not hit:
                    continue
                alias_key, score, _ = hit[0], hit[1], hit[2] if len(hit) > 2 else None
                # Length must be similar — blocks پیک≈تاپیک and استوری≈استوری هلیوس
                a_len = len(_normalize_persian_spacing(alias_key))
                p_len = len(phrase)
                if a_len == 0 or abs(a_len - p_len) > max(2, int(0.35 * max(a_len, p_len))):
                    continue
                threshold = 88 if width >= 2 else 93
                if score >= threshold:
                    canonical = self._aliases[alias_key]
                    out.append(canonical)
                    logger.debug("Fuzzy FA %r -> %r (%s)", phrase, canonical, score)
                    i += width
                    matched = True
                    break
            if not matched:
                out.append(tokens[i])
                i += 1
        return "".join(out)
