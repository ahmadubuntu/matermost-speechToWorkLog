"""Rule-based category and action parser for work log entries."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from daemon.stt.vocabulary import VocabularyProcessor

logger = logging.getLogger(__name__)


@dataclass
class ParsedEntry:
    categories: list[str]
    action: str
    raw: str

    def format_mattermost(self) -> str:
        action = self.action if isinstance(self.action, str) else str(self.action or "")
        raw = self.raw if isinstance(self.raw, str) else str(self.raw or "")
        if not self.categories:
            return action or raw
        header = " › ".join(f"**{cat}**" for cat in self.categories)
        body = action.strip() if action else raw.strip()
        return f"{header}\n{body}"


class CategoryParser:
    def __init__(self, categories_file: str, root: Path) -> None:
        self._path = Path(categories_file)
        if not self._path.is_absolute():
            self._path = root / self._path
        self._vocabulary = VocabularyProcessor("config/vocabulary.txt", root, categories_file)
        self._action_markers: list[str] = []
        self._separators: list[str] = []
        self._aliases: dict[str, str] = {}
        self._known_phrases: list[str] = []
        self._load()

    def _load(self) -> None:
        if not self._path.is_file():
            self._action_markers = [
                "ایجاد کردم", "ساختم", "اضافه کردم", "حذف کردم",
                "آپدیت کردم", "دیپلوی کردم", "تست کردم", "رفع کردم",
                "بررسی کردم", "انجام دادم",
            ]
            self._separators = ["،", ",", ".", " برای ", " در مورد "]
            return
        data = yaml.safe_load(self._path.read_text(encoding="utf-8")) or {}
        self._action_markers = data.get("action_markers", [])
        self._separators = data.get("separators", ["،", ","])
        aliases = data.get("aliases", {}) or {}
        self._aliases = {str(k): str(v) for k, v in aliases.items()}
        self._known_phrases = sorted(
            set(self._aliases.keys()) | set(self._aliases.values()),
            key=len,
            reverse=True,
        )

    def parse(self, text: str) -> ParsedEntry:
        cleaned = self._vocabulary.post_process(text.strip())
        if not cleaned:
            return ParsedEntry(categories=[], action="", raw=text)

        verb_index = self._find_verb_index(cleaned)
        if verb_index is None:
            categories, consumed = self._match_known_prefix(cleaned)
            if categories:
                remainder = cleaned[consumed:].strip(" ،,.")
                return ParsedEntry(categories=categories, action=remainder, raw=text)
            return ParsedEntry(categories=[], action=cleaned, raw=text)

        before_verb = cleaned[:verb_index].strip()
        from_verb = cleaned[verb_index:].strip()

        categories, consumed = self._match_known_prefix(before_verb)
        action_subject = before_verb[consumed:].strip(" ،,.")
        action = f"{action_subject} {from_verb}".strip() if action_subject else from_verb

        if not categories:
            categories = self._split_prefix_categories(before_verb)
            if categories:
                matched_len = sum(len(c) for c in categories) + max(0, len(categories) - 1)
                remainder = before_verb[matched_len:].strip(" ،,.")
                action = f"{remainder} {from_verb}".strip() if remainder else from_verb

        return ParsedEntry(categories=categories, action=action, raw=text)

    def _find_verb_index(self, text: str) -> int | None:
        earliest: int | None = None
        for marker in sorted(self._action_markers, key=len, reverse=True):
            idx = text.find(marker)
            if idx != -1 and (earliest is None or idx < earliest):
                earliest = idx
        return earliest

    def _match_known_prefix(self, text: str) -> tuple[list[str], int]:
        categories: list[str] = []
        remaining = text.strip()
        consumed_total = 0

        while remaining:
            matched = False
            for phrase in self._known_phrases:
                if not phrase:
                    continue
                pattern = re.compile(rf"^{re.escape(phrase)}(?=\s|$|[،,.])", re.IGNORECASE)
                match = pattern.match(remaining)
                if match:
                    canonical = self._aliases.get(phrase, self._aliases.get(phrase.lower(), phrase))
                    if canonical not in categories:
                        categories.append(canonical)
                    consumed_total += match.end()
                    remaining = remaining[match.end():].lstrip(" ،,.")
                    matched = True
                    break
            if not matched:
                break

        return categories, consumed_total

    def _split_prefix_categories(self, prefix: str) -> list[str]:
        if not prefix:
            return []
        parts = [prefix]
        for sep in sorted(self._separators, key=len, reverse=True):
            new_parts: list[str] = []
            for part in parts:
                if sep in part:
                    new_parts.extend(p.strip() for p in part.split(sep) if p.strip())
                else:
                    new_parts.append(part)
            parts = new_parts

        categories: list[str] = []
        for part in parts:
            normalized = self._aliases.get(part, self._aliases.get(part.lower(), part))
            if normalized and normalized not in categories:
                categories.append(normalized)
        return categories
