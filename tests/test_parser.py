"""Tests for category parser and vocabulary."""

from pathlib import Path

import pytest

from daemon.parser.category_parser import CategoryParser
from daemon.stt.vocabulary import VocabularyProcessor

ROOT = Path(__file__).resolve().parent.parent


class TestVocabularyProcessor:
    def test_hotwords_not_empty(self):
        vp = VocabularyProcessor("config/vocabulary.txt", ROOT)
        prompt = vp.hotwords_prompt()
        assert prompt
        assert "Kubernetes" in prompt

    def test_post_process_aliases(self):
        vp = VocabularyProcessor("config/vocabulary.txt", ROOT, "config/categories.yaml")
        result = vp.post_process("کالکشن هلیوس رو روی استیج ایجاد کردم")
        assert "Helios" in result or "collection" in result

    def test_post_process_stack_list(self):
        vp = VocabularyProcessor("config/vocabulary.txt", ROOT, "config/categories.yaml")
        text = (
            "مثلاً MySQL و MariaDB، فوسکرس، Kafka، الاستیک سرچ، مونگو دیبی، مونگو، "
            "والکی، کلیک هاوس، سنتری، کوبرنتیز، ای ال کی"
        )
        result = vp.post_process(text)
        for term in (
            "MySQL", "MariaDB", "PostgreSQL", "Kafka", "Elasticsearch",
            "MongoDB", "Valkey", "ClickHouse", "Sentry", "Kubernetes", "ELK",
        ):
            assert term in result, f"missing {term} in: {result}"
        assert "فوسکرس" not in result
        assert "الاستیک سرچ" not in result
        assert "مونگو دیبی" not in result



class TestCategoryParser:
    def test_parse_with_categories_and_action(self):
        parser = CategoryParser("config/categories.yaml", ROOT)
        text = "بکلاگ گتوی استوری هلیوس کالکشن هلیوس رو روی استیج ایجاد کردم"
        entry = parser.parse(text)
        assert len(entry.categories) >= 1
        assert "ایجاد کردم" in entry.action
        formatted = entry.format_mattermost()
        assert "**" in formatted

    def test_parse_plain_text(self):
        parser = CategoryParser("config/categories.yaml", ROOT)
        entry = parser.parse("امروز سرور را ریستارت کردم")
        assert entry.action

    def test_format_without_categories(self):
        parser = CategoryParser("config/categories.yaml", ROOT)
        entry = parser.parse("یک کار ساده")
        assert entry.format_mattermost()
