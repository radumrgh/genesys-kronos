from __future__ import annotations

import pytest

from village_sim.cognition.world_wiki import WorldWiki, WikiEntry


class TestWorldWiki:
    def test_query_finds_relevant(self):
        wiki = WorldWiki()
        results = wiki.query("how to mine stone")
        assert len(results) > 0
        topics = [r.topic for r in results]
        assert "stone" in topics or "pickaxe" in topics

    def test_query_by_category(self):
        wiki = WorldWiki()
        results = wiki.query("wood", category="blocks")
        assert len(results) > 0
        assert all(r.category == "blocks" for r in results)

    def test_get_topic(self):
        wiki = WorldWiki()
        entry = wiki.get("first_night")
        assert entry is not None
        assert entry.category == "survival"

    def test_random_tip(self):
        wiki = WorldWiki()
        tip = wiki.random_tip()
        assert tip is not None

    def test_random_tip_category(self):
        wiki = WorldWiki()
        tip = wiki.random_tip(category="survival")
        assert tip is not None
        assert tip.category == "survival"

    def test_categories(self):
        wiki = WorldWiki()
        cats = wiki.categories()
        assert "biomes" in cats
        assert "blocks" in cats
        assert "survival" in cats

    def test_topics_in_category(self):
        wiki = WorldWiki()
        topics = wiki.topics_in("recipes")
        assert "pickaxe" in topics
        assert "furnace" in topics

    def test_state_dict_roundtrip(self):
        wiki = WorldWiki()
        wiki.add(
            WikiEntry(topic="test", category="test_cat", text="hello", tags=["a", "b"])
        )
        state = wiki.state_dict()
        wiki2 = WorldWiki()
        wiki2.load_state_dict(state)
        assert wiki2.get("test") is not None
        assert wiki2.get("test").text == "hello"

    def test_empty_query_returns_empty(self):
        wiki = WorldWiki()
        results = wiki.query("")
        assert results == []

    def test_query_no_match(self):
        wiki = WorldWiki()
        results = wiki.query("xyz_nonexistent")
        assert results == []
