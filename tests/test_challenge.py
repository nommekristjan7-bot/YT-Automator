"""Interactive Shorts: generator checks, mode rotation and real FFmpeg rendering."""

from dataclasses import replace
from pathlib import Path

import pytest
from conftest import FakeAI, words_for

from yt_automator import captions, pipeline, quality, video_builder
from yt_automator.config import CHALLENGE_CATEGORY, FORMATS, Settings, challenge_spec, load_settings
from yt_automator.errors import ConfigError, QualityError
from yt_automator.script_generator import ScriptGenerator

NARRATION = ("Can you solve this without counting twice? Think of three cats in a room. Two more walk in. "
             "One leaves. How many cats are left? Take a moment before you answer. The answer is four.")
REVIEW = {"issues": [], "hook_score": 9, "pacing_score": 9, "clarity_score": 9, "improvements": []}


def draft(text=NARRATION, title="Count the cats challenge"):
    return {"title": title, "description": "A quick counting puzzle.", "tags": ["logic puzzle"],
            "thumbnail_text": "COUNT THE CATS", "sections": [{"heading": "", "text": text}]}


def test_challenge_config_and_limits(settings):
    env = {"CONTENT_MODE": "viral_challenge", "DATA_DIR": str(settings.data_dir),
           "OUTPUT_DIR": str(settings.output_dir), "LOGS_DIR": str(settings.logs_dir)}
    assert load_settings(env=env).content_mode == "viral_challenge"
    assert Settings().content_mode == "trending"
    assert (challenge_spec().min_words, challenge_spec().max_words) == (30, 80)
    assert FORMATS["short"].min_words != challenge_spec().min_words
    with pytest.raises(ConfigError):
        replace(settings, content_mode="nope").validate()


def test_writer_retries_short_script_and_review_even_if_fact_check_off(settings):
    bad_review = dict(REVIEW, issues=[{"claim": "This video disappears", "problem": "Unsupported promise"}])
    ai = FakeAI(ScriptOut=[draft("Too short."), draft(), draft()], Review=[bad_review, REVIEW])
    script = ScriptGenerator(replace(settings, fact_check=False), ai).write_challenge([])
    assert script.text == NARRATION
    prompts = [p for n, p in ai.prompts if n == "ScriptOut"]
    assert "must have 30 to 80" in prompts[1]
    assert "Unsupported promise" in prompts[2]


def test_writer_rejects_repeated_title(settings):
    ai = FakeAI(ScriptOut=draft(), Review=REVIEW)
    previous = [{"title": "Count the cats challenge", "category": CHALLENGE_CATEGORY, "script": NARRATION}]
    with pytest.raises(QualityError, match="Too similar"):
        ScriptGenerator(settings, ai).write_challenge(previous)


def test_mixed_alternates_and_keeps_longs_unchanged(settings, db):
    bot = pipeline.Pipeline(replace(settings, content_mode="mixed"), db, FakeAI(), youtube=None)
    assert bot._is_challenge("short", [])
    assert not bot._is_challenge("long", [])
    assert not bot._is_challenge("short", [])
    assert bot._is_challenge("short", [])
    bot = pipeline.Pipeline(replace(settings, content_mode="mixed"), db, FakeAI(), youtube=None)
    assert not bot._is_challenge("short", [{"category": CHALLENGE_CATEGORY, "video_format": "short"}])


def test_challenge_render_and_captions(tmp_path, make_media):
    spec = replace(challenge_spec(), size=(270, 480))
    voice = make_media("voice.mp3", "sine=frequency=300:duration=12")
    ass = tmp_path / "captions.ass"
    captions.write_captions(words_for("Can you solve this", 0.4), ass, spec.size, "DejaVu Sans", 3, centered=True)
    assert ",5," in ass.read_text()
    out = tmp_path / "out.mp4"
    video_builder.build_challenge_video(spec.size, voice, ass, out, 12)
    quality.check_video(out, spec, 12)


def test_challenge_pipeline_skips_research_and_footage(settings, db, make_media, monkeypatch):
    settings = replace(settings, content_mode="viral_challenge", pexels_api_key="")
    monkeypatch.setitem(FORMATS, "short", replace(FORMATS["short"], size=(270, 480)))
    voice = make_media("voice.mp3", "sine=frequency=300:duration=15")

    def synthesize(text, voice_name, out, _):
        out.write_bytes(voice.read_bytes())
        return words_for(text), voice_name

    class NoMedia:
        def __getattr__(self, _name):
            raise AssertionError("Challenge must not fetch research or footage")

    # Researcher.popular_subjects is wired at construction, but must never be called.
    class NoResearch:
        @staticmethod
        def popular_subjects():
            raise AssertionError("Challenge must not look up trends")

        research = popular_subjects

    monkeypatch.setattr(pipeline.tts, "synthesize", synthesize)
    ai = FakeAI(ScriptOut=draft(), Review=REVIEW)
    bot = pipeline.Pipeline(settings, db, ai, youtube=None, visuals=NoMedia(), researcher=NoResearch(),
                            images=NoMedia())
    result = bot.run(["short"])[0]
    assert result.status == "rendered", result.error
    assert Path(result.path).is_file()
    assert db.history() == []
    assert [name for name, _ in ai.prompts] == ["ScriptOut", "Review"]
