from unittest.mock import MagicMock, patch

import pytest

from src.config.model import (
    CORPUS_ENSEMBLE_HEAD_FAMILIES,
    CORPUS_ENSEMBLE_HEADS,
    CORPUS_HEAD_MAP,
    FAMILY_KIND,
    SUPPORTED_BACKBONES,
    ensemble_family_key,
    ensure_local_model,
    resolve_head_families,
)
from tests.conftest import checked


def test_corpus_head_map_flattened_column():
    assert CORPUS_HEAD_MAP["flattened"] == "label_encoded", (
        "the 'flattened' head (linux_bugs' pre-split L1[CONCAT]L2 label) must read from the "
        "label_encoded column -- same physical column name multi_lang's 'queue' head also uses, "
        "coexisting fine since each corpus only looks up its own CorpusSpec.head_classes keys"
    )


def test_corpus_ensemble_heads_linux_bugs_includes_flattened():
    assert CORPUS_ENSEMBLE_HEADS["linux_bugs"] == ("l1", "l2", "priority", "flattened"), (
        "linux_bugs' uh1 specialist set must include the new flattened head alongside the "
        "existing l1/l2/priority specialists"
    )


def test_corpus_ensemble_heads_multi_lang_unaffected():
    assert CORPUS_ENSEMBLE_HEADS["multi_lang"] == ("type", "priority", "queue"), (
        "multi_lang's uh1 specialist set must be unaffected by linux_bugs' new flattened head"
    )


# ── resolve_head_families / ensemble_family_key ─────────────────────────────


def test_corpus_ensemble_head_families_empty_by_default():
    assert CORPUS_ENSEMBLE_HEAD_FAMILIES == {}, (
        "no corpus should be pre-populated with a mixed-family override -- every corpus must "
        "default to broadcasting the single `family` argument to every head"
    )


def test_resolve_head_families_broadcasts_uniform_family():
    result = resolve_head_families("linux_bugs", "mbert")
    assert result == {h: "mbert" for h in CORPUS_ENSEMBLE_HEADS["linux_bugs"]}, (
        "with no override registered, every head must resolve to the single requested family"
    )


def test_resolve_head_families_honors_override(monkeypatch):
    override = {"l1": "mbert", "l2": "byt5", "priority": "mbert", "flattened": "byt5"}
    monkeypatch.setitem(CORPUS_ENSEMBLE_HEAD_FAMILIES, "linux_bugs", override)
    result = resolve_head_families("linux_bugs", "mbert")
    assert result == override, "a registered override must win over the broadcast `family` argument"


def test_ensemble_family_key_uniform_family_is_unchanged():
    assert ensemble_family_key("linux_bugs", "mbert") == "mbert", (
        "the common single-family case must produce the same key build_embedding_cache "
        "always wrote before this feature existed"
    )


def test_ensemble_family_key_mixed_family_is_sorted_join(monkeypatch):
    override = {"l1": "mbert", "l2": "byt5", "priority": "mbert", "flattened": "byt5"}
    monkeypatch.setitem(CORPUS_ENSEMBLE_HEAD_FAMILIES, "linux_bugs", override)
    assert ensemble_family_key("linux_bugs", "mbert") == "byt5+mbert", (
        "a mixed-family override must produce the sorted '+'-joined distinct-family key"
    )


@pytest.fixture()
def local_models_dir(tmp_path, monkeypatch):
    """Redirect the on-disk model cache at tmp_path.

    Note the patch targets below are `transformers.*`, not `src.config.model.*`:
    src.config.model imports AutoTokenizer/AutoModel INSIDE ensure_local_model rather
    than at module scope (so the utils/ statistics layer stays free of transformers,
    see tests/utils/test_no_heavy_imports.py), so there is no module attribute to patch.
    The lazy `from transformers import ...` resolves against the transformers module on
    every call, which is exactly what patching it there intercepts.
    """
    monkeypatch.setattr("src.config.model._local_models", tmp_path)
    return tmp_path


def test_ensure_local_model_cache_hit_skips_download(local_models_dir):
    cached_dir = local_models_dir / "mbert"
    cached_dir.mkdir(parents=True)
    (cached_dir / "config.json").write_text("{}")

    with (
        patch("transformers.AutoTokenizer") as tok_cls,
        patch("transformers.AutoModel") as model_cls,
    ):
        result = ensure_local_model("mbert")

    violations: list[str] = []
    with checked(violations, "cache_hit_skips_tokenizer_download"):
        tok_cls.from_pretrained.assert_not_called()
    with checked(violations, "cache_hit_skips_model_download"):
        model_cls.from_pretrained.assert_not_called()
    with checked(violations, "cache_hit_returns_existing_dir"):
        if result != str(cached_dir):
            violations.append(
                f"cache_hit_returns_existing_dir: a cache hit must return the existing local dir, "
                f"got {result!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def ensure_local_model failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_ensure_local_model_cache_miss_downloads_and_saves(local_models_dir):
    violations: list[str] = []
    with (
        patch("transformers.AutoTokenizer") as tok_cls,
        patch("transformers.AutoModel") as model_cls,
    ):
        tok = MagicMock()
        mdl = MagicMock()
        tok_cls.from_pretrained.return_value = tok
        model_cls.from_pretrained.return_value = mdl

        result = ensure_local_model("mbert")

    local_dir = local_models_dir / "mbert"
    with checked(violations, "cache_miss_downloads_tokenizer"):
        tok_cls.from_pretrained.assert_called_once_with(SUPPORTED_BACKBONES["mbert"])
    with checked(violations, "cache_miss_downloads_model_as_safetensors"):
        model_cls.from_pretrained.assert_called_once_with(
            SUPPORTED_BACKBONES["mbert"], use_safetensors=True
        )
    with checked(violations, "cache_miss_saves_tokenizer_locally"):
        tok.save_pretrained.assert_called_once_with(str(local_dir))
    with checked(violations, "cache_miss_saves_model_locally"):
        mdl.save_pretrained.assert_called_once_with(str(local_dir), safe_serialization=True)
    with checked(violations, "cache_miss_create_local_model_directory"):
        if not (local_dir.exists()):
            violations.append("cache_miss_create_local_model_directory: a cache miss must create the local model directory")
    with checked(violations, "cache_miss_return_newly_created_local"):
        if not (result == str(local_dir)):
            violations.append("cache_miss_return_newly_created_local: a cache miss must return the newly created local dir")

    if violations:
        raise AssertionError(
            f"Validation def ensure_local_model_cache_miss_downloads_and_saves failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_ensure_local_model_full_hf_hub_string_not_a_short_key(local_models_dir):
    hf_name = "google-bert/bert-base-multilingual-cased"
    with (
        patch("transformers.AutoTokenizer") as tok_cls,
        patch("transformers.AutoModel") as model_cls,
    ):
        tok_cls.from_pretrained.return_value = MagicMock()
        model_cls.from_pretrained.return_value = MagicMock()

        result = ensure_local_model(hf_name)

    expected_dir = local_models_dir / hf_name.replace("/", "_")
    violations: list[str] = []
    with checked(violations, "hub_name_passed_to_tokenizer_unchanged"):
        tok_cls.from_pretrained.assert_called_once_with(hf_name)
    with checked(violations, "hub_name_passed_to_model_unchanged"):
        model_cls.from_pretrained.assert_called_once_with(hf_name, use_safetensors=True)
    with checked(violations, "hub_name_gets_escaped_local_dir"):
        if result != str(expected_dir):
            violations.append(
                "hub_name_gets_escaped_local_dir: a full HF hub name (with a '/') must be "
                f"slashes-escaped into its own local dir, not treated as a short key, got {result!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def ensure_local_model failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_family_kind():
    violations: list[str] = []
    with checked(violations, "byt5_classify_as_family_kind_byt5"):
        if not (FAMILY_KIND["byt5"] == "byt5"):
            violations.append("byt5_classify_as_family_kind_byt5: 'byt5' must classify as family kind 'byt5'")
    with checked(violations, "mbert_classify_as_family_kind_subword"):
        if not (FAMILY_KIND["mbert"] == "subword"):
            violations.append("mbert_classify_as_family_kind_subword: 'mbert' must classify as family kind 'subword'")

    if violations:
        raise AssertionError(
            f"Validation def family_kind failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
