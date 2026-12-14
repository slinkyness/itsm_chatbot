"""src/schema/checkpoint_layout.py: the one definition of the checkpoint tree.

The replicate file/dir names are spelled out on purpose: they are the on-disk contract
(module docstring) that db_migrate and the model service read, with no production
constant to import for the full pattern.
"""

from pathlib import Path

from src.config.etl import CORPUS_SPECS
from src.schema import checkpoint_layout as cl
from tests.conftest import checked
from utils import paths

ROOT = Path("ckpts")


def test_pool_checkpoint_paths():
    violations: list[str] = []

    with checked(violations, "shared_checkpoint"):
        got = cl.shared_checkpoint(ROOT, "multi_lang", "xlmr")
        want = ROOT / "multi_lang" / "xlmr" / cl.BEST_MEAN
        if got != want:
            violations.append(
                f"shared_checkpoint: the shared encoder must sit at {{corpus}}/{{family}}/{cl.BEST_MEAN}, "
                f"got {got!r}"
            )

    with checked(violations, "specialist_checkpoint"):
        got = cl.specialist_checkpoint(ROOT, "multi_lang", "xlmr", "type")
        want = ROOT / "multi_lang" / "xlmr" / cl.specialist_name("type")
        if got != want:
            violations.append(
                f"specialist_checkpoint: a specialist must sit beside the shared encoder in the "
                f"family dir as {cl.specialist_name('type')}, got {got!r}"
            )

    with checked(violations, "manifest_sits_beside_checkpoint"):
        p = cl.combiner_checkpoint(ROOT, "linux_bugs", "mbert")
        got = cl.manifest_path(p)
        if got != p.with_name("best_mean.manifest.json"):
            violations.append(
                f"manifest_sits_beside_checkpoint: best_mean.pt's manifest must be "
                f"best_mean.manifest.json in the same directory, got {got!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def checkpoint_layout pool paths failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_ensemble_dir_naming():
    violations: list[str] = []

    with checked(violations, "underscore_suffix_not_model_family_tag"):
        d = cl.ensemble_dir(ROOT, "linux_bugs", "mbert")
        if d.name != f"mbert{cl.ENSEMBLE_SUFFIX}":
            violations.append(
                f"underscore_suffix_not_model_family_tag: the combiner dir must use the "
                f"'{cl.ENSEMBLE_SUFFIX}' suffix, never the '-ensemble' MLflow tag, got {d.name!r}"
            )
        combiner = cl.combiner_checkpoint(ROOT, "linux_bugs", "mbert")
        if combiner != d / cl.BEST_MEAN:
            violations.append(
                f"underscore_suffix_not_model_family_tag: the combiner checkpoint must be "
                f"{cl.BEST_MEAN} inside ensemble_dir, got {combiner!r}"
            )

    with checked(violations, "mixed_family_key_kept_verbatim"):
        got = cl.ensemble_dir(ROOT, "multi_lang", "byt5+mbert").name
        if got != f"byt5+mbert{cl.ENSEMBLE_SUFFIX}":
            violations.append(
                f"mixed_family_key_kept_verbatim: a mixed ensemble key must be used verbatim in the "
                f"dir name, got {got!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def ensemble_dir failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_split_family_dir_name():
    violations: list[str] = []
    cases = [
        ("ensemble_dir", f"xlmr{cl.ENSEMBLE_SUFFIX}", ("xlmr", True)),
        ("plain_family_dir", "xlmr", ("xlmr", False)),
        ("mixed_ensemble_round_trip", cl.ensemble_dir(ROOT, "c", "byt5+mbert").name, ("byt5+mbert", True)),
    ]
    for label, name, want in cases:
        with checked(violations, label):
            got = cl.split_family_dir_name(name)
            if got != want:
                violations.append(
                    f"{label}: split_family_dir_name({name!r}) must recover (family, is_ensemble) "
                    f"= {want!r}, got {got!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def split_family_dir_name failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_variant_family_dir_sits_outside_every_corpus_dir():
    """A variant arm's pool must never fall under {root}/{corpus}, which the checkpoint
    readers iterate as that corpus's promoted models, nor under any family dir."""
    violations: list[str] = []
    got = cl.variant_family_dir(ROOT, "teacher_forcing", "linux_bugs", "mbert")
    with checked(violations, "shape"):
        if got != ROOT / paths.VARIANTS_DIR / "teacher_forcing" / "linux_bugs" / "mbert":
            violations.append(f"shape: expected {{root}}/{paths.VARIANTS_DIR}/{{variant}}/{{corpus}}/{{family}}, got {got!r}")
    for corpus in CORPUS_SPECS:
        with checked(violations, f"outside/{corpus}"):
            if got.is_relative_to(cl.corpus_dir(ROOT, corpus)):
                violations.append(f"outside/{corpus}: {got!r} must not sit under {cl.corpus_dir(ROOT, corpus)!r}")
    with checked(violations, "not_a_corpus_name"):
        if paths.VARIANTS_DIR in CORPUS_SPECS:
            violations.append(f"not_a_corpus_name: {paths.VARIANTS_DIR !r} must not be a corpus name")

    if violations:
        raise AssertionError(
            f"Validation def variant_family_dir failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_replicate_paths_never_match_pool_prefixes():
    violations: list[str] = []
    shared = rdir = None

    with checked(violations, "shared_replicate_checkpoint"):
        shared = cl.shared_replicate_checkpoint(ROOT, "multi_lang", "xlmr", "sh4", 1, 77)
        if shared != ROOT / "multi_lang" / "xlmr" / "replicate_sh4__1__seed77.pt":
            violations.append(
                f"shared_replicate_checkpoint: an sh4 copy must be "
                f"{{family}}/replicate_{{stage}}__{{idx}}__seed{{seed}}.pt, got {shared!r}"
            )

    with checked(violations, "replicate_dir"):
        rdir = cl.replicate_dir(ROOT, "multi_lang", "uh4", 2, 5)
        if rdir != ROOT / "multi_lang" / "replicate_uh4__2__seed5":
            violations.append(
                f"replicate_dir: a uh4 copy dir must be "
                f"{{corpus}}/replicate_{{stage}}__{{idx}}__seed{{seed}}, got {rdir!r}"
            )

    for path in (shared, rdir):
        if path is None:
            continue
        with checked(violations, f"no_pool_prefix/{path.name}"):
            if path.name.startswith(("best", "specialist_")):
                violations.append(
                    f"no_pool_prefix/{path.name}: a replicate name must never start with a pool "
                    f"prefix ('best', 'specialist_'), or pool pruning would treat it as a pool member"
                )

    if violations:
        raise AssertionError(
            f"Validation def replicate paths failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── checkpoint manifest (B6: traceable sh3/uh3 -> sh4/uh4 checkpoint handoff) ──


def test_checkpoint_manifest_round_trips(tmp_path):
    import hashlib

    canonical_path = tmp_path / "best_mean.pt"
    canonical_path.write_bytes(b"checkpoint bytes")
    cl.write_checkpoint_manifest(canonical_path, run_id="run-abc123", stage="sh3")

    violations: list[str] = []
    with checked(violations, "manifest_written_beside_checkpoint"):
        if not (tmp_path / "best_mean.manifest.json").exists():
            violations.append(
                "manifest_written_beside_checkpoint: write_checkpoint_manifest must write a "
                "best_mean.manifest.json next to the .pt"
            )

    manifest = cl.read_checkpoint_manifest(canonical_path)
    if manifest is None:
        violations.append("manifest_verifies: a freshly-written manifest must verify against its own .pt")
        manifest = {}
    expected = {
        "run_id": "run-abc123",
        "stage": "sh3",
        # the streamed digest must equal a whole-file sha256, so pre-existing manifests still verify
        "sha256": hashlib.sha256(b"checkpoint bytes").hexdigest(),
    }
    for field, want in expected.items():
        with checked(violations, field):
            if manifest[field] != want:
                violations.append(f"{field}: the manifest must round-trip the written value {want!r}, got {manifest[field]!r}")

    if violations:
        raise AssertionError(
            f"Validation def write/read_checkpoint_manifest failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_read_checkpoint_manifest_returns_none_when_missing(tmp_path):
    canonical_path = tmp_path / "best_mean.pt"
    canonical_path.write_bytes(b"checkpoint bytes")  # no manifest written at all
    assert cl.read_checkpoint_manifest(canonical_path) is None, (
        "a checkpoint with no verification manifest must not verify: e.g. one promoted "
        "before this mechanism existed, or copied in by hand"
    )


def test_read_checkpoint_manifest_returns_none_on_hash_mismatch(tmp_path):
    canonical_path = tmp_path / "best_mean.pt"
    canonical_path.write_bytes(b"checkpoint bytes")
    cl.write_checkpoint_manifest(canonical_path, run_id="run-abc123", stage="sh3")

    # The .pt was regenerated/replaced after the manifest was written: the manifest's
    # recorded sha256 no longer matches what's actually on disk.
    canonical_path.write_bytes(b"different checkpoint bytes")
    assert cl.read_checkpoint_manifest(canonical_path) is None, (
        "a stale manifest whose sha256 no longer matches the .pt on disk must not verify"
    )
