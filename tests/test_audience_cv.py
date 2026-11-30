"""Audience holdout isolation and source-only attribute conditioning."""
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

from transfer_eval.data.build_training import render_budgeted_prompt
from transfer_eval.data.schema import TransferTask
from transfer_eval.transfer.conditioning import InferenceConditioner


def task():
    return TransferTask(task_id="s", cell_id="room::topic", room="room", topic="topic", domain="domain", split="test", source_platform="linkedin", target_platform="reddit", source_post_id="source", source_text="UNIQUE SOURCE TEXT", target_reference_ids=["target"])


@pytest.mark.parametrize("with_text", [False, True])
def test_source_aspect_uses_source_id_only(tmp_path, with_text):
    path = tmp_path / "source.json"
    path.write_text(json.dumps({"conditioning": "source_post", "profiles": {"source": {"post_id": "source", "platform": "linkedin", "split": "test", "aspects": [{"name": "source aspect", "score": .8}]}, "target": {"post_id": "target", "platform": "reddit", "aspects": [{"name": "FORBIDDEN TARGET ASPECT", "score": 1}]}}}))
    c = InferenceConditioner(mode="source_aspect_text" if with_text else "source_aspect", aspect_profile_file=path)
    prompt = c.render(task())
    assert "source aspect" in prompt
    assert "FORBIDDEN" not in prompt
    assert ("UNIQUE SOURCE TEXT" in prompt) == with_text
    assert c.task_metadata(task())["aspect_profile_post_id"] == "source"
    assert c.task_metadata(task())["attribute_origin"] == "source"


@pytest.mark.parametrize("with_text", [False, True])
def test_source_trait_uses_source_platform(tmp_path, with_text):
    path = tmp_path / "traits.json"
    path.write_text(json.dumps({"profiles": {"room::linkedin": [{"title": "Source trait", "keywords": ["source cue"]}], "room::reddit": [{"title": "FORBIDDEN TARGET TRAIT", "keywords": []}]}}))
    c = InferenceConditioner(mode="source_trait_text" if with_text else "source_trait", trait_profile_file=path)
    prompt = c.render(task())
    assert "source cue" in prompt
    assert "FORBIDDEN" not in prompt
    assert ("UNIQUE SOURCE TEXT" in prompt) == with_text


def test_source_aspect_rejects_target_annotation(tmp_path):
    path = tmp_path / "source.json"
    path.write_text(json.dumps({"conditioning": "source_post", "profiles": {"source": {"post_id": "source", "platform": "reddit", "aspects": []}}}))
    c = InferenceConditioner(mode="source_aspect", aspect_profile_file=path)
    with pytest.raises(LookupError):
        c.render(task())


def test_source_trait_does_not_fall_back_to_room_profile(tmp_path):
    path = tmp_path / "traits.json"
    path.write_text(json.dumps({"room": [{"title": "unknown platform", "keywords": []}]}))
    c = InferenceConditioner(mode="source_trait", trait_profile_file=path)
    with pytest.raises(LookupError):
        c.render(task())


def test_audience_splits_are_disjoint_and_repeatable():
    path = Path(__file__).resolve().parents[1] / "scripts/audience_cv/build.py"
    spec = importlib.util.spec_from_file_location("audience_cv_build", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    audiences = [f"a{i}" for i in range(29)]
    splits = module.audience_splits(audiences)
    assert splits == module.audience_splits(list(reversed(audiences)))
    tested = set()
    for split in splits:
        assert len(split["train"]) == 23
        assert len(split["test"]) == 6
        assert not set(split["train"]) & set(split["test"])
        assert not tested & set(split["test"])
        tested.update(split["test"])
    assert len(tested) == 18
    assert module.cell_id("room", "a/b") != module.cell_id("room", "a b")


class CharacterTokenizer:
    """An explicit toy tokenizer for boundary tests; never study measurements."""
    def __call__(self, text, **_kwargs):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, **_kwargs):
        return "".join(chr(i) for i in ids)

    def apply_chat_template(self, messages, **_kwargs):
        return [0] * (len(messages[0]["content"]) + 8)


def test_source_budget_preserves_attributes_and_prompt_tail():
    tokenizer = CharacterTokenizer()
    prompt = render_budgeted_prompt(tokenizer, room="room", topic="topic", domain="domain", target_platform="quora", source_platform="twitter", source_text="SOURCE " * 1000, traits=[{"title": "SOURCE TRAIT", "keywords": ["source keyword"]}], attribute_origin="source")
    assert len(tokenizer.apply_chat_template([{"content": prompt}])) <= 512
    assert "SOURCE TRAIT" in prompt and "source keyword" in prompt
    assert "source audience behavioral profile" in prompt
    assert prompt.endswith("Write a Quora post from this audience about this topic.\n")


def test_source_budget_rejects_oversized_attributes():
    with pytest.raises(ValueError, match="No source tokens fit"):
        render_budgeted_prompt(CharacterTokenizer(), room="room", topic="topic", domain="domain", source_text="source", traits="x" * 1000)


def test_sqlite_source_annotations_never_use_target_id(tmp_path):
    path = tmp_path / "corpus.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE posts(post_id TEXT PRIMARY KEY, platform TEXT, aspects TEXT)")
        db.execute("INSERT INTO posts VALUES(?,?,?)", ("source", "linkedin", json.dumps([{"name": "source lens", "score": .7}])))
        db.execute("INSERT INTO posts VALUES(?,?,?)", ("target", "reddit", json.dumps([{"name": "FORBIDDEN", "score": 1}])))
    c = InferenceConditioner(mode="source_aspect", aspect_profile_file=path)
    prompt = c.render(task())
    assert "source lens" in prompt and "FORBIDDEN" not in prompt
    assert c.task_metadata(task())["aspect_profile_post_id"] == "source"


def test_full_materialization_keeps_shared_targets_and_train_only_sources(tmp_path, monkeypatch):
    import transformers
    path = Path(__file__).resolve().parents[1] / "scripts/audience_cv/build.py"
    spec = importlib.util.spec_from_file_location("full_cv_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: CharacterTokenizer())
    db_file = tmp_path / "corpus.sqlite3"
    source_records = {}
    with sqlite3.connect(db_file) as db:
        db.execute("CREATE TABLE posts(post_id TEXT PRIMARY KEY, audience TEXT, room TEXT, topic TEXT, domain TEXT, platform TEXT, text TEXT, partition TEXT, aspects TEXT)")
        for audience in ("A", "B"):
            for platform in module.PLATFORMS:
                for part in ("train", "dev"):
                    pid = f"{audience}-{platform}-{part}"
                    aspects = [{"name": pid + " lens", "score": .8}]
                    db.execute("INSERT INTO posts VALUES(?,?,?,?,?,?,?,?,?)", (pid, audience, audience.lower(), "topic", "domain", platform, f"Discuss evidence from {platform} {part}", part, json.dumps(aspects)))
                    source_records[pid] = (audience, platform, part, aspects)
    module.write(tmp_path / "source_traits.json", {"profiles": {f"a::{p}": [{"title": "SOURCE TRAIT " + p, "keywords": []}] for p in module.PLATFORMS}})
    module.write(tmp_path / "manifest.json", {"folds": [{"train": ["A"], "test": ["B"]}] * 2, "training_materialized": False, "files": {"corpus.sqlite3": module.sha(db_file)}})
    module.materialize(tmp_path)
    assert json.loads((tmp_path / "manifest.json").read_text())["pairing"] == module.PAIRING
    assert len(list((tmp_path / "audience-cache").glob("*/manifest.json"))) == 1
    for variant in module.VARIANTS:
        for part in ("train", "dev"):
            assert (tmp_path / f"fold-0/training/{variant}.{part}.jsonl").read_bytes() == (tmp_path / f"fold-1/training/{variant}.{part}.jsonl").read_bytes()
    for part in ("train", "dev"):
        shared = []
        for variant in module.VARIANTS:
            rs = [json.loads(line) for line in (tmp_path / f"fold-0/training/{variant}.{part}.jsonl").read_text().splitlines()]
            assert {r["platform"] for r in rs} == set(module.PLATFORMS)
            shared.append({r["post_id"]: r["completion"] for r in rs})
            for r in rs:
                assert r["post_id"].startswith("A-")
                if r["source_post_id"]:
                    audience, platform, source_part, aspects = source_records[r["source_post_id"]]
                    assert audience == "A" and source_part == "train"
                    assert platform != r["platform"]
                    if variant == "target_lm_aspect":
                        assert aspects[0]["name"] in r["prompt"]
                        assert r["post_id"] + " lens" not in r["prompt"]
                    if variant == "target_lm_trait":
                        assert "SOURCE TRAIT " + platform in r["prompt"]
        assert all(ids == shared[0] for ids in shared)

    # The independent target-only builder must preserve the full-grid records.
    import sys
    directory = path.parent
    monkeypatch.setitem(sys.modules, "build", module)
    for name in ("tracker", "run", "target_lm_only"):
        spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
        loaded = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, loaded)
        spec.loader.exec_module(loaded)
    solo = sys.modules["target_lm_only"]
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["counts"] = [{"audience": "A", "count": 8}]
    prepared = tmp_path / "solo"
    tracker = solo.Tracker(tmp_path / "progress.json", [{"id": "fold-0/target_lm/preparation"}])
    solo.prepare_fold(tmp_path, prepared, 0, manifest, CharacterTokenizer(), tracker)
    for part in ("train", "dev"):
        original = {json.loads(line)["post_id"]: json.loads(line) for line in
                    (tmp_path / f"fold-0/training/target_lm.{part}.jsonl").read_text().splitlines()}
        independent = {json.loads(line)["post_id"]: json.loads(line) for line in
                       (prepared / f"fold-0/training/target_lm.{part}.jsonl").read_text().splitlines()}
        assert independent == original


def test_random_pairing_is_seeded_and_not_text_similarity():
    path = Path(__file__).resolve().parents[1] / "scripts/audience_cv/build.py"
    spec = importlib.util.spec_from_file_location("random_pair_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pools = {p: [] for p in module.PLATFORMS}
    pools["linkedin"] = [{"post_id": str(i), "platform": "linkedin", "text": "unrelated"} for i in range(9)]
    target = {"post_id": "target-id", "platform": "reddit", "text": "target"}
    chosen = module.sample_source(target, pools)
    assert chosen["post_id"] == str(module.rank("source-post", "target-id") % 9)
    assert module.sample_source({**target, "text": "changed completely"}, pools) == chosen
    assert module.sample_source({**target, "platform": "linkedin"}, pools) is None


def test_streamed_inference_resumes_without_losing_failures(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_PROMPT_TOKEN_BUDGET", "0")
    import sys

    import transfer_eval.transfer.loreft as loreft
    from transfer_eval.data.schema import TransferOutput

    directory = Path(__file__).resolve().parents[1] / "scripts/audience_cv"
    spec = importlib.util.spec_from_file_location("audience_stream_build_fixture", directory / "build.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    monkeypatch.setitem(sys.modules, "build", build)
    spec = importlib.util.spec_from_file_location("audience_stream_infer_fixture", directory / "infer.py")
    infer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(infer)

    data, run = tmp_path / "data", tmp_path / "results"
    data.mkdir()
    with sqlite3.connect(data / "corpus.sqlite3") as db:
        db.execute("CREATE TABLE posts(post_id TEXT PRIMARY KEY, room TEXT, topic TEXT, domain TEXT, platform TEXT, text TEXT)")
        for pid, room, platform in (("s1", "b", "twitter"), ("s2", "b", "twitter"), ("r1", "b", "quora"), ("train-source", "a", "twitter"), ("train-reference", "a", "quora")):
            db.execute("INSERT INTO posts VALUES(?,?,?,?,?,?)", (pid, room, "topic", "domain", platform, pid + " text"))
    build.write(data / "manifest.json", {"folds": [{"train": ["A"], "test": ["B"]}], "inventory": [{"directions": [{"source": "twitter", "target": "quora", "tasks": 2}]}]})
    adapter = run / "fold-0/checkpoints/target_lm/best"
    adapter.mkdir(parents=True)
    (adapter / "adapter.pt").write_bytes(b"synthetic fixture only")
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "training_config.json").write_text("{}")

    class FakeTransfer:
        interrupted = False
        calls = 0

        def __init__(self, **kwargs):
            self.name = kwargs["name"]

        def _load(self):
            return None

        def run(self, tasks, _corpus):
            FakeTransfer.calls += 1
            if tasks[0].source_post_id == "s2" and not FakeTransfer.interrupted:
                FakeTransfer.interrupted = True
                raise RuntimeError("fixture interruption")
            assert all(t.target_reference_ids == ["r1"] and not t.exemplar_ids for t in tasks)
            return [TransferOutput(task_id=t.task_id, cell_id=t.cell_id, transfer_fn=self.name, output_text="" if k == 2 else "fixture output", meta={"sample_index": k, "ok": k != 2}) for t in tasks for k in range(4)]

        def describe(self):
            return {"fixture": True}

    monkeypatch.setattr(loreft, "LoreftTransfer", FakeTransfer)
    monkeypatch.setattr(sys, "argv", ["infer.py", "--data", str(data), "--run", str(run), "--fold", "0", "--variant", "target_lm", "--source", "twitter", "--target", "quora", "--chunk-size", "1", "--batch-size", "1"])
    with pytest.raises(RuntimeError, match="fixture interruption"):
        infer.main()
    infer.main()
    calls = FakeTransfer.calls
    infer.main()
    assert FakeTransfer.calls == calls
    output = run / "fold-0/twitter_to_quora/outputs.loreft_target_lm_without_source.test.jsonl"
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 8
    assert len({(r["task_id"], r["meta"]["sample_index"]) for r in rows}) == 8
    assert sum(not r["meta"]["ok"] for r in rows) == 2


def test_full_traits_and_description_fallback():
    from transfer_eval.data.build_training import render_prompt
    kwargs = dict(room='room', topic='topic', domain='domain', target_platform='quora',
                  source_platform='twitter', attribute_origin='source')
    traits = [dict(title='Trait', keywords=['keyword one', 'keyword two'],
                   descriptions=['first complete behavior', 'second complete behavior', 'LONG ' * 300],
                   behavioralImplications=['full implication'])]
    full = render_budgeted_prompt(CharacterTokenizer(), 10000, traits=traits, **kwargs)
    assert 'full implication' in full and 'LONG' in full
    short = [dict(title=t['title'], keywords=t['keywords'], descriptions=t['descriptions'][:2]) for t in traits]
    budget = len(render_prompt(traits=short, **kwargs)) + 8
    prompt = render_budgeted_prompt(CharacterTokenizer(), budget, traits=traits, **kwargs)
    assert 'first complete behavior' in prompt and 'second complete behavior' in prompt
    assert 'keyword one' in prompt and 'keyword two' in prompt
    assert 'LONG' not in prompt and 'full implication' not in prompt
    with pytest.raises(ValueError):
        render_budgeted_prompt(CharacterTokenizer(), 20, traits=traits, **kwargs)


def test_subset_exact_balanced_and_independent_of_input_order():
    path = Path(__file__).resolve().parents[1] / "scripts/audience_cv/build.py"
    spec = importlib.util.spec_from_file_location("subset_build", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    selected = []
    for reverse in (False, True):
        db = sqlite3.connect(':memory:')
        db.execute('CREATE TABLE posts(post_id TEXT, audience TEXT, platform TEXT)')
        rows = [(str(i), 'a' if i < 10 else 'b', 'twitter') for i in range(20)]
        db.executemany('INSERT INTO posts VALUES(?,?,?)', rows[::-1] if reverse else rows)
        module.select_subset(db, 6)
        assert db.execute('SELECT COUNT(*) FROM posts').fetchone()[0] == 6
        assert db.execute('SELECT COUNT(*) FROM posts GROUP BY audience').fetchall() == [(3,), (3,)]
        selected.append(db.execute('SELECT post_id FROM posts ORDER BY post_id').fetchall())
    assert selected[0] == selected[1]
