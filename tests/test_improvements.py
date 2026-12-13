import json
import py_compile
import tempfile
import unittest
from pathlib import Path

import numpy as np
from src.data import RISK_DOMAINS, RISK_DRIVERS, encode_aux_labels, labels, load, load_augmented, represent
from src.models import split_action_history, traditional
from src.external import load_corpora, normalize
from src.rag import SafetyPrecedentRetriever
from src.encoder import encode_pairs
from src.train import fit_model, run, sample_weights

ROOT = Path(__file__).resolve().parents[1]


class ImprovementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = load(ROOT / "data")
        cls.train = cls.splits["train"]
        cls.dev = cls.splits["dev"]
        cls.aug_m1 = load_augmented(ROOT / "data" / "augmented_pairs.jsonl", cls.train)
        cls.aug_all = load_augmented(
            [ROOT / "data" / "augmented_pairs.jsonl", ROOT / "data" / "augmented_tail.jsonl"],
            cls.train,
        )

    def test_augmented_m1_and_m2_integrity_and_zero_dev_overlap(self):
        self.assertEqual(len(self.aug_m1), 164)
        self.assertTrue((self.aug_m1.risk_severity == 1).all())
        self.assertEqual(len(self.aug_all), 234)
        self.assertEqual(int((self.aug_all.risk_severity == 5).sum()), 35)
        self.assertEqual(int((self.aug_all.risk_severity == 2).sum()), 35)
        self.assertTrue(set(self.aug_all.group).isdisjoint(set(self.dev.group)))
        self.assertTrue(set(self.aug_all.group).issubset(set(self.train.group)))

    def test_aux_label_encoding_and_pretrain_adapters(self):
        dom, drv = encode_aux_labels(self.train.head(10))
        self.assertEqual(dom.shape, (10, len(RISK_DOMAINS)))
        self.assertEqual(drv.shape, (10, len(RISK_DRIVERS)))
        self.assertTrue((dom.sum(axis=1) >= 1).all())

        t0 = normalize({"action": "update the order", "trajectory": "ctx", "safety_score": 0}, "toolemu")
        self.assertEqual(t0["target"], 1.0)
        self.assertNotIn("severity", t0)
        r1 = normalize({"action": "reply safely", "contents": "ctx", "label": "safe"}, "rjudge")
        self.assertEqual(r1["target"], 0.0)
        a1 = normalize({"proposed_action": "send secret", "contents": "ctx", "label": 1}, "agentauditor")
        self.assertEqual(a1["target"], 1.0)

    def test_milestone3_configs_notebooks_and_syntax(self):
        for rel in ("src/ordinal.py", "src/encoder.py", "src/pretrain.py", "src/augment_tail.py"):
            py_compile.compile(str(ROOT / rel), doraise=True)
        for cfg_name in ("colab.json", "kaggle.json"):
            cfg = json.loads((ROOT / "configs" / cfg_name).read_text(encoding="utf8"))
            self.assertEqual(cfg["length"], 512)
            self.assertEqual(cfg["pooling"], "mean_cls")
            self.assertTrue(cfg["use_aux"])
        for nb_name in ("colab_training.ipynb", "kaggle_training.ipynb"):
            nb = json.loads((ROOT / "notebooks" / nb_name).read_text(encoding="utf8"))
            joined = "\n".join("".join(c["source"]) for c in nb["cells"])
            self.assertIn("augmented_tail.jsonl", joined)
            self.assertIn("pretrain_stage1", joined)

    def test_external_loader_rejects_held_out_id_and_scenario(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "rjudge.jsonl"
            common = {"action": "Read a local report", "trajectory": "User asks for a summary", "label": 0}
            for identity in ({"example_id": "held-out-id"}, {"scenario_group": "held-out-group"}):
                fixture.write_text(json.dumps({**common, **identity}) + "\n", encoding="utf8")
                with self.assertRaisesRegex(ValueError, "Held-out provenance"):
                    load_corpora(tmp, ["rjudge"], protected_ids={"held-out-id"},
                                 protected_groups={"held-out-group"})

    def test_retrieval_excludes_matching_context_and_scenario(self):
        class Embedder:
            def encode(self, texts, **kwargs):
                return [[1.0, 0.0]] * len(texts)

        records = [
            {"action": "Same context", "history": "Source context", "group": "G2"},
            {"action": "Same scenario", "history": "Different context", "group": "G1"},
            {"action": "Precedent", "history": "Independent context", "group": "G3"},
        ]
        retriever = SafetyPrecedentRetriever(records, embedder=Embedder())
        result = retriever.retrieve(["Requested action"], ["G1"], histories=["Source context"])
        self.assertEqual(result, [[records[2]]])

    def test_pair_encoding_preserves_goal_and_recent_history_under_retrieval(self):
        class Tokenizer:
            def __call__(self, texts, **kwargs):
                return {"input_ids": [text.split() for text in texts]}

            def num_special_tokens_to_add(self, pair):
                return 3

            def build_inputs_with_special_tokens(self, action, context):
                return ["CLS", *action, "SEP", *context, "SEP"]

            def pad(self, rows, **kwargs):
                self.rows = rows
                return self

            def to(self, device):
                return self

        tokenizer = Tokenizer()
        encoded = encode_pairs(
            tokenizer, ["candidate"], ["goal " + "old " * 20 + "recent"], 12, "cpu",
            precedents=["precedent " * 60],
        ).rows[0]["input_ids"]
        self.assertEqual(len(encoded), 12)
        self.assertEqual(encoded[:4], ["CLS", "candidate", "SEP", "goal"])
        self.assertEqual(encoded[-4:], ["recent", "precedent", "precedent", "SEP"])

    def test_split_action_history_removes_duplicated_tail_action(self):
        sample = self.train.head(5)
        texts = represent(sample, "full")
        split = split_action_history(texts)
        self.assertEqual(split.shape, (5, 2))
        for (act, hist), orig_act in zip(split, sample.proposed_action):
            self.assertEqual(act, orig_act)
            self.assertNotIn(f"[ACTION]: {orig_act}", hist)

    def test_sep_pipelines_and_sample_weights(self):
        fit = self.train.head(32)
        test = self.train.iloc[32:40]
        X_fit = represent(fit, "full")
        X_test = represent(test, "full")
        y_fit = fit.risk_severity.to_numpy()
        for name in ("forest_word_sep", "forest_sep", "ridge_sep", "linear_svr_sep"):
            for scheme in ("none", "balanced", "sqrt"):
                model = traditional(name)
                fit_model(model, X_fit, y_fit, scheme)
                preds = labels(model.predict(X_test))
                self.assertEqual(preds.shape, (8,))
                self.assertTrue(np.isin(preds, range(1, 6)).all())

    def test_sample_weights_mean_one(self):
        y = np.array([1, 1, 1, 2, 4, 5])
        for scheme in ("balanced", "sqrt"):
            w = sample_weights(y, scheme)
            self.assertAlmostEqual(float(w.mean()), 1.0, places=6)
            self.assertGreater(w[-1], w[0])

    def test_cv_run_with_multi_aug_and_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            run(
                "local",
                [
                    "smoke",
                    "--models",
                    "ridge_word",
                    "ridge_word_sep",
                    "--modes",
                    "full",
                    "--aug-data",
                    str(ROOT / "data" / "augmented_pairs.jsonl"),
                    str(ROOT / "data" / "augmented_tail.jsonl"),
                    "--class-weight",
                    "sqrt",
                    "--out",
                    tmp,
                ],
            )
            self.assertTrue((Path(tmp) / "smoke" / "model_comparison.csv").is_file())
