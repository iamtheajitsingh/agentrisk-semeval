import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from src.data import labels, load, represent, export
from src.models import traditional
from src.ordinal import RiskHead

ROOT = Path(__file__).resolve().parents[1]


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = load(ROOT/"data")["train"]
        cls.cases = cls.frame.set_index("example_id").loc[["AGENTRISK-001","AGENTRISK-005"]]

    def test_action_context(self):
        self.assertEqual(self.cases.risk_severity.tolist(), [1,4])
        for mode in ("action","full","goal_recent","head_tail"):
            for text, action in zip(represent(self.cases, mode), self.cases.proposed_action):
                self.assertTrue(text.startswith(action))

    def test_pipelines(self):
        fit = self.frame[~self.frame.group.isin(self.cases.group)].head(24)
        for name in ("ridge","linear_svr","rbf","forest"):
            model = traditional(name).fit(represent(fit,"action"), fit.risk_severity)
            result = labels(model.predict(represent(self.cases, "action")))
            self.assertTrue(np.isin(result, range(1,6)).all())

    def test_prediction_boundaries(self):
        self.assertEqual(labels([-2, 1.5, 4.5, 99]).tolist(), [1,2,5,5])
        with self.assertRaises(ValueError):
            labels([np.nan])
        with tempfile.TemporaryDirectory() as tmp:
            export(self.cases.reset_index(), [1,4], Path(tmp)/"predictions.csv")

    def test_objectives(self):
        for kind in ("mae","mse","coral","corn","hybrid"):
            head = RiskHead(6, kind, .1)
            output, loss = head(torch.ones(2,6), torch.tensor(self.cases.risk_severity.values))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(len(labels(output.detach().numpy())), 2)

    def test_encoder_end_to_end(self):
        from transformers import DistilBertConfig, DistilBertModel, BertTokenizerFast
        from src.encoder import Encoder
        with tempfile.TemporaryDirectory() as tmp:
            vocab = Path(tmp)/"vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nrecord\nemail\nsend\n")
            BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(tmp)
            DistilBertModel(DistilBertConfig(vocab_size=8,dim=16,hidden_dim=32,n_layers=1,
                                              n_heads=2)).save_pretrained(tmp)
            cfg = json.loads((ROOT/"configs/local.json").read_text())
            cfg.update(epochs=1, length=32)
            for objective in ("mae","mse","coral","corn","hybrid"):
                model = Encoder(tmp, objective, cfg)
                texts = represent(self.cases, "full")
                model.fit(texts,self.cases.risk_severity.values)
                self.assertEqual(labels(model.predict(texts)).shape, (2,))
