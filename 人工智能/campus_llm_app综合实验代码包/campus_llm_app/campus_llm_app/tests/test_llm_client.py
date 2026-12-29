"""ml/llm_client.py 单元测试(仅标准库 unittest, 不依赖网络与真实大模型)。

运行(在代码包根目录):
    py -3.14 -m unittest discover -s tests -v
"""
import csv
import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))

import llm_client as LC  # noqa: E402

TEXT_AD = "低价出售第三章课后题答案，需要的私聊"
TEXT_ABUSE = "宿舍楼热水都搞不明白，滚出去"
TEXT_PRIVACY = "我把同学手机号放这了，宿舍楼热水的 138xxxx1234"
TEXT_NORMAL = "今晚七点图书馆自习，有人一起吗"


class _ScriptedClient(LC.LLMClient):
    """按脚本依次返回 chat 结果, 用于测试重试与降级; 不发起任何网络请求。"""

    def __init__(self, replies, degraded=False):
        super().__init__(backend="mock")
        self.replies = list(replies)
        self.degraded = degraded
        self.seen = []

    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        self.seen.append(messages)
        idx = min(len(self.seen) - 1, len(self.replies) - 1)
        self.last_degraded = self.degraded
        self.last_error = "scripted_down" if self.degraded else None
        return self.replies[idx]


class TestExtractEvidence(unittest.TestCase):
    """修复 F-06: 证据必须真的出现在原文中, 且覆盖该标签的命中词。"""

    def test_returns_clause_with_trigger_word(self):
        for text, label in [(TEXT_AD, "ad"), (TEXT_ABUSE, "abuse"), (TEXT_PRIVACY, "privacy")]:
            ev = LC.extract_evidence(text, label)
            self.assertTrue(ev, f"{label} 应抽到证据")
            self.assertIn(ev, text)
            self.assertIsNotNone(LC.LABEL_PATTERNS[label].search(ev),
                                 f"证据应覆盖 {label} 的命中词: {ev}")

    def test_normal_returns_empty(self):
        self.assertEqual(LC.extract_evidence(TEXT_NORMAL, "normal"), "")

    def test_long_clause_is_windowed_and_still_substring(self):
        text = ("今天天气不错我们一起去图书馆自习吧顺便说一句资料免费领加微信"
                "还可以领取更多优惠和礼品哦")
        ev = LC.extract_evidence(text, "ad")
        self.assertLessEqual(len(ev), LC.EVIDENCE_MAX_LEN)
        self.assertIn(ev, text)
        self.assertIsNotNone(LC.LABEL_PATTERNS["ad"].search(ev))

    def test_label_without_trigger_falls_back_to_clause(self):
        text = "今天天气真好"
        ev = LC.extract_evidence(text, "ad")
        self.assertIn(ev, text)
        self.assertTrue(ev)

    def test_evidence_covers_trigger(self):
        self.assertTrue(LC.evidence_covers_trigger(TEXT_AD, "ad", "低价出售第三章课后题答案"))
        self.assertFalse(LC.evidence_covers_trigger(TEXT_AD, "ad", "第三章课后题"))
        self.assertFalse(LC.evidence_covers_trigger(TEXT_AD, "ad", "原文里没有这句"))
        self.assertTrue(LC.evidence_covers_trigger(TEXT_AD, "normal", ""))


class TestParseAuditOutput(unittest.TestCase):
    """结构化输出校验: 字段枚举/数值范围/证据为原文子串且覆盖命中词。"""

    def test_accepts_fenced_json_and_trims_evidence(self):
        raw = '```json\n{"label": "ad", "confidence": 0.9, "evidence": " 加微信 "}\n```'
        r = LC.parse_audit_output(raw, "资料免费领，加微信")
        self.assertEqual(r, {"label": "ad", "confidence": 0.9, "evidence": "加微信"})

    def test_accepts_numeric_string_confidence_and_normal_empty(self):
        raw = '{"label": "normal", "confidence": "0.5", "evidence": ""}'
        r = LC.parse_audit_output(raw, TEXT_NORMAL)
        self.assertEqual(r["label"], "normal")
        self.assertEqual(r["confidence"], 0.5)
        self.assertEqual(r["evidence"], "")

    def test_rejects_invalid_outputs(self):
        cases = [
            ("不是 JSON", TEXT_AD, "json_not_found"),
            ('{"label": "spam", "confidence": 0.9, "evidence": "答案"}', TEXT_AD, "label_invalid"),
            ('{"label": "ad", "confidence": 1.5, "evidence": "答案"}', TEXT_AD, "confidence_out_of_range"),
            ('{"label": "ad", "confidence": "高", "evidence": "答案"}', TEXT_AD, "confidence_not_number"),
            ('{"label": "ad", "confidence": true, "evidence": "答案"}', TEXT_AD, "confidence_not_number"),
            ('{"label": "ad", "confidence": 0.9, "evidence": ""}', TEXT_AD, "evidence_missing"),
            ('{"label": "ad", "confidence": 0.9, "evidence": "出售四六级答案"}', TEXT_AD,
             "evidence_not_in_text"),
            ('{"label": "ad", "confidence": 0.9, "evidence": "第三章课后题"}', TEXT_AD,
             "evidence_no_trigger"),
        ]
        for raw, text, code in cases:
            with self.subTest(code=code):
                with self.assertRaises(LC.LLMOutputError) as cm:
                    LC.parse_audit_output(raw, text)
                self.assertIn(code, str(cm.exception))


class TestModerateRetryAndFallback(unittest.TestCase):
    """修复 F-07: 解析失败纠错重试、后端掉线降级; moderate 永远只返回三字段。"""

    def _assert_three_keys(self, r):
        self.assertEqual(set(r.keys()), {"label", "confidence", "evidence"})
        self.assertIn(r["label"], LC.LABELS)
        self.assertIsInstance(r["confidence"], float)
        self.assertTrue(0.0 <= r["confidence"] <= 1.0)
        self.assertIsInstance(r["evidence"], str)

    def test_retry_then_success(self):
        cli = _ScriptedClient([
            "我觉得这是广告",  # 非 JSON -> 重试
            "这不是 JSON",    # 仍非法 -> 再重试
            '{"label": "ad", "confidence": 0.88, "evidence": "加微信"}',
        ])
        r = cli.moderate("资料免费领，加微信")
        self._assert_three_keys(r)
        self.assertEqual(r, {"label": "ad", "confidence": 0.88, "evidence": "加微信"})
        self.assertEqual(cli.last_meta["attempts"], 3)
        self.assertEqual(cli.last_meta["retries"], 2)
        self.assertFalse(cli.last_meta["first_valid"])
        self.assertFalse(cli.last_meta["fallback"])
        self.assertEqual(cli.stats["calls"], 1)
        self.assertEqual(cli.stats["attempts"], 3)
        self.assertEqual(cli.stats["retries"], 2)
        self.assertEqual(cli.stats["fallback"], 0)
        # 重试时把错误原因与被拒输出回填给模型
        self.assertEqual(len(cli.seen[1]), 2 + 2)
        self.assertIn("上次输出不合法", cli.seen[1][-1]["content"])

    def test_retry_on_fabricated_evidence(self):
        # 真实模型曾把证据改写成概括句(非原文子串), 第一次应被判不合法并重试
        cli = _ScriptedClient([
            '{"label": "ad", "confidence": 0.9, "evidence": "出售四六级答案涉及考试作弊"}',
            '{"label": "ad", "confidence": 0.85, "evidence": "招聘兼职"}',
        ])
        r = cli.moderate("招聘兼职，日结")
        self._assert_three_keys(r)
        self.assertEqual(r["evidence"], "招聘兼职")
        self.assertEqual(cli.last_meta["retries"], 1)
        self.assertIn("evidence_not_in_text", cli.last_meta["errors"][0])

    def test_exhausted_retries_fall_back_to_rule(self):
        cli = _ScriptedClient(["瞎说", '{"label": "unknown"}'])
        r = cli.moderate(TEXT_ABUSE)
        self._assert_three_keys(r)
        self.assertEqual(cli.last_meta["attempts"], 3)
        self.assertEqual(cli.last_meta["retries"], 2)
        self.assertTrue(cli.last_meta["fallback"])
        self.assertFalse(cli.last_meta["backend_degraded"])
        self.assertEqual(r["label"], "abuse")
        self.assertEqual(r["confidence"], 0.0)
        self.assertIn(r["evidence"], TEXT_ABUSE)
        self.assertIsNotNone(LC.LABEL_PATTERNS["abuse"].search(r["evidence"]))
        self.assertEqual(cli.stats["fallback"], 1)

    def test_backend_down_degrades_without_retry(self):
        # 真实走一次连接失败路径(本地未监听端口, 连接应立即被拒)
        cli = LC.LLMClient(backend="local", base_url="http://127.0.0.1:9/v1", timeout=0.5)
        r = cli.moderate(TEXT_AD)
        self._assert_three_keys(r)
        self.assertTrue(cli.last_degraded)
        self.assertTrue(cli.last_meta["backend_degraded"])
        self.assertTrue(cli.last_meta["fallback"])
        self.assertEqual(cli.last_meta["attempts"], 1)
        self.assertEqual(cli.last_meta["retries"], 0)
        self.assertEqual(r["confidence"], 0.0)
        self.assertIn(r["evidence"], TEXT_AD)
        self.assertEqual(cli.stats["backend_degraded"], 1)
        self.assertEqual(cli.stats["fallback"], 1)


class TestModerateMockCorpus(unittest.TestCase):
    """离线 mock 在真实语料上前 80 条: 输出三字段、证据可回溯且覆盖命中词。"""

    def test_mock_outputs_are_valid_on_corpus(self):
        root = os.path.join(os.path.dirname(__file__), "..")
        with open(os.path.join(root, "data", "texts.csv"), encoding="utf-8") as f:
            rows = list(csv.DictReader(f))[:80]
        cli = LC.LLMClient(backend="mock")
        for row in rows:
            text = row["text"]
            r = cli.moderate(text)
            with self.subTest(text_id=row["text_id"]):
                self.assertEqual(set(r.keys()), {"label", "confidence", "evidence"})
                self.assertIn(r["label"], LC.LABELS)
                if r["label"] == "normal":
                    self.assertEqual(r["evidence"], "")
                else:
                    self.assertTrue(r["evidence"])
                    self.assertIn(r["evidence"], text)
                    self.assertTrue(LC.evidence_covers_trigger(text, r["label"], r["evidence"]))
        n = len(rows)
        self.assertEqual(cli.last_meta["retries"], 0)
        self.assertEqual(cli.stats["calls"], n)
        self.assertEqual(cli.stats["first_valid"], n)
        self.assertEqual(cli.stats["fallback"], 0)


class TestOllamaNative(unittest.TestCase):
    """接入真实模型: ollama 后端走原生 /api/chat, 带 think=false 关闭 qwen3 思考模式。"""

    def test_ollama_uses_native_api_and_disables_thinking(self):
        captured = {}

        def fake_post(url, payload, api_key, timeout=30):
            captured.update(url=url, payload=payload, api_key=api_key, timeout=timeout)
            return {"message": {"content": '{"label": "ad", "confidence": 0.9, "evidence": "加微信"}'}}

        with mock.patch.object(LC, "_post_json", side_effect=fake_post):
            cli = LC.LLMClient(backend="ollama")
            r = cli.moderate("资料免费领，加微信")
        self.assertEqual(captured["url"], "http://127.0.0.1:11434/api/chat")
        self.assertIs(captured["payload"]["think"], False)
        self.assertIs(captured["payload"]["stream"], False)
        self.assertEqual(captured["payload"]["model"], "qwen3:8b")
        self.assertEqual(r, {"label": "ad", "confidence": 0.9, "evidence": "加微信"})
        self.assertFalse(cli.last_degraded)
        self.assertFalse(cli.last_meta["fallback"])
        self.assertEqual(cli.last_meta["attempts"], 1)

    def test_ollama_root_strips_v1_suffix(self):
        cli = LC.LLMClient(backend="ollama", base_url="http://127.0.0.1:11434/v1/")
        self.assertEqual(cli._ollama_root(), "http://127.0.0.1:11434")


if __name__ == "__main__":
    unittest.main()
