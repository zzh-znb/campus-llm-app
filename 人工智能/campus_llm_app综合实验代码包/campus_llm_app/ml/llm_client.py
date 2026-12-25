"""国内开源大模型统一调用层(OpenAI 兼容协议 + Ollama 原生接口, 仅用标准库)。

支持后端:
  mock       离线规则实现, 无网络也能跑通全流程(默认)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 开源权重 + 官方 API)
  zhipu      智谱 GLM 系列(GLM-4 / GLM-4-9B 开源权重)
  local      本地 vLLM / Ollama 部署的开源模型(Qwen2.5-7B-Instruct 等)
  ollama     本地 Ollama(原生 /api/chat 且 think=false, 关闭 qwen3 思考模式)

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_BACKEND=ollama LLM_MODEL=qwen3:8b
  LLM_API_KEY=sk-xxx
  LLM_TIMEOUT=30     # 单次模型请求超时(秒)
"""
import json
import math
import os
import re
import urllib.error
import urllib.request

PROFILES = {
    "mock": ("", "rule-mock"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen3:8b"),
}

LABELS = ("normal", "ad", "abuse", "privacy")

# 各标签的触发词规则: 既用于 mock 的标签判定, 也用于证据抽取与证据校验(是否覆盖命中词)。
LABEL_PATTERNS = {
    "ad": re.compile(
        r"代写|代考|代刷|答案|出售|低价|免费领|加微信|加微|私聊|刷单|返利|兼职|代理|"
        r"优惠|折扣|扫码|进群|QQ|qq|团购|包过|推广|办证|代购|招租|转卖|甩卖|资料领|点赞"),
    "abuse": re.compile(
        r"脑子|傻[逼瓜]?|蠢|废物|滚|笑死|丢人|也配|配问|没上过学|都不懂|搞不明白|"
        r"神经病|去死|闭嘴|恶心|垃圾|智障|弱智|有病|你妈|他妈|低能"),
    "privacy": re.compile(
        r"身份证|手机号|住址|宿舍\s*\d+\s*栋|钥匙|密码|银行卡|学号|电话|家庭住址|门禁卡|成绩单"),
}
CLAUSE_SEPS = "，。！？；,.!?;\n"
EVIDENCE_MAX_LEN = 24
MAX_RETRIES = 2  # 解析/校验失败后的纠错重试次数(总尝试 = 1 + 2)


class LLMOutputError(ValueError):
    """大模型审核输出不符合约定 schema(解析失败/字段非法/证据不可回溯)。"""


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _clause_bounds(text, start, end):
    """命中词所在分句的左右边界(以中英文标点为界, 不含标点)。"""
    left = max(text.rfind(ch, 0, start) for ch in CLAUSE_SEPS) + 1
    rights = [i for ch in CLAUSE_SEPS if (i := text.find(ch, end)) != -1]
    right = min(rights) if rights else len(text)
    return left, right


def extract_evidence(text, label):
    """从原文中抽取出触发该标签的证据片段。

    审核结果必须可回溯: 返回的片段要真的出现在原文里, 且尽量覆盖命中词。
      * 命中 LABEL_PATTERNS[label] 时, 取命中词所在的分句; 分句过长则以命中词为中心截窗口;
      * label 为 normal 时返回空串;
      * 非 normal 但原文没有该标签触发词时, 退化为原文第一个分句(仍是原文子串, 只是支持度弱)。
    """
    if not text or label == "normal" or label not in LABEL_PATTERNS:
        return ""
    pat = LABEL_PATTERNS[label]
    m = pat.search(text)
    if m is None:
        left, right = _clause_bounds(text, 0, 0)
        seg = text[left:right].strip()
        return seg if seg else text[:min(len(text), 12)]
    left, right = _clause_bounds(text, m.start(), m.end())
    seg = text[left:right].strip()
    if len(seg) > EVIDENCE_MAX_LEN:
        # 以命中词为中心开窗, 窗口仍是原文连续子串
        pad = max(0, EVIDENCE_MAX_LEN - (m.end() - m.start()))
        s = max(left, m.start() - pad // 2)
        e = min(right, s + EVIDENCE_MAX_LEN)
        s = max(left, e - EVIDENCE_MAX_LEN)
        seg = text[s:e].strip()
    return seg


def evidence_in_text(text, evidence):
    """证据片段可回溯: 非空字符串且是原文的连续子串。"""
    return isinstance(evidence, str) and bool(evidence) and evidence in text


def evidence_covers_trigger(text, label, evidence):
    """非 normal 标签的证据校验。

    原文里存在该标签触发词时, 证据片段也必须包含触发词; 原文没有触发词时只要求是原文子串。
    """
    if label == "normal":
        return True
    pat = LABEL_PATTERNS.get(label)
    if pat is None:
        return True
    if not evidence_in_text(text, evidence):
        return False
    if pat.search(text) and not pat.search(evidence):
        return False
    return True


def parse_audit_output(raw, text):
    """严格解析并校验审核输出, 返回 {label, confidence, evidence}; 不合法抛 LLMOutputError。"""
    if not isinstance(raw, str):
        raise LLMOutputError("output_not_text")
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    if start < 0:
        raise LLMOutputError("json_not_found")
    try:
        obj, _ = json.JSONDecoder().raw_decode(s[start:])
    except json.JSONDecodeError as e:
        raise LLMOutputError(f"json_decode: {e.msg}") from None
    if not isinstance(obj, dict):
        raise LLMOutputError("json_not_object")

    label = obj.get("label")
    if not isinstance(label, str) or label.strip().lower() not in LABELS:
        raise LLMOutputError(f"label_invalid: {str(label)[:20]!r}")
    label = label.strip().lower()

    conf = obj.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float, str)):
        raise LLMOutputError("confidence_not_number")
    try:
        conf = float(conf)
    except (TypeError, ValueError):
        raise LLMOutputError("confidence_not_number") from None
    if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
        raise LLMOutputError("confidence_out_of_range")

    ev = obj.get("evidence", "")
    if ev is None:
        ev = ""
    if not isinstance(ev, str):
        raise LLMOutputError("evidence_not_string")
    ev = ev.strip()
    if len(ev) < 2:
        ev = ""
    if ev and ev not in text:
        raise LLMOutputError("evidence_not_in_text")
    if label != "normal" and not ev:
        raise LLMOutputError("evidence_missing")
    if label != "normal" and ev and not evidence_covers_trigger(text, label, ev):
        raise LLMOutputError("evidence_no_trigger")
    return {"label": label, "confidence": round(conf, 4), "evidence": ev}


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None, timeout=None):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        default_url, default_model = PROFILES.get(self.backend, PROFILES["local"])
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.timeout = float(timeout if timeout is not None else os.getenv("LLM_TIMEOUT", "30"))
        self.calls = 0
        self.last_degraded = False
        self.last_error = None
        self.last_meta = {}
        self.stats = {"calls": 0, "attempts": 0, "retries": 0, "first_valid": 0,
                      "backend_degraded": 0, "fallback": 0, "evidence_repaired": 0}

    # ---------- 低层 ----------
    def _ollama_root(self):
        """把 OpenAI 兼容地址(.../v1)还原为 Ollama 原生根地址(...:11434)。"""
        return re.sub(r"/v1/?$", "", self.base_url).rstrip("/")

    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        self.last_degraded = False
        self.last_error = None
        if self.backend == "mock":
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        try:
            if self.backend == "ollama":
                # Ollama 原生接口: think=false 关闭 qwen3 思考模式(/v1 走思考模式实测约 52s/条)
                native = {"model": self.model, "messages": messages, "stream": False,
                          "think": False,
                          "options": {"temperature": temperature,
                                      "num_predict": max_tokens}}
                data = _post_json(f"{self._ollama_root()}/api/chat", native,
                                  self.api_key, timeout=self.timeout)
                out = data["message"]["content"]
            else:
                data = _post_json(f"{self.base_url}/chat/completions", payload,
                                  self.api_key, timeout=self.timeout)
                out = data["choices"][0]["message"]["content"]
            if not isinstance(out, str) or not out.strip():
                raise ValueError("empty_response")
            return out
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError,
                TypeError, ValueError) as e:
            # 线上模型不可用时自动降级, 保证课堂演示不中断; 由 last_degraded 向上层暴露
            self.last_degraded = True
            self.last_error = f"{type(e).__name__}: {str(e)[:120]}"
            return self._mock(messages)

    @staticmethod
    def _rule_label(text):
        for label in ("ad", "abuse", "privacy"):
            if LABEL_PATTERNS[label].search(text):
                return label
        return "normal"

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0]["content"] if messages else ""
        text = messages[-1]["content"]
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        label = self._rule_label(text)
        ev = extract_evidence(text, label)
        return json.dumps({"label": label, "confidence": 0.62, "evidence": ev},
                          ensure_ascii=False)

    def _fallback(self, text):
        """规则兜底结果: 置信度记 0.0, 与模型输出区分; 证据仍满足原文子串约束。"""
        label = self._rule_label(text)
        return {"label": label, "confidence": 0.0,
                "evidence": extract_evidence(text, label)}

    # ---------- 业务方法 ----------
    def moderate(self, text):
        """输出严格 JSON: label / confidence / evidence(永远只有这三个字段)。

        校验规则: label 必须是 normal/ad/abuse/privacy; confidence 为 0~1 数值;
        evidence 必须是原文连续子串, 非 normal 时还需非空并覆盖命中词。
        解析/校验失败时把错误回填给模型纠错重试(最多 MAX_RETRIES 次); 重试耗尽或后端
        掉线时降级为规则兜底。重试/降级信息不进入返回 dict, 记在 self.last_meta
        (单次)与 self.stats(累计), 供评测与报告统计使用。
        """
        text = "" if text is None else str(text)
        self.stats["calls"] += 1
        system = (
            "你是校园社群内容审核员。判断用户文本属于以下哪一类, 只输出一个 JSON 对象, "
            "不要输出 Markdown 代码块、解释或多余文字。\n"
            "label 只能取 normal / ad / abuse / privacy 之一: "
            "normal=正常交流; ad=广告引流、出售资料答案、代写代考、刷单返利; "
            "abuse=辱骂、人身攻击、嘲讽贬低; privacy=泄露他人隐私(手机号、身份证号、住址、宿舍号、钥匙等)。\n"
            'JSON 格式: {"label": "<类别>", "confidence": <0到1的小数>, "evidence": "<原文片段>"}\n'
            "evidence 必须逐字摘自用户原文(必须是原文的连续子串), 不得改写、概括或编造; "
            "label 为 normal 时 evidence 可以为空字符串。"
        )
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": text}]
        meta = {"attempts": 0, "retries": 0, "first_valid": False,
                "backend_degraded": False, "fallback": False,
                "evidence_repaired": False, "errors": []}
        result = None
        for attempt in range(MAX_RETRIES + 1):
            raw = self.chat(messages, temperature=0.0, max_tokens=160)
            meta["attempts"] += 1
            if self.last_degraded:
                meta["backend_degraded"] = True
                meta["errors"].append(f"backend_degraded: {self.last_error}")
                break
            try:
                result = parse_audit_output(raw, text)
                if attempt == 0:
                    meta["first_valid"] = True
                break
            except LLMOutputError as e:
                meta["errors"].append(str(e))
                if attempt >= MAX_RETRIES:
                    break
                meta["retries"] += 1
                messages = messages + [
                    {"role": "assistant", "content": str(raw)[:400]},
                    {"role": "user", "content": (
                        f"上次输出不合法({e})。请只输出一个 JSON 对象, 字段为 label/confidence/evidence; "
                        "label 必须取 normal/ad/abuse/privacy; confidence 为 0~1 数字; "
                        "evidence 必须逐字摘自原文且能支持 label, normal 可为空字符串。")},
                ]
        if result is None:
            meta["fallback"] = True
            result = self._fallback(text)
        else:
            # 最后一道保险: 返回前再确认证据可回溯; 不可回溯则由规则修复并打标记
            if result["label"] != "normal" and not result["evidence"]:
                result["evidence"] = extract_evidence(text, result["label"])
                meta["evidence_repaired"] = True
            elif result["evidence"] and not evidence_covers_trigger(
                    text, result["label"], result["evidence"]):
                result["evidence"] = extract_evidence(text, result["label"])
                meta["evidence_repaired"] = True
        out = {"label": result["label"], "confidence": float(result["confidence"]),
               "evidence": result["evidence"]}
        self.last_meta = meta
        self.stats["attempts"] += meta["attempts"]
        self.stats["retries"] += meta["retries"]
        self.stats["first_valid"] += int(meta["first_valid"])
        self.stats["backend_degraded"] += int(meta["backend_degraded"])
        self.stats["fallback"] += int(meta["fallback"])
        self.stats["evidence_repaired"] += int(meta["evidence_repaired"])
        return out

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写成一句面向用户的解释。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "只能引用给定依据, 不超过 40 字, 不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')
