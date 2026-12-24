"""生成 docs/figures/module_diagram.png —— 第 1~2 天交付：系统模块图与数据流。

复现（在代码包根目录执行）:
    py -3.14 scripts/make_module_diagram.py

只依赖 matplotlib（Anaconda 自带），不修改任何运行时代码。
图中反映的是提交 2196d77 时的工程现状；橙色 = 第 9~13 天计划改造的模块。
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "module_diagram.png"


def _cn_font():
    for fname in ("msyh.ttc", "simhei.ttf", "Deng.ttf"):
        p = Path("C:/Windows/Fonts") / fname
        if p.exists():
            font_manager.fontManager.addfont(str(p))
            return font_manager.FontProperties(fname=str(p)).get_name()
    return "sans-serif"


FONT = _cn_font()
plt.rcParams["font.family"] = FONT
plt.rcParams["axes.unicode_minus"] = False

INK = "#111827"
DIM = "#5B6472"
PLAN = "#EA580C"
PLAN_BG = "#FFF3E8"
PLAN_TX = "#9A3412"
DONE_BG = "#E7F8EF"
DONE_TX = "#065F46"
DONE_EC = "#059669"

STY = {
    "front": dict(fc="#E8F1FD", ec="#2563EB", tc="#12325B"),
    "service": dict(fc="#FFF7E8", ec="#D97706", tc="#4A2B00"),
    "algo": dict(fc="#ECFDF3", ec="#059669", tc="#064E3B"),
    "data": dict(fc="#F3F0FF", ec="#7C3AED", tc="#3B1D7A"),
    "ext": dict(fc="#F3F4F6", ec="#4B5563", tc="#1F2937"),
}
ARROW = "#374151"


def rbox(ax, x, y, w, h, fc, ec, lw=1.3, ls="-", r=1.2, z=2):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def txt(ax, x, y, s, size=8.5, color=INK, weight="normal", ha="left", va="center"):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight,
                   ha=ha, va=va, zorder=6)


def tag(ax, x, y, s, fc, ec, tc, size=7.0):
    """带底色的小标签（右对齐到 x）。"""
    ax.text(
        x, y, s, fontsize=size, color=tc, ha="right", va="center", zorder=8,
        bbox=dict(boxstyle="round,pad=0.34", facecolor=fc, edgecolor=ec, linewidth=0.9),
    )


def arrow(ax, p1, p2, style="-|>", lw=1.5, ls="-", ms=12, color=ARROW):
    a = FancyArrowPatch(
        p1, p2, arrowstyle=style, mutation_scale=ms, linewidth=lw,
        color=color, linestyle=ls, zorder=5, shrinkA=0, shrinkB=2,
    )
    ax.add_patch(a)


def alabel(ax, x, y, s, size=7.6, ha="center", color=ARROW):
    ax.text(
        x, y, s, fontsize=size, color=color, ha=ha, va="center", zorder=7,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92),
    )


def band(ax, y0, h, title, color):
    rbox(ax, 4, y0, 152, h, "#FBFBFD", "#CBD5E1", lw=1.0, r=1.6, z=1)
    txt(ax, 7, y0 + h - 2.7, title, size=10.6, color=color, weight="bold")


def bullets(ax, x, y0, lines, gap=2.55, size=7.9, color=INK):
    for k, line in enumerate(lines):
        txt(ax, x, y0 - k * gap, line, size=size, color=color)


def build():
    fig = plt.figure(figsize=(16, 10), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ---------- 标题与图例 ----------
    txt(ax, 5, 97.2, "campus_llm_app 系统模块图与数据流", size=18, weight="bold")
    txt(ax, 5, 93.6,
        "第 1~2 天交付 · 读通工程与接口冻结 · 基线：提交 2196d77 · 复现：py -3.14 scripts/make_module_diagram.py",
        size=9.6, color=DIM)
    rbox(ax, 109, 93.5, 4.6, 2.4, PLAN_BG, PLAN, lw=1.2, ls=(0, (3.2, 2.0)), r=0.6, z=2)
    txt(ax, 115, 94.7, "第 9~13 天计划改造模块", size=8.4, color=PLAN_TX)
    rbox(ax, 137.5, 93.5, 4.6, 2.4, "#F3F4F6", "#6B7280", lw=1.1, ls=(0, (3.2, 2.0)), r=0.6, z=2)
    txt(ax, 143.5, 94.7, "可选外部依赖", size=8.4, color=DIM)

    # ---------- ① 前端层 ----------
    band(ax, 79.2, 11.8, "① 前端层 · app/static/index.html（单页四区块；第 12~13 天补理由/证据展示）",
         STY["front"]["tc"])
    front = [
        ("身份 · 登录", "POST /api/login · 顶栏 GET /api/stats"),
        ("发布内容", "POST /api/publish → 先审核再入推荐池"),
        ("推荐流", "GET /api/recommend?user_id&k"),
        ("审核记录", "GET /api/audit?limit · 表格含证据列"),
    ]
    for i, (t1, t2) in enumerate(front):
        x = 8 + i * 36
        rbox(ax, x, 80.6, 35, 6.0, "#FFFFFF", STY["front"]["ec"], lw=1.1, r=1.0, z=2)
        txt(ax, x + 17.5, 84.7, t1, size=8.6, color=STY["front"]["tc"], weight="bold", ha="center")
        txt(ax, x + 17.5, 82.2, t2, size=7.2, color=DIM, ha="center")

    # ---------- ② 服务层 ----------
    band(ax, 57.8, 18.6, "② 服务层 · app/main.py（FastAPI，http://127.0.0.1:8000）", STY["service"]["tc"])
    rbox(ax, 8, 59.2, 104, 12.8, STY["service"]["fc"], "#EA580C", lw=1.6,
         ls=(0, (4.2, 2.4)), r=1.2, z=2)
    txt(ax, 11, 70.2, "app/main.py · FastAPI 应用", size=10.6, color=STY["service"]["tc"], weight="bold")
    tag(ax, 110.2, 70.3, "待改造 · 第 9~11 / 12~13 天", PLAN_BG, PLAN, PLAN_TX)
    txt(ax, 11, 67.6,
        "路由：GET / · POST /api/login · POST /api/publish · GET /api/recommend · GET /api/audit · GET /api/stats",
        size=7.9)
    txt(ax, 11, 65.4,
        "ENGINE = {rec: ItemKNN(topk=30), llm: LLMClient(), cache: {}, audit: []} ｜ 启动预热 warm_sec",
        size=7.9)
    txt(ax, 11, 63.2,
        "已知问题：候选过滤 R[i,j] > 0（应为 == 0）；推荐理由为模板句；缓存无失效/TTL；无耗时统计",
        size=7.9, color=PLAN_TX)
    txt(ax, 11, 61.0,
        "改造：第 9~11 天 候选过滤修正 + 可核验理由；第 12~13 天 缓存/批处理 + P95 计时",
        size=7.9)

    # 外部大模型后端
    rbox(ax, 118, 59.2, 33, 12.8, STY["ext"]["fc"], STY["ext"]["ec"], lw=1.3,
         ls=(0, (4.2, 2.4)), r=1.2, z=2)
    txt(ax, 120.5, 70.3, "外部大模型后端（LLM_BACKEND）", size=9.2, color=STY["ext"]["tc"], weight="bold")
    for k, line in enumerate([
        "mock（离线规则，默认；无网络也能跑）",
        "dashscope · deepseek · zhipu（OpenAI 兼容 API）",
        "local（vLLM :8000/v1）· ollama（:11434/v1）",
        "env：LLM_BACKEND · LLM_BASE_URL · LLM_MODEL · LLM_API_KEY",
    ]):
        txt(ax, 120.5, 67.7 - k * 2.2, line, size=7.3 if k < 3 else 6.6, color=INK)

    # 前端 → 服务
    arrow(ax, (97.5, 80.6), (97.5, 72.0), style="<|-|>", ms=11)
    alabel(ax, 100.2, 77.8, "fetch('/api/*') · JSON", ha="left")

    # 服务 → 算法层
    arrow(ax, (26, 59.2), (26, 49.2))
    alabel(ax, 27.8, 54.2, "启动载入：load_all · build_matrix · social_edges", ha="left", size=7.3)
    arrow(ax, (62.5, 59.2), (62.5, 49.2))
    alabel(ax, 64.2, 54.2, "score(R)", ha="left")
    arrow(ax, (98.5, 59.2), (98.5, 49.2))
    alabel(ax, 96.3, 54.2, "moderate / explain", ha="right")

    # 大模型客户端 → 外部后端
    arrow(ax, (113.5, 49.2), (122.5, 59.2), lw=1.4)
    alabel(ax, 124.5, 54.2, "chat()：HTTP / JSON", ha="left", size=7.4)

    # ---------- ③ 算法层 ----------
    band(ax, 18.2, 35.4, "③ 算法层 · ml/（纯 numpy 手写实现；离线实验可复现）", STY["algo"]["tc"])
    axs = [8, 45, 82, 119]
    bw, by, bh = 35, 20.0, 29.2
    btop = by + bh

    # data.py
    x = axs[0]
    rbox(ax, x, by, bw, bh, STY["algo"]["fc"], STY["algo"]["ec"], lw=1.3)
    txt(ax, x + 2.4, 46.8, "ml/data.py · 数据工具", size=10.2, color=STY["algo"]["tc"], weight="bold")
    tag(ax, x + bw - 1.8, 46.9, "已改 · 第 3~5 天", DONE_BG, DONE_EC, DONE_TX)
    bullets(ax, x + 2.4, 43.8, [
        "load_all(data_dir) → 6 张表",
        "build_matrix(inter, n_u, n_i) → R",
        "social_edges(social, n_u) → (a, b, w)",
        "build_text_matrix(texts) → 453 维",
        "group_train_test_split(texts, 0.25, 7)",
        "resolve_text_label_conflicts(texts)",
    ])
    txt(ax, x + 2.4, 22.6, "第 3~5 天：1+2-gram、分组切分、冲突消歧", size=7.1, color=DIM)

    # recommend.py
    x = axs[1]
    rbox(ax, x, by, bw, bh, STY["algo"]["fc"], PLAN, lw=1.6, ls=(0, (4.2, 2.4)))
    txt(ax, x + 2.4, 46.8, "ml/recommend.py · 推荐算法", size=10.2, color=STY["algo"]["tc"], weight="bold")
    tag(ax, x + bw - 1.8, 46.9, "待改造 · 第 9~11 天", PLAN_BG, PLAN, PLAN_TX)
    bullets(ax, x + 2.4, 43.8, [
        "Popularity / ItemKNN / MF / SocialMF",
        "ItemKNN.score(R) → 用户×内容 打分",
        "MF：SGD 隐向量分解（k=16）",
        "SocialMF.fit(R, W)：社交正则 alpha",
        "precision_at_k / recall_at_k",
        "cold_start_users(R_train, R_test, S)",
    ])
    txt(ax, x + 2.4, 27.2, "已知问题：topk 截断破坏对称", size=7.1, color=PLAN_TX)
    txt(ax, x + 2.4, 24.6, "MF 用新 P 算 Q；社交项只按行更新", size=7.1, color=PLAN_TX)

    # llm_client.py
    x = axs[2]
    rbox(ax, x, by, bw, bh, STY["algo"]["fc"], PLAN, lw=1.6, ls=(0, (4.2, 2.4)))
    txt(ax, x + 2.4, 46.8, "ml/llm_client.py · 审核与大模型", size=10.2, color=STY["algo"]["tc"], weight="bold")
    tag(ax, x + bw - 1.8, 46.9, "待改造 · 第 9~11 天", PLAN_BG, PLAN, PLAN_TX)
    bullets(ax, x + 2.4, 43.8, [
        "LLMClient.chat(messages) → 原文",
        "moderate(text) → {label, confidence, evidence}",
        "explain(user_id, item_title, reason)",
        "extract_evidence(text, label)",
        "_post_json() / _mock() 规则兜底",
        "PROFILES：5 个可选后端 + mock",
    ], size=7.6)
    txt(ax, x + 2.4, 27.2, "已知问题：extract_evidence 返回 text[:12]", size=7.1, color=PLAN_TX)
    txt(ax, x + 2.4, 24.6, "解析失败静默 normal；无重试；ollama 思考慢", size=7.1, color=PLAN_TX)

    # 离线实验与脚本
    x = axs[3]
    rbox(ax, x, by, bw, bh, "#F0FDFA", "#0D9488", lw=1.3)
    txt(ax, x + 2.4, 46.8, "离线实验与脚本", size=10.2, color="#134E4A", weight="bold")
    tag(ax, x + bw - 1.8, 46.9, "已完成 · 第 3~8 天", DONE_BG, DONE_EC, DONE_TX)
    bullets(ax, x + 2.4, 43.8, [
        "supervised.py：LR / KNN / NB / 决策树",
        "cluster.py：kmeans / silhouette / choose_k",
        "train.py：有监督 / 聚类 / 推荐 / 审核",
        "plot_curves.py：2 张超参数曲线图",
        "scripts/data_audit.py：数据审计",
        "scripts/gen_data.py：合成 data/ 六表",
        "tests/：单元测试（unittest）",
    ], gap=2.42, size=7.4)
    txt(ax, x + 2.4, 25.0, "（第 3~8 天已交付日志与报告）", size=7.1, color=DIM)

    # data.py ↔ recommend.py：交互矩阵 R
    arrow(ax, (45, 33.0), (43, 33.0), style="<|-|>", ms=8, lw=1.3)
    txt(ax, 44, 36.0, "R", size=8.4, color=ARROW, weight="bold", ha="center")

    # ---------- ④ 数据层 ----------
    band(ax, 1.6, 12.8, "④ 数据层 · data/（scripts/gen_data.py 合成，seed=20260101）", STY["data"]["tc"])
    csv_cards = [
        ("users.csv", "320 用户 · 年龄/院系"),
        ("items.csv", "60 内容 · 分类/标题"),
        ("interactions.csv", "≈5.3k 条 · 交互流水"),
        ("social.csv", "无向边 + 权重 0.3~1.0"),
        ("texts.csv", "900 条 · text/label"),
        ("context.csv", "hour · is_weekend 偏差"),
    ]
    for i, (t1, t2) in enumerate(csv_cards):
        x = 7 + i * 20.7
        rbox(ax, x, 2.9, 19.5, 7.5, "#FFFFFF", STY["data"]["ec"], lw=1.0, r=0.9, z=2)
        txt(ax, x + 9.75, 8.1, t1, size=8.2, color=STY["data"]["tc"], weight="bold", ha="center")
        txt(ax, x + 9.75, 5.4, t2, size=6.9, color=DIM, ha="center")

    # 输出产物
    rbox(ax, 133, 2.9, 20, 7.5, "#F5F3FF", "#7C3AED", lw=1.0, ls=(0, (3.2, 2.0)), r=0.9, z=2)
    txt(ax, 143, 8.5, "产物（可复现）", size=8.0, color=STY["data"]["tc"], weight="bold", ha="center")
    txt(ax, 143, 6.0, "reports/*.json|md", size=6.8, color=INK, ha="center")
    txt(ax, 143, 4.1, "docs/*.md · figures/*.png", size=6.4, color=INK, ha="center")

    # data/ → data.py（读）
    arrow(ax, (33, 14.4), (33, 20.0), lw=1.4, ms=11)
    alabel(ax, 34.8, 16.2, "读 CSV（utf-8）", ha="left", size=7.4)
    # 离线脚本：读 data/ 、写产物
    arrow(ax, (128, 20.0), (128, 14.4), lw=1.3, ms=10)
    alabel(ax, 126.4, 16.2, "读 data/", ha="right", size=7.3)
    arrow(ax, (143, 20.0), (143, 10.4), lw=1.4, ms=11)
    alabel(ax, 141.5, 16.2, "写 reports/ · docs/", ha="right", size=7.3)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"saved {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    build()
