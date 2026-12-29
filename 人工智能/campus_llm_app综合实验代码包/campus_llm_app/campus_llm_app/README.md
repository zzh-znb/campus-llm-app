# 校园社群大模型推荐与内容审核平台（课程综合项目基线代码）

本代码包是《人工智能》课程综合项目的**起点工程**：可以离线跑通，但故意留了若干与注释不一致的实现，
需要两人一组在两周内完成功能完善、算法超参数实验与大模型模块改造，并据此撰写实验报告。

## 1. 环境

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # 仅 numpy / fastapi / uvicorn
```

大模型后端默认 `mock`（纯离线规则实现），无 GPU、无网络也能跑通全部流程。
接入国内开源大模型时改环境变量即可，代码无需改动：

```bash
# 本地 vLLM 部署 Qwen2.5-7B-Instruct
export LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct

# 本地 Ollama（原生 /api/chat + think=false，默认模型 qwen3:8b；200 审核评测约 12 分钟）
export LLM_BACKEND=ollama LLM_MODEL=qwen3:8b

# 阿里云百炼（Qwen 系列，OpenAI 兼容模式）
export LLM_BACKEND=dashscope LLM_API_KEY=sk-xxx

# DeepSeek（开源权重 + 官方 API）
export LLM_BACKEND=deepseek LLM_API_KEY=sk-xxx

# 智谱 GLM 系列
export LLM_BACKEND=zhipu LLM_API_KEY=sk-xxx
```

## 2. 一键复现

```bash
python scripts/gen_data.py                 # 生成 D1/D2/D3 数据集到 data/
python scripts/data_audit.py               # 数据审计 -> reports/data_profile.*, annotation_consistency.*
python scripts/eval_recommend.py           # 推荐对比与冷启动消融(5 seed) -> reports/recommend.*, cold_start.*
python scripts/recommend_diagnostics.py    # 社交正则诊断(步长/alpha 扫描) -> reports/recommend_diagnostics.*
python scripts/eval_llm.py                 # 大模型审核评测 mock vs Ollama qwen3:8b -> reports/llm.*
python scripts/bench_api.py                # 推荐接口 P95 基准(优化前后分阶段分解) -> reports/perf.*
python ml/train.py --all                   # 跑全部基线(含上面的 200 条 Ollama 评测, 约 12 分钟; 结果写入 reports/)
python ml/plot_curves.py                   # 超参数-指标曲线 -> reports/fig_logreg.png, fig_kmeans.png
python scripts/make_module_diagram.py      # 系统模块图 -> docs/figures/module_diagram.png
python -m unittest discover -s tests -v    # 单元测试
python app/main.py                         # 打开 http://127.0.0.1:8000
```

> 本机统一用 `py -3.14` 代替 `python`（`D:\Anaconda\python.exe`）。超参数实验说明见
> `docs/超参数验证实验报告.md`，推荐对比与冷启动实验见 `docs/推荐模块实验.md`，
> 大模型模块改造与可解释推荐见 `docs/大模型模块改造.md`，
> 性能优化（P95 分解）与界面改造见 `docs/性能优化与界面.md`，
> 系统模块图与接口映射见 `docs/系统模块图.md`，
> 注释与实现不一致清单见 `docs/注释与实现不一致清单.md`。
> 没有本地 Ollama / qwen3:8b 时，审核评测可只跑离线替身：`py -3.14 scripts/eval_llm.py --backends mock`。

## 3. 目录

```
ml/data.py          数据加载、矩阵构建、切分
ml/supervised.py    逻辑回归 / KNN / 高斯朴素贝叶斯 / CART 决策树
ml/cluster.py       K-Means 与轮廓系数
ml/recommend.py     Popularity / ItemKNN / MF / SocialMF / ColdStartSocialMF 与 P@K、R@K、冷启动指标
ml/llm_client.py    国内开源大模型统一调用层（mock / local / ollama / dashscope / deepseek / zhipu）
ml/train.py         基线实验入口
app/main.py         FastAPI 后端（登录 / 发布 / 推荐流 / 审核记录）
app/static/         前端页面
scripts/gen_data.py 数据生成
scripts/eval_llm.py 大模型审核评测（mock vs Ollama qwen3:8b）
scripts/bench_api.py 推荐接口 P95 基准（优化前后分阶段耗时分解）
reports/            基线实验结果（JSON + Markdown）
docs/实验任务书.md   任务书源文件
```

## 4. 注意

- 报告中出现的每个数字，都应能由 `reports/` 下对应脚本与随机种子复现。
- 代码中若干处实现与注释不一致，属于项目任务的一部分，请自行定位并在报告中说明修正依据。
- 本项目数据全部由 `scripts/gen_data.py` 合成，禁止替换为公开数据集冒充自建数据。