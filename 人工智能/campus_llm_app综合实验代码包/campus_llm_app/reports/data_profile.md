# 数据画像报告（第 3~5 天 · 数据与特征工程）

> 由 `scripts/data_audit.py` 自动生成；数据来源 `data/`（seed=20260101）。

## 1. 各表规模与关键统计

| 表 | 行数 | 列 | 关键统计 |
|---|---|---|---|
| users | 320 | user_id, age, dept, device, group_id, signup_day | age 17~26; dept {'外国语学院': 67, '经管学院': 74, '艺术学院': 83, '计算机学院': 96}; device {'android': 97, 'ios': 97, 'web': 126}; group_id {'0': 80, '1': 80, '2': 80, '3': 80} |
| items | 60 | item_id, title, category, owner_id, created_ts | category {'二手交易': 12, '失物招领': 12, '社团活动': 12, '讲座信息': 12, '课程资料': 12}; owner 去重 53 |
| social | 971 | src, dst, weight | 度 1~15 均值 6.07; 组内边 742 (76.4%); 权重均值 0.65 |
| interactions | 5290 | user_id, item_id, ts, hour, device, action, dwell_sec, is_noise | 用户覆盖 319/320, 内容覆盖 60/60; 人均 16.53 中位 11.0 最大 60; action {'click': 3987, 'collect': 1303}; 噪声 264 (4.99%) |
| context | 5290 | user_id, item_id, hour, device, is_weekend | 与 interactions 行对齐=True; is_weekend=1 1333 条, 但疑为晚间标记(见 DQ-01) |
| texts | 900 | text_id, text, label, label_source | label {'abuse': 170, 'ad': 190, 'normal': 400, 'privacy': 140}; 唯一文本仅 121 条; groupB 76 条(8.44%) |

## 2. 数据质量问题清单（自动核对）

| 编号 | 级别 | 表 / 字段 | 问题 | 证据 | 处理建议 |
|---|---|---|---|---|---|
| DQ-01 | 高 | context.csv / is_weekend | 字段名是 is_weekend, 实际恒等于 hour>=18(晚间标记), 与真实周末仅 60.1% 一致 | is_weekend=1 共 1333 条, 真实周末 1481 条, 一致 3180/5290 (60.1%); 与 hour>=18 完全等价=True | 重命名为 is_evening, 或由 interactions.ts 重新计算真实周末; 报告与特征中不得当作周末特征使用 |
| DQ-02 | 高 | texts.csv / text | 模板化文本高度重复, 900 条只有 121 条唯一文本; 行级随机划分导致训练/测试几乎全重叠 | 唯一文本 121/900, 单条文本最多重复 38 次; seed=7 的 75%/25% 随机划分中测试集 225/225 (100.0%) 的文本在训练集见过 | 使用按唯一文本分组划分(见 ml/data.py group_train_test_split), 并单独汇报去重后的指标 |
| DQ-03 | 高 | texts.csv / label / label_source | 8.44% 的 groupB 标注与文本内容意图完全不符(0% 一致), 并造成同一文本多标签冲突 | groupB 76/900 条 (8.44%), 与内容意图一致 0/76; 冲突文本 49/121, 涉及 408 行, 全部冲突可由剔除 groupB 消除 | 主实验采用多数投票/剔除 groupB 清洗后的标签, 并保留噪声实验作为鲁棒性对照 |
| DQ-04 | 中 | interactions.csv / ts | 交互时间跨度为约 840 天(839.96 天, 2026-03-01 至 2028-06-17 23:00), 与 items.created_ts(559~19542, 单位未声明)不对齐 | ts_min=2026-03-01 00:00:00, ts_max=2028-06-17 23:00:00, span=840.0 天; gen_data.py 中 timedelta(hours=randint(0, 60*24*14)) 实际为 20160 小时≈840 天 | 在数据说明书中如实标注时间语义; 若需按天/周分析, 以 interactions.ts 为准并重新构造时间特征 |
| DQ-05 | 中 | interactions.csv / is_noise | 5% 误点噪声由生成脚本随机打标, 在点击行为、停留时长上无可区分的信号; 基线 build_matrix 未剔除噪声 | 噪声 264/5290 (4.99%); click 5.0% vs collect 4.9%; dwell 均值 噪声 159.95s vs 正常 153.02s | 训练/评测时对比 is_noise=0 清洗版与原始版; 论文中如实说明噪声标签为合成真值 |
| DQ-06 | 中 | users.csv / interactions.csv / group_id | group_id 是生成器按用户序号 i%4 分配的隐变量(不是院系等真实属性), 决定 80% 交互的类目偏好, 与 dept 独立 | group_id 四组各 80 人; 交互落在偏好类目的占比 73.6% | 严禁把 group_id 作为推荐/分类特征(会直通生成规则造成泄漏); 仅可用于分析或构造冷启动分组 |
| DQ-07 | 中 | users.csv / interactions.csv / user_id | 存在 1 个零交互用户与 10 个不足 3 次交互的冷启动用户 | 零交互用户 ['u0320']; <3 次用户 10 人 (10/320) | 推荐评测保留冷启动子集单独汇报; 特征侧使用 popularity/社交/注册属性兜底 |
| DQ-08 | 低 | items.csv / title / category / created_ts / owner_id | title 为占位符「内容N」无语义; category 按 i%5 轮转(每类 12 条); 60 条内容仅来自 53 个 owner | category 分布 {'二手交易': 12, '失物招领': 12, '社团活动': 12, '讲座信息': 12, '课程资料': 12}; owners_unique=53; max_items_per_owner=2; title 示例 ['内容1', '内容2', '内容3'] | 推荐理由不能依赖 title 文本语义, 应基于类目/行为/社交; 不使用 owner_id 直接作特征避免偏置 |
| DQ-09 | 低 | texts.csv / text (PII) | 隐私类文本含仿真的手机号/身份证/住址/钥匙等 PII 占位内容(如 138xxxx1234) | 如「我把同学手机号放这了…138xxxx1234」, 均为脚本模板合成, 非真实个人信息 | 说明数据全部合成、不含真实 PII; 演示截图注意脱敏 |

## 3. 复现

```bash
python scripts/data_audit.py
```
