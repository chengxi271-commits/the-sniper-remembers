# 部署交易 intrinsic 特征抽取（Part 2）

## 结论

已实现 `scripts/extract_intrinsic_from_archive.py`：它在第二次顺序读取官方未压缩 tar 时，直接把 `not_bought_deploy_txs.jsonl.gz` 交给 gzip 解码器逐行解析，并按批次写入 Zstandard Parquet；约 14 GB 的负例 gzip 成员无需落盘。正例则从本地已下载的 gzip 以相同代码路径抽取。

所有 86 列都严格停在部署交易完成时：交易位置、费用/计算量、账户与指令结构、部署者交易前余额及同交易净支出、同交易 dev-buy、链上 CreateEvent 中的四个 pubkey 与 metadata 名称/符号/URI。未读取后续目标钱包动作、交易、蜡烛或标签派生信息。

## 相对公开实现的增量

思路起点来自 Ivan 的公开 Kaggle notebook `external/notebooks/zero_block_dna/zero-block-dna-solana-sniper-reverse-engineering.ipynb`，实现为独立重写。公开实现的强点是正确识别 Pump `Program data` metadata、基础交易结构、signer 余额变化与 URI host。当前实现保留这些机制，并补充：

- 用 metadata Anchor discriminator `1b72a94ddeeb6376` 后再解三段 Rust string，避免误把后续 swap event 当 metadata；
- 在三段 Rust string 后继续按 CreateEvent schema 解四个连续 pubkey：mint、bonding curve、create user、creator。保留 `fee_payer_address` / `create_user_address` / `creator_address` 三种身份，避免把代发交易的 signer 当真正 creator；
- 从 create 指令账户与 signer 交集推断 creator，并处理 legacy `Create` 与被 launcher 包裹在 inner instruction 的 `CreateV2`；
- 区分 static/loaded accounts、address-table 引用数、outer/inner instruction、invoke 和 unique-program 结构；
- 统计 ComputeBudget/System/Pump 指令、部署者发出的 outer system transfers；
- 分别保留 fee payer、create user、creator 的 pre/post/delta/spend；若真正 creator 不在账户列表中，其余额明确为 null，不把不可见余额伪装成 0；
- Base58 解码四类 Pump buy discriminator，提取两个 u64 参数，并根据 Buy/ExactSolIn 语义给出 token amount 与 max SOL；
- URI scheme/host/粗粒度 provider、path/query/IPFS/raw-IP，名称/符号字符结构；
- 明确存储 metadata/dev-buy args 解码成功标记与 creator 来源。

不应把这些列全部机械塞进模型：高基数 `name`/`uri` 主要用于严格历史复用计数，主模型应优先使用长度、字符结构、provider、交易结构和 dev-buy 数值；完整 URI 本身不作为类别特征。

## 快速验证

在 `data/features/positive_intrinsic.parquet` 完整正例上：

- 15,927 / 15,927 行成功；86 列，5.69 MB；约 3,444 rows/s；四个 CreateEvent pubkey 均无缺失；
- 与官方 index 按 tx hash 一一连接 15,927 行；token address、fee payer 与 create user 均 100% 对齐官方 `tx_signer`；15,927 个 CreateEvent creator 全部解出；其中 1 个 creator 与 user 不同，恰好 100% 对齐官方 index 中唯一非空的 `creator_address`；
- metadata 15,927 / 15,927 可解；同交易 buy log 15,491 / 15,927，且其 buy args 全部可解；
- token / fee payer / create user / creator 均无缺失；费用、CU、transaction index、账户数等核心数值有非退化分布。

在历史负例 partial gzip 的前 2,000 行 smoke test：

- 2,000 / 2,000 metadata 与 CreateEvent 四 pubkey 可解；token / fee payer / create user / creator 均无缺失；8 个真正 creator 与 create user 不同、2 个 create user 与 fee payer 不同；公共 index 的 10 个非空 `creator_address` 与解出的 CreateEvent creator 100% 对齐；
- 1,920 行含 buy，1,920 行 buy args 可解；
- 约 4,264 rows/s，输出 0.50 MB。

正负 smoke 位于不同时段，以上只验证 parser 覆盖率与吞吐，不构成特征 lift 证据。真正的增益判定必须使用完整时间切分（例如 March-April train、May selection、June frozen test），并分别报告已见 creator 与冷启动 creator。

## 运行方式

仅正例：

```powershell
$env:PYTHONPATH = (Resolve-Path .tools/analytics)
& PYTHON scripts/extract_intrinsic_from_archive.py --negative-source none
```

以后在官方大流空闲后抽完整负例（不要与另一个 tar 下载并行）：

```powershell
$env:PYTHONPATH = (Resolve-Path .tools/analytics)
& PYTHON scripts/extract_intrinsic_from_archive.py --negative-source remote
```

快速复现 partial smoke：

```powershell
$env:PYTHONPATH = (Resolve-Path .tools/analytics)
& PYTHON scripts/extract_intrinsic_from_archive.py --negative-source partial `
  --max-positive-rows 2000 --max-negative-rows 2000 `
  --output-dir data/features_smoke
```

## 与公开全量 processed 特征的合并原则

若 Kaggle 公共 dataset 的 `features_all.parquet` / `index_with_features.parquet` 覆盖全量 deployment，应先以 tx hash、token、block time、label 无泄漏检查并读取其生成代码。可直接复用可追溯且 deployment-time 的列；本实现只补公共表缺失的 creator 选择、buy args、结构/URI 特征。禁止把事后价格、交易、目标钱包后续响应、按全时间标签拟合的编码混入 Part 2。

## 公共 `index_with_features.parquet` 审阅（2026-08-12）

`data/public_processed/index_with_features.parquet` 有 5,076,421 行、19 列，但其中 recurrence 列不应直接复用：

- `creator_address` 缺失 5,050,541 / 5,076,421（99.49%）；15,927 个正例仅 1 个非空；`creator_is_signer` 全表恒为 0。这是 schema 使用错误，而非“creator 大多未知”：官方 `tx_signer` 全表非空，正例也已通过 raw tx 证实 signer 是 creator。
- `creator_total_deploys` 在非空 creator 的 25,880 行上，100% 等于该 creator 在完整 Jan-Jul 表中的最终总次数（相关系数 1.0）。这是未来全窗口聚合，在部署时不可见，属于明确 leakage，必须删除。
- `tokens_in_same_slot` 若按整槽最终总数计算，会看到当前交易之后的同槽部署；需要按 `(slot, transaction_index)` 严格累计，或不用。
- `num_prior_deploys` 在非空子集多数近似历史计数，但因 creator 缺失无法覆盖总体；按 `(blockTime, blockSlot, tx hash)` 独立检查仍有 941 / 25,880 与严格前序计数不一致。应从完整 `tx_signer` 重算，而非修补此列。
- `hour_of_day` / `day_of_week` / `is_weekend` 可从 blockTime 安全重算；index 的 tx hash、token、time、slot、signer、label 可作为可靠原始键。

因此公共 index 的正确用途是避免重新下载负例 index，而不是作为获胜型 recurrence feature table。完整历史特征应以 `tx_signer`（必要时 raw creator 覆盖）按严格事件顺序重建；任何 final-count 列都不得进入 Part 2。

## 公共 activity 基线 `aleaiest/features_all.parquet` 审阅

该表不是 raw-transaction intrinsic 特征：它含 1,098,455 行（March 12 起全部 15,927 正例、训练负例 20:1 抽样、完整 June 负例）和 24 列，主要是部署者在 `timestamp < deploy_time` 的 activity 累计、近 24h/7d launch、钱包日历特征。代码位于 `external/public_aleaiest/unzipped/code/`。

**可复用部分。** `features_fast.py` 对每个 wallet 的 timestamp 排序，并用 `searchsorted(..., side="left")`；同秒 activity 被排除。`build_features.py` 在 June 保留全部负例，因此 June 指标反映真实约 1:202 prevalence；模型也显式删除 token/wallet、sample bookkeeping、deploy time/slot。可作为独立 activity baseline 或与 target-memory/intrinsic 分支做 May-only stacking，需在 Writeup 公开链接与归因。

**局限。**

1. 不是 intrinsic tx 表，无法替代本脚本的 fee/CU/dev-buy/metadata/provider 特征。
2. 公共实现没有独立 May model-selection window：March-May fit、June 一次 test；我们应在自己的 March-April / May / June 协议中重新选择模型和融合权重。
3. provider 只保留每钱包“最近 10,000”条 activity。是否有更早记录被剔除取决于截止数据集时的后续活动。实现的 `history_truncated = (pre-cutoff count >= 9999)` 无法识别“未来记录把早期历史挤出但 pre-cutoff count <9999”的情况，因而 wallet age/全历史累计是下界。优先采用明确短窗与 recency，并把此作为数据覆盖限制；不要把“最终是否达到 cap”作为模型输入。
4. `verify_truncation` 验证 timestamp 边界，但无法发现上述 snapshot-retention censoring；这不是重复跑审计能补回的数据。

**复算 June 成绩。** 852,083 行、4,195 正例、base rate 0.4923%。公开 GBDT：PR-AUC 0.07615、ROC-AUC 0.89068；最佳 June 后验 F1 仅作为诊断为 0.1613（precision 0.1223, recall 0.2367），top-4,195 overlap 618（14.73%）。Logistic PR-AUC 0.01568。GBDT PR-AUC 随月内时间从 early 0.0903 降到 mid 0.0712、late 0.0540，存在明显 drift，不能单独作为冠军解。

**互补性。** 使用 target first-buy history 严格 `< deploy_time` 分层：

- 从未被目标买过的 creator：743,374 行 / 1,414 正例，base rate 0.1902%，activity PR-AUC 0.02306；
- 已被目标买过的 creator：108,709 行 / 2,781 正例，base rate 2.5582%，activity PR-AUC 0.12441。

所以 activity 分支虽弱于 stateful target-memory 主干，却并非无用：在冷 creator 上仍约 12.1x base-rate lift；应作为 May-only 学习的 residual/cold-start 分支，而不是用 June 手调权重。完整 URI/name 不应直接高基数拟合，intrinsic provider/结构特征将补这个冷启动缺口。

## 严格历史复用的模型接口

compact Parquet 故意保留原始 `name`、`symbol`、`uri`、`creator_address` 和 `create_user_address`，供模型构造因果复用特征；这些原始高基数字符串本身不直接 one-hot。将全表按 `(block_time, slot, transaction_index, tx_hash)` 排序，对当前行只使用更早行：

- `creator_prior_deploys` / `creator_seconds_since_prior_deploy`；
- `create_user_prior_deploys` / `create_user_seconds_since_prior_deploy`；
- 标准化 `name.casefold()` 与 `symbol.casefold()` 的 prior uses；
- URI 用 `uri_host` / `uri_host_registered` 的 prior uses；完整 URI 可做 exact-prior-reuse count，但不能用全表最终 count；
- target-memory 必须按目标 first-buy 的**观测时间**严格 `< candidate block_time`，分别对真正 creator、create user/fee payer 统计；同秒目标动作不计入。

同一秒内仅有 slot/transaction index 能可靠给出先后时才允许复用；若缺 transaction index，则同秒全部排除。任何 `groupby(...).transform("count")`、完整时期最终 frequency/target encoding 都属于未来信息，不进入 Part 2。
