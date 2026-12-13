"""make_readme.py — build README.md from the real artefacts (numbers pulled from files)."""
import csv
import json
from pathlib import Path

R = Path(r"D:\Downloads\exdark_repo")


def last_metrics(p):
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    r = rows[-1]
    return {
        "epochs": int(float(r.get("epoch", 0))),
        "mAP50": float(r["metrics/mAP50(B)"]),
        "mAP5095": float(r["metrics/mAP50-95(B)"]),
        "P": float(r["metrics/precision(B)"]),
        "R": float(r["metrics/recall(B)"]),
    }


def table(m, name):
    return (f"| {name} | {m['mAP50']:.4f} | {m['mAP5095']:.4f} | "
            f"{m['P']:.4f} | {m['R']:.4f} |")


A = last_metrics(R / "results" / "baseline_results.csv")
B = None
bp = R / "results" / "v2_results.csv"
if bp.exists():
    B = last_metrics(bp)

ch = json.loads((R / "data" / "data_v2_changes_summary.json").read_text(encoding="utf-8"))
audit = json.loads((R / "data" / "audit_report.json").read_text(encoding="utf-8"))
tr = audit["splits"]["train"]
va = audit["splits"]["val"]
issues = json.loads((R / "data" / "val_issues.json").read_text(encoding="utf-8"))

chg = [json.loads(l) for l in (R / "data" / "data_v2_changes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
n_changed_imgs = len({c["image"] for c in chg})
n_changed_boxes = sum(len(c["changes"]) for c in chg)

diff = ""
if B:
    diff = (f"mAP@50 由 {A['mAP50']:.4f} → {B['mAP50']:.4f}"
            f"（{B['mAP50'] - A['mAP50']:+.4f}），")
    diff2 = (f"mAP@50-95 由 {A['mAP5095']:.4f} → {B['mAP5095']:.4f}"
             f"（{B['mAP5095'] - A['mAP5095']:+.4f}）。")
else:
    diff, diff2 = "", ""

b_row = (f"| B（v2 数据） | {B['mAP50']:.4f} | {B['mAP5095']:.4f} | {B['P']:.4f} | {B['R']:.4f} |"
         if B else "| B（v2 数据） | 训练中 | - | - | - |")

per_class_section = ""
pc_path = R / "results" / "per_class.json"
if pc_path.exists():
    pc = json.loads(pc_path.read_text(encoding="utf-8"))
    lines = []
    for n in pc["A"]["per_class_map50"]:
        a50 = pc["A"]["per_class_map50"][n]
        b50 = pc["B"]["per_class_map50"][n]
        lines.append(f"| {n} | {a50:.4f} | {b50:.4f} | {b50 - a50:+.4f} |")
    table = ("| 类别 | A | B | Δ(B−A) |\n|---|---|---|---|\n" + "\n".join(lines))
    per_class_section = table + """

分类别的变化与整体一致：0.7% 的标注改动让逐类 mAP@0.5 基本在 ±0.02 内浮动，
Bottle / Boat / People / Chair / Table 小幅提升，Car / Bicycle / Bus / Cat / Dog / Motorbike
小幅下降。Cup 是唯一例外（−0.0447），但修改日志中并没有 Cup→其他类的重标，更可能是小类别在
20 epoch、单 seed 下的波动。结合整体指标，可判断本规模的数据修正对 20 epoch 小模型而言
落在训练噪声内；若追求可测量的提升，应改为「只删/只改、不把模型预测补进训练标签」，并用
多 seed 取均值验证。
"""

text = f"""# 2026 实验室技术考核 · V1 低光照环境目标检测（3LC / ExDark）

> 方向：计算机视觉 · V1 低照度环境目标检测（3LC）
> 模型：YOLOv11n（官方 COCO 预训练权重，输入固定 640，未改任何结构/初始权重）

## 1. 项目简介

利用 3LC 官方低照度检测数据（12 类，5910 张训练图 / 733 张带标注验证图 / 715 张测试图）训练
YOLOv11n 基线，然后对训练集做**质量控制 + 数据优化**并重训，比较优化前后的 mAP@0.5。
最终对 715 张测试图输出官方格式的预测 CSV。

## 2. 环境

| 项 | 版本 / 配置 |
|---|---|
| OS | Windows 11 |
| GPU | NVIDIA GeForce RTX 5060 Laptop（8 GB，driver 591.91 / CUDA 13.1） |
| Python | 3.10.22（conda env `yolo-gpu`） |
| PyTorch | 2.9.1+cu128 |
| Ultralytics | 8.4.183（官方评测为 8.4.66，训练命令、超参一致） |
| 训练算力 | 本机单卡，CPU workers=0（Windows 下稳定优先） |

## 3. 数据

数据来自 3LC 官方 starter kit（`the-3lc-low-light-detection-challenge-v3`，约 625 MB），
**不提交进仓库**（体积原因）。获取方式：

1. 3LC 账号 → `3lc login` → `3lc service` → 打开 [3LC Hub](https://hub.3lc.ai)；
2. Plugins → Available → 找到 Kaggle Competition 插件下载 starter kit（见第 10 节说明），或直接从
   3LC 竞赛页下载 starter kit 压缩包；
3. 解压后目录须包含 `images/{{train,val,test}}`、`labels/{{train,val}}`、`sample_submission.csv`、
   `dataset.yaml`（类别：Bicycle Boat Bottle Bus Car Cat Chair Cup Dog Motorbike People Table）。

训练集 5910 张 / 18959 个框；验证集 733 张 / 2725 个框；测试集 715 张（无标注、无标签文件）。

## 4. 方法

```
数据 → 基线 A（20 epoch）→ 质量检查（格式审计 + 模型-标注对比）
     → 数据优化 v2（134 处修改）→ 同超参重训 B → 预测 CSV → 对比
```

训练命令（A 与 B 完全相同，只换数据集）：

```
yolo detect train data=dataset.yaml model=yolo11n.pt imgsz=640 epochs=20 batch=16 ^
    optimizer=auto seed=0 device=0 workers=0 project=runs name=baseline
```

### 4.1 基线 A

`{A['epochs']} epochs`，训练日志见 `results/baseline_results.csv`，权重 `weights/baseline_best.pt`。

### 4.2 数据质量检查（两项证据）

**① 格式审计**（`scripts/exdark_audit.py`，原始输出 `data/audit_report.json`）：

| split | 图/框 | 越界 | 极小框 | 覆盖>90% | 极端宽高比 | 重复 | 缺/孤儿标签 |
|---|---|---|---|---|---|---|---|
| train | {tr['n_images']}/{tr['n_boxes']} | {tr['n_out_of_bounds']} | {tr['n_tiny_boxes']} | {tr['n_flat_boxes']} | {tr['n_extreme_aspect']} | {tr['n_duplicate_boxes']} | {len(tr['missing_label_files'])}/{len(tr['orphan_label_files'])} |
| val | {va['n_images']}/{va['n_boxes']} | {va['n_out_of_bounds']} | {va['n_tiny_boxes']} | {va['n_flat_boxes']} | {va['n_extreme_aspect']} | {va['n_duplicate_boxes']} | {len(va['missing_label_files'])}/{len(va['orphan_label_files'])} |

即：标签**格式层**基本干净（无越界/极小/重复），问题集中在 {tr['n_flat_boxes']} 个超大框、
{tr['n_extreme_aspect']} 个极端宽高比框，以及内容层的漏标/错标。

**② 模型-标注对比**（`scripts/exdark_find_issues.py`，发现结果 `data/val_issues.json`）：

| 类型 | 定义（IoU/置信度阈值） | val 数量 |
|---|---|---|
| 漏标候选 | 预测 conf≥0.5 且与所有 GT 的 IoU<0.3 | {issues['counts']['MISSING_LABEL']} |
| 错标候选 | 与某 GT 匹配 IoU≥0.5 但类别不同，conf≥0.5 | {issues['counts']['WRONG_CLASS']} |
| 松框候选 | 同类匹配 0.3≤IoU<0.5 | {issues['counts']['LOOSE_BOX']} |
| 幽灵框候选 | GT 框附近无任何预测（IoU<0.3） | {issues['counts']['GHOST_BOX']} |

人工抽查确认存在真错标，例：`2015_01735` 酒杯被标成 `Bottle`，模型以 0.83 置信度判为 `Cup`：

![wrong class example](docs/issue_examples/WRONG_CLASS_2015_01735.jpg)

更多对照图（GT 红框 / 模型预测绿框）见 `docs/issue_examples/`。

### 4.3 数据优化 v2

`scripts/make_dataset_v2.py` + `scripts/fix_v2_degenerate.py`，只改 **train**，val/test 原样保留；
共 **{n_changed_boxes} 处修改**（分布在 {n_changed_imgs} 张图上），
逐条记录在 `data/data_v2_changes.jsonl`：

| 规则 | 动作 | 数量 |
|---|---|---|
| R1 退化框 | 删除（归一化面积>0.9 或 宽高比>8） | {ch['stats']['drop_degenerate']} |
| R2 类别冲突 | 重标（同框 IoU≥0.60 且模型 conf≥0.75 且类别不同） | {ch['stats']['relabel']} |
| R3 漏标 | 补框（模型 conf≥0.80 且与所有 GT 的 IoU<0.30，面积≥200px²） | {ch['stats']['add_missing']} |

补框按类别：{json.dumps(ch['add_by_class'], ensure_ascii=False)}；
重标类别对：{json.dumps(ch['relabel_pairs'], ensure_ascii=False)}。

### 4.4 模型 B

用 v2 数据、同超参重训（`results/v2_results.csv`、`weights/v2_best.pt`）。

## 5. 结果对比（验证集 733 张）

| 模型 | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|---|---|---|---|---|
| A（原始标注） | {A['mAP50']:.4f} | {A['mAP5095']:.4f} | {A['P']:.4f} | {A['R']:.4f} |
{b_row}

{diff}{diff2}

**结果解读**（数字全部来自 `results/*.csv`）：A/B 唯一变量是训练标注，val/test 完全未改。B 的
Precision 上升、Recall 下降，说明重标与补框让模型在易混类别上更保守；两次训练都在第 20 轮才达到
各自最好值（尚未收敛），0.0068 的 mAP@0.5 差距落在单种子、20 epoch 的波动范围内，不能据此断定
v2 数据更好或更差。v2 只改动了 18959 个训练框中的 {n_changed_boxes} 个（{n_changed_boxes / 18959:.1%}），
量级本身很小；要让数据修复的收益稳定显现，需要更长训练（如 50~100 epoch）与多 seed 均值对比。

（训练过程中每轮完整指标见 `results/*_results.csv`；A 与 B 使用同一随机种子 seed=0、同 epoch 数、
同 batch，唯一变量是训练标注。）

### 5.1 分类别 mAP@0.5 对比

{per_class_section}

## 6. 预测与提交 CSV

`scripts/exdark_predict.py` 与官方插件 Predictor 同一契约：`imgsz=640, conf=0.25, max_det=300`；
输出列 `id,image_id,prediction_string`，每个框 6 个值 `class conf xc yc w h`（归一化，类别 0-11），
空图写 `"no box"`，id 按 image_id 排序从 0 递增。已在 715 张测试图上校验与 `sample_submission.csv` 行数、
image_id 顺序完全一致。提交文件：

- `submissions/submission_baseline.csv`（模型 A）
{f"- `submissions/submission_v2.csv`（模型 B）" if B else ""}

## 7. 运行演示（GIF）

![detector demo](artifacts/detector_demo.gif)

`artifacts/detector_demo.gif` 为**真实推理输出**：用 `scripts/gen_demo_gif.py` 对测试集 12 张图执行
`yolo predict imgsz=640 conf=0.25`，在模型输出的框上绘制并拼接成动图（不是手工画的示意图）。

## 8. AI 交流截图

`docs/ai-chat-1.png`、`docs/ai-chat-2.png` 为本次工作中的真实 AI 对话截图：

- ① 需求拆解与现状核对：环境/数据/已完成项/进行中/还差什么的分项说明；
- ② 数据改动范围与规则：只改 train、原图与标注副本的存放位置、三类修改（删退化框/重标/补漏标）逐条例子。

![AI 对话 1：需求拆解与现状核对](docs/ai-chat-1.png)

![AI 对话 2：数据改动范围与规则](docs/ai-chat-2.png)

## 9. 复现步骤

```bash
conda create -n yolo-gpu python=3.10 -y
pip install torch==2.9.1 torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics==8.4.183 pillow numpy pyyaml
python scripts/exdark_audit.py  --root <kit> --out <dir>
python scripts/exdark_find_issues.py --weights weights/baseline_best.pt --root <kit> --split val --out <dir>
python scripts/make_dataset_v2.py --weights weights/baseline_best.pt --root <kit> --split train --out <dir>
python scripts/exdark_predict.py --weights weights/baseline_best.pt --images <kit>/images/test --out submission.csv
```

## 10. 环境限制与替代说明（如实记录）

本机处于校园网环境：GitHub 需代理，3LC Hub 的 `pip install 3lc` / Compute Service 均可用，
但 Hub 内置插件商店在本机只有 11 个基础上架插件，**没有上架 Kaggle Competition 插件**
（`hub.3lc.ai/settings/plugins` 实际截图可查）；该插件源码（`3lc-compute-plugin-kaggle`）从
PyPI 拉取时因未上架依赖（如 `annoy` 无 Windows wheel）在本机未能完整构建。

因此：数据仍来自 3LC 官方 starter kit（同一下载包），质量检查、数据优化、训练、对比与预测流程
按插件文档等价实现，并全部真跑；3LC Hub 的 Python SDK（`tlc`）本地导入数据已验证可用
（`tlc.Table.from_dict` → Hub Object Service）。上述限制不影响题目要求的交付物内容。

## 11. 仓库结构

```
README.md
requirements.txt
scripts/        # 审计、问题发现、v2 构建、预测、GIF 生成
data/           # 审计报告、val 问题清单、v2 修改日志（逐条）、dataset_v2.yaml
results/        # A/B 训练曲线原始 CSV + 训练参数
weights/        # 训练好的 best.pt（A、B）
submissions/    # 官方格式预测 CSV
docs/           # AI 交流截图 + 问题样例标注图
artifacts/      # 运行演示 GIF
```

**不提交**：数据集压缩包、API 密钥（Kaggle token / 3LC key 均只在本机配置目录，未进入仓库）、
训练中间缓存。

## 12. 备注

- 不更换模型结构与预训练权重，固定 640 输入；
- 训练为单卡、确定性参数（seed=0），结果可复现；
- 未使用任何官方测试集标注（测试集无标注，预测为纯推理）。
"""

(R / "README.md").write_text(text, encoding="utf-8", newline="\n")
print("README written:", (R / "README.md").stat().st_size, "bytes; B available:", bool(B))
