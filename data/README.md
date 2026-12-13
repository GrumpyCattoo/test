# 数据获取说明

数据集来自 3LC 官方“The 3LC Low-Light Detection Challenge”starter kit，
**不随仓库提交**（约 625 MB，且为第三方数据）。

获取方式（任选其一）：

## A. 通过 3LC Hub 下载（推荐，本机已验证可用）

```bash
pip install 3lc
3lc login          # 粘贴 account.3lc.ai/api-key 页面的 API Key
3lc service        # 保持前台运行，供 Hub 访问本地数据
```

浏览器打开 <https://hub.3lc.ai> → 进入 **Kaggle Competition** 相关插件/数据集页面 →
下载 starter kit（导出为 zip），解压后得到 `images/`、`labels/`、`sample_submission.csv`、`dataset.yaml`。

> 本机 Hub 插件商店未上架 Kaggle Competition 插件（11 个基础上架插件中无此项，
> 见 README 第 10 节），因此实际使用的是直接从竞赛页下载的 starter kit 压缩包，
> 内容与插件输出一致（5910/733/715 张）。

## B. 从竞赛页面直接下载

3LC 竞赛页（Kaggle Competition：the 3lc low light detection challenge）→ Data 标签页 →
下载提供的 starter kit 压缩包。

## 解压后的目录结构

```
the-3lc-low-light-detection-challenge-v3/
├── dataset.yaml
├── images/{train,val,test}/
├── labels/{train,val}/        # test 无标签
└── sample_submission.csv      # 715 行，格式 id,image_id,prediction_string
```

`images/val` 共 733 张，全部带标签（`labels/val` 与之一一对应，无缺失）。
