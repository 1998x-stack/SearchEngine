# SearchEngine

Search engine internals in Chinese: 94 runnable topics in 7 parts, each topic a runnable example plus a lecture note · 搜索引擎原理中文课程：7 大部分、23 章、94 个主题，每个主题一对可运行示例与讲义

[![Docs](https://img.shields.io/badge/docs-1998x--stack.github.io-blue)](https://1998x-stack.github.io/SearchEngine/)
[![License](https://img.shields.io/badge/licence-未声明-lightgrey)](#license)

> In one line: for readers who want to learn search engines in Chinese — 94 topics, each one a numpy example that runs offline plus a lecture note. No corpus download, no framework, no GPU.

[Online course site (tree navigation)](https://1998x-stack.github.io/SearchEngine/) · [Book PDF](SearchEngineBook.pdf) · [Topic catalogue](docs/superpowers/catalog.md) · [Verification script](scripts/verify_all.sh) · [中文 README](README.md)

## Quick start

Requirements: Python 3 (the environment recorded in this repository is Python 3.9.6 + numpy 2.0.2, see the [implementation plan](docs/superpowers/plans/2026-08-17-search-engine-code-docs-enhancement.md)). The writing constraint is that an example may import only `numpy` and `matplotlib` (see the [design spec](docs/superpowers/specs/2026-08-17-search-engine-code-docs-enhancement-design.md)); what the 94 topic scripts actually import is `numpy` plus the standard library, so no GPU, dataset or web service is involved.

```bash
# numpy is the only third-party dependency; matplotlib is allowed but unused by the current examples
python3 -m pip install numpy
```

Every topic runs on its own; the path is exactly the path shown in the [full topic index](#full-topic-index):

```bash
python3 "<topic>.py"

# for example: 2.1.1 binary classification
python3 "2_第二部分_机器学习基础/2.1_机器学习任务/00_2.1.1_二分类任务.py"
```

Expected output (gradient descent pushes the cross-entropy loss down, then three points are scored):

```text
二分类任务 (Binary Classification) Demo
初始loss=0.6931, 最终loss=0.4380
  特征 (0, 0) -> 预测概率 0.458
  特征 (1.5, 1.5) -> 预测概率 0.837
  特征 (0.5, 2.5) -> 预测概率 0.797
```

## Why this exists

Search engine write-ups usually keep the conclusions and either show a snippet or assume you already have a real index. Here every topic is a self-contained pair of files: a `.py` example that runs on `numpy` alone, and a `.md` lecture note that ends with how to run that example and what it demonstrates. The list of 94 topics is pinned in [docs/superpowers/catalog.md](docs/superpowers/catalog.md), and `scripts/verify_all.sh` compares that list with the file set on disk and then executes every example — so "all 94 topics exist and all of them run" is a mechanically checkable claim, not a self-description.

## What it does

- **7 parts, 23 chapters, 94 topics**: search engine basics and evaluation metrics; machine learning basics (tasks / offline metrics / NLP training); what decides user experience (relevance, content quality, freshness, locality, personalisation and CTR); query processing and text understanding (segmentation and NER, term weighting, category recognition, intent recognition, query rewriting); retrieval (text / vector / offline); ranking (features and training methods for fusion models); query suggestion (scenarios / recall / ranking).
- **Three files per topic**: `xx.py` runnable example, `xx.md` lecture note (whose body closes with a "代码示例 (Code Example)" section), `xx.html` site page. All three exist for all 94 topics.
- **A navigation site with no build step**: `index.html` in the root groups the tree by the 7 parts, styled by `style.css`. Open `index.html` locally, or use the [online course site](https://1998x-stack.github.io/SearchEngine/).
- **Full book PDF**: [SearchEngineBook.pdf](SearchEngineBook.pdf).
- **Mechanical verification**: `scripts/verify_all.sh` reads the topic catalogue, compares the expected and the actual path sets, then executes each example. A missing file, an extra file, a failed enumeration or a failing example never prints `ALL OK`; the regression tests are in [scripts/test_verify_all.py](scripts/test_verify_all.py).

## Course structure

| Part | Chapters | Topics |
|---|---|---|
| [1_第一部分_搜索引擎基础](1_第一部分_搜索引擎基础/) | 1.1 搜索引擎技术概要; 1.2 搜索引擎的评价指标 | 8 |
| [2_第二部分_机器学习基础](2_第二部分_机器学习基础/) | 2.1 机器学习任务; 2.2 离线评价指标; 2.3 NLP 模型的训练 | 13 |
| [3_第三部分_什么决定用户体验？](3_第三部分_什么决定用户体验？/) | 3.1 相关性; 3.2 内容质量; 3.3 时效性; 3.4 地域性; 3.5 个性化与点击率预估 | 22 |
| [4_第四部分_查询词处理与文本理解](4_第四部分_查询词处理与文本理解/) | 4.1 分词与命名实体识别; 4.2 词权重; 4.3 类目识别; 4.4 意图识别; 4.5 查询词改写 | 19 |
| [5_第五部分_召回](5_第五部分_召回/) | 5.1 文本召回; 5.2 向量召回; 5.3 离线召回 | 12 |
| [6_第六部分_排序](6_第六部分_排序/) | 6.1 排序的基本原理; 6.2 训练融合模型的方法 | 8 |
| [7_第七部分_查询词推荐](7_第七部分_查询词推荐/) | 7.1 查询词推荐的场景; 7.2 查询词推荐的召回; 7.3 查询词推荐的排序 | 12 |

A part is a directory, a chapter is one level below it, and the topic files sit in the chapter directory:

```text
7_第七部分_查询词推荐/
└── 7.2_查询词推荐的召回/
    ├── 00_7.2.1_SUG_召回.py
    ├── 00_7.2.1_SUG_召回.md
    └── 00_7.2.1_SUG_召回.html
```

The root also holds: `index.html` / `style.css` (the navigation site), `SearchEngineBook.pdf` (the whole book), `docs/superpowers/catalog.md` (the 94-topic catalogue), `scripts/verify_all.sh` with `scripts/test_verify_all.py` (verification and its regression tests), and `main.py` (the early directory/README generator, see the next section).

Read in order 1 → 7; the last topic of most chapters is a knowledge summary you can skim first.

## Full topic index

### 1_第一部分_搜索引擎基础

#### 1_第一部分_搜索引擎基础/1.1_搜索引擎技术概要

- [00_1.1.1_基本概念](./1_第一部分_搜索引擎基础/1.1_搜索引擎技术概要/00_1.1.1_基本概念.py) · [notes](./1_第一部分_搜索引擎基础/1.1_搜索引擎技术概要/00_1.1.1_基本概念.md)
- [01_1.1.2_什么决定用户满意度？](./1_第一部分_搜索引擎基础/1.1_搜索引擎技术概要/01_1.1.2_什么决定用户满意度？.py) · [notes](./1_第一部分_搜索引擎基础/1.1_搜索引擎技术概要/01_1.1.2_什么决定用户满意度？.md)
- [02_1.1.3_搜索引擎链路](./1_第一部分_搜索引擎基础/1.1_搜索引擎技术概要/02_1.1.3_搜索引擎链路.py) · [notes](./1_第一部分_搜索引擎基础/1.1_搜索引擎技术概要/02_1.1.3_搜索引擎链路.md)
- [03_1.1.4_知识点小结](./1_第一部分_搜索引擎基础/1.1_搜索引擎技术概要/03_1.1.4_知识点小结.py) · [notes](./1_第一部分_搜索引擎基础/1.1_搜索引擎技术概要/03_1.1.4_知识点小结.md)

#### 1_第一部分_搜索引擎基础/1.2_搜索引擎的评价指标

- [00_1.2.1_用户规模与留存指标](./1_第一部分_搜索引擎基础/1.2_搜索引擎的评价指标/00_1.2.1_用户规模与留存指标.py) · [notes](./1_第一部分_搜索引擎基础/1.2_搜索引擎的评价指标/00_1.2.1_用户规模与留存指标.md)
- [02_1.2.2_中间过程指标](./1_第一部分_搜索引擎基础/1.2_搜索引擎的评价指标/02_1.2.2_中间过程指标.py) · [notes](./1_第一部分_搜索引擎基础/1.2_搜索引擎的评价指标/02_1.2.2_中间过程指标.md)
- [03_1.2.3_人工体验评估](./1_第一部分_搜索引擎基础/1.2_搜索引擎的评价指标/03_1.2.3_人工体验评估.py) · [notes](./1_第一部分_搜索引擎基础/1.2_搜索引擎的评价指标/03_1.2.3_人工体验评估.md)
- [04_1.2.4_知识点小结](./1_第一部分_搜索引擎基础/1.2_搜索引擎的评价指标/04_1.2.4_知识点小结.py) · [notes](./1_第一部分_搜索引擎基础/1.2_搜索引擎的评价指标/04_1.2.4_知识点小结.md)
- 1.2.1.1_用户规模、1.2.1.2_用户留存: no example or notes file exists.

### 2_第二部分_机器学习基础

#### 2_第二部分_机器学习基础/2.1_机器学习任务

- [00_2.1.1_二分类任务](./2_第二部分_机器学习基础/2.1_机器学习任务/00_2.1.1_二分类任务.py) · [notes](./2_第二部分_机器学习基础/2.1_机器学习任务/00_2.1.1_二分类任务.md)
- [01_2.1.2_多分类任务](./2_第二部分_机器学习基础/2.1_机器学习任务/01_2.1.2_多分类任务.py) · [notes](./2_第二部分_机器学习基础/2.1_机器学习任务/01_2.1.2_多分类任务.md)
- [02_2.1.3_回归任务](./2_第二部分_机器学习基础/2.1_机器学习任务/02_2.1.3_回归任务.py) · [notes](./2_第二部分_机器学习基础/2.1_机器学习任务/02_2.1.3_回归任务.md)
- [03_2.1.4_排序任务](./2_第二部分_机器学习基础/2.1_机器学习任务/03_2.1.4_排序任务.py) · [notes](./2_第二部分_机器学习基础/2.1_机器学习任务/03_2.1.4_排序任务.md)
- [04_2.1.5_知识点小结](./2_第二部分_机器学习基础/2.1_机器学习任务/04_2.1.5_知识点小结.py) · [notes](./2_第二部分_机器学习基础/2.1_机器学习任务/04_2.1.5_知识点小结.md)

#### 2_第二部分_机器学习基础/2.2_离线评价指标

- [00_2.2.1_pointwise_评价指标](./2_第二部分_机器学习基础/2.2_离线评价指标/00_2.2.1_pointwise_评价指标.py) · [notes](./2_第二部分_机器学习基础/2.2_离线评价指标/00_2.2.1_pointwise_评价指标.md)
- [01_2.2.2_pairwise_评价指标](./2_第二部分_机器学习基础/2.2_离线评价指标/01_2.2.2_pairwise_评价指标.py) · [notes](./2_第二部分_机器学习基础/2.2_离线评价指标/01_2.2.2_pairwise_评价指标.md)
- [02_2.2.3_listwise_评价指标](./2_第二部分_机器学习基础/2.2_离线评价指标/02_2.2.3_listwise_评价指标.py) · [notes](./2_第二部分_机器学习基础/2.2_离线评价指标/02_2.2.3_listwise_评价指标.md)
- [03_2.2.4_知识点小结](./2_第二部分_机器学习基础/2.2_离线评价指标/03_2.2.4_知识点小结.py) · [notes](./2_第二部分_机器学习基础/2.2_离线评价指标/03_2.2.4_知识点小结.md)

#### 2_第二部分_机器学习基础/2.3_NLP模型的训练

- [00_2.3.1_预训练任务](./2_第二部分_机器学习基础/2.3_NLP模型的训练/00_2.3.1_预训练任务.py) · [notes](./2_第二部分_机器学习基础/2.3_NLP模型的训练/00_2.3.1_预训练任务.md)
- [01_2.3.2_后预训练](./2_第二部分_机器学习基础/2.3_NLP模型的训练/01_2.3.2_后预训练.py) · [notes](./2_第二部分_机器学习基础/2.3_NLP模型的训练/01_2.3.2_后预训练.md)
- [02_2.3.3_微调](./2_第二部分_机器学习基础/2.3_NLP模型的训练/02_2.3.3_微调.py) · [notes](./2_第二部分_机器学习基础/2.3_NLP模型的训练/02_2.3.3_微调.md)
- [03_2.3.4_蒸馏](./2_第二部分_机器学习基础/2.3_NLP模型的训练/03_2.3.4_蒸馏.py) · [notes](./2_第二部分_机器学习基础/2.3_NLP模型的训练/03_2.3.4_蒸馏.md)

### 3_第三部分_什么决定用户体验？

#### 3_第三部分_什么决定用户体验？/3.1_相关性

- [00_3.1.1_相关性的定义与分档](./3_第三部分_什么决定用户体验？/3.1_相关性/00_3.1.1_相关性的定义与分档.py) · [notes](./3_第三部分_什么决定用户体验？/3.1_相关性/00_3.1.1_相关性的定义与分档.md)
- [01_3.1.2_文本匹配分数](./3_第三部分_什么决定用户体验？/3.1_相关性/01_3.1.2_文本匹配分数.py) · [notes](./3_第三部分_什么决定用户体验？/3.1_相关性/01_3.1.2_文本匹配分数.md)
- [02_3.1.3_相关性_BERT_模型](./3_第三部分_什么决定用户体验？/3.1_相关性/02_3.1.3_相关性_BERT_模型.py) · [notes](./3_第三部分_什么决定用户体验？/3.1_相关性/02_3.1.3_相关性_BERT_模型.md)
- [03_3.1.4_相关性模型的训练](./3_第三部分_什么决定用户体验？/3.1_相关性/03_3.1.4_相关性模型的训练.py) · [notes](./3_第三部分_什么决定用户体验？/3.1_相关性/03_3.1.4_相关性模型的训练.md)
- [04_3.1.5_知识点小结](./3_第三部分_什么决定用户体验？/3.1_相关性/04_3.1.5_知识点小结.py) · [notes](./3_第三部分_什么决定用户体验？/3.1_相关性/04_3.1.5_知识点小结.md)

#### 3_第三部分_什么决定用户体验？/3.2_内容质量

- [00_3.2.1_EAT_分数](./3_第三部分_什么决定用户体验？/3.2_内容质量/00_3.2.1_EAT_分数.py) · [notes](./3_第三部分_什么决定用户体验？/3.2_内容质量/00_3.2.1_EAT_分数.md)
- [01_3.2.2_文本质量](./3_第三部分_什么决定用户体验？/3.2_内容质量/01_3.2.2_文本质量.py) · [notes](./3_第三部分_什么决定用户体验？/3.2_内容质量/01_3.2.2_文本质量.md)
- [02_3.2.3_图片质量](./3_第三部分_什么决定用户体验？/3.2_内容质量/02_3.2.3_图片质量.py) · [notes](./3_第三部分_什么决定用户体验？/3.2_内容质量/02_3.2.3_图片质量.md)

#### 3_第三部分_什么决定用户体验？/3.3_时效性

- [00_3.3.1_查询词时效性意图分类](./3_第三部分_什么决定用户体验？/3.3_时效性/00_3.3.1_查询词时效性意图分类.py) · [notes](./3_第三部分_什么决定用户体验？/3.3_时效性/00_3.3.1_查询词时效性意图分类.md)
- [01_3.3.2_时效性数据](./3_第三部分_什么决定用户体验？/3.3_时效性/01_3.3.2_时效性数据.py) · [notes](./3_第三部分_什么决定用户体验？/3.3_时效性/01_3.3.2_时效性数据.md)
- [02_3.3.3_下游链路的承接](./3_第三部分_什么决定用户体验？/3.3_时效性/02_3.3.3_下游链路的承接.py) · [notes](./3_第三部分_什么决定用户体验？/3.3_时效性/02_3.3.3_下游链路的承接.md)
- [03_3.3.4_知识点小结](./3_第三部分_什么决定用户体验？/3.3_时效性/03_3.3.4_知识点小结.py) · [notes](./3_第三部分_什么决定用户体验？/3.3_时效性/03_3.3.4_知识点小结.md)

#### 3_第三部分_什么决定用户体验？/3.4_地域性

- [00_3.4.1_POI_识别](./3_第三部分_什么决定用户体验？/3.4_地域性/00_3.4.1_POI_识别.py) · [notes](./3_第三部分_什么决定用户体验？/3.4_地域性/00_3.4.1_POI_识别.md)
- [01_3.4.2_查询词处理](./3_第三部分_什么决定用户体验？/3.4_地域性/01_3.4.2_查询词处理.py) · [notes](./3_第三部分_什么决定用户体验？/3.4_地域性/01_3.4.2_查询词处理.md)
- [02_3.4.3_召回](./3_第三部分_什么决定用户体验？/3.4_地域性/02_3.4.3_召回.py) · [notes](./3_第三部分_什么决定用户体验？/3.4_地域性/02_3.4.3_召回.md)
- [03_3.4.4_排序](./3_第三部分_什么决定用户体验？/3.4_地域性/03_3.4.4_排序.py) · [notes](./3_第三部分_什么决定用户体验？/3.4_地域性/03_3.4.4_排序.md)
- [04_3.4.5_实验结果](./3_第三部分_什么决定用户体验？/3.4_地域性/04_3.4.5_实验结果.py) · [notes](./3_第三部分_什么决定用户体验？/3.4_地域性/04_3.4.5_实验结果.md)

#### 3_第三部分_什么决定用户体验？/3.5_个性化与点击率预估

- [00_3.5.1_特征](./3_第三部分_什么决定用户体验？/3.5_个性化与点击率预估/00_3.5.1_特征.py) · [notes](./3_第三部分_什么决定用户体验？/3.5_个性化与点击率预估/00_3.5.1_特征.md)
- [01_3.5.2_精排点击率模型](./3_第三部分_什么决定用户体验？/3.5_个性化与点击率预估/01_3.5.2_精排点击率模型.py) · [notes](./3_第三部分_什么决定用户体验？/3.5_个性化与点击率预估/01_3.5.2_精排点击率模型.md)
- [02_3.5.3_粗排点击率模型](./3_第三部分_什么决定用户体验？/3.5_个性化与点击率预估/02_3.5.3_粗排点击率模型.py) · [notes](./3_第三部分_什么决定用户体验？/3.5_个性化与点击率预估/02_3.5.3_粗排点击率模型.md)
- [03_3.5.4_模型训练](./3_第三部分_什么决定用户体验？/3.5_个性化与点击率预估/03_3.5.4_模型训练.py) · [notes](./3_第三部分_什么决定用户体验？/3.5_个性化与点击率预估/03_3.5.4_模型训练.md)
- [04_3.5.5_知识点小结](./3_第三部分_什么决定用户体验？/3.5_个性化与点击率预估/04_3.5.5_知识点小结.py) · [notes](./3_第三部分_什么决定用户体验？/3.5_个性化与点击率预估/04_3.5.5_知识点小结.md)

### 4_第四部分_查询词处理与文本理解

#### 4_第四部分_查询词处理与文本理解/4.1_分词与命名实体识别

- [00_4.1.1_基于词典的分词方法](./4_第四部分_查询词处理与文本理解/4.1_分词与命名实体识别/00_4.1.1_基于词典的分词方法.py) · [notes](./4_第四部分_查询词处理与文本理解/4.1_分词与命名实体识别/00_4.1.1_基于词典的分词方法.md)
- [01_4.1.2_词典的构造](./4_第四部分_查询词处理与文本理解/4.1_分词与命名实体识别/01_4.1.2_词典的构造.py) · [notes](./4_第四部分_查询词处理与文本理解/4.1_分词与命名实体识别/01_4.1.2_词典的构造.md)
- [02_4.1.3_基于深度学习的分词方法](./4_第四部分_查询词处理与文本理解/4.1_分词与命名实体识别/02_4.1.3_基于深度学习的分词方法.py) · [notes](./4_第四部分_查询词处理与文本理解/4.1_分词与命名实体识别/02_4.1.3_基于深度学习的分词方法.md)
- [03_4.1.4_命名实体识别](./4_第四部分_查询词处理与文本理解/4.1_分词与命名实体识别/03_4.1.4_命名实体识别.py) · [notes](./4_第四部分_查询词处理与文本理解/4.1_分词与命名实体识别/03_4.1.4_命名实体识别.md)
- [04_4.1.5_评价指标](./4_第四部分_查询词处理与文本理解/4.1_分词与命名实体识别/04_4.1.5_评价指标.py) · [notes](./4_第四部分_查询词处理与文本理解/4.1_分词与命名实体识别/04_4.1.5_评价指标.md)
- [05_4.1.6_知识点小结](./4_第四部分_查询词处理与文本理解/4.1_分词与命名实体识别/05_4.1.6_知识点小结.py) · [notes](./4_第四部分_查询词处理与文本理解/4.1_分词与命名实体识别/05_4.1.6_知识点小结.md)

#### 4_第四部分_查询词处理与文本理解/4.2_词权重

- [00_4.2.1_词权重的定义与标注方法](./4_第四部分_查询词处理与文本理解/4.2_词权重/00_4.2.1_词权重的定义与标注方法.py) · [notes](./4_第四部分_查询词处理与文本理解/4.2_词权重/00_4.2.1_词权重的定义与标注方法.md)
- [01_4.2.2_基于注意力机制的方法](./4_第四部分_查询词处理与文本理解/4.2_词权重/01_4.2.2_基于注意力机制的方法.py) · [notes](./4_第四部分_查询词处理与文本理解/4.2_词权重/01_4.2.2_基于注意力机制的方法.md)
- [02_4.2.3_知识点小结](./4_第四部分_查询词处理与文本理解/4.2_词权重/02_4.2.3_知识点小结.py) · [notes](./4_第四部分_查询词处理与文本理解/4.2_词权重/02_4.2.3_知识点小结.md)

#### 4_第四部分_查询词处理与文本理解/4.3_类目识别

- [00_4.3.1_多标签分类模型](./4_第四部分_查询词处理与文本理解/4.3_类目识别/00_4.3.1_多标签分类模型.py) · [notes](./4_第四部分_查询词处理与文本理解/4.3_类目识别/00_4.3.1_多标签分类模型.md)
- [01_4.3.2_离线评价指标](./4_第四部分_查询词处理与文本理解/4.3_类目识别/01_4.3.2_离线评价指标.py) · [notes](./4_第四部分_查询词处理与文本理解/4.3_类目识别/01_4.3.2_离线评价指标.md)
- [02_4.3.3_知识点小结](./4_第四部分_查询词处理与文本理解/4.3_类目识别/02_4.3.3_知识点小结.py) · [notes](./4_第四部分_查询词处理与文本理解/4.3_类目识别/02_4.3.3_知识点小结.md)

#### 4_第四部分_查询词处理与文本理解/4.4_意图识别

- [00_4.4.1_影响下游链路调用的意图](./4_第四部分_查询词处理与文本理解/4.4_意图识别/00_4.4.1_影响下游链路调用的意图.py) · [notes](./4_第四部分_查询词处理与文本理解/4.4_意图识别/00_4.4.1_影响下游链路调用的意图.md)
- [01_4.4.2_知识点小结](./4_第四部分_查询词处理与文本理解/4.4_意图识别/01_4.4.2_知识点小结.py) · [notes](./4_第四部分_查询词处理与文本理解/4.4_意图识别/01_4.4.2_知识点小结.md)

#### 4_第四部分_查询词处理与文本理解/4.5_查询词改写

- [00_4.5.1_改写的目标](./4_第四部分_查询词处理与文本理解/4.5_查询词改写/00_4.5.1_改写的目标.py) · [notes](./4_第四部分_查询词处理与文本理解/4.5_查询词改写/00_4.5.1_改写的目标.md)
- [01_4.5.2_基于分词的改写](./4_第四部分_查询词处理与文本理解/4.5_查询词改写/01_4.5.2_基于分词的改写.py) · [notes](./4_第四部分_查询词处理与文本理解/4.5_查询词改写/01_4.5.2_基于分词的改写.md)
- [02_4.5.3_基于相关性的改写](./4_第四部分_查询词处理与文本理解/4.5_查询词改写/02_4.5.3_基于相关性的改写.py) · [notes](./4_第四部分_查询词处理与文本理解/4.5_查询词改写/02_4.5.3_基于相关性的改写.md)
- [03_4.5.4_基于意图的改写](./4_第四部分_查询词处理与文本理解/4.5_查询词改写/03_4.5.4_基于意图的改写.py) · [notes](./4_第四部分_查询词处理与文本理解/4.5_查询词改写/03_4.5.4_基于意图的改写.md)
- [04_4.5.5_本章小结](./4_第四部分_查询词处理与文本理解/4.5_查询词改写/04_4.5.5_本章小结.py) · [notes](./4_第四部分_查询词处理与文本理解/4.5_查询词改写/04_4.5.5_本章小结.md)

### 5_第五部分_召回

#### 5_第五部分_召回/5.1_文本召回

- [00_5.1.1_倒排索引](./5_第五部分_召回/5.1_文本召回/00_5.1.1_倒排索引.py) · [notes](./5_第五部分_召回/5.1_文本召回/00_5.1.1_倒排索引.md)
- [01_5.1.2_文本召回](./5_第五部分_召回/5.1_文本召回/01_5.1.2_文本召回.py) · [notes](./5_第五部分_召回/5.1_文本召回/01_5.1.2_文本召回.md)
- [02_5.1.3_知识点小结](./5_第五部分_召回/5.1_文本召回/02_5.1.3_知识点小结.py) · [notes](./5_第五部分_召回/5.1_文本召回/02_5.1.3_知识点小结.md)

#### 5_第五部分_召回/5.2_向量召回

- [00_5.2.1_相关性向量召回](./5_第五部分_召回/5.2_向量召回/00_5.2.1_相关性向量召回.py) · [notes](./5_第五部分_召回/5.2_向量召回/00_5.2.1_相关性向量召回.md)
- [01_5.2.2_个性化向量召回](./5_第五部分_召回/5.2_向量召回/01_5.2.2_个性化向量召回.py) · [notes](./5_第五部分_召回/5.2_向量召回/01_5.2.2_个性化向量召回.md)
- [02_5.2.3_线上推理](./5_第五部分_召回/5.2_向量召回/02_5.2.3_线上推理.py) · [notes](./5_第五部分_召回/5.2_向量召回/02_5.2.3_线上推理.md)
- [03_5.2.4_知识点小结](./5_第五部分_召回/5.2_向量召回/03_5.2.4_知识点小结.py) · [notes](./5_第五部分_召回/5.2_向量召回/03_5.2.4_知识点小结.md)

#### 5_第五部分_召回/5.3_离线召回

- [00_5.3.1_挖掘曝光日志](./5_第五部分_召回/5.3_离线召回/00_5.3.1_挖掘曝光日志.py) · [notes](./5_第五部分_召回/5.3_离线召回/00_5.3.1_挖掘曝光日志.md)
- [01_5.3.2_离线搜索链路](./5_第五部分_召回/5.3_离线召回/01_5.3.2_离线搜索链路.py) · [notes](./5_第五部分_召回/5.3_离线召回/01_5.3.2_离线搜索链路.md)
- [02_5.3.3_反向召回](./5_第五部分_召回/5.3_离线召回/02_5.3.3_反向召回.py) · [notes](./5_第五部分_召回/5.3_离线召回/02_5.3.3_反向召回.md)
- [03_5.3.4_结合查询词改写与缓存召回](./5_第五部分_召回/5.3_离线召回/03_5.3.4_结合查询词改写与缓存召回.py) · [notes](./5_第五部分_召回/5.3_离线召回/03_5.3.4_结合查询词改写与缓存召回.md)
- [04_5.3.5_知识点小结](./5_第五部分_召回/5.3_离线召回/04_5.3.5_知识点小结.py) · [notes](./5_第五部分_召回/5.3_离线召回/04_5.3.5_知识点小结.md)

### 6_第六部分_排序

#### 6_第六部分_排序/6.1_排序的基本原理

- [00_6.1.1_融合模型的特征](./6_第六部分_排序/6.1_排序的基本原理/00_6.1.1_融合模型的特征.py) · [notes](./6_第六部分_排序/6.1_排序的基本原理/00_6.1.1_融合模型的特征.md)
- [01_6.1.2_融合规则_vs_融合模型](./6_第六部分_排序/6.1_排序的基本原理/01_6.1.2_融合规则_vs_融合模型.py) · [notes](./6_第六部分_排序/6.1_排序的基本原理/01_6.1.2_融合规则_vs_融合模型.md)
- [02_6.1.3_融合模型训练数据](./6_第六部分_排序/6.1_排序的基本原理/02_6.1.3_融合模型训练数据.py) · [notes](./6_第六部分_排序/6.1_排序的基本原理/02_6.1.3_融合模型训练数据.md)
- [03_6.1.4_知识点小结](./6_第六部分_排序/6.1_排序的基本原理/03_6.1.4_知识点小结.py) · [notes](./6_第六部分_排序/6.1_排序的基本原理/03_6.1.4_知识点小结.md)

#### 6_第六部分_排序/6.2_训练融合模型的方法

- [00_6.2.1_pointwise_训练方法](./6_第六部分_排序/6.2_训练融合模型的方法/00_6.2.1_pointwise_训练方法.py) · [notes](./6_第六部分_排序/6.2_训练融合模型的方法/00_6.2.1_pointwise_训练方法.md)
- [01_6.2.2_pairwise_训练方法](./6_第六部分_排序/6.2_训练融合模型的方法/01_6.2.2_pairwise_训练方法.py) · [notes](./6_第六部分_排序/6.2_训练融合模型的方法/01_6.2.2_pairwise_训练方法.md)
- [02_6.2.3_listwise_训练方法](./6_第六部分_排序/6.2_训练融合模型的方法/02_6.2.3_listwise_训练方法.py) · [notes](./6_第六部分_排序/6.2_训练融合模型的方法/02_6.2.3_listwise_训练方法.md)
- [03_6.2.4_知识点小结](./6_第六部分_排序/6.2_训练融合模型的方法/03_6.2.4_知识点小结.py) · [notes](./6_第六部分_排序/6.2_训练融合模型的方法/03_6.2.4_知识点小结.md)

### 7_第七部分_查询词推荐

#### 7_第七部分_查询词推荐/7.1_查询词推荐的场景

- [00_7.1.1_搜索前推词](./7_第七部分_查询词推荐/7.1_查询词推荐的场景/00_7.1.1_搜索前推词.py) · [notes](./7_第七部分_查询词推荐/7.1_查询词推荐的场景/00_7.1.1_搜索前推词.md)
- [01_7.1.2_查询建议](./7_第七部分_查询词推荐/7.1_查询词推荐的场景/01_7.1.2_查询建议.py) · [notes](./7_第七部分_查询词推荐/7.1_查询词推荐的场景/01_7.1.2_查询建议.md)
- [02_7.1.3_搜索结果页推词](./7_第七部分_查询词推荐/7.1_查询词推荐的场景/02_7.1.3_搜索结果页推词.py) · [notes](./7_第七部分_查询词推荐/7.1_查询词推荐的场景/02_7.1.3_搜索结果页推词.md)
- [03_7.1.4_文档内推词](./7_第七部分_查询词推荐/7.1_查询词推荐的场景/03_7.1.4_文档内推词.py) · [notes](./7_第七部分_查询词推荐/7.1_查询词推荐的场景/03_7.1.4_文档内推词.md)
- [04_7.1.5_评价指标总结](./7_第七部分_查询词推荐/7.1_查询词推荐的场景/04_7.1.5_评价指标总结.py) · [notes](./7_第七部分_查询词推荐/7.1_查询词推荐的场景/04_7.1.5_评价指标总结.md)

#### 7_第七部分_查询词推荐/7.2_查询词推荐的召回

- [00_7.2.1_SUG_召回](./7_第七部分_查询词推荐/7.2_查询词推荐的召回/00_7.2.1_SUG_召回.py) · [notes](./7_第七部分_查询词推荐/7.2_查询词推荐的召回/00_7.2.1_SUG_召回.md)
- [01_7.2.2_用查询词召回查询词（Q2Q）](./7_第七部分_查询词推荐/7.2_查询词推荐的召回/01_7.2.2_用查询词召回查询词（Q2Q）.py) · [notes](./7_第七部分_查询词推荐/7.2_查询词推荐的召回/01_7.2.2_用查询词召回查询词（Q2Q）.md)
- [02_7.2.3_用文档召回查询词（D2Q）](./7_第七部分_查询词推荐/7.2_查询词推荐的召回/02_7.2.3_用文档召回查询词（D2Q）.py) · [notes](./7_第七部分_查询词推荐/7.2_查询词推荐的召回/02_7.2.3_用文档召回查询词（D2Q）.md)
- [03_7.2.4_各推词场景的召回方法](./7_第七部分_查询词推荐/7.2_查询词推荐的召回/03_7.2.4_各推词场景的召回方法.py) · [notes](./7_第七部分_查询词推荐/7.2_查询词推荐的召回/03_7.2.4_各推词场景的召回方法.md)

#### 7_第七部分_查询词推荐/7.3_查询词推荐的排序

- [00_7.3.1_预估点击和转化](./7_第七部分_查询词推荐/7.3_查询词推荐的排序/00_7.3.1_预估点击和转化.py) · [notes](./7_第七部分_查询词推荐/7.3_查询词推荐的排序/00_7.3.1_预估点击和转化.md)
- [01_7.3.2_多样性](./7_第七部分_查询词推荐/7.3_查询词推荐的排序/01_7.3.2_多样性.py) · [notes](./7_第七部分_查询词推荐/7.3_查询词推荐的排序/01_7.3.2_多样性.md)
- [02_7.3.3_知识点小结](./7_第七部分_查询词推荐/7.3_查询词推荐的排序/02_7.3.3_知识点小结.py) · [notes](./7_第七部分_查询词推荐/7.3_查询词推荐的排序/02_7.3.3_知识点小结.md)

## Design and roadmap

- The directory skeleton and the original README index came from `main.py`, which rebuilds every topic file and the root `README.md` in write mode. Running `main.py` again would therefore overwrite the 94 examples and lecture notes with stubs and replace this README; it is kept only as the historical source of the directory layout, while the README is maintained by hand now.
- November 2026 fixed a false green in the verification script: the original `scripts/verify_all.sh` still printed `通过: 0, 失败: 0 / ALL OK` when `find` failed or when no file was enumerated at all. It now reads the expected paths from `docs/superpowers/catalog.md`, propagates failures with `pipefail`, compares the expected and actual path sets, and refuses to report success when paths are missing, extra, empty or unenumerable; `scripts/test_verify_all.py` adds 5 standard-library regression tests (all passing, missing file, same count with a wrong set, `find` failure, one failing example). Full record with commit and [PR #1](https://github.com/1998x-stack/SearchEngine/pull/1): [docs/improvements.md](docs/improvements.md).
- `README.html`, `markdown.css` and `markdown.js` are the earlier HTML rendering of the README, kept in the repository.

## Further reading

- [Topic catalogue: 94 entries, the source of the verification script's expectations](docs/superpowers/catalog.md)
- [Verification script change record (commit, PR and evidence)](docs/improvements.md)
- [Design spec for the code and documentation enhancement](docs/superpowers/specs/2026-08-17-search-engine-code-docs-enhancement-design.md) · [Implementation plan](docs/superpowers/plans/2026-08-17-search-engine-code-docs-enhancement.md)
- [Regression tests for the verification script](scripts/test_verify_all.py)
- [中文 README](README.md) · English twin of this page: [README.en.md](README.en.md)
- Course discussion thread kept from the original README: https://chatgpt.com/share/c78e018b-7654-4cf7-ac7e-374fdd243cb0

## License

This repository **contains no LICENSE file and declares no licence** (with no licence declared, all rights are reserved). Please contact the author before reusing or redistributing it.
