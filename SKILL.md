---
name: cs-sop-qa-knowledge-base
version: 1.0.0
description: "CS SOP QA Knowledge Base: 基于向量检索的知识库 Skill，从预构建的 QA 知识库中检索最相关的问答对。当用户提问涉及客服 SOP、产品 FAQ、账号安全等问题时触发。"
---

# CS SOP QA Knowledge Base

## 概述

本 Skill 封装了一个基于向量检索的 QA 知识库，能够根据用户查询从知识库中找到最相关的 5 篇问答对。

## 技术架构

| 组件 | 技术 | 说明 |
|------|------|------|
| 向量模型 | sentence-transformers (all-MiniLM-L6-v2) | 轻量级语义嵌入模型 |
| 向量数据库 | ChromaDB | 本地持久化向量存储 |
| 相似度计算 | Cosine Similarity | 余弦相似度匹配 |

## 目录结构

```
cs-sop-qa-knowledge-base/
├── SKILL.md                          # 技能说明文件
├── data/
│   ├── qa_knowledge_base.json        # QA 知识库数据源
│   └── chroma_db/                    # ChromaDB 向量索引（构建后生成）
└── scripts/
    ├── build_index.py                # 索引构建脚本
    └── search.py                     # 检索脚本
```

## 首次使用

### 1. 安装依赖

```bash
pip install sentence-transformers chromadb --break-system-packages
```

### 2. 构建向量索引

```bash
cd /data/user/skills/cs-sop-qa-knowledge-base/scripts
python3 build_index.py
```

可选参数：
- `--data`: QA 数据文件路径（默认: ../data/qa_knowledge_base.json）
- `--db-dir`: ChromaDB 存储目录（默认: ../data/chroma_db）

## 使用方式

### 方式一：命令行检索

```bash
cd /data/user/skills/cs-sop-qa-knowledge-base/scripts
python3 search.py --query "如何重置密码"
```

可选参数：
- `--query`: 查询文本（必填）
- `--top-k`: 返回结果数量（默认: 5）
- `--db-dir`: ChromaDB 存储目录（默认: ../data/chroma_db）

### 方式二：在对话中使用

当用户提出与客服 SOP、产品 FAQ 相关的问题时，Agent 应：

1. 调用 `search.py` 执行向量检索
2. 解析返回的 JSON 结果
3. 基于检索到的 QA 对回答用户问题

示例调用：
```bash
python3 /data/user/skills/cs-sop-qa-knowledge-base/scripts/search.py --query "forgot password"
```

返回格式（JSON）：
```json
[
  {
    "id": "qa_001",
    "question": "How do I reset my TikTok password if I forgot it?",
    "answer": "If you're not logged in: 1. Open the TikTok app...",
    "category": "Account",
    "score": 0.92
  }
]
```

## 更新知识库

### 添加新的 QA

1. 编辑 `data/qa_knowledge_base.json`，添加新的 QA 对象：
```json
{
  "id": "qa_016",
  "question": "新问题",
  "answer": "新答案",
  "category": "Account",
  "tags": ["tag1", "tag2"]
}
```

2. 重新构建索引：
```bash
python3 /data/user/skills/cs-sop-qa-knowledge-base/scripts/build_index.py
```

### 替换整个知识库

1. 替换 `data/qa_knowledge_base.json` 文件
2. 确保 JSON 格式正确，每个对象包含 `id`, `question`, `answer`, `category`, `tags` 字段
3. 重新运行 `build_index.py`

## 触发条件

当用户消息涉及以下场景时，应使用本 Skill：
- 客服 SOP 相关问题
- 产品使用 FAQ
- 账号安全问题（密码重置、账号恢复、ATO 等）
- 登录/注册问题
- 账号管理（绑定变更、注销、合并等）
- 任何需要从知识库中检索标准答案的场景

## 注意事项

- **向量索引已预构建**：`data/chroma_db/` 已随技能包一同分发，开箱即用
- **嵌入模型按需下载**：`all-MiniLM-L6-v2`（约 80MB）首次调用 `search.py` 时会自动下载到 `data/embedding_model/` 并缓存，之后离线使用
- 仅当替换 `qa_knowledge_base.json` 后才需要重新运行 `build_index.py`
- 查询支持中英文混合输入
- 返回结果按相似度从高到低排序（`score` 字段，范围 0-1）
- 如果检索结果相似度较低（< 0.3），建议结合自身知识回答并提示用户知识库中未找到精确匹配
- 知识库当前包含 1339 条 QA，覆盖 29 篇可访问的客服 SOP 文档
