# Tokenizer 别名边界回归（2026-12-14）

- 将显式 `subfolder=None` 归一化为空目录，保留缺省、空字符串和正常子目录行为。
- 匹配本地 basename 前先识别完整 Hub snapshot 所属仓库；只有目标 Hygon
  仓库的合法快照根目录可以使用目标别名。目标/非目标快照的同名子目录均不继承
  根目录身份，普通本地镜像目录仍按既有策略处理。
- 保留显式 config 与实际 tokenizer 目录分离、大小写、本地路径及 upstream
  loader/非目标 Llama 行为；不替换 AutoTokenizer。

在隔离源码目录、离线模式下使用 Transformers 5.20.2 / tokenizers 0.23.3，
执行 `tests/adapter/test_tokenizer_alias_bridge.py`：103 passed。
另用隔离 PYTHONPATH 覆盖 Transformers 5.16.1（不修改安装版依赖），配合同一
tokenizers 0.23.3 和真实 Core tokenizer registry 再跑完整文件：103 passed、零跳过。
新增对照覆盖缺省/None/空 subfolder、显式 config，以及 Hub ID 与直接快照子目录
的类型、backend 内容、编码、解码和 padding 一致性。本次没有重跑模型设备精度。
