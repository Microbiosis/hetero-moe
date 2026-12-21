# V35.0-α 大模型容器 + 异质入口注入规范

> **本文件是薄指针 (thin pointer), 非权威副本.**
> 权威规范: [`src/research/scale_heterogeneous/v35_container_entries/SPEC.md`](../src/research/scale_heterogeneous/v35_container_entries/SPEC.md)
> 机器可读声明: [`src/research/scale_heterogeneous/v35_container_entries/MANIFEST.json`](../src/research/scale_heterogeneous/v35_container_entries/MANIFEST.json)
> 指标快照: [`src/research/scale_heterogeneous/v35_container_entries/results/metrics.json`](../src/research/scale_heterogeneous/v35_container_entries/results/metrics.json)
> 权威测试: [`src/research/scale_heterogeneous/v35_container_entries/tests/test_package.py`](../src/research/scale_heterogeneous/v35_container_entries/tests/test_package.py)

原因: 让每一代成为**自包含独立子包**——规范、指标快照、测试与代码同处一目录.
规范见 [`docs/GENERATION_MANIFEST_SCHEMA.md`](GENERATION_MANIFEST_SCHEMA.md).
