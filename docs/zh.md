# LibRSI 源码使用说明

LibRSI v1 包含框架、方法实现和[汇总结果](results.zh-CN.md)。不含训练池、数据集、权重、运行日志和私有部署配置。详见[中文首页](../README.zh-CN.md)。

从源码根目录执行 README 中的命令。建议使用 Python 3.12。先运行 `python -m librsi.demo .runtime/demo` 查看六轮状态继承，再运行 `python tests/check_matrix.py` 验证两个模型、三套基准、八个方法、两个种子的入口。演示和静态检查只使用人工构造的输入。

- [框架与运行协议](protocol.md) 解释预算、提名、逐题配对与回退。
- [真实实验部署](native.md) 介绍数据格式、配置生成、服务、训练及审计。
- [验证范围](verification.md) 区分离线检查与真实训练复现。

Validation 和 Test 在原生代码里分别称为 selection 和 audit。主实验固定使用严格净胜规则。新增的组合实验接口允许传入不同的算子顺序，需要接入真实模型回调。通用 YAML 示例还保留了旧版研究配置，不能作为v1 主实验的默认参数。
