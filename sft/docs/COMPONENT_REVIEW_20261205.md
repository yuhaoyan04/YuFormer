# 近邻关系组件的保守审查

完整规范问题扫描不能覆盖所有改写；近邻检索的直接边也不能发现全部传递切分风险。新工具[`review_posttrain_components.py`](../../tools/review_posttrain_components.py)只消费完整且同身份的候选池、独立契约审计及词面review graph，不消费运行中的前缀。它逐文件重核SHA/stat/行数，校验图中的跨split/branch标志与实际记录归属一致，再做连通组件。

组件ID来自排序成员ID及固定哈希域，与union顺序无关。所有相连成员一并标review；跨train/validation/test、跨SFT/RL另加fence理由。超长/过短、热门桶及检索候选预算未覆盖成员即使没有边，也作为单点或相连组件保留review。记录不会自动删除、改split或加入新训练候选，未标记补集也不获得训练资格。

产物分别为每组件的摘要和每成员的来源/理由清单，完整JSONL与原语料留在本地数据目录，Git只保留代码、配置和轻量聚合回执。该工具不能证明词面关系是语义等价，不能证明无召回遗漏，也不能替代回答正确性/内容/许可审查。下一版候选必须显式物化审查决策、独立重审切分与最终监督token配方，之后才重新pack。

当前22项合成CPU控制0.36秒通过，覆盖传递与顺序稳定、未解决单点、伪造边、缺失ID、错误source pin/计数/文件字节、重复边/理由和路径/节点预算。与184项SFT/RL主测试及既有22项辅助工具分别统计。真实全池扫描已完成：1558716条、91922 review成员、64859组件；336组件跨split、421跨branch。见[实际全池回执](../../report/metrics/posttrain_component_review_full_20261205_v1.json)。未标记补集训练SFT1440250/RL17583也不获得训练release。

全量扫描使用原raw16GiB/effective32GiB准入、nice15、CUDA隐藏、3GiB独立RSS和200万record/1000万edge显式上限。失败保留，不放宽门槛或回写原候选/near graph。
