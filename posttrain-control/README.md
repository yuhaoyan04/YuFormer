# 后训练共享节点预约

本模块为 SFT/RL 提供同一节点的互斥预约、当前 generation/token/进程身份校验与训练步失效保护。它不签发训练数据或 GPU 放行资格。原有预训练 lease 源码未改动，公共 RunLease 算法的副本沿用已核验版本。

正式训练的外部 Root 控制器必须先验证完整预训练/长上下文能力与资源交接。用户另行授权的独立诊断保持未release身份，不把PT阶段FAIL改为PASS；控制器同样必须获取完整八卡 UUID 与真实空闲证据，再为本阶段实际 out_dir/run_root 获取 NodeReservation。控制器保持预约，通过 make_stage_ticket 和 spawn_registered_stage 登记唯一 leader。它负责监控、实际全部后代清理、最后空闲核验与 finish_after_cleanup；不能直接信任模拟 callbacks 或单个 status 字符串。

设置绝对、真实且无软链的 YUFORMER_POSTTRAIN_CONTROL_SRC 指向本目录 src，并将准确源码根纳入阶段 source identity。SFT contract.source_roots 需包含该根。RL GPU launch spec v4 另外绑定六个固定文件的 SHA identity，按已验证字节加载，拒绝旧/外来预加载与字节码缓存。节点输出绑定必须是 RL run_root，之前 PT context_output 仅供原有 handoff/lifecycle lease 使用。

SFT 与 RL 的实际父入口和 worker 在构造 config/model 前校验上下文；训练步前后复核租约，失效后永久停止当前 trainer 并阻止保存。启动 ticket 的时效只用于准入，训练期持续检查实时 lease。CPU qualification/preflight 保持不获取 GPU node lease。

独立Root监管的实际八卡SFT完整模型更新/保存/新进程恢复，以及tiny八卡online两更新/ACK/新进程恢复已通过；各次源与资源范围见当前后训练报告。正式生产issuer/H0/NFS、总体数据与能力release仍待资格。RL 生产 approval 常量仍为空。禁止以本模块的测试替代实际交接。
