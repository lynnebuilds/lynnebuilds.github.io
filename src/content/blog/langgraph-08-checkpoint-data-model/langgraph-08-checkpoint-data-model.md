---
title: 'LangGraph 源码学习08：持久化层基石——Checkpoint 与 CheckpointTuple 全拆解'
description: '深入 langgraph-checkpoint 核心源码，逐字段拆解 Checkpoint、CheckpointMetadata、CheckpointTuple 的内存结构，以及 create_checkpoint 快照生成全过程。'
publishDate: '2026-11-30 16:00:00'
tags:
  - AI Agent
  - LangGraph
  - Python
  - 源码学习
category: 源码学习
---

## 1. 引言：为什么保存一个 Agent 快照需要这么多字段？

在前 7 篇针对执行引擎层与编译层的源码剖析中，几乎每一个核心能力（断点续跑、`interrupt` 人机交互、`pending_writes` 部分失败恢复、时间旅行 Time Travel）最终都指向了同一个底层包——**`langgraph-checkpoint`**。

很多开发者第一次去翻数据库里的 `checkpoints` 表（或者调用 `app.get_state(config)` 查看快照详情）时，都会惊讶于它的数据结构复杂度：
*我不就是在 `State` 里存了一个 `messages` 列表和一个 `count` 整数吗？为什么存下来的一个 Checkpoint 里除了 `channel_values`，还有 `channel_versions`、`versions_seen`、`pending_sends`，外面还套着一层 `CheckpointMetadata` 和 `CheckpointTuple`？*

这篇笔记作为持久化层的开篇，直接进入 `libs/checkpoint/langgraph/checkpoint/base/__init__.py` 与 `libs/langgraph/langgraph/pregel/_checkpoint.py`，把这组核心数据结构的每一个字段、每一处设计意图彻底拆解清楚。


## 2. 全家桶视图：`CheckpointTuple`、`Checkpoint` 与 `CheckpointMetadata`

当执行引擎在 `SyncPregelLoop.__enter__()` 启动时，它会调用 `checkpointer.get_tuple(config)` 从存储层读取状态。注意：存储层返回的顶层对象不是裸的 `Checkpoint`，而是一个名为 **`CheckpointTuple`** 的 `NamedTuple`。

先直接看 `libs/checkpoint/langgraph/checkpoint/base/__init__.py` 中的真实类型定义源码：

```python
# libs/checkpoint/langgraph/checkpoint/base/__init__.py

class Checkpoint(TypedDict):
    """State snapshot at a given point in time."""
    v: int
    id: str
    ts: str
    channel_values: dict[str, Any]
    channel_versions: ChannelVersions
    versions_seen: dict[str, ChannelVersions]
    pending_sends: list[Send]

class CheckpointMetadata(TypedDict, total=False):
    """Metadata associated with a checkpoint."""
    source: Literal["input", "loop", "update", "fork"]
    step: int
    writes: dict[str, Any] | None
    parents: dict[str, str]

class CheckpointTuple(NamedTuple):
    """A tuple containing a checkpoint and its associated data."""
    config: RunnableConfig
    checkpoint: Checkpoint
    metadata: CheckpointMetadata
    parent_config: Optional[RunnableConfig] = None
    pending_writes: Optional[list[PendingWrite]] = None
```

源码里这三个类型是平铺定义的，还用到了 `ChannelVersions`、`PendingWrite` 等类型别名。将它们按包含关系拼装起来，并把类型别名与各字段语义展开后的全景结构如下：

![CheckpointTuple、Checkpoint 与 CheckpointMetadata 全景结构](./checkpoint-tuple-structure.png)


## 3. 逐字段挖掘：为什么 `Checkpoint` 的 7 个字段一个都不能少？

### 3.1 `id`：为什么不用随机的 `uuid4`，而要用 `uuid6`？

在 `libs/checkpoint/langgraph/checkpoint/base/id.py` 中，每次生成新 Checkpoint 的 `id` 时，调用的不是标准库的 `uuid.uuid4()`，而是定制移植的 **`uuid6()`**。
原因在于数据库索引与排序性能：
- `uuid4` 是纯随机的，作为数据库主键（如 PostgreSQL 的 B-Tree 索引）插入时会造成严重的页分裂，且无法按字面顺序判断先后。
- **`uuid6` 是基于时间戳高位在前（Time-ordered）的单调递增 UUID**。这保证了同一个 `thread_id` 下后生成的 Checkpoint，其 `id` 字符串在字典序上天然大于先生成的 Checkpoint。存储层只需要简单的 `ORDER BY checkpoint_id DESC LIMIT 1`，就能以极高的索引效率直接取出最新的一条快照！

### 3.2 `channel_values`：跨进程、跨机器的状态载体

`channel_values` 是一个 `dict[str, Any]`，键是 Channel 名称（例如 `"messages"`、`"count"`），值是各 Channel 调用 `channel.checkpoint()` 导出的当前值。
需要注意两点：
1. **瞬态通道通常不进 `channel_values`**：像 `EphemeralValue` 如果在当前步末尾已被消费清空（值为 `MISSING`），在生成快照时会被直接跳过，不占用存储空间。
2. **存储层序列化解耦**：在内存的 `Checkpoint` 字典里，`channel_values` 放的是还原后的 Python 对象（如 `HumanMessage` 实例）；而在写入 SQLite / Postgres 时，`BaseCheckpointSaver` 会使用 `JsonPlusSerializer`（默认采用高性能的 `ormsgpack` 二进制序列化）将其转化为字节流（`blobs`）落盘，从而确保快照可以在任意时间、换任意一台机器无损恢复。

### 3.3 `channel_versions` 与 `versions_seen`：调度器的“大脑记忆”

这两个字段在前几篇中多次出现，这里放在一起做个总结对比：

```python
# 一个真实的 Checkpoint 内部示例
"channel_versions": {
    "__start__": 1,
    "messages": 3,
    "branch:to:tools": 2,
    "branch:to:agent": 3
},
"versions_seen": {
    "__input__": {},
    "agent": {"__start__": 1},
    "tools": {"branch:to:tools": 2}
}
```

如果把 `channel_versions` 和 `versions_seen` 删掉，只持久化 `channel_values: {"messages": [HumanMessage, AIMessage, ToolMessage]}`，会发生什么？
当你从数据库恢复出这 3 条消息时，Pregel 引擎看着这 3 条消息会彻底傻眼：**现在到底该唤醒 `agent` 节点，还是唤醒 `tools` 节点，还是整个图其实已经跑完该退出了？**
有了上面这两个字典，恢复后的 `prepare_next_tasks()` 只需做一次减法：
- 检查 `tools` 订阅的 `"branch:to:tools"`：当前版本 `2` == `versions_seen["tools"]` 中的 `2` -> 不触发；
- 检查 `agent` 订阅的 `"branch:to:agent"`：当前版本 `3` > `versions_seen["agent"]` 中的 `0`（未看过） -> **立即唤醒 `agent` 节点！**

这就是为什么说：`channel_values` 存的是**数据（Data）**，而 `channel_versions` + `versions_seen` 存的是**控制流游标（Control Flow Cursor）**。

### 3.4 `pending_sends`：动态 Map-Reduce 分支的救生舱

当节点或条件边通过 `Send("worker_node", {"item": x})` 动态派发并行任务时，在 `apply_writes()` 的第 4 步中，这些 `Send` 对象被收集进了 `checkpoint["pending_sends"]` 列表中。
为什么要把 `pending_sends` 持久化进 Checkpoint？
假设在 Super-step 0 结束时，规划节点生成了 5 个 `Send` 动态任务存入了 Checkpoint 0；紧接着在 Super-step 1 启动前触发了 `interrupt_before=["worker_node"]` 暂停了。如果 Checkpoint 0 里没有存 `pending_sends`，等你审批通过恢复执行时，那 5 个动态生成的 Map-Reduce 分支及其携带的局部参数 `{"item": x}` 就会彻底人间蒸发。


## 4. 源码拆解：`create_checkpoint()` 是如何拍下快照的？

在每个 Super-step 的 `loop.after_tick()` 末尾，引擎都会调用 `libs/langgraph/langgraph/pregel/_checkpoint.py` 中的 `create_checkpoint()` 生成新快照。直接看这段核心源码：

```python
# libs/langgraph/langgraph/pregel/_checkpoint.py

def empty_checkpoint() -> Checkpoint:
    return Checkpoint(
        v=LATEST_VERSION,
        id=str(uuid6(clock_seq=-2)),
        ts=datetime.now(timezone.utc).isoformat(),
        channel_values={},
        channel_versions={},
        versions_seen={},
        pending_sends=[],
    )

def create_checkpoint(
    checkpoint: Checkpoint,
    channels: Optional[Mapping[str, BaseChannel]],
    step: int,
    *,
    id: Optional[str] = None,
) -> Checkpoint:
    """在当前 step 结束时，基于已有 checkpoint 和最新 channels 状态创建新的快照。"""
    ts = datetime.now(timezone.utc).isoformat()
    if channels is None:
        values = checkpoint["channel_values"]
    else:
        values = {}
        for k in channels:
            if k not in checkpoint["channel_versions"]:
                continue
            try:
                # 调用每个已激活 Channel 的 .checkpoint() 方法导出当前值
                v = channels[k].checkpoint()
                if v is not MISSING:
                    values[k] = v
            except EmptyChannelError:
                pass

    return Checkpoint(
        v=LATEST_VERSION,
        ts=ts,
        id=id or str(uuid6(clock_seq=step)),  # 将当前 step 编码进 uuid6 的 clock_seq 中
        channel_values=values,
        channel_versions=checkpoint["channel_versions"].copy(),
        # 深拷贝两层嵌套的 versions_seen 字典，保证历史快照的不可变性 (Immutability)
        versions_seen={k: v.copy() for k, v in checkpoint["versions_seen"].items()},
        pending_sends=checkpoint.get("pending_sends", []).copy(),
    )
```

注意代码中对 `channel_versions`、`versions_seen` 和 `pending_sends` 全部做了 `.copy()` 浅/深拷贝：
这保证了每一个生成的 `Checkpoint` 在内存中都是**不可变的（Immutable Snapshot）**——后续 Super-step 对 `self.checkpoint` 的原地修改，绝不会污染已经交给异步线程去写库的历史 `Checkpoint`。


## 5. `CheckpointMetadata` 与 `parent_config`：构建Time Travel的分叉树

在 `CheckpointTuple` 中，除了 `checkpoint` 本体，还有两个支撑**可观测性**与**时间旅行（Time Travel）**的关键成员：

### 5.1 `metadata` 中的 `source` 与 `step`

每生成一个 Checkpoint，引擎都会附上一段 `CheckpointMetadata`：

| `metadata["source"]` | `metadata["step"]` | 生成时机与含义 |
| :--- | :--- | :--- |
| **`"input"`** | `-1`（首轮）或 `N`（多轮续聊） | 用户调用 `invoke(input)` 时，先将用户输入写入 `START` 通道并拍下的初始快照（此时尚未执行任何业务节点） |
| **`"loop"`** | `0, 1, 2, ...` | 每完成一轮 Super-step 的 `after_tick()` 后拍下的常规循环快照 |
| **`"update"`** | 当前 `step + 1` | 开发者在图外显式调用 `app.update_state(config, values)` 手动注入/篡改状态时生成的快照 |
| **`"fork"`** | 历史 `step + 1` | 指定历史某个 `checkpoint_id` 分叉重跑时生成的快照 |

在用 `app.get_state_history(config)` 调试时，我经常疑惑为什么跑了 2 个节点的顺序图，历史记录里却有 **3 个** Checkpoint（`step` 分别是 `-1`、`0`、`1`）——原因就在这里：`step = -1`（`source = "input"`）是用户输入刚进入通道、第一个节点还没开始跑时的起跑线快照。

### 5.2 `parent_config`：单向链表如何演进为多分支树？

每次调用 `_put_checkpoint()` 保存新快照时，`PregelLoop` 都会把上一个快照的 `{thread_id, checkpoint_ns, checkpoint_id}` 作为 `parent_config` 一起存入数据库。

这就使得同一个 `thread_id` 下的所有快照构成了一棵**以 `parent_config` 为父指针的有向树（DAG / Tree）**：

```
  [ Checkpoint A ] (step=-1, source="input")
         ^
         | parent_config
  [ Checkpoint B ] (step=0,  source="loop",  agent 节点执行完)
         ^
         +-------------------------------+
         | parent_config                 | parent_config (Time Travel 分叉!)
  [ Checkpoint C ] (step=1, 原分支)   [ Checkpoint D ] (step=1, 传入 B 的 id 重新 invoke 或 update_state)
```

因为所有的历史 Checkpoint 都是只追加（Append-only）、不可变的：
当你想要做**时间旅行调试**或**A/B 分支探索**时，只需要从 `get_state_history()` 里挑出历史上的 `Checkpoint B` 的 `config`（里面带着 `checkpoint_id = B.id`），传给 `app.invoke(None, config=b_config)` 或 `app.update_state(b_config, ...)`。
引擎就会以 `B` 为父节点分叉出一条全新的分支 `Checkpoint D`，而原本的 `Checkpoint C` 分支依然完好无损地保留在数据库里，随时可以切回去对比。


## 6. 小结

拆解完 `langgraph-checkpoint` 的核心数据结构，其底层设计逻辑可以总结为 4 条：

1. **三层包装职责分明**：`Checkpoint` 存引擎状态与版本游标，`CheckpointMetadata` 存来源（`input/loop/update/fork`）与步数审计信息，最外层的 `CheckpointTuple` 则将快照、配置指针与节点级半成品写入（`pending_writes`）打包为完整的恢复单元。
2. **数据与控制流游标并重**：`channel_values` 保存业务数据快照，而 `channel_versions` + `versions_seen` + `pending_sends` 保存了完整的 BSP 调度器游标，二者合一才能在任意机器上无损恢复有环图的下一步执行。
3. **时间序 `uuid6` 主键**：采用高位编码时间戳的单调递增 `uuid6` 作为 `checkpoint_id`，天然支持存储层按主键字典序高效检索最新快照。
4. **不可变快照与父指针树**：每个 Checkpoint 通过 `parent_config` 指向前驱快照；这种只追加、不可变链式结构让时间旅行回溯与多分支状态分叉（Forking）变得水到渠成。
