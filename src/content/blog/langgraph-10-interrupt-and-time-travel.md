---
title: 'LangGraph 源码学习10：人机交互 interrupt() 与时间旅行 Time Travel'
description: '深入 types.py、_runner.py、_loop.py 与 pregel/main.py 源码，拆解 interrupt() 异常穿透、Command(resume=...) 索引重放机制，以及 update_state 与 Time Travel 不可变分叉树的底层实现。'
publishDate: '2026-12-05 21:00:00'
tags:
  - AI Agent
  - LangGraph
  - Python
  - 源码学习
category: 源码学习
---

## 1. 引言：Agent 如何实现“暂停等人类”和“读档重来”？

在前两篇拆解完 `Checkpoint` 数据模型与存储引擎后，我们终于可以来看建立在持久化层之上的两项杀手级能力：**人机交互（Human-in-the-loop，`interrupt()`）**与**时间旅行（Time Travel）**。

在实际用这两项能力开发复杂 Agent 时，经常会碰到几个问题：
- 在普通 Python 函数里调用一次 `answer = interrupt("是否批准转账？")`，代码既没有 `yield` 也没有 `await`，它是怎么把整张图“冻结”住，等几小时后用户点确认再拿到 `answer` 继续往下跑的？
- 为什么官方文档反复警告：**不要用 `try...except Exception` 包裹 `interrupt()`**，也**不要在 `if` 分支里动态改变多个 `interrupt()` 的调用顺序**？
- 当并行分支同时触发了两个 `interrupt()`，用 `Command(resume={id: val})` 精准恢复时，引擎怎么知道哪个值该交给哪个任务？
- 调用 `app.update_state(config, {"messages": [...]}, as_node="agent")` 时，`as_node` 参数到底改变了什么，为什么它能直接决定下一步跳到哪个节点？

这篇通过学习 `types.py`、`errors.py`、`pregel/_runner.py`、`pregel/_algo.py`、`pregel/_loop.py` 与 `pregel/main.py`，把中断恢复与时间旅行的完整源码链路彻底拉直。


## 2. `interrupt()` 的真相：没有协程魔法，全靠异常穿透与索引重放

初见 `answer = interrupt(payload)` 时，我以为 LangGraph 在底层做了类似 Python 生成器或操作系统快照的“栈帧挂起”。查看 `libs/langgraph/langgraph/types.py` 我发现其实很简单·  ——**它就是靠抛出异常 + 从头重跑 + `scratchpad.resume` 列表按序回填**实现的。

### 2.1 `interrupt()` 核心源码逐行拆解

```python
# libs/langgraph/langgraph/types.py (核心逻辑精简)

def _interrupt_id(ns: str, answered: int) -> str:
    # 以当前任务的 checkpoint_ns + 已回答中断序号生成确定性 128 位哈希 ID
    return xxh3_128_hexdigest((f"{ns}{NS_SEP}{answered}" if answered else ns).encode())

def interrupt(value: Any, *, response_schema: dict[str, Any] | type | None = None) -> Any:
    conf = get_config()["configurable"]
    scratchpad = conf[CONFIG_KEY_SCRATCHPAD]

    # 1. 原子计数器递增，标记这是当前节点函数本次运行遇到的第几个 interrupt() (0, 1, 2...)
    idx = scratchpad.interrupt_counter()

    # 2. 命中历史已回答列表：在多 interrupt 节点的重放阶段，直接按索引回填旧答案
    if scratchpad.resume:
        if idx < len(scratchpad.resume):
            v = scratchpad.resume[idx]
            validated = _validate_resume(adapter, v) if adapter else v
            conf[CONFIG_KEY_SEND]([(RESUME, scratchpad.resume[: idx + 1])])
            return validated

    # 3. 命中本次新传入的单值恢复：消费 NULL_TASK_ID 下的 RESUME 写入并追加进任务历史
    v = scratchpad.get_null_resume(True)
    if v is not None:
        assert len(scratchpad.resume) == idx
        validated = _validate_resume(adapter, v) if adapter else v
        scratchpad.resume.append(v)
        conf[CONFIG_KEY_SEND]([(RESUME, scratchpad.resume)])
        return validated

    # 4. 既无历史答案也无新恢复值：直接抛出 GraphInterrupt 异常打断当前节点执行！
    raise GraphInterrupt(
        (
            Interrupt(
                value=value,
                id=_interrupt_id(conf[CONFIG_KEY_CHECKPOINT_NS], len(scratchpad.resume)),
                response_schema=adapter.json_schema() if adapter else response_schema,
            ),
        )
    )
```

假设一个节点函数内部先后调用了两次中断：`a = interrupt("确认金额")` 和 `b = interrupt("输入验证码")`。对照上面 4 步，它在时间轴上的真实执行轨迹如下：

```
第 1 次 invoke(input):
  执行节点第 1 行 -> 到达 interrupt("确认金额") [idx=0]
  -> scratchpad.resume 为空，get_null_resume 为 None
  -> raise GraphInterrupt(id=hash(ns)) -> 节点中止，前端收到第 1 个中断请求

第 2 次 invoke(Command(resume="批准")):
  节点从第 1 行【重新执行】！
  -> 到达 interrupt("确认金额") [idx=0] -> 消费 get_null_resume("批准")
     -> scratchpad.resume 变为 ["批准"]，通过 CONFIG_KEY_SEND 记录 (RESUME, ["批准"])，返回 "批准"
  -> 继续往下跑到 interrupt("输入验证码") [idx=1]
     -> idx=1 >= len(["批准"])，且 get_null_resume 已被消费变空
     -> raise GraphInterrupt(id=hash(ns|1)) -> 节点再次中止，同时把已消费的 RESUME=["批准"] 落盘

第 3 次 invoke(Command(resume="8848")):
  节点再次从第 1 行【重新执行】！
  -> 到达 interrupt("确认金额") [idx=0] -> 命中 scratchpad.resume[0]，直接返回 "批准"
  -> 到达 interrupt("输入验证码") [idx=1] -> 消费 get_null_resume("8848")，返回 "8848"
  -> 节点跑完全部业务逻辑，正常返回状态更新！
```

### 2.2 `GraphInterrupt` 如何在 `PregelRunner` 中穿透并落盘？

`GraphInterrupt` 继承自 `GraphBubbleUp(Exception)`（`libs/langgraph/langgraph/errors.py`）。当节点抛出它时，执行引擎会对其走一套与普通业务异常截然不同的特殊通道：

1. **不取消并发兄弟节点**：在 `pregel/_runner.py` 的 `_should_stop_others()` 中明确排除了 `isinstance(exc, GraphBubbleUp)`。也就是说，如果同一 Super-step 里有并行节点 A 和 B，A 触发了 `interrupt()`，引擎**不会**粗暴取消 B，而是等 B 跑完（将 B 的成功结果写入 `checkpoint_writes`）或也触发中断。
2. **`commit()` 持久化中断现场与已消费答案**：
   ```python
   # libs/langgraph/langgraph/pregel/_runner.py

   elif isinstance(exception, GraphInterrupt):
       if exception.args[0]:
           writes = [(INTERRUPT, exception.args[0])]
           # 极其关键：若本轮重放中已消费过前面的 interrupt，把最新 RESUME 列表一并落盘
           if resumes := [w for w in task.writes if w[0] == RESUME]:
               writes.extend(resumes)
           self.put_writes()(task.id, writes)
   ```
   之前在第 09 篇提到的 `WRITES_IDX_MAP`：`INTERRUPT`（`-3`）和 `RESUME`（`-4`）都属于负索引控制信号，因此每次中断都会以 `ON CONFLICT DO UPDATE` 覆写到当前 Checkpoint 对应的 `checkpoint_writes` 表中，而**不会生成新的 `loop` Checkpoint**（因为这个 Super-step 还没走完）。
3. **合并多个并行中断并冒泡给调用方**：在 `_panic_or_proceed()` 中，如果同一步内多个并行节点都抛出了 `GraphInterrupt`，引擎会把它们收集到 `interrupts` 列表中合并为一个 `GraphInterrupt(tuple(...))` 抛出，最终在根图主循环中被捕获并向客户端吐出 `{"__interrupt__": (Interrupt(...), ...)}`。


## 3. `Command(resume=...)` 的唤醒链路与三大工程避坑法则

当人工审批完成后，客户端传入 `Command(resume=...)` 重新调用 `invoke` / `stream`。在 `PregelLoop._first()`（`libs/langgraph/langgraph/pregel/_loop.py`）中，恢复逻辑按**单值恢复**和**多中断 ID 映射恢复**两条路径分发：

### 3.1 单值恢复 vs 字典 ID 映射恢复

```python
# libs/langgraph/langgraph/pregel/_loop.py (_first 核心逻辑精简)

if (resume := cast(Command, self.input).resume) is not None:
    if not self.checkpointer:
        raise RuntimeError("Cannot use Command(resume=...) without checkpointer")

    # 路径 A：传入 {interrupt_id: value} 映射表（所有 key 均为 128 位 xxh3 十六进制哈希）
    if resume_is_map := (
        isinstance(resume, dict)
        and all(is_xxh3_128_hexdigest(k) for k in resume)
    ):
        self.config[CONF][CONFIG_KEY_RESUME_MAP] = resume
    else:
        # 路径 B：单值恢复。若当前存在多个并行挂起中断，直接拒绝以防张冠李戴
        if len(pending := self._pending_interrupts()) > 1:
            raise RuntimeError(
                "When there are multiple pending interrupts, you must specify the interrupt id when resuming."
            )
        # 通过 map_command 生成 (NULL_TASK_ID, RESUME, resume_val) 并调用 put_writes
```

随后在 Plan 阶段为每个待重跑的任务构造 `PregelScratchpad`（`pregel/_algo.py` 中的 `_scratchpad()`）时：
- 它先从 `pending_writes` 里捞出属于该 `task_id` 的历史 `RESUME` 列表作为 `task_resume_write`；
- 如果存在 `resume_map`，则按 `_interrupt_id(task_checkpoint_ns, len(task_resume_write))` 查表，把匹配到的新答案直接 `append` 进该任务专属的 `task_resume_write`；
- 如果是单值恢复，则把 `(NULL_TASK_ID, RESUME, val)` 交给闭包函数 `get_null_resume(consume=True)`——**谁先调用，谁就把这条记录从 `pending_writes` 中 `remove` 消费掉**。
- 与此同时，同一步里之前已经跑完的并行兄弟节点，会由 `_reapply_writes_to_succeeded_nodes()` 直接回填它们上次存下来的 `pending_writes`，无需重跑；只有被中断的任务因为 `task.writes` 为空而被重新调度执行。

### 3.2 由源码直接推导的三大避坑法则

看懂上面 30 行源码，官方文档里那些看似死板的规则就全都有了解释：
1. **不要在节点里用宽泛的 `except Exception:` 吞掉中断**：`GraphInterrupt` 继承自 `Exception`，如果节点内写了 `try: ... interrupt(...) ... except Exception: return fallback`，中断异常会被业务代码直接吃掉，图既不会暂停也拿不到人工输入。
2. **`interrupt()` 之前禁止放不可重入的副作用**：恢复时整个节点从第 1 行重跑。如果你在 `interrupt()` 前面直接扣款、发邮件或调了一次昂贵的 LLM，每次 resume 都会重复执行一次。正确做法是将副作用拆到独立的前置节点，或者在 Functional API 中用 `@task` 包裹缓存。
3. **同一节点内多个 `interrupt()` 的调用顺序必须 100% 确定**：匹配完全依赖 `scratchpad.interrupt_counter()` 的递增下标 `0, 1, 2...`；如果在 `if random.random() > 0.5:` 之类的非确定性分支里条件调用 `interrupt()`，重放时下标错位会导致答案张冠李戴。

### 3.3 动态 `interrupt()` vs 静态断点 `interrupt_before` / `interrupt_after`

除了节点内部主动调用的 `interrupt()`，编译图时还可以传入 `interrupt_before=["tools"]` 或 `interrupt_after=["agent"]`：
- **静态断点**：在 `PregelLoop.tick()`（执行前）或 `after_tick()`（执行并保存完 Checkpoint 后）由 `should_interrupt()` 判定，满足条件直接抛出无载荷的 `GraphInterrupt()`。它工作在 **Super-step 边界**，恢复时只需传入 `app.invoke(None, config)` 即可继续，适合开发调试或固定流程卡点。
- **动态 `interrupt()`**：工作在**节点代码内部任意位置**，能根据运行时业务状态决定是否暂停、把动态审批数据透传给前端，并接收人工返回的结构化结果（甚至支持通过 `response_schema` 传入 Pydantic 模型自动校验恢复载荷）。


## 4. Time Travel 源码拆解：不可变分叉引擎

第 08 篇已经展示过，每个 Checkpoint 通过 `parent_config` 构成一棵不可变的版本树。那么在运行期，LangGraph 是如何支撑**查看历史**、**原样读档重放（Replay）** 和**篡改状态分叉（Fork via `update_state`）** 这三种时间旅行操作的？

### 4.1 `get_state` 与 `get_state_history`：把存储快照还原为 `StateSnapshot`

在 `libs/langgraph/langgraph/pregel/main.py` 中，`get_state(config)` 与 `get_state_history(config)` 底层分别调用 `checkpointer.get_tuple()` 和 `checkpointer.list()`，再统一交给 `_prepare_state_snapshot()` 组装出用户看到的 `StateSnapshot`：
- `values`：用 `channels_from_checkpoint()` 还原出通道后，叠加 `live` 模式下的 `pending_writes` 并调用 `read_channels()` 得到当前状态视图；
- `next`：当场调用一次 `prepare_next_tasks()` 推算出**下一步即将执行的节点名元组**（剔除已有 `writes` 的已完成任务）；
- `tasks` 与 `interrupts`：挂接上待执行任务的错误信息、子图状态以及尚未回答的 `Interrupt` 对象。

### 4.2 读档重放（Replay）：`is_time_traveling` 与自动 `source="fork"`

假设你想从历史上的某个 `Checkpoint B` 原样重跑（比如换了新版 Prompt 或想复现某次 LLM 输出），只需把从 `get_state_history` 里拿到的 `b_snapshot.config`（包含 `thread_id` 和 `checkpoint_id = B.id`）直接传给 `app.invoke(None, config=b_config)`。

来看 `PregelLoop._first()` 是如何精准区分“常规断点恢复”和“时间旅行重放”的：

```python
# libs/langgraph/langgraph/pregel/_loop.py (_first 核心逻辑精简)

# 1. 只要 config 显式指定了历史 checkpoint_id，且不是在针对最新中断执行 Command(resume=...)，
#    就判定为时间旅行 (is_time_traveling = True)
is_time_traveling = self._addressed and not (
    (input_is_command and cast(Command, self.input).resume is not None)
    or configurable.get(CONFIG_KEY_RESUMING, False)
)

# 2. 开启重放模式：不复用老 Checkpoint 上已完成的 pending_writes，强制节点真正重新执行！
self.is_replaying = is_time_traveling or self._addressed_checkpoint_superseded

if is_time_traveling:
    # 丢弃历史 RESUME 缓存，确保重放时遇到 interrupt() 会重新暂停而不是复用老答案
    self.checkpoint_pending_writes = [
        w for w in self.checkpoint_pending_writes if w[1] != RESUME
    ]

# 3. 立即落盘一个 source="fork" 的新分支起点，彻底保护原历史 Checkpoint B 不被后续写入污染
if forks:
    self.checkpoint_pending_writes = [
        w for w in self.checkpoint_pending_writes if w[1] != INTERRUPT
    ]
    self._put_checkpoint({"source": "fork"})
```

这段逻辑揭示了三个非常细腻的工程保护：
1. **为什么要先清除 `RESUME` 和 `INTERRUPT` 写入？** 如果历史节点当时曾中断过，不清除旧的 `RESUME` 会导致重放时直接拿到老答案跳过审批；不清除旧的 `INTERRUPT` 则会污染新分叉上的中断列表。
2. **为什么要立刻保存一个 `source="fork"` 的空分叉 Checkpoint？** 如果新分叉在第 1 步还没走到 `after_tick()` 就触发了新的 `interrupt()`，引擎需要把新中断写入挂载到这个新分叉的 `checkpoint_id` 上，否则会直接写到老的 `Checkpoint B` 上污染原时间线！
3. **`self.is_replaying = True` 只在首轮生效**：首轮强制重跑该步节点，一旦走完 `after_tick()`，`self.is_replaying` 立刻重置为 `False`，后续步骤恢复正常执行。

### 4.3 `update_state` 与 `as_node`：不是改字典，而是“伪装节点跑一遍 Writers”

比原样重放更常用的是**修改历史状态后再继续执行**——例如人工修正 LLM 生成错误的 SQL 参数，或者把对话改写后从某一步分叉重跑：

```python
new_config = app.update_state(
    b_config,
    values={"sql": "SELECT count(*) FROM orders"},
    as_node="sql_generator",
)
app.invoke(None, config=new_config)
```

之前我以为 `update_state` 只是把 `values` 直接 `dict.update()` 写进 `channel_values`。看了 `libs/langgraph/langgraph/pregel/main.py` 中的 `bulk_update_state()` 源码：

```python
# libs/langgraph/langgraph/pregel/main.py (bulk_update_state 核心逻辑精简)

# 1. 若未指定 as_node，通过 _infer_as_node() 对比 versions_seen 推断上一步唯一更新状态的节点
if as_node is None:
    as_node = self._infer_as_node(checkpoint["versions_seen"])
if as_node is None:
    raise InvalidUpdateError("Ambiguous update, specify as_node")

# 2. 取出目标节点编译后的全部 writers（含 ChannelWrite 与挂载在尾部的条件边 Branch！）
writers = self.nodes[as_node].flat_writers
writes: deque[tuple[str, Any]] = deque()
task = PregelTaskWrites((INTERRUPT, i), as_node, writes, [INTERRUPT])

# 3. 把用户传入的 values 喂给该节点的 writers 链路真正执行一遍！
run = RunnableSequence(*writers) if len(writers) > 1 else writers[0]
run.invoke(values, config_with_send_to_writes)

# 4. 通过 apply_writes 合并进 Channel（自动走 Reducer！）并保存 source="update" 的新 Checkpoint
apply_writes(checkpoint, channels, run_tasks, checkpointer.get_next_version, self.trigger_to_nodes)
```

看清 `self.nodes[as_node].flat_writers` 这一行，一切疑问瞬间贯通：
1. **自动走 Reducer**：因为 `values` 经过了节点的 `ChannelWrite` 和 `apply_writes`，如果你传入 `{"messages": [new_msg]}`，它不会覆盖整个消息列表，而是走 `add_messages` 正常追加（或按相同 ID 原地替换！）；如果真的想绕过 Reducer 强行覆写，配合 `Overwrite(value=...)` 包装即可。
2. **`as_node` 直接控制下一步路由**：回忆第 05、06 篇，普通边 `A -> B` 和条件边 `Branch` 都是作为写入器挂在节点 `A` 的 `writers` 尾部的！因此当你传入 `as_node="sql_generator"` 时，引擎不仅更新了 `sql` 通道，还会**顺带触发 `sql_generator` 的所有出边信号（`branch:to:...`）**——下一次 `invoke(None, new_config)` 就会无缝从 `sql_generator` 的下游节点接着往下跑。
3. **三个内置特殊 `as_node` 值**：
   - `as_node=END`（且 `values=None`）：通过 `apply_writes` 消费掉所有未完成任务的触发信号，直接清空 `next` 任务列表，强制终止当前图分支；
   - `as_node=INPUT`（`__input__`）：将 `values` 作为外部输入通道写入（生成 `source="input"` 快照）；
   - `as_node="__copy__"`：原地克隆一个 `source="fork"` 的 Checkpoint 副本，便于先建分支再批量应用更新。


## 5. 小结

把人机交互与时间旅行的底层源码串起来看，这两项高级特性，其实完全建立在前几篇拆解过的 BSP 与两层持久化原语之上：

1. **`interrupt()` 是异常驱动的重放协议**：没有协程栈冻结，而是通过 `GraphInterrupt` 打断节点、将 `INTERRUPT` 与已消费 `RESUME` 写入 `checkpoint_writes` 负索引槽位；恢复时整节点从头重跑，按 `scratchpad.interrupt_counter()` 顺序下标逐个回填答案。
2. **并发中断与精准恢复**：`PregelRunner` 不把 `GraphInterrupt` 视为故障，不取消并发兄弟节点；单值恢复靠 `get_null_resume(True)` 一次性消费，多并行中断则通过 `xxh3_128` 哈希 ID 映射表精准投递。
3. **Time Travel 重放保护原分支**：传入历史 `checkpoint_id` 重跑时，`_first()` 自动清理旧的 `RESUME`/`INTERRUPT`、开启 `is_replaying = True` 强制重新计算，并立即落盘 `source="fork"` 快照作为新分支起点，绝不污染原时间线。
4. **`update_state` 的本质是“伪装节点执行 Writers”**：指定 `as_node` 会直接运行该节点的 `flat_writers`（含状态通道写入与出边触发器），既保证了 Reducer 合并语义一致，又让调用方能够精确改写图的下一步执行走向。
