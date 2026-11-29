---
title: 'LangGraph 源码学习07：Functional API (@task 与 @entrypoint) 原理'
description: '深入 langgraph/func 源码，拆解 @entrypoint 与 @task 如何在不声明 StateGraph 的情况下，将普通 Python 控制流转化为 Pregel 引擎的持久化与并发调度。'
publishDate: '2026-11-29 21:00:00'
tags:
  - AI Agent
  - LangGraph
  - Python
  - 源码学习
category: 源码学习
---

## 1. 引言：写工作流一定要“先画一张图”吗？

在前 6 篇中拆解的 Graph API（`StateGraph`）遵循的是一种**声明式图构建范式**：必须先定义全局共享的 `State` `TypedDict`，再把每个步骤拆成节点函数，最后用 `add_edge` 和 `add_conditional_edges` 把 `if/else` 与 `for/while` 翻译成图的拓扑结构。

这种范式在复杂 Multi-Agent 编排和需要可视化拓扑的场景下非常清晰；但面对很多中小型工程需求（或者改造已有的大段业务 Python 代码）时，强行“画图”反而会带来不小的心智负担：
- 我只是想写一个带重试的 `for` 循环，依次调 3 个函数，中间加一个 `interrupt()` 人工审批——为什么非要拆成 4 个节点、定义一堆只在相邻两步之间传递的临时 `State` 字段？

为了解决这个痛点，LangGraph 推出了 **Functional API（函数式 API）**：只需两个装饰器 **`@entrypoint`** 和 **`@task`**，就能直接用原生 Python 的 `if / else / for / while` 写代码，同时白嫖 LangGraph 底层的 Checkpoint 持久化、`interrupt` 人机交互、流式输出和并发恢复能力。

一个疑问是：**没有了 `StateGraph`、没有了 `add_edge`、甚至没有了 `State` 字典，`@entrypoint` 和 `@task` 到底是怎么在同一个 `Pregel` 引擎上跑起来的？**

这篇笔记深入 `libs/langgraph/langgraph/func/` 与 `pregel/_call.py` 源码，揭开 Functional API 底层的实现机制。


## 2. 核心心智模型：`@entrypoint` 是一张单节点图，`@task` 是动态子任务

先看一段典型的 Functional API 代码：

```python
from langgraph.func import entrypoint, task
from langgraph.types import interrupt

@task
def fetch_data(query: str) -> str:
    # 耗时或有副作用的外部 API 调用
    return f"Result for {query}"

@entrypoint(checkpointer=memory)
def workflow(topic: str) -> dict:
    # 1. 并发启动两个 @task（返回类似 Future 的 SyncAsyncFuture 对象）
    fut_a = fetch_data(f"{topic} part 1")
    fut_b = fetch_data(f"{topic} part 2")

    # 2. 阻塞等待两个并发 task 完成并汇总结果
    combined = f"{fut_a.result()} + {fut_b.result()}"

    # 3. 触发人机交互中断！当用户 resume 时，workflow 会从第 1 行重跑，
    #    但 fut_a 和 fut_b 会直接从 Checkpoint 缓存中秒级返回，绝不重复调用 API！
    approved = interrupt({"preview": combined})
    return {"final": combined, "approved": approved}
```

如果把上面这段代码放到 `Pregel` 引擎的视角下，它的真实架构图是这样的：

```
+===========================================================================+
| @entrypoint(checkpointer=...) 装饰后返回的其实是一个 Pregel 实例！         |
|                                                                           |
|   [ 顶层 Pregel 图 ]：只有 1 个主节点 (即 workflow 函数本身)               |
|   ├── 输入通道: START (EphemeralValue)                                    |
|   ├── 输出通道: END   (LastValue)                                         |
|   └── 跨轮记忆通道: PREVIOUS (LastValue，用于注入 previous 参数)           |
|                                                                           |
|   ================ 当 workflow 主节点执行时 ================              |
|   workflow() 从头开始跑普通 Python 代码：                                 |
|     │                                                                     |
|     ├─> 调用 @task 函数 fetch_data("...part 1")                           |
|     │     └── 通过 CONFIG_KEY_CALL 向 PregelRunner 动态注册子任务 Task 1  |
|     ├─> 调用 @task 函数 fetch_data("...part 2")                           |
|     │     └── 通过 CONFIG_KEY_CALL 向 PregelRunner 动态注册子任务 Task 2  |
|     │                                                                     |
|     ├─> 调用 fut_a.result() / fut_b.result()：                            |
|     │     ├── 若 pending_writes 已有缓存（恢复重放场景）-> 直接返回缓存值  |
|     │     └── 若无缓存 -> 交给 PregelRunner 并发执行并调用 put_writes 落盘 |
|     │                                                                     |
|     └─> 遇到 interrupt() 抛出 GraphInterrupt：                            |
|           Task 1 和 Task 2 的结果已经安全保存在 checkpoint_writes 表中！   |
+===========================================================================+
```

**也就是说：`@entrypoint` 把主函数包装成了一个只包含单个主节点的 `Pregel` 实例；而主函数内部调用的每一个 `@task`，则是通过 `CONFIG_KEY_CALL` 动态派发给 `PregelRunner` 执行并独立持久化到 `checkpoint_writes` 表的子任务**


## 3. 源码拆解一：`@entrypoint` 如何构造单节点 `Pregel` 实例？

打开 `libs/langgraph/langgraph/func/__init__.py`，查看 `entrypoint` 装饰器的核心实现：

```python
# libs/langgraph/langgraph/func/__init__.py (entrypoint 核心实现精简)

class entrypoint:
    def __init__(
        self,
        checkpointer: Optional[BaseCheckpointSaver] = None,
        store: Optional[BaseStore] = None,
        cache: Optional[BaseCache] = None,
        context_schema: Optional[type[Any]] = None,
        cache_policy: Optional[CachePolicy] = None,
        retry_policy: Optional[Union[RetryPolicy, Sequence[RetryPolicy]]] = None,
    ) -> None:
        self.checkpointer = checkpointer
        self.store = store
        self.cache = cache
        self.cache_policy = cache_policy
        self.retry_policy = retry_policy
        self.context_schema = context_schema

    def __call__(self, func: Callable[..., Any]) -> Pregel:
        # 1. 将用户编写的入口函数包装为 Runnable
        bound = get_runnable_for_entrypoint(func)

        # 2. 定义入口/出口与跨轮状态保存逻辑 (支持 entrypoint.final 解耦返回值与保存值)
        output_type = ...
        save_type = ...

        # 3. 直接构造并返回一个 Pregel 实例！
        return Pregel(
            nodes={
                func.__name__: PregelNode(
                    bound=bound,
                    triggers=[START],
                    channels=[START],
                    writers=[
                        # 将函数返回值（或 final.value）写入 END 输出通道
                        ChannelWrite([ChannelWriteEntry(END, mapper=get_Wait_or_value)]),
                        # 将函数返回值（或 final.save）写入 PREVIOUS 持久通道，供下一轮读取
                        ChannelWrite([ChannelWriteEntry(PREVIOUS, mapper=get_save_value)]),
                    ],
                )
            },
            channels={
                START: EphemeralValue(input_type),
                END: LastValue(output_type),
                PREVIOUS: LastValue(save_type),
            },
            input_channels=START,
            output_channels=END,
            stream_channels=END,
            stream_mode="updates",
            stream_eager=True,
            checkpointer=self.checkpointer,
            store=self.store,
            cache=self.cache,
            context_schema=self.context_schema,
        )
```

这段源码把 `@entrypoint` 的底牌亮得一干二净：
1. **它返回的直接就是一个 `Pregel` 对象**：所以被 `@entrypoint` 装饰后的函数，天然拥有 `.invoke()`、`.ainvoke()`、`.stream()`、`.astream()`、`.get_state()` 等所有与 `CompiledStateGraph` 一模一样的方法。
2. **整张图只有 3 个 Channel**：
   - `START`（`EphemeralValue`）：接收本次调用的入参；
   - `END`（`LastValue`）：存放本次调用返回给用户的最终结果；
   - `PREVIOUS`（`LastValue`）：这是一个会被持久化进 `Checkpoint["channel_values"]` 的通道！当你的 `@entrypoint` 函数签名声明了 `previous: Any` 参数时，引擎会自动从上一轮 Checkpoint 的 `PREVIOUS` 通道中把上次的结果注入进来。
3. **`entrypoint.final(value=..., save=...)` 的原理**：
   观察上面的两个 `ChannelWrite`——如果函数最后返回了 `entrypoint.final(value="给用户看的简短回复", save=full_messages_history)`，第一个 `ChannelWrite` 会提取 `.value` 写入 `END` 通道返回给调用方，而第二个 `ChannelWrite` 会提取 `.save` 写入 `PREVIOUS` 通道存入 Checkpoint，实现了“对外返回值”与“对内持久化状态”的解耦。


## 4. 源码拆解二：`@task` 与 `CONFIG_KEY_CALL` 的动态调度及缓存重放

既然 `@entrypoint` 只有一个主节点，如果主节点执行到一半触发了 `interrupt()`，下次恢复时主节点函数肯定会从第 1 行重新执行。那它是怎么做到**“跳过前面已经执行过的 `@task`，直接拿到上次的结果”**的？

来看 `libs/langgraph/langgraph/func/__init__.py` 与 `pregel/_call.py` 中 `@task` 的核心实现：

```python
# libs/langgraph/langgraph/func/__init__.py & pregel/_call.py (核心逻辑精简)

class _TaskFunction(Generic[P, T]):
    def __init__(
        self,
        func: Callable[P, T],
        *,
        retry_policy: Sequence[RetryPolicy] = (),
        cache_policy: Optional[CachePolicy] = None,
        name: Optional[str] = None,
    ) -> None:
        self.func = func
        self.retry_policy = retry_policy
        self.cache_policy = cache_policy
        self.name = name or func.__name__

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> SyncAsyncFuture[T]:
        # 从当前上下文的 RunnableConfig 中获取 PregelRunner 注入的 call 钩子函数
        conf = get_config()[CONF]
        call_hook = conf[CONFIG_KEY_CALL]
        # 调用 call_hook，将当前函数及其参数动态注册为一个子任务，立即返回一个 Future 对象
        return call_hook(
            self.func,
            input=get_args_tuple(*args, **kwargs),
            retry_policy=self.retry_policy,
            cache_policy=self.cache_policy,
            name=self.name,
        )
```

当 `@entrypoint` 主函数在运行过程中调用 `@task` 装饰的 `fetch_data("query")` 时，触发了 `call(t, func, input, ...)`：

1. **生成确定性的子任务 `task_id`**：
   引擎根据父任务路径 + `@task` 函数名 + 调用序号（第几次调用该 task），使用确定性的 `uuid5` 算法生成唯一的子任务 `task_id`（路径形如 `('__pregel_call', parent_path, func_name, seq_idx)`）。
2. **检查 `pending_writes` 缓存（重放恢复的关键！）**：
   在构造完这个动态子任务 `PregelExecutableTask` 后，引擎立刻去当前 Checkpoint 的 `pending_writes` 里查找是否已经存在 `tid == sub_task_id and chan == RETURN` 的记录：
   - **如果命中（说明在中断或崩溃前，这个 `@task` 已经成功跑完并调过 `put_writes` 了）**：引擎直接把缓存的值塞进 `SyncAsyncFuture` 并将其标记为已完成（`set_result(cached_val)`），**根本不会再去执行 `self.func`**。
   - **如果未命中（首次执行）**：引擎将该子任务通过 `self.submit()` 提交给后台线程池或 `asyncio` 事件循环并发运行；当用户调用 `fut.result()` 或 `await fut` 时阻塞等待其完成，并在完成瞬间通过 `commit()` 将 `(RETURN, result)` 写入数据库的 `checkpoint_writes` 表。

这就是为什么在 Functional API 中有一条铁律：
**任何非确定性操作（生成随机数、获取当前时间戳）和有副作用的 I/O 操作（调用 LLM、请求外部 API、写文件），都必须封装在 `@task` 函数里，绝不能裸写在 `@entrypoint` 主体中。**
因为恢复执行时，`@entrypoint` 主体代码会完完全全重跑一遍：写在 `@task` 里的逻辑会直接命中 `checkpoint_writes` 缓存返回上次的确定值；而裸写在 `@entrypoint` 主体里的 `random.randint()` 或 API 请求则会真的再执行一次，如果随机结果变了导致走到不同的 `if` 分支，整个重放序列就会错位崩溃。


## 5. 自动并发的奥秘：怎么写是并行，怎么写是串行？

因为 `@task` 调用返回的是一个 `SyncAsyncFuture` 对象（既支持同步调用 `.result()`，也支持在异步函数中直接 `await`），所以并发控制完全取决于你**“什么时候发起调用”**与**“什么时候索要结果”**：

```python
# 写法 A：串行执行（总耗时 = T1 + T2）
# 原因：第一个 task 刚创建就立刻调 .result() 阻塞等待，等它跑完才创建第二个 task
res_1 = my_task("a").result()
res_2 = my_task("b").result()

# 写法 B：并行执行（总耗时 = max(T1, T2)）
# 原因：连续两次调用 my_task()，两个子任务立即被 PregelRunner.submit() 并发丢进线程池/事件循环；
#       随后再依次 .result() 收集结果（在 async @entrypoint 中也可用 asyncio.gather(my_task("a"), my_task("b"))）
fut_1 = my_task("a")
fut_2 = my_task("b")
res_1, res_2 = fut_1.result(), fut_2.result()
```

无需定义 `Send`、无需声明并行边，只需先拿到一组 `Future` 列表 `[my_task(x) for x in items]`，再 `[f.result() for f in futures]`，底层 `PregelRunner` 就会自动将它们作为同一批次并发调度。


## 6. Graph API (`StateGraph`) vs Functional API (`@entrypoint`) 架构对比

既然两套 API 底层跑的都是同一个 `Pregel` 引擎，它们在工程能力边界上有什么本质区别？

| 对比维度 | Graph API (`StateGraph`) | Functional API (`@entrypoint` + `@task`) |
| :--- | :--- | :--- |
| **状态流转模型** | 全局共享 `State`（各字段映射为独立 `Channel`，靠 `Reducer` 合并） | 普通函数局部变量与返回值传递，无须定义 `TypedDict` 和 `Reducer` |
| **控制流表达** | 声明式拓扑（`add_node` / `add_edge` / `add_conditional_edges`） | 命令式原生 Python（`if` / `else` / `for` / `while` / `try-except`） |
| **Checkpoint 粒度** | **细粒度（节点 / Super-step 级）**：每走完一步都生成一个新 `Checkpoint` | **粗粒度（Entrypoint 级）**：每次调用生成一个新 `Checkpoint`，内部各 `@task` 的结果以 `pending_writes` 形式挂在该 Checkpoint 下 |
| **时间旅行 (Time Travel)** | 支持回退到图中间的**任意一个历史节点步**并修改状态分叉重跑 | 仅支持在**历次 `entrypoint` 调用之间**回退，不支持停在某两个内部 `@task` 之间分叉 |
| **静态图可视化** | 原生支持导出完整的 Mermaid / PNG 节点拓扑图 | 控制流在 Python 运行时动态决定，无法静态画出内部 `@task` 流转图 |
| **最佳适用场景** | 多角色 Multi-Agent 协作、复杂环路状态机、需要精细节点级时间旅行与可视化的核心架构 | 线性/循环工具链、存量 Python 业务代码快速接入持久化与 Human-in-the-loop、在 `StateGraph` 某节点内部做细粒度步骤缓存 |

值得一提的是，**这两套 API 可以零成本嵌套混用**：
因为 `CompiledStateGraph` 和 `@entrypoint` 本质上都是实现了 `Runnable` 接口的 `Pregel` 实例，所以你既可以在 `StateGraph` 的某个节点函数内部使用 `@task` 把子步骤包起来做幂等缓存，也可以在一个 `@entrypoint` 函数内部直接调用另一个编译好的 `StateGraph` 子图。


## 7. 小结

拆解完 `langgraph/func/` 与 `pregel/_call.py` 的源码，Functional API 的设计精髓可以浓缩为 4 点：

1. **单节点 `Pregel` 包装**：`@entrypoint` 并没有另起炉灶写新引擎，而是将入口函数封装为只含 `START`、`END`、`PREVIOUS` 三个通道的单节点 `Pregel` 实例。
2. **`CONFIG_KEY_CALL` 动态派发**：`@task` 在被调用时通过运行时上下文中的 `call` 钩子，向正在运行的 `PregelRunner` 动态注册子任务并立即返回 `SyncAsyncFuture`，天然支持先批量派发再阻塞收集的自动并发。
3. **`pending_writes` 支撑中断重放**：当 `@entrypoint` 内部因 `interrupt()` 或异常恢复重跑时，主函数从第 1 行重新执行，但已完成的 `@task` 会凭借确定性的 `uuid5` 任务 ID 直接命中 `checkpoint_writes` 表中的 `(RETURN, val)` 缓存，避免副作用重复执行。
4. **确定性边界约束**：所有非确定性逻辑（随机数、时间）和外部 I/O 必须包裹在 `@task` 内，以确保 `@entrypoint` 从头重放时的控制流分支与中断前 100% 一致。
