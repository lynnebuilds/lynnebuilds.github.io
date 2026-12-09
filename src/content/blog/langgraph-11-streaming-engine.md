---
title: 'LangGraph 源码学习11：流式输出引擎——StreamModes 与跨层 Token 透传'
description: '深入 pregel/main.py、_messages.py、_io.py 与 config.py 源码，拆解 SyncQueue + get_waiter 实时唤醒机制、多种 stream_mode 的触发时机、StreamMessagesHandler 跨层截获 Token 流，以及 DuplexStream 子图流汇聚。'
publishDate: '2026-12-09 20:00:00'
tags:
  - AI Agent
  - LangGraph
  - Python
  - 源码学习
category: 源码学习
---

## 1. 引言：BSP 同步屏障下，Token 是怎么实时吐出来的？

在前面几篇梳理执行引擎源码时，一个底层前提是：LangGraph 采用的是 **BSP 批量同步并行模型**——同一 Super-step 里的并发节点都在 Execute 阶段各自运行，等全部完成后才在 Update 阶段合并状态。

但如果切换回前端聊天交互的视角，看源码之前，我还是会有一些如下疑问：
- 既然 Execute 阶段要等节点函数执行完才返回状态更新，为什么 `stream_mode="messages"` 能在**节点函数还没 return、LLM 还在吐字的中途**就把每一个 Token 实时推给用户？
- 节点函数里明明写的是普通的 `llm.invoke(state["messages"])`（甚至没调用 `llm.stream()`），外层 `graph.stream(..., stream_mode="messages")` 凭什么就能截获到逐字生成的 `AIMessageChunk`？
- `values`、`updates`、`messages`、`custom`、`debug` 这几种 `stream_mode` 在引擎生命周期里到底分别在什么时间点发射？
- 如果外层图嵌套了子图（Subgraph），`subgraphs=True` 是怎么把深层子图的 Token 和进度消息精准透传出来的？

这篇笔记聚焦 **L2 流式传输层**，沿着 `pregel/main.py`、`pregel/_messages.py`、`pregel/_io.py` 与 `config.py`，拆解 LangGraph 的整套流式管道架构。


## 2. 中心队列 + `get_waiter`：打破 Super-step 延迟的核心引擎

理解 LangGraph 流式引擎，首先要抓住一个事实：**`app.invoke()` 只是 `app.stream()` 的语法糖包装**，整个 Pregel 运行时的唯一原生驱动循环就是 `stream()` / `astream()`。

### 2.1 统一三元组 `StreamChunk` 与 `StreamProtocol`

在 `Pregel.stream()` 启动瞬间，引擎会在内存中创建一个线程安全的中心队列 `stream = SyncQueue()`（异步模式为 `asyncio.Queue`），并将 `StreamProtocol(stream.put, stream_modes)` 注入 `PregelLoop`。

无论数据来自哪个模式、哪一层子图，进入中心队列的都是完全同构的三元组 **`StreamChunk`**：

```python
StreamChunk = tuple[tuple[str, ...], StreamMode, Any]
#                   ^                ^           ^
#            命名空间路径 ns      流模式标签    实际载荷 payload

# 队列中实际流动的示例：
# 主图发出的更新事件：  ((),                                    "updates", {"router": {"next": "researcher"}})
# 子图发出的更新事件：  (("researcher:8a3f1c2b",),              "updates", {"search": {"docs": [...]}})
# 两层嵌套子图的事件：  (("researcher:8a3f1c2b", "web:19c20e"), "messages", (AIMessageChunk(...), metadata))
```

其中第一位 `ns` 用元组记录了事件来源的调用栈：主图没有外层前缀，固定为空元组 `()`；子图则按 `"节点名:task_id"` 逐层追加（默认 `subgraphs=False` 时外层会自动拆掉 `ns` 只返回载荷，开启 `subgraphs=True` 时才会把 `(ns, payload)` 一并暴露出来）。

### 2.2 `get_waiter` 竞速唤醒：节点还在跑，队列如何抢先 `yield`？

打开 `libs/langgraph/langgraph/pregel/main.py`（`stream()` 主循环附近），就能看到最精妙的设计——**流队列等待器（`waiter`）与并发任务同池竞速**：

```python
# libs/langgraph/langgraph/pregel/main.py (stream 核心逻辑精简)

# 只要开启了需要“节点执行中途实时吐数据”的模式，就构造一个队列 waiter
if (
    self.stream_eager
    or subgraphs
    or "messages" in stream_modes
    or "custom" in stream_modes
    or "tools" in stream_modes
):
    waiter: concurrent.futures.Future | None = None
    def get_waiter() -> concurrent.futures.Future[None]:
        nonlocal waiter
        if waiter is None or waiter.done():
            waiter = loop.submit(stream.wait)  # 阻塞等待 stream 队列从空变为非空
        return waiter

while loop.tick():
    for _ in runner.tick(
        [t for t in loop.tasks.values() if not t.writes],
        get_waiter=get_waiter,
        ...
    ):
        # 每次 runner.tick() yield 回来，立刻把中心队列里积攒的事件全部消费吐给调用方！
        yield from _output(stream_mode, print_mode, subgraphs, stream.get, ...)
    loop.after_tick()
```

再对照 `PregelRunner.tick()`的 `FIRST_COMPLETED` 循环，整条实时链路瞬间清晰：

```
  [后台线程/协程: 节点 A 正在调用 LLM]          [后台线程/协程: stream.wait()]
       |                                              |
       | 吐出第 1 个 Token -> stream.put(...)          | 信号量被释放，waiter Future 立刻完成
       |                                              v
       |                       concurrent.futures.wait(futures, FIRST_COMPLETED)
       |                                              |
       |                                              v
       |                             runner.tick() 立刻 yield 控制权
       |                             主循环 yield from _output(...) -> 前端收到 Token
       |                             随后重新挂载下一个 waiter，继续等待下一个 Token 或节点完成
```

**按需开关的性能取舍**：
- **未开启实时流时**（只订阅 `values` / `updates` 且 `subgraphs=False`）：节点跑完前没有中途数据要吐，`get_waiter` 为 `None`，单节点步可以直接走第 03 篇讲过的 **Fast-path** 原地同步跑完，省去额外线程和竞速等待的开销；
- **开启实时流时**（订阅了 `messages` / `custom` / `tools` 或 `subgraphs=True`）：哪怕本步只有 1 个节点，也必须跳过 Fast-path，把队列 `waiter` 放进 `FIRST_COMPLETED` 竞速池，这样节点中途塞进来的每一个 Token 或进度事件，都能立刻把主循环叫醒并 `yield` 给下游（SSE / WebSocket）。


## 3. 五大核心 `stream_mode` 触发时机与源码差异

LangGraph 支持在调用时传入单个模式或模式列表（如 `stream_mode=["messages", "updates", "custom"]`，此时每条输出为 `(mode, data)`；若传 `version="v2"` 则统一输出带 `type` / `ns` / `data` 键的强类型 `StreamPart` 字典）。

把五大高频模式放进一个 Super-step 的时间轴里，它们的触发时机泾渭分明：

| `stream_mode` | 触发时间点 | 核心源码位置 | 输出载荷结构 | 典型用途 |
| :--- | :--- | :--- | :--- | :--- |
| **`"messages"`** | **节点执行中途**（LLM 每吐一个 Token）及节点结束兜底 | `pregel/_messages.py`<br>`StreamMessagesHandler` | `(BaseMessageChunk, metadata)` | 前端打字机流式对话展示 |
| **`"custom"`** | **节点执行中途**任意时刻主动调用 `writer(data)` | `config.py`<br>`get_stream_writer()` | 任意用户自定义对象 | 推送检索进度、工具状态卡片、思考步骤 |
| **`"updates"`** | **单个节点刚执行完**调用 `put_writes()` 时立即触发 | `pregel/_io.py`<br>`map_output_updates()` | `{node_name: delta_dict}` | 增量监听各节点产出，无需等慢兄弟节点 |
| **`"values"`** | **整个 Super-step 结束** `after_tick()` 完成 `apply_writes()` 后 | `pregel/_io.py`<br>`map_output_values()` | 完整最新 `State` 字典 | 同步整张图的最新全局状态视图 |
| **`"debug"`**（含 `"tasks"` / `"checkpoints"`） | 任务启动、任务结束、Checkpoint 保存三个阶段 | `pregel/debug.py`<br>`map_debug_*` | 含 `step`、`timestamp`、`type`、`payload` 的完整事件 | 链路追踪、可视化调试与审计日志 |

> 实战性能提示：**`"updates"` 的延迟显著低于 `"values"`**。在包含 1 个快节点（100ms）和 1 个慢节点（5s）的并行 Super-step 中，`"updates"` 会在 100ms 时就先吐出快节点的结果，而 `"values"` 必须等到 5s 同步屏障越过并执行完 `apply_writes()` 后才输出完整快照。


## 4. `StreamMessagesHandler`：为什么节点里写 `llm.invoke()` 也能流式出字？

这是 LangGraph 源码里最让人拍案叫绝的跨层协作之一。在节点里完全可以只写同步/异步的 `response = llm.invoke(messages)`，不需要改成 `for chunk in llm.stream(...)`，但外层调用 `graph.stream(..., stream_mode="messages")` 时依然能逐 Token 收到 `AIMessageChunk`。

秘密全部藏在 `libs/langgraph/langgraph/pregel/_messages.py` 的 **`StreamMessagesHandler`** 中。

### 4.1 隐式激活流式：`BaseCallbackHandler` + `_StreamingCallbackHandler`

在 `Pregel.stream()` 初始化回调管理器时，只要 `"messages" in stream_modes`，引擎就会实例化 `StreamMessagesHandler(stream.put, subgraphs)` 并塞进 **`run_manager.inheritable_handlers`**（可继承回调列表，自动穿透所有子节点、LCEL 链与嵌套子图）。

而 `StreamMessagesHandler` 的类声明同时继承了 LangChain Core 的标记基类 `_StreamingCallbackHandler`：

```python
# libs/langgraph/langgraph/pregel/_messages.py

class StreamMessagesHandler(BaseCallbackHandler, _StreamingCallbackHandler):
    # 强制在当前线程/协程内联同步执行回调，避免异步回调线程池造成 Token 乱序！
    run_inline = True
```

在 `langchain-core` 的 `BaseChatModel.invoke()` / `ainvoke()` 内部，只要检测到当前 `callbacks` 列表中存在 `_StreamingCallbackHandler` 实例，就会**自动将底层的单次请求切换为内部流式迭代**，一边逐块触发 `on_llm_new_token(chunk=...)`，一边在内存中把所有块拼回完整的 `AIMessage` 返回给节点代码，业务代码零改动，直接获得流式能力。

### 4.2 回调全生命周期：路由标签、去重与屏蔽辅助 LLM

来看 `StreamMessagesHandler` 的四个核心钩子是如何配合的：

```python
# libs/langgraph/langgraph/pregel/_messages.py (核心逻辑精简)

def on_chat_model_start(self, serialized, messages, *, run_id, tags=None, metadata=None, **kwargs):
    # 1. 支持通过 tags=["nostream"] 主动屏蔽不希望流向前端的内部 LLM 调用（如意图分类/路由模型）
    if metadata and (not tags or TAG_NOSTREAM not in tags):
        ns = graph_namespace(metadata)
        if not self.subgraphs and len(ns) > 0 and ns != self.parent_ns:
            return
        self.metadata[run_id] = (ns, metadata)  # metadata 已自动包含 langgraph_node / langgraph_step

def on_llm_new_token(self, token, *, chunk=None, run_id, **kwargs):
    if not isinstance(chunk, ChatGenerationChunk):
        return
    if meta := self.metadata.get(run_id):
        # 2. 直接发射 (ns, "messages", (chunk.message, metadata)) 到中心队列，并记录 message.id 到 self.seen
        self._emit(meta, chunk.message)

def on_chain_end(self, response, *, run_id, **kwargs):
    # 3. 兜底非 LLM 节点：例如 ToolNode 返回的 ToolMessage 或节点手动构造的 AIMessage
    #    _find_and_emit_messages 内部使用 dedupe=True（查 self.seen），防止把上面已经流过的 AIMessage 再发一遍！
    if meta := self.metadata.pop(run_id, None):
        if isinstance(response, Command):
            self._find_and_emit_messages(meta, response.update)
        else:
            self._find_and_emit_messages(meta, response)
```

从这段源码里，可以直接提炼出三个极其有用的实战技巧：
1. **多节点流式区分来源**：前端收到 `(chunk, metadata)` 后，直接检查 `metadata["langgraph_node"]`（或自定义 `tags`），即可精准区分这是 `"planner"` 节点的思考流，还是 `"responder"` 节点的最终回复流。
2. **屏蔽内部辅助模型吐字**：如果某个节点里调用了一个只用于做 JSON 结构化路由的 LLM，不希望它的中间字符出现在用户界面，只需在调用模型时传入 `llm.with_config(tags=["nostream"])`（对应 `TAG_NOSTREAM`），`on_chat_model_start` 就会直接忽略它。
3. **无 LLM 节点的消息也能进 `messages` 流**：由于 `on_chain_end` 做了节点输出扫描和 `self.seen` 按 `message.id` 去重，`ToolNode` 产出的 `ToolMessage` 同样会自动进入 `messages` 流，而刚才已经流式发完的 `AIMessage` 则因 ID 已在 `self.seen` 中被精准去重，绝不会重复发送。


## 5. 自定义流 `custom`、子图双工汇聚与 `astream_events`

### 5.1 `custom` 模式：`get_stream_writer()` 如何零参数直通队列？

如果在节点内部想实时推送“正在查询第 3/10 份文档”之类的业务进度，不需要层层透传回调函数，只需调用 `langgraph.config.get_stream_writer()`：

```python
# libs/langgraph/langgraph/pregel/main.py & config.py

# 1. 在 Pregel.stream() 初始化 Runtime 时：
if "custom" in stream_modes:
    def stream_writer(c: Any) -> None:
        stream.put((
            tuple(get_config()[CONF][CONFIG_KEY_CHECKPOINT_NS].split(NS_SEP)[:-1]),
            "custom",
            c,
        ))
else:
    def stream_writer(c: Any) -> None:
        pass  # 未订阅 custom 模式时自动退化为空操作 (No-op)，业务代码无需加 if 判断！

# 2. 节点内部通过 contextvars 读取当前 RunnableConfig 里的 Runtime.stream_writer
writer = get_stream_writer()
writer({"stage": "retrieval", "progress": "3/10"})
```

因为未开启 `"custom"` 模式时 `stream_writer` 自动退化为空函数，节点里可以放心埋点推送进度，即使在单元测试里直接调用 `graph.invoke()` 也不会报错。

### 5.2 子图流汇聚：`DuplexStream` 双工管道

当父图调用 `parent.stream(input, stream_mode=["updates", "messages"], subgraphs=True)` 时，流事件如何跨越父子两层 `PregelLoop`？

1. 父图在启动 `PregelLoop` 后，看到 `subgraphs=True`，便把自己的流管道写进配置：`loop.config[CONF][CONFIG_KEY_STREAM] = loop.stream`。
2. 子图作为父图的一个节点被唤醒时，子图 `PregelLoop.__init__` 检测到 `CONFIG_KEY_STREAM in config[CONF]`，立刻用 **`DuplexStream`** 把“子图本地流”与“父图传入流”串联成双工管道：
   ```python
   # libs/langgraph/langgraph/pregel/_loop.py

   def DuplexStream(*streams: StreamProtocol) -> StreamProtocol:
       def __call__(value: StreamChunk) -> None:
           for stream in streams:
               if value[1] in stream.modes:
                   stream(value)
       return StreamProtocol(__call__, {mode for s in streams for mode in s.modes})
   ```
3. 子图每发射一条 `(sub_ns, mode, payload)`，`DuplexStream` 都会将其同步塞进父图的中心队列，并触发父图的 `waiter` 立刻向最外层客户端输出 `(sub_ns, mode, payload)`！而对于 `messages` 模式，因为 `StreamMessagesHandler` 本身在 `inheritable_handlers` 上被所有子图继承，且初始化时设置了 `self.subgraphs = True`，它甚至不需要经过 `DuplexStream` 就已经直连父图中心队列。

### 5.3 `graph.astream(stream_mode=...)` vs `graph.astream_events(version="v2")`

最后理清一个高频选型问题：既然 `CompiledStateGraph` 继承自 `Runnable`，它也自带 LangChain 的 `astream_events(version="v2")`，二者该怎么选？

- **`graph.astream(stream_mode=[...])`（推荐首选）**：基于上述 `SyncQueue`/`asyncio.Queue` + `StreamMessagesHandler` 的原生图流管道。**开销极低**，原生支持 `values` / `updates` / `custom` / `subgraphs` 命名空间语义，且能按需只开启所需模式。
- **`graph.astream_events(version="v2")`**：走 LangChain Core 的通用回调事件流，会把图内每一个 `Runnable`（Prompt 模板、OutputParser、Retriever、Tool、Chain）的 `on_*_start` / `on_*_stream` / `on_*_end` 全部摊平上报。适合需要极细粒度观测非 LLM 组件内部事件的调试场景，但事件噪音大、序列化与调度开销也明显高于原生 `stream_mode`。


## 6. 小结

把 LangGraph 的 L2 流式传输层拆开来看，它的高效与灵活源于四个克制的工程设计：

1. **中心队列 + `get_waiter` 竞速机制**：所有流事件归一化为 `(ns, mode, payload)` 塞入中心队列；启用实时模式时将 `stream.wait` 包装为 `waiter` Future 加入 `FIRST_COMPLETED` 竞速池，在不破坏 BSP 同步屏障的前提下实现微秒级实时 `yield`。
2. **多模式分层触发**：`messages` 与 `custom` 在节点执行中途实时发射，`updates` 在单节点完成 `put_writes` 时立刻发射，`values` 在整步 `apply_writes` 完成后发射，按业务场景自由组合。
3. **回调继承实现零侵入 Token 截获**：`StreamMessagesHandler` 借助 `_StreamingCallbackHandler` + `run_inline = True` 让节点内的普通 `llm.invoke()` 自动流式吐字，并配合 `TAG_NOSTREAM` 过滤、`metadata["langgraph_node"]` 路由与 `self.seen` 按 ID 去重。
4. **`DuplexStream` 无缝穿透子图**：父图通过 `CONFIG_KEY_STREAM` 下传流管道，子图自动包装为双工流并携带层级 `checkpoint_ns`，让多层嵌套多 Agent 系统的实时可观测性保持扁平简洁。
