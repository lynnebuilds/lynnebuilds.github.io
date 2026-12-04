---
title: 'LangGraph 源码学习09：持久化存储引擎、序列化机制与长期记忆 Store'
description: '深入 langgraph-checkpoint 与 sqlite/postgres 源码，拆解 BaseCheckpointSaver 协议、三表分片与版本防冲突设计、JsonPlusSerializer 与加密扩展，以及 BaseStore 跨线程长期记忆。'
publishDate: '2026-12-04 16:30:00'
tags:
  - AI Agent
  - LangGraph
  - Python
  - 源码学习
category: 源码学习
---

## 1. 引言：从内存数据结构到真实落盘

在上一篇中，我们拆解了 `Checkpoint`、`CheckpointMetadata` 与 `CheckpointTuple` 的内存数据结构。但真正把 Agent 推向生产环境时，数据落盘层的工程细节才刚开始浮现：

- 同样是实现 `BaseCheckpointSaver`，为什么 `SqliteSaver` 只建了 **2 张表**，而 `PostgresSaver` 却拆出了 **3 张表**（多出一张 `checkpoint_blobs`）？
- 在 `checkpoint_writes` 表里，为什么普通节点输出遇到主键冲突时选择直接忽略（`DO NOTHING`），而异常和中断记录却要强制覆盖（`DO UPDATE`）？
- 查看数据库里的 `channel_versions`，为什么版本号不是简单的 `1, 2, 3`，而是形如 `"00000000000000000000000000000002.0.7318294..."` 的超长字符串？
- 既然 `Checkpointer` 已经能把状态持久化到 PostgreSQL，为什么 LangGraph 还要在同一个底层包里专门再造一套 `BaseStore`？

因此，这篇笔记直接深入 `libs/checkpoint/`、`libs/checkpoint-sqlite/` 与 `libs/checkpoint-postgres/` 源码，把**存储引擎实现、序列化与加密机制、跨线程长期记忆 Store** 这三块拼图一次啃透。


## 2. `BaseCheckpointSaver` 抽象协议与两处隐藏巧思

`BaseCheckpointSaver` 定义在 `libs/checkpoint/langgraph/checkpoint/base/__init__.py`，它为所有存储后端划定了 Sync / Async 双轨的最小协议面：

| 同步方法 | 异步方法 | 核心职责 |
| :--- | :--- | :--- |
| `get_tuple(config)` | `aget_tuple(config)` | 按 `thread_id` + `checkpoint_ns`（及可选 `checkpoint_id`）拉取完整 `CheckpointTuple` |
| `list(config, filter, before, limit)` | `alist(...)` | 按时间倒序遍历历史快照，支撑 `get_state_history` 与元数据过滤 |
| `put(config, checkpoint, metadata, new_versions)` | `aput(...)` | 在 Super-step 结束时原子写入新快照及本轮新增的通道版本 |
| `put_writes(config, writes, task_id, task_path)` | `aput_writes(...)` | 在节点刚执行完时，立刻把单任务半成品写入落盘（支撑部分失败恢复） |
| `delete_thread(thread_id)` / `prune(...)` | `adelete_thread(...)` / `aprune(...)` | 清理会话全量历史或按 `keep_latest` 策略裁剪旧快照 |

在这套看似常规的 CRUD 接口背后，藏着两处极容易被忽略、却决定了并发与分叉正确性的底层设计。

### 2.1 `WRITES_IDX_MAP`：用负索引隔离控制信号与业务写入

在 `put_writes` 中，同一个 `(thread_id, checkpoint_ns, checkpoint_id, task_id)` 下可能保存多条写入记录，主键里的序号 `idx` 并非一律从 `0, 1, 2...` 递增：

```python
# libs/checkpoint/langgraph/checkpoint/base/__init__.py

# 普通写入使用列表下标 (0, 1, 2...)；特殊控制写入映射到负索引，避免与业务写入冲突
WRITES_IDX_MAP = {ERROR: -1, SCHEDULED: -2, INTERRUPT: -3, RESUME: -4}
```

更妙的是，所有存储后端在执行 `put_writes` 时，都会根据写入集合是否全为负索引控制信号，切换**两种完全不同的冲突策略**（以 `PostgresSaver` 为例）：

```python
# libs/checkpoint-postgres/langgraph/checkpoint/postgres/__init__.py

def put_writes(self, config, writes, task_id, task_path=""):
    # 若全为特殊控制信号 (ERROR / SCHEDULED / INTERRUPT / RESUME)，允许覆盖更新 (DO UPDATE)
    # 若包含普通业务写入 (idx >= 0)，遇到主键冲突直接跳过 (DO NOTHING)
    query = (
        self.UPSERT_CHECKPOINT_WRITES_SQL
        if all(w[0] in WRITES_IDX_MAP for w in writes)
        else self.INSERT_CHECKPOINT_WRITES_SQL
    )
    ...
```

为什么必须区分对待？
1. **业务写入不可覆盖（`DO NOTHING` / `INSERT OR IGNORE`）**：某个并行任务成功完成后，其普通输出（`idx >= 0`）一旦落盘就成为既定事实。即使同一步里另一个节点失败导致整步恢复重放，也不允许覆写已成功任务的产出。
2. **控制信号必须可覆盖（`DO UPDATE` / `INSERT OR REPLACE`）**：如果一个任务第一次重试报了超时错误（`idx = -1`），第二次恢复又报了新异常，或者连续触发了新的中断/恢复标记，最新的控制状态必须覆盖旧记录，否则恢复器读到的永远是过时的报错。

### 2.2 `get_next_version`：32 位补零 + 随机后缀的防碰撞设计

虽然基类默认使用自增整数 `1, 2, 3`，但 `InMemorySaver`、`SqliteSaver` 和 `PostgresSaver` 都不约而同地重写了 `get_next_version`：

```python
# libs/checkpoint-postgres/langgraph/checkpoint/postgres/base.py

def get_next_version(self, current: str | None, channel: None) -> str:
    if current is None:
        current_v = 0
    elif isinstance(current, int):
        current_v = current
    else:
        current_v = int(current.split(".")[0])
    next_v = current_v + 1
    next_h = random.random()
    return f"{next_v:032}.{next_h:016}"
```

生成出来的版本号形如 `"00000000000000000000000000000002.0.6481920384719283"`，每一段都有明确目的：
- **前半段 32 位左侧补零**：在数据库的 `TEXT` 列里，字符串比较 `"10" < "2"`，但补零后 `"000...0002" < "000...0010"`，保证**字典序与数值单调递增严格一致**。
- **后半段随机小数 `next_h`**：这是为了给 **Time Travel（时间旅行分叉）** 兜底。假设你在 Checkpoint B（此时 `messages` 版本为 `2`）分叉出分支 C 和分支 D，两条分支都会把 `messages` 推进到第 `3` 版。如果没有随机后缀，两条分支在 `checkpoint_blobs` 表中就会撞上同一个主键 `(thread_id, checkpoint_ns, "messages", "000...0003")`，导致后写入的分支内容直接被 `ON CONFLICT DO NOTHING` 静默丢弃，加上随机后缀后，同一线程内任意分叉产生的同代版本都拥有全局唯一的 Blob 坐标。


## 3. 三大存储实现横向拆解：Memory vs SQLite vs Postgres

先从整体结构上对比 LangGraph 官方提供的三种内置 Checkpointer：

| 维度 | `InMemorySaver` | `SqliteSaver` / `AsyncSqliteSaver` | `PostgresSaver` / `AsyncPostgresSaver` |
| :--- | :--- | :--- | :--- |
| **底层结构** | 3 个内存 `defaultdict`（`storage` / `writes` / `blobs`） | **2 张表**（`checkpoints` + `writes`） | **3 张业务表**（`checkpoints` + `checkpoint_blobs` + `checkpoint_writes`）+ 迁移表 |
| **序列化时机** | 内存写入前依然完整调用 `serde.dumps_typed` | 整个 `checkpoint` 打包为单个 `BLOB` 落盘 | 标量内联进 `JSONB`，大对象按 `(channel, version)` 拆入 `checkpoint_blobs` |
| **并发与事务** | 无锁（仅适合单测与本地调试） | `PRAGMA journal_mode=WAL` + 单连接 `threading.Lock` | 支持 `ConnectionPool` / `AsyncConnectionPool` + `psycopg` Pipeline 批写 |
| **建表迁移** | 无需建表 | 首次读写时自动懒执行 `setup()` | 必须显式调用 `saver.setup()`，基于 `checkpoint_migrations` 增量升级 |

### 3.1 `InMemorySaver`：为什么放内存里还要做序列化？

翻看 `libs/checkpoint/langgraph/checkpoint/memory/__init__.py` 会发现，`InMemorySaver` 并没有直接把 Python 字典塞进 `self.storage`，而是严格维护了 `storage`、`writes`、`blobs` 三个字典，并且在 `put()` / `put_writes()` 时**照常调用 `self.serde.dumps_typed(...)` 转成字节流**，读取时再 `loads_typed` 还原。

这个看似“多此一举”的开销其实有两个工程价值：
1. **天然深拷贝隔离**：彻底斩断内存引用，防止外部代码或后续 Super-step 原地修改列表/字典污染历史快照。
2. **本地开发早暴露问题**：如果你不小心往 `State` 里塞了一个无法序列化的对象（比如数据库连接句柄或 lambda 闭包），用 `InMemorySaver` 跑本地单测时就会立刻报错，而不是等上线切到 `PostgresSaver` 才线上崩溃。

### 3.2 `SqliteSaver`：轻量双表与单锁约束

`libs/checkpoint-sqlite/langgraph/checkpoint/sqlite/__init__.py` 的建表脚本非常克制，只有两张表：

```sql
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint BLOB,
    metadata BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);

CREATE TABLE IF NOT EXISTS writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    task_path TEXT NOT NULL DEFAULT '',
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    value BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);
```

注意两个实战容易踩的坑：
1. **无 Blob 去重**：`SqliteSaver.put()` 直接把整个 `checkpoint`（含全量 `channel_values`）序列化成一坨 `BLOB` 写进单行。对于单机 Demo 或短任务足够简单，但通道多、轮次长时空间膨胀明显。
2. **单连接 + `threading.Lock()`**：`SqliteSaver` 在 `from_conn_string()` 中开启了 `check_same_thread=False`，靠实例级 `self.lock` 串行化所有游标操作；且它的异步方法（`aget_tuple` / `aput` 等）会直接抛出 `NotImplementedError`，在 `asyncio` 服务中必须换用基于 `aiosqlite` 的 `AsyncSqliteSaver`。

### 3.3 `PostgresSaver`：三表分片、标量内联与 Pipeline 批写

生产级 `PostgresSaver`（`libs/checkpoint-postgres/langgraph/checkpoint/postgres/`）的 Schema 设计明显高了一个维度，核心是 **3 张业务表**（外加记录版本号的 `checkpoint_migrations`）：

```
+-------------------------------------------------------------------+
| checkpoints (JSONB 骨架)                                          |
| PK: (thread_id, checkpoint_ns, checkpoint_id)                     |
| - parent_checkpoint_id                                            |
| - checkpoint (JSONB: channel_versions, versions_seen, 内联标量值)  |
| - metadata   (JSONB: source, step, parents, 可用 @> 操作符过滤)    |
+-------------------------------------------------------------------+
         |  通过 checkpoint -> 'channel_versions' 的 (channel, version) 关联
         v
+-------------------------------------------------------------------+
| checkpoint_blobs (按版本内容寻址的通道大对象池)                       |
| PK: (thread_id, checkpoint_ns, channel, version)                 |
| - type (序列化标签，如 'msgpack' / 'msgpack+aes' / 'empty')         |
| - blob (BYTEA 二进制载荷)                                          |
+-------------------------------------------------------------------+

+-------------------------------------------------------------------+
| checkpoint_writes (节点级半成品缓冲 & 中断/异常控制记录)               |
| PK: (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)       |
| - task_path (确保重放时按 writes_sort_key 确定序排序)                 |
| - channel, type, blob (BYTEA)                                     |
+-------------------------------------------------------------------+
```

来看 `PostgresSaver.put()` 源码中非常精妙的**标量内联 + 增量 Blob 写入**逻辑：

```python
# libs/checkpoint-postgres/langgraph/checkpoint/postgres/__init__.py

# 1. 拆分标量与复杂对象：基础类型直接内联留在 JSONB 中，其余弹出进入 blob_values
blob_values = {}
for k, v in checkpoint["channel_values"].items():
    if isinstance(v, _DeltaSnapshot):
        blob_values[k] = copy["channel_values"].pop(k)
        copy["channel_values"][k] = True
    elif v is None or isinstance(v, (str, int, float, bool)):
        pass
    else:
        blob_values[k] = copy["channel_values"].pop(k)

with self._cursor(pipeline=True) as cur:
    # 2. 仅针对本轮发生变化的 new_versions 写 checkpoint_blobs（ON CONFLICT DO NOTHING）
    if blob_versions := {k: v for k, v in new_versions.items() if k in blob_values}:
        cur.executemany(
            self.UPSERT_CHECKPOINT_BLOBS_SQL,
            self._dump_blobs(thread_id, checkpoint_ns, blob_values, blob_versions),
        )
    # 3. 写入轻量级 checkpoints 骨架行
    cur.execute(
        self.UPSERT_CHECKPOINTS_SQL,
        (thread_id, checkpoint_ns, checkpoint["id"], checkpoint_id, Jsonb(copy), ...),
    )
```

这段 20 行代码同时解决了三个生产痛点：
1. **消除未变更通道的写放大（按版本号去重共享）**：注意 `checkpoint_blobs` 的主键是 `(thread_id, checkpoint_ns, channel, version)`，**里面没有 `checkpoint_id`**；而 `checkpoints` 表通过 `.pop(k)` 移除了大对象本体，只保留 `"channel_versions"` 版本指针。假设第 1 步检索出一个 2 MB 的 `retrieved_docs`（版本 `v1`），后续 20 个 Super-step 只在更新 `messages` 而没动 `retrieved_docs`：由于 `new_versions` 仅包含本轮版本号递增的通道，`retrieved_docs` 不会再触发 Blob 写入；后续 20 行 `checkpoints` 骨架只需记录 `"retrieved_docs": "v1"`，读取时通过 `channel_versions` 全部 JOIN 指向 `checkpoint_blobs` 中的**同一行 `("retrieved_docs", "v1")`**（注：每步都在追加变化的 `messages` 通道由于版本号持续递增，仍会每步产生新 Blob，这也是新版引入实验性 `DeltaChannel` 的动因）。
2. **避免小标量产生多余 Blob 行**：`int`、`bool`、`str` 等基础标量直接内联在 `checkpoints.checkpoint` 的 JSONB 里，既省去写入 `checkpoint_blobs` 的开销，又方便直接用 SQL 查看状态。
3. **一次查询拼装 + Pipeline 降延迟**：
   - 读取时，`SELECT_SQL` 通过 `jsonb_each_text(checkpoint -> 'channel_versions') INNER JOIN checkpoint_blobs` 加上 `checkpoint_writes` 子查询，**单条 SQL** 就能把骨架、所有历史版本 Blob 和挂起写入一次性拉回。
   - 写入时，`_cursor(pipeline=True)` 利用 `psycopg` 的 **Pipeline 模式**将多条 `executemany` 与 `execute` 打包发送，减少数据库网络往返（RTT）；同时生产部署务必使用 `ConnectionPool` / `AsyncConnectionPool`，并在建连时开启 `autocommit=True`（因为 `setup()` 里包含 `CREATE INDEX CONCURRENTLY`，PostgreSQL 禁止该语句在显式事务块内运行）。

---

## 4. 序列化引擎：`SerializerProtocol`、`JsonPlusSerializer` 与静态加密

在 `libs/checkpoint/langgraph/checkpoint/serde/` 中，LangGraph 把“如何把 Python 对象变成字节流”完全抽象成了一个极简的协议。

### 4.1 `(type, bytes)` 自描述契约

```python
# libs/checkpoint/langgraph/checkpoint/serde/base.py

@runtime_checkable
class SerializerProtocol(Protocol):
    def dumps_typed(self, obj: Any) -> tuple[str, bytes]: ...
    def loads_typed(self, data: tuple[str, bytes]) -> Any: ...
```

之所以不是返回裸 `bytes`，而是返回 `(type_tag, bytes)` 二元组，是因为**类型标签与字节载荷分离**带来极强的演进弹性：
- 同一张数据库表里可以同时共存历史版本的 `"json"` 行、默认高性能的 `"msgpack"` 行、原生二进制的 `"bytes"` 行、空值 `"null"` 行，以及叠加加密后的 `"msgpack+aes"` 行；
- 存储层只需老实保存 `type` 和 `blob` 两列，完全不需要关心里面用的是什么序列化协议。

### 4.2 `JsonPlusSerializer`：基于 `ormsgpack` 的扩展编码与安全白名单

`BaseCheckpointSaver` 默认使用的 `JsonPlusSerializer` 底层早已从标准 `json` 切换为 Rust 编写的 **`ormsgpack`**（二进制体积更小、速度远超 JSON），并且保留了对老数据 `"json"` 格式的向后兼容读取。

纯 MessagePack 原生只支持基础类型，而 Agent 的 `State` 里充满了 `HumanMessage`、`AIMessage`、Pydantic Model、`dataclass`、`UUID`、`datetime`、`Enum`、`Send` 甚至 `numpy.ndarray`。LangGraph 在 `jsonplus.py` 中定义了 8 个 `ormsgpack.Ext` 扩展码（`EXT_CONSTRUCTOR_SINGLE_ARG = 0` 到 `EXT_DELTA_SNAPSHOT = 7`）：

```python
# libs/checkpoint/langgraph/checkpoint/serde/jsonplus.py (精简)

def _msgpack_default(obj: Any) -> str | ormsgpack.Ext:
    if hasattr(obj, "model_dump") and callable(obj.model_dump):  # Pydantic v2 (含 LangChain BaseMessage)
        return ormsgpack.Ext(
            EXT_PYDANTIC_V2,
            _msgpack_enc((obj.__class__.__module__, obj.__class__.__name__, obj.model_dump(), "model_validate_json")),
        )
    elif dataclasses.is_dataclass(obj):
        return ormsgpack.Ext(
            EXT_CONSTRUCTOR_KW_ARGS,
            _msgpack_enc((obj.__class__.__module__, obj.__class__.__name__, {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)})),
        )
    elif isinstance(obj, UUID):
        return ormsgpack.Ext(EXT_CONSTRUCTOR_SINGLE_ARG, _msgpack_enc((obj.__class__.__module__, obj.__class__.__name__, obj.hex)))
    elif isinstance(obj, datetime):
        return ormsgpack.Ext(EXT_METHOD_SINGLE_ARG, _msgpack_enc((obj.__class__.__module__, obj.__class__.__name__, obj.isoformat(), "fromisoformat")))
    ...
```

**生产级安全考点：反序列化白名单（Strict Msgpack）**
既然反序列化时要靠 `(module, class_name)` 动态 `importlib.import_module` 并实例化对象，如果攻击者能够篡改你的 Checkpoint 数据库，就可能构造恶意类型触发任意代码执行。
因此源码在 `_create_msgpack_ext_hook` 中内置了三层防线：
1. **`SAFE_MSGPACK_TYPES` 内置安全集**：涵盖 `langchain_core.messages`、`langgraph` 自身类型和标准库基础类型，始终放行。
2. **严格模式开关**：默认情况下对未注册的自定义类型会放行并打印一次性警告；在生产环境中设置环境变量 `LANGGRAPH_STRICT_MSGPACK=true`，或显式传入 `JsonPlusSerializer(allowed_msgpack_modules=[("my_app.models", "UserProfile")])`，即可彻底拦截白名单之外的动态类构造。
3. **`pickle_fallback` 默认关闭**：除非手动传入 `pickle_fallback=True`，否则遇到不可序列化的对象会直接抛出 `MsgpackEncodeError` 而不是静默降级到高危的 `pickle`。

### 4.3 `EncryptedSerializer`：零侵入的装饰器落盘加密

如果业务涉及敏感隐私对话需要落盘加密，LangGraph 提供了基于装饰器模式的 `EncryptedSerializer`（`libs/checkpoint/langgraph/checkpoint/serde/encrypted.py`）：

```python
# libs/checkpoint/langgraph/checkpoint/serde/encrypted.py (核心逻辑)

class EncryptedSerializer(SerializerProtocol):
    def dumps_typed(self, obj: Any) -> tuple[str, bytes]:
        typ, data = self.serde.dumps_typed(obj)
        ciphername, ciphertext = self.cipher.encrypt(data)
        # 在原始 type 标签后拼接 "+加密算法名"，例如 "msgpack+aes"
        return f"{typ}+{ciphername}", ciphertext

    def loads_typed(self, data: tuple[str, bytes]) -> Any:
        enc_cipher, ciphertext = data
        # 向后兼容：老的未加密历史数据（无 "+" 号）直接透传给内层 serde 解码
        if "+" not in enc_cipher:
            return self.serde.loads_typed(data)
        typ, ciphername = enc_cipher.split("+", 1)
        decrypted_data = self.cipher.decrypt(ciphername, ciphertext)
        return self.serde.loads_typed((typ, decrypted_data))
```

内置的 `EncryptedSerializer.from_pycryptodome_aes()` 默认读取 `LANGGRAPH_AES_KEY` 环境变量，采用 **AES-EAX** 认证加密模式，将 `16 字节 nonce + 16 字节 tag + 密文` 拼成最终 `bytes`，既加密内容又防篡改；而且因为 `loads_typed` 判断 `"+" not in enc_cipher`，存量未加密系统可以平滑原地开启加密，无需停机迁移历史表数据。


## 5. 跨线程长期记忆：`BaseStore` 与 `Store vs Checkpoint` 边界

有了 `Checkpointer`，单次会话（`thread_id`）内的上下文记忆已经完美解决。但现实中的 AI 助手还需要**跨会话的长期记忆**——比如用户昨天在 `thread-1` 里说“我回复偏好简洁、只用 Python 3.12”，今天新开了 `thread-2`，Agent 依然应该记得这条偏好。

把这类信息塞进 `Checkpoint` 是行不通的，因为 Checkpoint 强绑定 `thread_id` 且每次 Super-step 都在复制状态快照。于是 `langgraph-checkpoint` 在同包内提供了独立的 **`langgraph.store`** 子系统。

### 5.1 为什么 `BaseStore` 的核心抽象不是 CRUD，而是 `batch(ops)`？

打开 `libs/checkpoint/langgraph/store/base/__init__.py`，你会发现 `BaseStore` 只有两个抽象方法——**`batch(ops)`** 和 **`abatch(ops)`**：

```python
# libs/checkpoint/langgraph/store/base/__init__.py

Op = GetOp | SearchOp | PutOp | ListNamespacesOp

class BaseStore(ABC):
    @abstractmethod
    def batch(self, ops: Iterable[Op]) -> list[Result]: ...

    @abstractmethod
    async def abatch(self, ops: Iterable[Op]) -> list[Result]: ...

    # 上层的 get / put / delete / search / list_namespaces 全部只是封装成单元素 Op 后调用 batch/abatch
```

这种 **Command / Operation 对象化 + 统一批处理** 的设计，直接支撑了 `libs/checkpoint/langgraph/store/base/batch.py` 中的 `AsyncBatchedBaseStore` 优化：
当多个并行节点在同一个事件循环 tick 内各自调用 `await store.aget(...)` 或 `await store.aput(...)` 时，请求不会立刻各自打一次数据库，而是先写入 `self._aqueue` 并返回一个 `asyncio.Future`，由后台协程把队列里积攒的一批 `Op` 合并成单次 `abatch(ops)` 批量提交给数据库，大幅降低高并发下的数据库连接与 Embedding API 往返开销。

> 注意：在 `AsyncBatchedBaseStore` 中还内置了 `@_check_loop` 防呆检查——如果你在异步事件循环主线程里误调了同步的 `store.get()`，它会直接抛出 `asyncio.InvalidStateError` 阻止死锁。

### 5.2 层级命名空间、语义向量检索与 TTL 生命周期

Store 中的每条记录抽象为 `Item(namespace, key, value, created_at, updated_at)`：
- **层级命名空间 `namespace: tuple[str, ...]`**：类似文件系统路径，例如 `("users", user_id, "preferences")` 或 `("org_1", "memories")`，支持前缀/后缀通配符查询。
- **双表结构与向量检索**：以 `PostgresStore`（`libs/checkpoint-postgres/langgraph/store/postgres/base.py`）为例，底层建有两张表：

```sql
-- 主文档表：按 (prefix, key) 定位，支持 JSONB 过滤与按条目 TTL 过期
CREATE TABLE IF NOT EXISTS store (
    prefix text NOT NULL,
    key text NOT NULL,
    value jsonb NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    expires_at TIMESTAMP WITH TIME ZONE,
    ttl_minutes INT,
    PRIMARY KEY (prefix, key)
);

-- 向量索引表（需 pgvector 扩展）：支持对单条 JSON 内的特定 JSONPath 字段分别建向量索引
CREATE TABLE IF NOT EXISTS store_vectors (
    prefix text NOT NULL,
    key text NOT NULL,
    field_name text NOT NULL,          -- 如 "$", "summary", "context[*].content"
    embedding vector(1536),            -- 支持 HNSW / IVFFlat / halfvec
    PRIMARY KEY (prefix, key, field_name),
    FOREIGN KEY (prefix, key) REFERENCES store(prefix, key) ON DELETE CASCADE
);
```

通过 `index={"dims": 1536, "embed": ..., "fields": ["summary", "facts[*]"]}`，你在调用 `store.put(...)` 存入结构化 JSON 时，Store 会自动按 JSONPath 抽取出指定字段计算向量写入 `store_vectors`；随后 `store.search(("users", "u1"), query="用户的编程习惯", filter={"category": "coding"})` 就能同时完成 **命名空间前缀裁剪 + JSONB 结构化过滤 + pgvector 语义相似度打分**，返回带 `score` 的 `SearchItem`。同时配合 `TTLConfig`（支持读刷新 `refresh_on_read` 与后台周期清理），可以轻松实现短期缓存记忆的自动淘汰。

### 5.3 架构分水岭：`Checkpoint` vs `Store`

在设计真实 Agent 系统时，务必划清二者的职责边界：

| 对比维度 | `Checkpointer`（短期执行态 / 会话记忆） | `BaseStore`（跨线程长期记忆） |
| :--- | :--- | :--- |
| **核心作用域** | 强绑定单条会话 `thread_id`（及子图 `checkpoint_ns`） | 跨任意 `thread_id` 共享，按业务 `namespace` 组织（如 `("users", uid)`） |
| **数据结构** | 完整 `State` 通道快照 + BSP 调度游标（版本/父指针/挂起写） | 键值 JSON 文档（`Item`）+ 可选多字段向量索引（`SearchItem`） |
| **历史与不可变性** | **只追加、不可变版本树**，天然支持断点恢复与 Time Travel | **原地更新（Upsert）与删除**，只维护当前最新知识，不保留快照链 |
| **读写驱动方** | 由 **Pregel 引擎在每个 Super-step 自动读写**，业务节点无感知 | 由 **业务节点显式注入调用**（通过节点参数 `store: BaseStore` 主动读写） |
| **典型存放内容** | 当前对话消息流、工具调用中间产物、审批中断现场 | 用户长期画像/偏好、跨会话经验总结、共享知识条目、语义记忆库 |


## 6. 小结

梳理完 `langgraph-checkpoint` 与 `sqlite`/`postgres` 后端源码，LangGraph 整个 L3 持久化层的设计脉络已经完全闭环：

1. **协议分层与写入语义隔离**：`BaseCheckpointSaver` 统一了 Sync/Async 存储契约；通过 `WRITES_IDX_MAP` 负索引将业务输出（`DO NOTHING` 防覆写）与控制信号（`DO UPDATE` 保持最新）严格区分，并用 `32 位补零 + 随机后缀` 版本号消除 Time Travel 分叉时的 Blob 主键碰撞。
2. **从开发到生产的平滑演进**：`InMemorySaver` 照常走序列化以提前暴露类型问题；`SqliteSaver` 以 WAL + 双表满足轻量级单机落盘；`PostgresSaver` 则通过**三表分片（`checkpoints` / `checkpoint_blobs` / `checkpoint_writes`）+ 标量内联 + Pipeline 批写**，解决长流程中未变更通道的存储写放大问题。
3. **自描述序列化与安全边界**：`(type, bytes)` 协议让 `JsonPlusSerializer`（`ormsgpack` + Ext 扩展码）与 `EncryptedSerializer`（`"msgpack+aes"` 装饰器）解耦组合；生产环境可通过 `LANGGRAPH_STRICT_MSGPACK=true` 与白名单收紧反序列化安全面。
4. **短期快照与长期记忆解耦**：`Checkpointer` 负责引擎自动驱动的线程级不可变快照树，而 `BaseStore` 基于 `batch/abatch` 批处理抽象、层级命名空间、`pgvector` 语义检索与 TTL 机制，补齐了跨会话长期记忆的最后一块拼图。
