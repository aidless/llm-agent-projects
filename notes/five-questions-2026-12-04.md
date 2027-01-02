# 五问：llm-agent-projects（2026-12-04）

题面：`.agent-memory/prompts/five-questions.md`（唯一载体）。本轮**只审不改**：不修改项目源码/数据/配置，不 commit，不 push。
升级背景：机器层基线 `.agent-memory/five-questions/llm-agent-projects.md` 登记级别为 **auto**（Q1 只有静态信号、Q4/Q5 未做），本轮升级为 **full**。
采样口径：仓库含 17 个编号子项目 + `archive/`，规模过大，**本轮按「静态全仓扫描 + 4 个子项目实跑 + 2 个热点深挖」采样**，未逐个跑完 17 个子项目的测试与基准；采样范围在每节写明。

底物（命令原文 + 输出原文）：
- `git -C llm-agent-projects rev-parse HEAD` → `5b8f08da3dd4051ac76387ffb9c6ba0d082a243c`（`git log -1 --oneline` → `5b8f08d ci: pr-checks 去掉假绿（不再用 || true 和 command -v pytest 吞掉失败），编译检查改为阻断；测试由 ci.yml 负责`）。
- `git -C llm-agent-projects status --porcelain` → **12 个未提交改动**（本轮不还原，只记录，见下）。
- `du -sh llm-agent-projects` → `16M`；`df -h .` → `/dev/nvme1n1p5 613G 587G 19G 97% /`。

## verifier（本轮实跑；下列每行数字均附命令或路径作为 source）

- 资源闸：`python3 scripts/resource-guard.py --check` → **无 stdout，`GUARD_EXIT=2`**（`scripts/resource-guard.py:316` `LEVELS = {"ok": 0, "warn": 1, "crit": 2}`，故 exit 2 = **crit**）；`python3 scripts/resource-guard.py --once --json` → `"level":"crit"`，原因 `"disk/"` `"crit"` `"/ 已用 95.89% > 95.0%且只剩 18.9G < 20.0G"`，`"extra":["磁盘 crit：只告警，不熔断 CPU（收紧 CPU 救不了磁盘）"]`；同次采样 `"cpu_idle_pct":53.23`、`"mem_avail_gb":4.14`（`"mem_avail_pct":27.66`）、`"cpu_temp":78.75`、`"gpu_mem_free_pct":99.76`、`"fan_rpms":[3061,3703]`、`"throttled":false`。**磁盘 crit 照实记录**；据此本轮全部重活加 `nice -n 10`、单命令 `timeout` ≤120s、探针产物只落 `/tmp` 且用完即删（`/tmp/fq22_bench.py`、`/tmp/fq22_sandbox.py`，均非项目文件）。
- 规模：`find . -name '*.py' -not -path './.git/*' -not -path '*/__pycache__/*' -print0 | xargs -0 wc -l | tail -1` → `79502 total`；`find . -path '*/test*' -name 'test_*.py' -not -path './.git/*' | wc -l` → `91`；测试行数同法 `wc -l` → `16608 total`。生产/工具代码 = `79502 - 16608 = 62894` 行（由前两个 `wc -l` 输出相减）。
- 子项目规模（`for d in [0-9]*/; do find "$d" -name '*.py' -not -path '*/__pycache__/*' -print0 | xargs -0 cat | wc -l; done | sort -rn`，命令输出）：`7822 06-lora-finetune/`、`4674 09-multimodal-doc-understanding/`、`4498 19-voice-ai-assistant/`、`4436 14-mcp-tool-integration/`、`4399 01-rag-knowledge-base/`、`4389 18-agent-long-term-memory/`、`4203 17-llm-observability/`、`4031 20-llm-eval-benchmark/`、`4022 04-guardrails-chat/`、`3895 07-code-review-agent/`、`3647 15-agent-security-sandbox/`、`3560 02-agent-workflow/`、`3314 11-dify-workflow/`、`3059 16-kg-rag-fusion/`、`2770 12-prompt-eval-framework/`、`2767 03-multi-model-gateway/`、`2602 05-vector-db-manager/`（17 个子项目，命令输出）。
- 未提交改动（外部改动，本轮**只记录不还原**）：`git diff --stat | tail -20` → `12 files changed, 61 insertions(+), 13 deletions(-)`；逐文件 `sha256sum | cut -c1-16` + `stat -c '%y'`：
  | sha256[:16] | mtime | 文件 |
  |---|---|---|
  | `f0f0fc540031b697` | `2026-11-13 22:29:58` | `06-lora-finetune/scripts/train_qlora_smoke.py` |
  | `8eb4eb4a0b7d06f5` | `2026-11-13 22:30:23` | `06-lora-finetune/training/training_config.py` |
  | `e617142022070ebd` | `2026-11-14 00:51:48` | `09-multimodal-doc-understanding/ocr/preprocessor.py` |
  | `80448294c957f364` | `2026-11-14 00:51:29` | `11-dify-workflow/nodes/aggregate_node.py` |
  | `a0b0f2932bc3f3a9` | `2026-11-14 00:52:06` | `11-dify-workflow/nodes/base.py` |
  | `8f76e1f7e1eaaa99` | `2026-11-14 00:51:48` | `11-dify-workflow/nodes/code_node.py` |
  | `da3b4d23755ed6e8` | `2026-11-14 00:51:48` | `11-dify-workflow/nodes/condition_node.py` |
  | `f25a0e6eb042eb5e` | `2026-11-14 00:51:48` | `11-dify-workflow/nodes/http_node.py` |
  | `2bcd85de9ac67187` | `2026-11-14 00:51:48` | `11-dify-workflow/nodes/llm_node.py` |
  | `28266bebfcfad5d0` | `2026-11-14 00:51:48` | `11-dify-workflow/nodes/loop_node.py` |
  | `0af677debfd50456` | `2026-11-14 00:51:48` | `11-dify-workflow/nodes/sub_workflow_node.py` |
  | `efb7546dfa457642` | `2026-11-14 00:51:48` | `11-dify-workflow/nodes/timer_node.py` |
  （命令：`git diff --name-only | while read f; do sha256sum "$f" | cut -c1-16; stat -c '%y' "$f"; done`。）
- 测试可跑性（4 个子项目采样实跑，`cd <子项目> && timeout 90 nice -n 10 python3 -m pytest -q`）：
  - `16-kg-rag-fusion` → `98 passed in 2.50s`（命令输出）。
  - `01-rag-knowledge-base` → `INTERNALERROR> google.protobuf.runtime_version.VersionError: Detected incompatible Protobuf Gencode/Runtime versions when loading google/rpc/error_details.proto: gencode 6.33.5 runtime 5.29.6.`，`1 warning in 1.47s`（命令输出）。
  - `05-vector-db-manager` → 同一条 protobuf `INTERNALERROR`，`1 warning in 31.93s`（命令输出）。
  - `12-prompt-eval-framework` → `INTERNALERROR> E   ModuleNotFoundError: No module named 'nltk'`，`no tests ran in 0.07s`（命令输出）。
- Q1 基准（本轮临时脚本 `/tmp/fq22_bench.py`，`timeout 110 nice -n 10 python3 /tmp/fq22_bench.py`，命令输出；被测对象 `09-multimodal-doc-understanding/rag/document_indexer.py` 的 `SimpleVectorStore`）：
  ```
  n=50  incr_add=0.050s bulk_add=0.002s query=0.02ms
  n=100 incr_add=0.179s bulk_add=0.003s query=0.03ms
  n=200 incr_add=0.747s bulk_add=0.007s query=0.06ms
  n=400 incr_add=3.318s bulk_add=0.024s query=0.13ms
  top_k=-1 -> [(0, 0.5714285714285714), (1, 0.5714285714285714)]
  top_k=0  -> []
  ```
- Q3 沙箱超时绕过复现（本轮临时脚本 `/tmp/fq22_sandbox.py`，`timeout 60 nice -n 10 python3 /tmp/fq22_sandbox.py`，命令输出）：
  ```
  returned_after=1.01s err=TimeoutError('Execution timed out after 1.0 seconds') timed_out=True
  runaway_threads_still_alive=1 spin_len=1746002
  cpu_time_reported=1.000 (real spin continues)
  ```
- 静态扫描（`grep -rn ... --include=*.py .`）：`except:` 共 `8` 处（其中 `7` 处紧跟 `pass`）；`== None` 共 `5` 处；`TODO|FIXME` 共 `7` 处；`shell=True` 共 `4` 处；`eval/exec` 动态执行见 `15-agent-security-sandbox/sandbox/executor.py:147`（`grep -rn "shell=True"` / `grep -rn "except:" -A1` / `grep -rn "== None"` / `grep -rn "TODO\|FIXME"` 命令输出）。

---

## 1. 把这段代码的性能提升 100 倍（题面 `.agent-memory/prompts/five-questions.md:29`）

**裁决：部分采纳——在「文档批量入库」这条路径上，实测已有 138 倍的可达倍数（超过 100 倍目标），但本轮只审不改，未落地；检索路径达不到也不必达到。**

- 基线（实测，命令见 verifier）：`SimpleVectorStore` 逐块入库 `n=400` → `incr_add=3.318s`；同批一次性入库 `n=400` → `bulk_add=0.024s`（`/tmp/fq22_bench.py` 输出）。两者**终态相同**：`add()` 只做 `self.chunks.extend(chunks)` + `self._rebuild_index()`（`09-multimodal-doc-understanding/rag/document_indexer.py:42-45`），`_rebuild_index` 从 `self.chunks` 全量重算 `_doc_vectors` 与 `_idf`（`:60-84`），故逐块调用是「每块重算全库」。
- 可达倍数：`3.318 / 0.024 = 138.25` 倍（由上面两个实测秒数相除，`/tmp/fq22_bench.py` 输出）。这是**同一功能、同一终态**下的实测倍数，不是把目标数字当结果；它成立的前提是调用方能一次性拿到全部 chunk（`document_indexer.py:42` 的 `chunks: List[DocumentChunk]` 参数本就支持）。
- 瓶颈依据（复杂度，非猜测）：`n` 从 `200`→`400`（2 倍），`incr_add` 从 `0.747s`→`3.318s`（`4.44` 倍，命令输出），是超线性增长；`_rebuild_index` 内层对每个 chunk 调 `_tokenize`（`:47-58`，含 `re.findall` 两次 + 2-gram 循环）并重建 `df`（`:70-79`），逐块调用即 `O(n²)`。`bulk_add` 从 `n=200` 的 `0.007s` 到 `n=400` 的 `0.024s`（`3.4` 倍，命令输出）同为超线性，但常数小两个数量级。
- 达不到的部分：检索路径 `search` 在 `n=400` 时 `query=0.13ms`（命令输出），100 倍即 `0.0013 ms`，低于单次 Python 函数调用开销，**做不到也不需要**；`search` 的真实瓶颈是 `:105-112` 对全部文档线性扫 + `:114` 全量 `sort`（`O(n log n)`），可用 `heapq.nsmallest` 换掉排序常数，但那是常数级收益，**未测量**，不写为收益。
- 未实施：本轮不改代码，`git status --porcelain` 仍为 verifier 中那 12 个文件（命令输出），**实测落地提升 0 倍**；138 倍是「按现有 API 换调用方式」的实测可达值，不是已交付收益。
- 采样口径：只深挖 `09-multimodal-doc-understanding` 一处；`05-vector-db-manager/services/vector_store.py`、`16-kg-rag-fusion/rag/vector_store.py` 同样是自研向量检索（`find` 输出），**未测**，不外推。

## 2. 删掉一半代码，同时保留所有功能（题面 `.agent-memory/prompts/five-questions.md:33`）

**裁决：不采纳「删一半」（`62894` 行生产代码里可证安全删除量远小于一半）；但采纳一条有判据的瘦身方向：把教程文本从 `.py` 源文件搬出去。**

- 规模：生产/工具 `62894` 行、测试 `16608` 行（verifier 中 `wc -l` 输出相减）；删一半即 `31447` 行，**本轮找不到这么多可证安全的删除量**。
- 功能保全判据（现状）：4 个采样子里只有 `16-kg-rag-fusion` 能跑测试 → `98 passed in 2.50s`（命令输出）；另 3 个**在收集阶段就崩**（protobuf `gencode 6.33.5 runtime 5.29.6` 冲突 ×2、缺 `nltk` ×1，命令输出）。**在 3/4 采样项目测试跑不起来的前提下，任何删除都无法证明「功能没少」**——这是本条不采纳的硬判据，不是「无需修改」。
- 机器层基线的死符号/静态信号**大量是假阳**，本轮逐条核对后不采纳为删除依据：
  - `shell=True` 4 处中，`07-code-review-agent/tests/test_agents.py:33` 的 `subprocess.call(cmd, shell=True)` 位于 `SECURITY_CODE` **字符串字面量内**（`test_agents.py:21-35` 是待审代码样本，不是项目代码）；`06-lora-finetune/scripts/gen_part8.py:85` 的 `shell=True` 出现在教程正文里（`nl -ba` 输出）。
  - 可变默认参数 `def process(data, items=[])` 在 `07-code-review-agent/tests/test_agents.py:61`，同样是 `LOGIC_CODE` 字符串样本（`:60-68`）。
  - `== None` 5 处中 3 处在 `07-code-review-agent/tests/test_agents.py:66`、`tests/test_workflow.py:24`、`github/client.py:191`，前两处是样本字符串、`:191` 是 diff 文本（`grep` 输出）；`agents/logic_agent.py:126` 正是**检测器本身**在提示「将 == None 改为 is None」。
  - 结论：机器层报的 37 处可变默认参数 / 36 处吞异常 / 27 处 eval-exec / 4 处 shell=True / 5 处 `== None`（`.agent-memory/five-questions/llm-agent-projects.md`）**不能直接当缺陷计数**，需先剔除字符串字面量与教程数据；本轮只核对了 `07-code-review-agent` 与 `06-lora-finetune/scripts/gen_part*.py` 两处来源，其余子项目未逐一核对。
- 真正可瘦身的部分（有判据）：`06-lora-finetune/scripts/*.py` 共 `3755` 行（`wc -l` 输出），其中 `gen_part*.py` 共 `628` 行（`wc -l 06-lora-finetune/scripts/gen_part*.py | tail -3` 输出）；`gen_part3.py` 单文件 `85726` 字符里 `80295` 字符是字符串字面量，占 `93.7%`（`python3 -c` 用 `ast` 统计，命令输出）。把教程正文搬到 `.jsonl`/`.md` 数据文件，可让 `06-lora-finetune` 的「代码行」从 `3755` 降到约 `628×(1-0.937)+…` 量级——**精确前后行数未测**（本轮不改），不写具体收益数字。
- 死代码（本轮确证 1 处）：`15-agent-security-sandbox/sandbox/resource_limiter.py:92` 创建一个 `threading.Thread(target=lambda: setattr(target, 'result', target()))` 后**从未 `start()`**，紧接着在 `:101` 被新线程覆盖；`target()` 函数（`:83-88`）随之成为死代码（`nl -ba ... | sed -n '88,104p'` 输出）。这是可证安全删除的 `6` 行左右，量级远小于 `31447` 行。

## 3. 找出所有潜在的边界条件和逻辑漏洞（题面 `.agent-memory/prompts/five-questions.md:37`）

**裁决：采纳（按六类枚举；复现出 2 条真漏洞，另有 3 条由代码定位但本轮未复现，理由随条给出）。**

### 3.1 `top_k` 为负数时静默返回「除最后一条外全部」（输入域）— 真漏洞，已复现
- 位置：`09-multimodal-doc-understanding/rag/document_indexer.py:114-115`
  ```python
  scores.sort(key=lambda x: -x[1])
  return scores[:top_k]
  ```
- 复现命令：`cd llm-agent-projects && timeout 110 nice -n 10 python3 /tmp/fq22_bench.py`（脚本内对 3 个 chunk 的库调 `s.search("hello", top_k=-1)`）
- 复现输出：`top_k=-1 -> [(0, 0.5714285714285714), (1, 0.5714285714285714)]`；对照 `top_k=0 -> []`（命令输出）。
- 机理：`top_k=-1` 走 Python 切片 `scores[:-1]`，返回 3 条里的前 2 条，调用方拿到「看起来正常」的结果而不是报错或空列表；`top_k=0` 反而正确返回 `[]`。
- 修法：`search` 入口校验 `top_k >= 0`，负数抛 `ValueError`（或归一为 `0`）。验证：`search("hello", top_k=-1)` 必须抛错或返回 `[]`，`top_k=0` 与正数行为不变。

### 3.2 沙箱超时只报警不杀线程，失控代码继续吃满 CPU（资源上限 / 时序）— 真漏洞，已复现
- 位置：`15-agent-security-sandbox/sandbox/resource_limiter.py:101-113`（`thread.daemon = True`；`thread.join(timeout=self.max_time)`；`if thread.is_alive(): ... error = TimeoutError(...)`）
- 复现命令：`cd llm-agent-projects && timeout 60 nice -n 10 python3 /tmp/fq22_sandbox.py`（`ResourceLimiter(max_time=1.0, max_memory_mb=256, cpu_time_limit=1.0)` 执行一个自旋 8 秒的函数）
- 复现输出：
  ```
  returned_after=1.01s err=TimeoutError('Execution timed out after 1.0 seconds') timed_out=True
  runaway_threads_still_alive=1 spin_len=1746002
  cpu_time_reported=1.000 (real spin continues)
  ```
- 机理：超时后 `execute_with_limits` 返回 `TimeoutError` 并把 `usage.timed_out=True`，但线程**没有被终止**（Python 无法强杀线程，`daemon=True` 只保证主进程退出时不阻塞）。调用方（`sandbox/executor.py:161`）拿到超时结果就认为执行已结束，失控线程继续运行——复现里它在「超时」之后又自旋了 `1746002` 次。攻击面：任何能在沙箱里写 `while True: pass` 的输入，都能以「每次调用泄漏一个满核线程」的方式绕过 `max_execution_time` 与 `cpu_time_limit`。
- 修法：改用子进程（`multiprocessing`/`subprocess`）执行并在超时时 `kill()`；或把 `max_execution_time` 降级为「仅报告」并在文档/返回结构里显式标注 `thread_still_running=True`，同时在 `executor.py:161` 之后拒绝复用该进程。
- 验证：超时后 `threading.enumerate()` 中不得残留该线程；`psutil` 采样进程 CPU 占用在超时后 1 秒内回落。

### 3.3 `cpu_time` 是被上限截断的假数字，CPU 限额永远不会「超」（时序 / 失败注入）— 已定位，未复现
- 位置：`15-agent-security-sandbox/sandbox/resource_limiter.py:110` `usage.cpu_time = min(elapsed, self.cpu_time_limit)`
- 判据：`min(...)` 使 `cpu_time` 在数学上不可能超过 `cpu_time_limit`，因此任何「CPU 超限」的下游判定恒为假。3.2 的复现输出里 `cpu_time_reported=1.000` 正是被钳到 `1.0` 的结果（而真实自旋持续了 8 秒）。
- 未复现理由：不需要独立复现——它与 3.2 是同一次运行的同一行输出（`/tmp/fq22_sandbox.py` 输出 `cpu_time_reported=1.000`），单独造一次「CPU 超限被检出」的用例只会重复 3.2 的证据。
- 修法：改用 `time.process_time()` 在子线程外测，或在子进程方案下取 `resource.getrusage(RUSAGE_CHILDREN)`。验证：自旋 8 秒 / 限额 1 秒时 `usage.cpu_time` 必须 `> 1.0` 且 `cpu_exceeded=True`。

### 3.4 内存限额取的是**整个进程** RSS，与沙箱无关（资源上限）— 已定位，未复现
- 位置：`15-agent-security-sandbox/sandbox/resource_limiter.py:121-124` `process = psutil.Process(os.getpid())` → `usage.memory_used_mb = process.memory_info().rss / (1024*1024)` → 与 `self.max_memory_mb` 比较
- 判据：沙箱内存用量被替换成宿主进程 RSS。两个方向都错：宿主进程本身占 `500MB` 时，任何 `max_memory_mb=256` 的沙箱都会误报 `memory_exceeded`；沙箱只分配 `10MB` 但宿主已占 `200MB` 时，真正超限的 `300MB` 请求才会被拦。
- 未复现理由：本轮时间预算已用在 3.1/3.2 的复现上；该条是 `:121-122` 两行的直接读数，不需要运行时证据即可判定取错底物（AGENTS.md 第 37 条「取错底物」型假阳）。
- 修法：子进程方案下取子进程 RSS；线程方案下用 `tracemalloc` 测沙箱分配量，并明确文档「线程模式下内存限额不可靠」。

### 3.5 内存检查的异常被 `except (ImportError, Exception): pass` 全吞（失败注入）— 已定位，未复现
- 位置：`15-agent-security-sandbox/sandbox/resource_limiter.py:129-130`
- 判据：`except (ImportError, Exception)` 等价于 `except Exception`，`psutil` 缺失或 `memory_info()` 抛错时静默 `pass`，`memory_exceeded` 保持默认 `False`，调用方看到「内存正常」。**声明了限额却不会失败** = 装饰性门（同 AGENTS.md 第 8 条）。
- 未复现理由：未在缺 `psutil` 的环境重跑（本轮不装/不卸依赖，避免改动环境）；代码路径无分支，判据即 `:129-130` 原文。
- 修法：`except ImportError` 单独处理并把 `usage.memory_check_failed=True` 传出去；其余异常不吞。验证：屏蔽 `psutil` 后 `usage.memory_check_failed` 必须为 `True` 且调用方可见。

### 已查无命中 / 未复现的类（给判据）
- **并发**：`15-agent-security-sandbox/sandbox/executor.py:141-152` 在**子线程内**替换全局 `sys.stdout`/`sys.stderr`（`:145-146`），`finally` 恢复（`:150-152`）。多个 `execute` 并发时，两个线程会互相把对方的输出写进对方的 `StringIO`，且恢复顺序可能错乱（A 恢复成 B 的 buffer）。**未复现**（理由：本轮未写并发用例，时间预算已满）；`grep -n 'global '` 类的共享可变全局状态在其他子项目未逐个核。修法：改用 `contextlib.redirect_stdout` 或在子进程里跑（与 3.2 的修法同一个方向）。
- **权限**：`15-agent-security-sandbox/sandbox/restricted_env.py:141-153` 用 RestrictedPython `compile_restricted` 编译，`:75-84` 用 `safe_globals` + `_safe_builtins(import_guard)` + `default_guarded_getiter`/`safer_getattr`/`_write_guard` 覆盖内建与属性访问。**本轮未做沙箱逃逸尝试**（未复现，理由：只审不改 + 时间预算），因此**不能声称沙箱安全，也不能声称已被突破**；这条列为待办而不是结论。
- **输入域（其余）**：`document_indexer.py:96` `if not self.chunks: return []` 已处理空库；`:108` `if term in self._idf and term in doc_tf` 对未登录词静默跳过（设计选择，非漏洞，但会让「查不到」与「分数为 0」不可区分）。
- **采样限制**：六类枚举只覆盖 `09-multimodal-doc-understanding` 与 `15-agent-security-sandbox` 两个子项目的深挖 + 全仓 `grep` 静态扫描；其余 15 个子项目未做运行时复现。

## 4. 假设你有无限时间，重新审视整个技术方案（题面 `.agent-memory/prompts/five-questions.md:41`）

**裁决：采纳 1 条「真该改」（把重复的检索实现与教程数据从源码里抽出来），不采纳整体重写。**

- **当前方案里最贵的一个决定**：把「教学/演示用的语料与教程正文」直接写进 `.py` 源文件，同时让多个子项目各自带一份自研向量检索实现。代价可量化：
  - `06-lora-finetune/scripts/gen_part3.py` 单文件 `85726` 字符中 `80295`（`93.7%`）是字符串字面量（`ast` 统计命令输出）；`06-lora-finetune/scripts/*.py` 共 `3755` 行（`wc -l` 输出）。这些文件让「代码规模」「死符号扫描」「静态缺陷扫描」全部失真——机器层 auto 基线报的 37 处可变默认参数 / 36 处吞异常里就有大量来自这些字符串（见第 2 条的核对）。
  - 检索实现至少三份并存：`09-multimodal-doc-understanding/rag/document_indexer.py:33` 的 `SimpleVectorStore`、`05-vector-db-manager/services/vector_store.py`、`16-kg-rag-fusion/rag/vector_store.py`（`find` 输出）。第 1 条的 `O(n²)` 入库缺陷是 `document_indexer.py` 独有的，**另外两份是否存在同样缺陷本轮未测**——这正是「各写一份」的代价：同一个缺陷要修三遍，且没人知道要修几遍。
- **如果今天重做**：① 教程语料落 `data/*.jsonl`，生成脚本只留 schema + 校验；② 抽一个共享的 `retrieval` 包（分块 + TF-IDF/向量 + top_k 校验），17 个子项目按需引用，各自只保留自己的业务层；③ 沙箱执行从线程改子进程（同时解掉 3.2/3.3/3.4/3.5 与并发输出串扰）。
- **迁移成本与回滚点**：影响面 `62894` 行生产代码 + `16608` 行测试（verifier 中 `wc -l` 输出相减），17 个子项目（子项目行数清单见 verifier）。回滚点 = 单个 commit `git revert`，底物 HEAD `5b8f08da3dd4051ac76387ffb9c6ba0d082a243c`（`git rev-parse HEAD` 输出）；工作树有 12 个未提交改动（verifier 表），**回滚前必须先处理这 12 个文件，否则 `git revert` 会与之冲突**。人力与墙钟**未测量**，不写估算数字。
- **真该改 vs 只是更优雅**：真该改 = 沙箱线程→子进程（3.2–3.5 一并解决）+ `top_k` 负数（3.1）+ 教程数据外置（消除静态扫描假阳）；只是更优雅 = 把 17 个子项目合并成一个大 monorepo 包或统一 CLI——会破坏各子项目独立的 `README`/依赖/演示路径，且本轮拿不出「合并后更好」的判据，**不采纳**。
- **与第 1/2 条交叉**：方案层的「共享 retrieval 包」不改变第 1 条的 138 倍结论（那是调用方式问题，同一 API 内即可获得）；但它会让第 2 条的「删一半」**更可行**——三份检索实现合一后才有可删的重复代码，而当前第 2 条判「不采纳」正是因为重复被分散在三个子项目里、逐个删都要独立证明功能没少。

## 5. 以顶级工程师的标准，把这个项目重新打磨一遍（题面 `.agent-memory/prompts/five-questions.md:45`）

**裁决：采纳（列出 5 项有判据的差距；本轮只审不改，改动列待办）。**

| # | 现状证据 | 差距 | 改法 | 验证方式 |
|---|---|---|---|---|
| 5.1 | 4 个采样子项目里 3 个**测试在收集阶段就崩**：`01-rag-knowledge-base` 与 `05-vector-db-manager` → `INTERNALERROR> google.protobuf.runtime_version.VersionError: ... gencode 6.33.5 runtime 5.29.6`；`12-prompt-eval-framework` → `INTERNALERROR> E ModuleNotFoundError: No module named 'nltk'`，`no tests ran in 0.07s`；只有 `16-kg-rag-fusion` → `98 passed in 2.50s`（全部为 `cd <子项目> && timeout 90 nice -n 10 python3 -m pytest -q` 输出） | 仓库有 `91` 个测试文件 / `16608` 行测试（`wc -l` 输出），但多数子项目在本机**根本跑不起来**；HEAD commit `5b8f08d` 刚把 CI 的假绿去掉（`git log -1 --oneline`），于是「测试由 ci.yml 负责」而本地无法自证 | 各子项目 `requirements.txt` 钉住 `protobuf`（对齐 gencode `6.33.5`）并补 `nltk`；仓库根加一条 `python3 -m pytest --collect-only -q` 冒烟门，任一子项目收集失败即 exit≠0 | 17 个子项目逐一 `pytest --collect-only` 全部 exit 0；`16-kg-rag-fusion` 的 `98 passed` 不退化 |
| 5.2 | `15-agent-security-sandbox/sandbox/resource_limiter.py:110` `usage.cpu_time = min(elapsed, self.cpu_time_limit)`；`:121-122` 用 `psutil.Process(os.getpid()).memory_info().rss` 当沙箱内存；`:129-130` `except (ImportError, Exception): pass`。3.2 复现输出 `cpu_time_reported=1.000 (real spin continues)`（命令输出） | 「资源限额」三个数字全部不可证伪：CPU 被 `min` 钳死、内存取错底物（整进程 RSS）、检查失败被静默吞掉。与 HEAD commit 刚清掉的「CI 假绿」是同一类问题，只是搬到了运行时 | CPU 用 `time.process_time()`/子进程 `getrusage`；内存取子进程 RSS 或 `tracemalloc`；`except` 拆成 `ImportError` 与其余，并把 `memory_check_failed` 传出去 | 自旋 8s / 限额 1s → `cpu_time > 1.0` 且 `cpu_exceeded=True`；屏蔽 `psutil` → `memory_check_failed=True`；超时后无残留线程（`threading.enumerate()` 判据） |
| 5.3 | `15-agent-security-sandbox/sandbox/resource_limiter.py:92` 创建的 `threading.Thread(target=lambda: setattr(target, 'result', target()))` 从未 `start()`，`:101` 立刻被新线程覆盖；`target()`（`:83-88`）成为死代码（`nl -ba ... | sed -n '88,104p'` 输出） | 死代码 + 误导性变量名（`target` 既是函数又是线程参数来源），读者会以为 `:92` 是真正执行路径 | 删 `:83-88` 与 `:92`，只保留 `run_in_thread`（`:94-99`）与 `:101-104` | 删后 `15-agent-security-sandbox` 现有测试全绿；3.2 的复现行为不变（超时仍报 `TimeoutError`） |
| 5.4 | `06-lora-finetune/scripts/gen_part3.py` `85726` 字符中 `80295`（`93.7%`）是字符串字面量（`ast` 统计命令输出）；`06-lora-finetune/scripts/*.py` 共 `3755` 行、`gen_part*.py` 共 `628` 行（`wc -l` 输出） | 教程正文与代码混装，让规模统计、死符号扫描、静态缺陷扫描全部失真（机器层 auto 基线的假阳主要来源之一，见第 2 条） | 语料搬 `data/*.jsonl`，`gen_part*.py` 只留 schema + 校验 + 写出；生成产物加 sha256 清单 | 搬后 `06-lora-finetune/scripts/*.py` 行数大幅下降且 `python3 -m pytest`（该子项目当前能否跑见 5.1）通过；生成的 jsonl 与原内嵌文本逐条 `sha256` 对账一致 |
| 5.5 | `09-multimodal-doc-understanding/rag/document_indexer.py:114-115` `return scores[:top_k]`；复现 `top_k=-1 -> [(0, 0.5714...), (1, 0.5714...)]`（`/tmp/fq22_bench.py` 输出） | 负数 `top_k` 走切片语义，静默返回「除最后一条外全部」；同类「用切片当参数校验」的写法未在其他子项目排查 | 入口校验 `top_k >= 0`（负数 `ValueError`），并在共享 retrieval 包里统一（见第 4 条） | `search(q, top_k=-1)` 抛错或返回 `[]`；`top_k=0` 仍返回 `[]`；正数行为不变 |

不属于本轮的差距：机器层基线列出的 12 处 TODO/FIXME（`.agent-memory/five-questions/llm-agent-projects.md`）本轮实测为 `7` 处（`grep -rn "TODO\|FIXME" --include=*.py . | wc -l` 输出），两者口径不同（基线含非 `.py` 或含 `archive/`），**未对齐，不在本轮改**；`.github/workflows` 的远端实跑结果本轮未验证。

---

## 待办 / 未做

- **未做（本轮只审不改）**：3.1 `top_k` 负数、3.2 沙箱超时线程泄漏、3.3 `cpu_time` 假数字、3.4 内存取整进程 RSS、3.5 异常全吞；3.6 并发 stdout 串扰（未复现）；5.1–5.5 全部修补；第 4 条的共享 retrieval 包与教程数据外置。建议顺序：先 5.1（让测试能跑，否则任何改动都无法证明功能没少）→ 3.1（一行校验）→ 3.2/3.3/3.4/3.5（同一处子进程改造一次解决）→ 5.3 死代码 → 5.4/第 4 条。
- **做不到**：`100 倍` 性能目标在检索路径上（`query=0.13ms`，100 倍即 `0.0013 ms`，低于函数调用开销，`/tmp/fq22_bench.py` 输出）；「找出所有边界」的穷尽性证明（六类已枚举，2 条已复现 + 3 条已定位未复现 + 并发/权限未测）；沙箱逃逸测试（未做，故既不声称安全也不声称被突破）。
- **没做**：不改源码/数据/配置，不 commit，不 push（`git status --porcelain` 仍为 verifier 中那 12 个文件；AGENTS.md 第 3 条）。12 个未提交改动是外部改动，本轮只记录 sha256[:16] + mtime（verifier 表），**未还原**。
- **采样未覆盖**：17 个子项目里只实跑 4 个的测试（`01`/`05`/`12`/`16`）、只深挖 2 个的代码（`09`/`15`）、只测 1 个的性能（`09`）。其余 13 个子项目的运行时行为**未验证**，本报告结论不外推。
- **环境限制**：磁盘 crit（`/ 已用 95.89% > 95.0%且只剩 18.9G < 20.0G`，`resource-guard.py --once --json` 输出），本轮探针产物只落 `/tmp`（`/tmp/fq22_bench.py`、`/tmp/fq22_sandbox.py`），未在项目内落任何临时文件，未产生需要清理的 >50MB 产物。
- **一句话总结**：先让测试能跑（5.1：3/4 采样子项目在 pytest 收集阶段就崩），因为在测试跑不起来的前提下，第 2 条的「删一半」和第 5 条的任何修补都无法证明没有破坏功能。
