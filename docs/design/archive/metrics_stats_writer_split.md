# Modularize Runtime Stats Writer and Register CMake Unit Tests

- **Author(s)**: Shaked Flur
- **Component Doc(s)**: [metrics.md](../metrics.md) *(updated in chained CL 2)*
- **Roadmap**: [CoralNPU Metrics Roadmap][metrics-roadmap] *(Track 1, item 2 —
  Runtime Stats Writer Modularization)*
- **Bug(s)**: None *(searched component 2161972; no open runtime stats-writer or
  CMake unit-test issues found)*

---

## 1. Summary & Motivation

Today, `metrics/runtime/stats_writer.c` packs 684 lines of five coupled concerns
into one C file: option parsing and file I/O, locking and ELF layout caching,
JSON Lines streaming, per-export aggregation, and `pretty` table formatting.
Table formatting also duplicates cross-export `(total)` rollups across 15 local
variables while writing straight to `FILE *`. Because these helpers are
file-private, we only test them end-to-end via `stats_test.py` on MPACT. That
test runs one dispatch per device and splits table lines on whitespace, leaving
multi-run rollups, partial-counter suppression, JSON escaping, and column
alignment unverified. Meanwhile, `metrics/tests/CMakeLists.txt` skips `runtime/`
entirely, so host C tests like `metrics/tests/runtime/stack_peak_test.c` never
run under CMake `ctest -L "ci"`. This change implements Track 1, item 2 of the
[CoralNPU Metrics Roadmap][metrics-roadmap], keeping `metrics/runtime/`
`stack_peak.*`, compiler passes, and `runtime/sim/fpga/` untouched.

We split the writer into a thin thread-safe coordinator and two single-threaded,
`<stdio.h>`-free C libraries: JSON Lines formatting (`stats_json`) and
per-export summary aggregation + `pretty` table formatting (`stats_pretty`).
Each formatter writes into an `iree_string_builder_t`, enabling direct in-memory
testing and single-`fwrite` output. We also add three per-module plain-C unit
tests alongside `stack_peak_test` and register all four C tests in Bazel and
CMake.

- **Goals**:
  - Separate JSON serialization and `pretty` aggregation/rendering into focused
    C libraries with byte-for-byte identical `coralnpu.stats.v1` JSON and
    `pretty` output, ready for simulator telemetry (Track 1 #3) and FPGA
    profiling (Track 4 #10).
  - Unify per-export and grand-total rollup logic via one private monoidal merge
    helper in `metrics/runtime/stats_pretty.c`, and emit each JSON Lines record
    with a single `fwrite` instead of ~20 stdio calls.
  - Cover multi-dispatch grouping, partial-counter suppression, JSON escaping,
    optional-field omission, `pretty` alignment/overflow, and observer/option
    behavior via host C unit tests in both Bazel and CMake (`ctest -L "ci"`),
    with zero edits to `metrics/runtime/stats_flags.c` or `runtime/driver/`.
- **Non-Goals**:
  - Adding new telemetry fields or schema keys (Track 1 #3
    `metrics_simulator_telemetry` and Track 4 #10 `metrics_fpga_profiling`).
  - Running Python runtime/tool tests or workload baselines (`metrics/tests/`
    `report/`, `tools/`, `*.py`) in CMake (Bazel stays the sole runner for
    Python harnesses and zero-tolerance baselines to avoid duplicating Starlark
    macros and cross-build baseline drift).
  - Extracting the 36-line per-device ELF cache from `stats_writer.c` into
    `metrics/runtime/firmware_memory.{h,c}` (single caller sharing
    `stats->mutex`).
  - Adopting GoogleTest (`iree::testing::gtest`) for runtime C tests (zero
    CoralNPU tests use GTest, and plain C `main(void)` checks C header
    compatibility).

---

## 2. Proposed Change & Component Doc Delta

Consider a device running two dispatches of an export on `mpact`. Before each
dispatch, the HAL device calls `stats_writer.c`'s `begin_dispatch`, which reads
the cached ELF layout under `stats->mutex` and allocates a dispatch collector.
After execution, `end_dispatch` acquires `stats->mutex`. In `json` mode, it
resets a reusable `iree_string_builder_t`, formats one `coralnpu.stats.v1` line
via `stats_json`, and emits the buffer with one `fwrite` and `fflush`. In
`pretty` mode, it records the dispatch into `stats_pretty`. On `destroy` in
`pretty` mode, `stats_writer.c` formats the table via `stats_pretty` (which
folds the grand-total row with the same internal merge helper), writes it once,
and cleans up.

- **Pure JSON Formatter & Schema Ownership ([metrics.md §1.4](../metrics.md),
  `metrics/runtime/stats_{json,writer}.h`)**: Moving
  `IREE_HAL_CORALNPU_STATS_SCHEMA` and its schema contract from `stats_writer.h`
  to `stats_json.h` keeps the JSON contract beside its serializer and avoids a
  Bazel target dependency cycle without adding transitive includes. Internally,
  `metrics/runtime/stats_json.c` appends fixed-order fields directly into
  `iree_string_builder_t` (matching upstream IREE's
  `iree_hal_allocator_statistics_format`), handling the sole conditional comma
  inside `cycles` inline.
- **Private Aggregation & Pretty Table Formatting
  ([metrics.md §1.4](../metrics.md), `metrics/runtime/stats_pretty.h`)**:
  `stats_pretty.{h,c}` keeps `iree_hal_coralnpu_stats_entry_t` opaque and owns
  first-seen per-export grouping, a single private monoidal `entry_merge` helper
  shared by `record` and `(total)` rollup (deleting the 15 inline total
  variables so Track 1 #3 and Track 4 #10 add reductions in one place), and a
  single column-width table driving headers, rows, and totals.
- **Thin Coordinator ([metrics.md §1.4](../metrics.md),
  `metrics/runtime/stats_writer.c`)**: Retains option parsing, file opening,
  mutex locking, the ELF cache, and observer hooks. It checks format and I/O
  status around each single `fwrite` + `fflush` (details in
  [metrics.md §1.4](../metrics.md)).
- **Per-Module C Unit Tests ([metrics.md §1.4](../metrics.md))**: All runtime
  tests remain in `metrics/tests/runtime/`. Entering
  `metrics/tests/runtime/CMakeLists.txt` from
  `build_tools/cmake/iree_runtime_plugin.cmake` inherits `third_party/iree`'s
  sanitizers, `iree_fix_ndebug()` (preserving assertions in non-Debug builds),
  C11 standard, and `lld`. Package-root overrides keep CTest names as
  `metrics/tests/runtime/<test>` while Bazel registers all four C tests in CI.

| Invariant / Edge Case            | Policy / Behavior                                                                                           |
| :------------------------------- | :---------------------------------------------------------------------------------------------------------- |
| Byte-for-byte output parity      | Keep `\u%04x` escapes, column widths, `stack(max)` `"!"` width, and blank `(total)` avg/min/max.            |
| Empty `iree_string_view_t`       | Guard `size > 0` before `iree_string_builder_append_string` (avoids UBSan `memcpy`).                        |
| Completeness & range merge       | `cycles(*)`/`kcycles`/`kinstret` need full `count`; memory/stack max need `> 0`; `entry_merge` skips `0`.   |
| Formatting / I/O errors          | Skip `fwrite` on format error; `end_dispatch` returns status; `destroy` warns on `stderr` and ignores.      |
| Plain-C test assertions          | Use explicit `if` checks like `stack_peak_test.c` (never `assert()`/`IREE_ASSERT*` in C tests).             |
| Bazel `--config=release` linking | Set `linkstatic = True` on every `cc_test` (`-fvisibility=hidden` hides shared libs).                       |
| CMake `iree-test-deps` & temp IO | Pass `GROUP iree-test-deps`, `LABELS "ci"`; `stats_writer_test` uses `_POSIX_C_SOURCE` + `mkstemp`.         |

### Alternatives Considered

- **4-module split with public `stats_aggregate.{h,c}`**: Exposes
  `stats_entry_t` and `stats_aggregate_totals` for direct struct inspection, but
  neither Track 1 #3 nor Track 4 #10 adds a second C consumer of runtime
  aggregation (`stats_json` streams per-dispatch JSONL directly for
  `report.py`). Keeping `stats_entry_t` opaque inside `stats_pretty` saves a
  120-line public header, a separate test binary, and defensive guards for
  impossible-in-production synthetic entries (`dispatch_count == 0`, stale
  zero-count fields), while golden table tests verify rollups directly without
  ASCII parsing.
- **2-module split (`stats_writer` + combined `stats_format`)**: Saves one more
  header and build rule (~95 LOC), but mixes stateless per-dispatch JSON
  streaming with stateful per-export summary accumulation.
- **Keep `FILE *` sinks in `stats_json` and `stats_pretty`**: Smaller mechanical
  diff with `void` formatters, but couples formatters to `<stdio.h>`, requires
  `tmpfile()` in unit tests, and loses single-`fwrite` atomicity on unbuffered
  `stderr`.
- **Keep `IREE_HAL_CORALNPU_STATS_SCHEMA` in `stats_writer.h` (passing `schema`
  or `#include`ing `stats_json.h`)**: Passing `schema` splits the schema spec
  from `stats_json.c` with a redundant argument; including `stats_json.h` leaks
  transitive headers when zero callers outside `stats_json.c` use the macro.
- **Enter `metrics/tests/runtime/` from `metrics/tests/CMakeLists.txt` or
  colocate C tests in `metrics/runtime/`**: Root-scoped
  `metrics/tests/CMakeLists.txt` misses `third_party/iree`'s
  `iree_setup_toolchain` flags, breaking `-DIREE_ENABLE_{ASAN,UBSAN,TSAN}=ON`
  linking against sanitized runtime libs; colocating in `metrics/runtime/`
  renames `//metrics/tests/runtime:stack_peak_test` and splits runtime tests.
- **One combined `metrics/tests/runtime/stats_writer_test.c` binary or
  Bazel-only runtime C tests**:
  One binary saves ~200 LOC of test scaffolding at the expense of 1:1
  module-to-test mapping as Track 1 #3 and Track 4 #10 grow; skipping CMake
  leaves runtime metrics code unexecuted under `ctest -L "ci"`.

---

## 3. Implementation & Verification Plan

- [x] **Step 1 (`metrics/runtime/stats_{json,pretty}.{h,c}`)**: Implement
  `iree_hal_coralnpu_stats_format_json_record` (`\u%04x` escaping, optional-key
  omission) and `iree_hal_coralnpu_stats_pretty_{initialize,deinitialize,record,format}`
  (opaque `stats_entry_t`, single private monoidal `entry_merge`, shared
  column-width table), guarding empty string views.
- [x] **Step 2 (`metrics/runtime/stats_writer.{h,c}`,
  `metrics/runtime/{BUILD.bazel,CMakeLists.txt}`)**: Delegate `stats_writer.c`
  to `stats_json` and `stats_pretty` with reusable `iree_string_builder_t`,
  single `fwrite` + `fflush`, and formatting/I/O error checks; add the two
  library targets in Bazel and CMake.
- [x] **Step 3 (`metrics/tests/runtime/stats_{json,pretty,writer}_test.c`,
  `metrics/tests/runtime/{BUILD.bazel,CMakeLists.txt}`,
  `build_tools/cmake/iree_runtime_plugin.cmake`,
  `metrics/tests/CMakeLists.txt`)**: Add the three plain-C tests
  (`linkstatic = True`, `tags = ["ci"]`, explicit `if` checks). Enter
  `metrics/tests/runtime` from `iree_runtime_plugin.cmake` (gated on
  `IREE_BUILD_TESTS`, without `EXCLUDE_FROM_ALL`), update the comment in
  `metrics/tests/CMakeLists.txt`, and register all four C tests in
  `metrics/tests/runtime/CMakeLists.txt` (with `IREE_PACKAGE_ROOT_DIR`, empty
  `IREE_PACKAGE_ROOT_PREFIX`, `GROUP iree-test-deps`, and `LABELS "ci"`).
- [x] **Tests (`//metrics/tests/runtime:ci`, `//metrics/tests/report:ci`, CMake
  `ctest`)**:
  - *Positive*: Table-driven full/partial JSON records and `\u%04x` escaping
    (`stats_json_test`); empty table, first-seen `(exec, export, ordinal)`
    grouping, multi-dispatch `avg`/`min`/`max`, golden aligned output, and
    overflow `"!"` width (`stats_pretty_test`); table-driven
    `format_parse`/`collect_parse`, zero-dispatch `pretty`, and hook-wired
    JSON/pretty file append via cleaned-up `mkstemp` in verified `TEST_TMPDIR`
    or `/tmp` (`stats_writer_test`). Verify with `bazel test --config=dev` on
    `//metrics/tests/{runtime,report}:ci`, plus CMake `iree-test-deps` target
    wiring and `ctest -R "metrics/tests/runtime/.*" -L "ci"`.
  - *Negative / Fallback*: `iree_string_view_empty()` (`{NULL, 0}`) passed to
    `stats_json` and `stats_pretty` (UBSan guard); partial-validity `"-"`
    suppression and mixed `count == 0` + `count > 0` `(total)` rollups;
    `cycles.kernel` without `cycles.total`; `STACK_PEAK` without `MEMORY`;
    non-OK status codes; `FORMAT_NONE` and unopenable path rejection in observer
    `create`; empty `backend_name` -> `"unknown"`; invalid
    `format_parse`/`collect_parse` tokens.
- [x] **Build, Doc & Archive Sync**: Update `metrics/README.md` if module
  pointers changed, verify `docs/design/{metrics,INDEX}.md`, move this doc to
  `docs/design/archive/metrics_stats_writer_split.md` via `git mv`, and run
  `./scripts/format-code.sh`.

### Implementation Notes & Adaptations

- **3-module consolidation (`stats_pretty` owns private aggregation)**: After
  Minimalist and Skeptical lens review against the
  [CoralNPU Metrics Roadmap][metrics-roadmap], folded
  `stats_aggregate.{h,c}` privately into `stats_pretty.{h,c}` with a single
  `entry_merge` helper and opaque `stats_entry_t`, removing the 120-line
  `stats_aggregate.h`, `stats_aggregate_test.c`, and impossible synthetic-state
  tests (`dispatch_count == 0`, stale zero-count fields, fixed-buffer capacity
  loops, upstream array growth, and the out-of-scope `stats_collector` mailbox
  mock).
- **Direct JSON formatting in `stats_json.c`**: Dropped the private
  object-comma helper struct in favor of direct `iree_string_builder_append_*`
  calls (handling the sole conditional comma inside `cycles` inline).
- **Drop `EXCLUDE_FROM_ALL` in `iree_runtime_plugin.cmake`**: CI's `cmake_test`
  stage builds the default `all` target (not `iree-test-deps`) before running
  `ctest -L "ci"`; gating entry on `IREE_BUILD_TESTS` without `EXCLUDE_FROM_ALL`
  keeps tests excluded when `IREE_BUILD_TESTS=OFF` while building them under
  both `all` and `iree-test-deps` when `IREE_BUILD_TESTS=ON`.

---

## 4. Follow-Up Items (`metrics.md` TODOs / Buganizer `2161972`)

- *(None — upcoming runtime telemetry and FPGA timing extensions are tracked in
  [metrics.md](../metrics.md) `## TODOs` and the
  [CoralNPU Metrics Roadmap][metrics-roadmap].)*

[metrics-roadmap]: https://docs.google.com/document/d/1rsSJH-8OgeOK8DVD-aNpmV_5VUq-Fgae-OMTGllg06o/edit?usp=sharing&resourcekey=0-U1bbtWMxLDkVScXejQ-wjA
