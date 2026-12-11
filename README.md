# faster-pai

> **当前 pai 库速度：1 亿位 ≈ 15.7 s（`pai.p()` 库调用，C++ 直调 ≈ 14.4 s），测试环境 2 核 / 4 GB 内存**（干净窗口推算，未实测；源码见 `pai_2_8_3/`）。


用 Rust 手写一个 **AVX-512 IFMA52 的 NTT 大整数乘法内核**，并用可复现的基准实验去证伪每一个“优化想法”。

这不是“再造一个 FLINT”，而是回答三个问题：

1. stable Rust 能否真的发射 `vpmadd52luq` / `vpmadd52huq`，且结果逐位正确？
2. 同一算法下，IFMA 8 路向量化相对 Rust 标量能拿到多少？
3. 端到端大整数乘法相对 GMP / FLINT 差多少，差在哪个可量化项？

## 内核设计

- 模数取 52 位 NTT 友好素数（正好是 IFMA 的原生宽度，2^26 次单位根）：
  - `p1 = 4503597144342529 = 67108827 * 2^26 + 1`
  - `p2 = 4503592312504321 = 67108755 * 2^26 + 1`
  - 变换长度上限 `2^26`
- 模乘用 Montgomery（`R = 2^52`）：IFMA 的 `madd52lo/hi` 直接给出 52×52 乘积的低/高 52 位，REDC 全程在 `zmm` 寄存器里完成，没有标量除法和 `u128 % u64`。
- 双模（p1/p2）+ CRT 还原，逐位结果与 GMP / FLINT 对齐校验。

## 实验结论速览

| 轮次 | 假设 | 结果 | 判定 |
|---|---|---|---|
| v1 | IFMA 向量化 vs 同算法标量 | 1.45–1.83x（大尺寸双模最明显） | 成立 |
| v2 | w 表向量化预计算 | 建表 2.24–2.59x | 成立 |
| v3 | radix-4 / vauto 自动分级 | 几何平均 1.14–1.18x | 成立（小尺寸仅 0.94x） |
| v4 | 8×8 分块转置 | 2.35–2.73x | 成立 |
| v4 | 4-step（六步/四步分解） | 0.43–0.47x | **否决** |
| v4 | radix-8 | 几何平均 0.8394x | **否决** |
| v5 | 双模分线程 `PAI_PAR` | 几何平均 1.217x | 成立 |
| v5 | 叠加内部并行 `PAI_PAR_INNER` | 几何平均 1.2643x，但大尺寸仅 0.88–0.96x | 部分否决 |
| v5 | NT-store / 对齐改造 | 0.956x | **否决** |
| v6 | 单核 ILP 交错（fused） | 几何平均 0.8556x | **否决** |
| v6 | taskset 绑单核复验 | 1.556x → 0.955x，收益消失 | 证明 1.43x 是真核数收益 |

### 端到端的定位

- 顶层规模 `N = 2^23`（操作数 167.77 Mbit）同窗口三方对照：
  - Rust 双模并行 ≈ 643–703 ms，**快过 GMP**（1036–1066 ms，约 1.48x）
  - 仍慢于 FLINT（239–262 ms，慢约 2.7x）
- bs（binary splitting）全树尺寸扫描显示：Rust 需要的 2 的幂补齐平均因子只有 **1.371x**（理论最坏 2x），且 FLINT 侧不规则尺寸无台阶；建表总支出只占 FLINT 段总时间的 **2.59%**，不是主要障碍。
- π 端到端（1e8 位）18.9 s，本轮改动未影响该路径（`pai_final_md5 = 9749 6405 a33c…`，见 `v6_bench_data.csv`）。

## 仓库结构

```
.
├── README.md
├── rust_ntt/
│   ├── main.rs              # 内核本体（单文件，约 2800 行）：NTT / Montgomery / 双模 / 自检 / 基准
│   ├── build.sh             # 复现脚本（16 组实验的完整跑法）
│   ├── ntt_scalar_cpp.cpp   # 与 Rust 标量完全同构的 C++ 对照
│   ├── tri_bench.c          # Rust vs GMP vs FLINT 三方对比 + 逐位校验
│   ├── flint_size_bench.c   # 不规则尺寸（bs 真实尺寸）扫描
│   ├── bs_sizes.py          # Chudnovsky 二进制分裂乘法尺寸递推模拟
│   ├── bench_data_v1.csv    # v1 基准原始数据
│   ├── v2…v6_bench_data.csv # 各轮实验数据
│   └── v5_*.log, v6_ab.log  # 原始日志（四轮交替取最小）
└── reports/
    ├── v1_report.html … v6_report.html   # 每轮实验的可视化报告
```

## 编译与运行

需要 **支持 AVX-512 IFMA 的 CPU**（Ice Lake / Sapphire Rapids 及以后）和 stable Rust。

```sh
# 只跑 Rust 内核
rustc -O -C target-cpu=native -C lto=fat -C codegen-units=1 rust_ntt/main.rs -o rust_ntt/rust_ntt

cd rust_ntt
./rust_ntt selftest                      # 39 项正确性自检（含 radix-8 / 4-step / w 表）
./rust_ntt stage4                        # radix-4 分级耗时
./rust_ntt trans                         # 8x8 分块转置吞吐
./rust_ntt fsselftest && ./rust_ntt fsbench && ./rust_ntt fsbreak   # 4-step 正确性/性能/分项
./rust_ntt bigint 23 40 ifma dual vauto  # 顶层规模基准
PAI_PAR=1 ./rust_ntt bigint 23 40 ifma dual vauto   # 双模分线程
taskset -c 0 env PAI_PAR=1 ./rust_ntt bigint 22 41 ifma dual v5r   # 绑单核对照
```

完整的 16 组实验（含指令计数、FLINT 尺寸扫描、三方逐位校验）见 `rust_ntt/build.sh`。

> 注意：`build.sh` 里的 `tri_bench` / `flint_size_bench` 依赖外部 GMP 头与一个 FLINT 桥接静态库（`../fakegmp`、`../libflintmini.a`、`flint_bridge_*`），这些不属于本仓库，仅 `rust_ntt` 可直接独立编译运行。

## 方法学备注

- 所有性能对比都是**同窗口严格交替多轮、取最小值**，避免热节流与缓存预热带来的伪差值；单轮“看起来 1.5x”的结论在 v4 的 radix-8、v5 的内部并行上都出现过，随后被严格 A/B 推翻。
- 每个变体都以“与 GMP / FLINT 逐位一致”作为正确性门禁（`selftest` 43 项、`tri_bench` 逐 hex 比对），性能收益只有在正确性通过后才计入。
- 报告里的“否决”同样是一等结论：radix-8 / 4-step / NT-store / 单核交错四类改造全部被判死，并给出了可量化原因（寄存器压力 +59%、转置占比 22.2%、上界仍慢 24%、栈引用 90→143 等）。
