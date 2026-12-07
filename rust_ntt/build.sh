#!/bin/sh
# 复现脚本（Rust 1.100.1 + gcc，需 AVX-512 IFMA）
set -e
export PATH=/data/workspace/rust/bin:$PATH
rustc -O -C target-cpu=native -C lto=fat -C codegen-units=1 main.rs -o rust_ntt
g++ -O3 -march=native -std=c++17 ntt_scalar_cpp.cpp -o ntt_scalar_cpp
gcc -O3 -march=native -std=c11 -I ../fakegmp -I ../flintq/flint-main/src \
    tri_bench.c ../libflintmini.a /usr/lib/x86_64-linux-gnu/libgmp.so.10 \
    -lpthread -fopenmp -lm -o tri_bench
gcc -O3 -march=native -std=c11 -I ../fakegmp -I ../flintq/flint-main/src \
    flint_size_bench.c ../libflintmini.a /usr/lib/x86_64-linux-gnu/libgmp.so.10 \
    -lpthread -fopenmp -lm -o flint_size_bench

echo "=== 1. 正确性自检（39 项，含 radix-8 / 4-step / w 表）==="; ./rust_ntt selftest
echo "=== 2. IFMA 指令计数（必须 >= 1）==="; objdump -d rust_ntt | grep -c vpmadd52luq
echo "=== 3. radix-4 分级（每级恒定 → 纯带宽流）==="; ./rust_ntt stage4
echo "=== 4. 8x8 分块转置吞吐（2.35~2.73x）==="; ./rust_ntt trans
echo "=== 5. 4-step 正确性（朴素 DFT / 往返 / 卷积）==="; ./rust_ntt fsselftest
echo "=== 6. 4-step 性能（0.43~0.47x）==="; ./rust_ntt fsbench
echo "=== 7. 4-step 分项（同窗口交替）==="; ./rust_ntt fsbreak
echo "=== 8. radix-8 严格 A/B（见 v4_bench_data.csv）==="
for v in v2 vauto v8; do ./rust_ntt bigint 24 39 ifma dual $v | grep logN=; done
echo "=== 9. bs 尺寸分布与 Rust 补齐惩罚 ==="; python3 bs_sizes.py
echo "=== 10. FLINT 不规则尺寸扫描（np2 无台阶）==="
for f in 0.55 0.85 1.00 1.25 1.60; do
  an=$(python3 -c "print(int(243304*$f))"); bn=$(python3 -c "print(int(238236*$f))")
  ./flint_size_bench $an $bn
done
echo "=== 11. NT-store / 对齐 / 基线 4 轮交替（0.956x，否决）==="; ./rust_ntt ntbench
echo "=== 12. 双模并行推荐配置 + 端到端逐位校验 ==="
PAI_PAR=1 ./rust_ntt bigint 23 40 ifma dual vauto; ./tri_bench
echo "=== 13. 2 核配额下 PAI_PAR 严格 A/B（见 v5_bench_data.csv）==="
for p in "" 1; do
  if [ -z "$p" ]; then ./rust_ntt bigint 22 41 ifma dual vauto | grep logN=;
  else PAI_PAR=1 ./rust_ntt bigint 22 41 ifma dual vauto | grep logN=; fi
done

echo "=== 14. 双模 ILP 交错正确性（0.856x，否决）==="; ./rust_ntt fusedselftest
echo "=== 15. 双线程 vs 单核交错（见 v6_bench_data.csv）==="
PAI_PAR=1 ./rust_ntt bigint 22 41 ifma dual v5r | grep logN=
./rust_ntt bigint 22 41 ifma dual fused | grep logN=
echo "=== 16. taskset 绑单核：收益应消失 ==="
taskset -c 0 env PAI_PAR=1 ./rust_ntt bigint 22 41 ifma dual v5r | grep logN=
