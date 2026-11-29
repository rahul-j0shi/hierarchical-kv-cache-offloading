# Beyond GPU Memory: Hierarchical KV-Cache Offloading Across GPU, Host and NVMe Tiers for Long-Context Inference

Nov 23, 2026 · @Rahul

**Abstract.** This project builds a memory manager for the attention key–value (KV) cache of a language model. The cache is stored in fixed-size blocks addressed through a block table, in the style of PagedAttention, and shared across requests through prefix caching. When the fastest tier fills, cold blocks are evicted to host RAM and then to NVMe storage. They are prefetched back layer by layer, overlapping data movement with computation so the decode loop does not stall. The system is evaluated on time to first token, time per output token, cache hit rate, exposed stall time and concurrent-request capacity, with the GPU transfer path validated on an NVIDIA T4.

**Project 3 of 6** in the inference-systems series. It builds on the decoding loop from Project 1. Development and tier logic run on a CPU-only Ubuntu workstation (16 GB RAM); the GPU-to-host transfer path is measured on an NVIDIA T4 (Colab or Kaggle).

## 1. Problem and motivation

During generation, a transformer stores the attention keys and values of every previous token in every layer, so it never recomputes them. This **KV cache** grows linearly with context length and with the number of concurrent requests. For long contexts it rivals the model itself: Llama-3.1-8B needs about 128 KiB per token, so a single 128K-token session needs about 16 GiB, roughly the size of the model's FP16 weights.

Long-context agents, multi-turn chat and retrieval-heavy workloads therefore run out of GPU memory before they run out of compute. The server must then either reject requests, evict caches and recompute them later, or keep them somewhere cheaper. Keeping them pays off. vLLM's native KV-offloading connector reported 2–22× lower time to first token and up to 9× higher throughput on H100 ([vLLM blog](https://vllm.ai/blog/2026-01-08-kv-offloading-connector)). Kimi's Mooncake architecture, organised around a shared KV store, won Best Paper at FAST '25 and handles about twice the requests in production ([USENIX](https://www.usenix.org/conference/fast25/presentation/qin)).

The central difficulty is latency. Host memory is reached over PCIe and NVMe is slower still, so a naive implementation pauses generation every time it fetches a block. The goal is to make offloading invisible to the decode loop.

## 2. Background: KV cache, paging, memory tiers

### 2.1 Prefill and decode

Inference has two phases. **Prefill** processes the whole prompt in parallel and writes its KV entries; it is compute-heavy and sets **time to first token (TTFT)**. **Decode** generates one token per step, reading the entire cache each time; it is memory-heavy and sets **time per output token (TPOT)**.

### 2.2 Sizing the cache

```latex
\text{KV bytes per token} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times \text{bytes per element}
```

The factor 2 is for keys and values. For Qwen2.5-0.5B (24 layers, 2 KV heads, head dimension 64, FP16) this is 12 KiB per token; for Llama-3.1-8B (32 layers, 8 KV heads, head dimension 128) it is 128 KiB. **Grouped-query attention (GQA)** shrinks the cache by sharing each KV head across several query heads.

### 2.3 Paging

Early servers reserved one contiguous buffer per request sized for the maximum length, wasting most of it. **PagedAttention** (vLLM, 2023) applies operating-system virtual memory to the cache: fixed-size **blocks** of, say, 16 tokens, and a **block table** per request mapping logical block numbers to physical blocks. Waste falls to near zero, and throughput rose 2–4× ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180)).

### 2.4 Prefix sharing

Many requests begin with identical text: a system prompt, a document, earlier conversation turns. **Prefix caching** hashes each full block's token contents so identical prefixes map to the same physical blocks. SGLang's **RadixAttention** organises cached prefixes in a radix tree for the same purpose.

### 2.5 Memory tiers

| Tier | Typical capacity | Typical bandwidth | Reached via |
| --- | --- | --- | --- |
| GPU HBM / VRAM | 16–192 GB | hundreds of GB/s to several TB/s | On-device |
| Host DRAM | 64 GB–2 TB | tens of GB/s over PCIe | DMA copy engines |
| Local NVMe SSD | 1–30 TB | a few GB/s | File I/O, GPUDirect Storage |
| Remote store | Cluster-wide | Network-bound | RDMA, TCP |

The figures are order-of-magnitude guides; the T4 used here has 16 GB at about 320 GB/s.

### 2.6 Hiding transfers

GPUs have **copy engines** that move data while the compute units run kernels, provided copies are issued on a separate **CUDA stream** from **pinned** (page-locked) host memory. A layer-wise **prefetch** loads layer l+1's blocks while layer l computes. **Transfer granularity** matters: vLLM found that per-layer blocks of a few KB starved the copy engines, and laying each block out contiguously across all layers, giving 0.5–2.5 MB transfers, made offloading fast ([vLLM blog](https://vllm.ai/blog/2026-01-08-kv-offloading-connector)).

### 2.7 Eviction

When a tier fills, an **eviction policy** chooses what moves down. Least-recently-used (LRU) is the baseline. SGLang's HiCache reported 2.9–16.6% lower TTFT on agent traces with session-aware eviction compared with LRU ([LMSYS](https://lmsys.org/blog/2026-08-11-unified-radix-cache/)).

### 2.8 Storage in GPU clusters

The tiers below host RAM are storage systems, and GPU clouds hire for them directly. Lambda's storage roles list NVMe over Fabrics (NVMe/TCP, NVMe/IB, NVMe/RoCE), RDMA, GPUDirect Storage and parallel file systems ([Lambda](https://jobgether.com/offer/69b9747524d79271ee098dba-staff-storage-engineer)); Together AI's list Vast, Weka, Ceph and Lustre at multi-petabyte scale ([Together AI](https://www.teamblind.com/jobs/324217957)).

- **NVMe over Fabrics (NVMe-oF)** exposes a remote NVMe drive as if it were local, over TCP (NVMe/TCP) or RDMA (NVMe/RoCE, NVMe/IB). Linux ships both the target (`nvmet`) and the initiator (`nvme-cli`).
- **GPUDirect Storage** moves data between storage and GPU memory directly, bypassing a copy through host RAM.
- **Parallel file systems** (Lustre, Weka, VAST, GPFS, BeeGFS) stripe files across many servers for aggregate throughput; **Ceph** and **S3-compatible object stores** hold datasets, checkpoints and, increasingly, shared KV caches.
- **Shared KV stores.** Mooncake's store and LMCache's remote backends turn the KV cache into a cluster-wide tier that any server can read.
- **DPUs** such as NVIDIA BlueField can present remote storage to the host as a local NVMe device and handle the storage protocol on the card, freeing host CPUs. This needs the hardware; the project explains where a DPU would sit rather than claiming to use one.
- **Benchmarking.** `fio` is the standard tool for measuring storage bandwidth, IOPS and latency under a defined access pattern.

## 3. System design

Six components, each independently testable.

1. **Block allocator.** A fixed pool of physical blocks per tier with a free list and reference counts, so a block shared by several requests is freed only when the last one releases it.
2. **Block table and attention adapter.** Per-request mapping from logical to physical blocks, and an attention implementation that gathers K and V through the table. On CPU this is a PyTorch gather; on GPU it can use a paged-attention kernel.
3. **Prefix cache.** A hash map from a block's token contents (chained with its parent block's hash) to a physical block, with hit and miss counters.
4. **Tier manager.** Three tiers: device pool, host pool, and an NVMe-backed file pool (`numpy.memmap` or direct file I/O). It moves blocks between tiers according to the eviction policy and tracks each block's location.
5. **Prefetcher.** Given the scheduled requests for the next step, issues asynchronous fetches layer by layer: a background thread on CPU; a dedicated CUDA stream with pinned buffers and events on GPU.
6. **Scheduler.** Admits, pauses and resumes requests each step (continuous batching), decides when to swap a request out, and enforces a memory budget per tier.

## 4. Implementation plan

| # | Milestone | Deliverable | Done when |
| --- | --- | --- | --- |
| M1 | Custom cache | Project 1's decode loop with your own contiguous KV cache replacing the library's | Greedy output token-identical to `model.generate` |
| M2 | Paged cache | Block allocator, block table, gather-based attention | Identical outputs; memory waste measured vs contiguous |
| M3 | Continuous batching | Many concurrent requests sharing the block pool; per-step admission | Throughput vs batch size curve; correctness per request |
| M4 | Prefix caching | Hashed blocks, reference counting, multi-turn replay | Hit rate and TTFT reduction on a 50-conversation replay |
| M5 | Host and NVMe tiers | Tier manager, LRU eviction, NVMe file pool opened with `O_DIRECT` | Correct output under any pool size; tier-occupancy logs |
| M6 | Asynchronous prefetch | Layer-wise background fetch | Exposed vs hidden stall time reported |
| M7 | Networked storage tier | NVMe/TCP target with the kernel's `nvmet` in a second VM, attached with `nvme-cli` as tier 3; an S3-compatible object tier with MinIO as tier 4; `fio` baselines for every tier | Cache works across all four tiers; per-tier bandwidth and latency from `fio` explain the measured stall times |
| M8 | GPU transfer path | Device tier on a T4; pinned memory, copy stream, CUDA events | Copy bandwidth vs transfer size; overlap shown in a profiler trace |
| M9 | Report | Benchmarks, plots, write-up including where GPUDirect Storage and a DPU would change the design | Section 5 experiments reproducible with one command |

Model: Qwen2.5-0.5B-Instruct (12 KiB of KV per token, so tens of thousands of cached tokens fit in RAM). On the CPU workstation, the "device" tier is a capped in-memory pool; the tier logic, policies and correctness are fully exercised. Two caveats belong in the write-up. The Linux page cache will absorb NVMe reads unless files are opened with `O_DIRECT`, which hides real SSD latency. And CPU-only runs cannot reproduce PCIe or DMA behaviour, which is why M8 runs on a GPU. Expected effort: five to seven weeks part-time.

## 5. Evaluation

**Workloads.** (a) Multi-turn chat replay with a shared system prompt; (b) long-document question answering with several questions per document; (c) an agent-style trace with long, branching histories.

| Metric | Definition | Why it matters |
| --- | --- | --- |
| TTFT | Time from request to first output token, p50/p99 | Prefix reuse should cut it sharply |
| TPOT | Time per generated token, p50/p99 | Offloading must not slow decoding |
| Throughput | Generated tokens/s across all requests | Capacity of the server |
| Prefix hit rate | % of prompt tokens served from cache | Effectiveness of sharing |
| Exposed stall time | Decode time spent waiting on transfers | Whether prefetch hides the tiers |
| Max concurrency | Requests served before rejection or recompute | Value of extra tiers |
| Copy bandwidth | GB/s vs transfer size (GPU) | Granularity effect |

**Experiments.**

1. Device-pool size sweep, with and without host and NVMe tiers: TTFT, throughput, max concurrency.
2. Prefetch on vs off: exposed stall time and TPOT.
3. Eviction policy: LRU vs least-frequently-used vs session-aware.
4. Block size: 8, 16, 32, 64 tokens; effect on waste, hit rate and copy efficiency.
5. Transfer granularity on the T4: per-layer small copies vs contiguous multi-layer blocks, reproducing the vLLM finding.
6. Offload vs recompute: at what context length fetching a cached prefix beats recomputing it.

**Storage experiment.** Measure each tier with `fio` (sequential and random reads at the cache's block size), then compare with stall times observed in the decode loop. Report at which tier and block size prefetching stops hiding transfer time.

## 6. What you will learn and what it demonstrates

**What you will learn:**

- **Transformer inference internals.** Exactly what the KV cache holds, how prefill and decode differ, and why decoding is memory-bound.
- **Operating-systems ideas applied to GPUs.** Paging, page tables, reference counting, copy-on-write, swapping and eviction policies.
- **Memory hierarchy engineering.** Bandwidth and latency of HBM, DRAM and NVMe, and how to design around a 10–100× gap between tiers.
- **Asynchronous programming on GPUs.** CUDA streams, events, pinned memory, copy engines, and how to read a profiler timeline to prove overlap.
- **Serving-engine scheduling.** Continuous batching, admission control and preemption, the core of how vLLM and SGLang work.
- **Systems measurement.** Latency percentiles, hit rates and stall accounting under realistic workloads.

**What it demonstrates to a reviewer:**

- You understand the component that most often limits long-context serving, and can build it rather than only configure it.
- You can reason quantitatively about memory: size a cache, budget tiers and predict when offload beats recompute.
- You know how vLLM, SGLang, LMCache and Mooncake approach the same problem, which postings for inference roles name directly.

## 7. Extensions

- **Chunked prefill.** Split long prompts into pieces interleaved with other requests' decode steps, so one long prompt does not stall everyone else.
- **FP8 KV cache.** Store cached keys and values in 8 bits to double capacity, measuring quality impact (connects to Project 2).
- **Session-aware eviction.** Evict by conversation or agent session rather than individual block recency.
- **vLLM connector backend.** Implement a disk or NVMe backend for vLLM's pluggable KV-offloading connector, a realistic first upstream contribution.
- **Disaggregated prefill and decode.** Run prefill and decode in separate processes and transfer the KV cache between them, as NVIDIA Dynamo and llm-d do (connects to Project 6).

## 8. Glossary and references

| Term | Meaning |
| --- | --- |
| KV cache | Stored attention keys and values for all past tokens |
| Prefill, decode | Processing the prompt; generating one token per step |
| TTFT, TPOT, ITL | Time to first token; time per output token; inter-token latency |
| GQA, MQA | Grouped- or multi-query attention: fewer KV heads, smaller cache |
| PagedAttention | Fixed-size KV blocks addressed through a table |
| Block, block table | One page of KV; the logical-to-physical map per request |
| Reference counting, copy-on-write | Sharing blocks safely across requests |
| Prefix caching | Reusing KV for identical prompt prefixes |
| RadixAttention | SGLang's radix-tree prefix cache |
| Continuous batching | Requests joining and leaving the batch each step |
| Preemption: swap vs recompute | Pausing a request by moving or discarding its cache |
| Eviction policy, LRU | Rule for what leaves a full tier; least recently used |
| KV offloading, tiered storage | Keeping KV in host RAM, SSD or remote stores |
| HBM, DRAM, NVMe | GPU memory; system memory; fast SSD |
| Pinned memory | Page-locked host memory the GPU can DMA from |
| CUDA stream, event | Ordered queue of GPU work; a timestamp marker in it |
| Copy engine, DMA | Hardware that moves data alongside compute |
| Prefetching, double buffering | Loading the next data while using the current |
| KV connector | vLLM's interface for external KV storage |
| LMCache, Mooncake, HiCache | Production KV caching and offloading systems |
| GPUDirect Storage | Direct SSD-to-GPU transfers bypassing the CPU |
| Disaggregated serving | Prefill and decode on separate workers |

**Storage terms**

| Term | Meaning |
| --- | --- |
| NVMe-oF, NVMe/TCP, NVMe/RoCE | Remote NVMe drives over a network; over TCP; over RDMA |
| `nvmet`, `nvme-cli` | Linux NVMe-oF target; command-line initiator |
| GPUDirect Storage | Storage-to-GPU transfers without a host-memory copy |
| Parallel file system | Files striped across many servers (Lustre, Weka, VAST) |
| Object storage, S3, MinIO | Key-based blob storage; its API; an open-source server |
| IOPS | Input/output operations per second |
| `fio` | Standard storage benchmark tool |
| DPU storage offload | Card presents remote storage as local NVMe |

**References**

1. Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023. [arXiv 2309.06180](https://arxiv.org/abs/2309.06180)
2. Sheng et al., *FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU*, 2023. [arXiv 2303.06865](https://arxiv.org/abs/2303.06865)
3. Qin et al., *Mooncake: A KVCache-centric Architecture for Serving LLM Chatbot*, FAST '25. [USENIX](https://www.usenix.org/conference/fast25/presentation/qin)
4. LMCache. [arXiv 2510.09665](https://arxiv.org/abs/2510.09665)
5. vLLM, *KV offloading connector*, Jan 2026. [vllm.ai](https://vllm.ai/blog/2026-01-08-kv-offloading-connector)
6. LMSYS, *Unified radix cache and HiCache*, Aug 2026. [lmsys.org](https://lmsys.org/blog/2026-08-11-unified-radix-cache/)
