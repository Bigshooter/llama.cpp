# llama.cpp - Lazarus

This fork optimizes [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) for a retired mining rig with **six NVIDIA GeForce GTX 1060 6 GB cards on PCIe x1 risers**. The goal is responsive text and image chat for one user.

| Component | Tested setup |
|---|---|
| GPUs | NVIDIA Pascal (`sm_61`), 36 GiB of VRAM split across six cards |
| Host | Intel Core i7-7700K, 32 GB RAM, ASUS PRIME H270-PLUS |
| Build | Linux, CUDA 12.8 |
| Model | Qwen4-35B-A3B in `UD-Q4_K_XL` GGUF format, with the BF16 vision projector |
| Inference | 192K-token context, FP16 KV cache, one-token MTP speculative decoding |

The `lazarus` branch adds Pascal-specific CUDA kernels and optional CUDA graph replay. It also moves normalization to the GPU that consumes the result to reduce traffic over the narrow PCIe links. An optional server change keeps the last full prompt microbatch in the pipeline.

## Measured performance

On this rig, a 512-token response to a 4K prompt took **19.26 s instead of 30.41 s** at the median. Compared with [stock llama.cpp at `3a4d30417`](https://github.com/ggml-org/llama.cpp/commit/3a4d30417d94d6856b60ea3fcf9d4817dd512c58) using the original settings, the full setup processed prompts **3.25 times as fast** and generated tokens **11.4% faster**.

### What came from the code versus the settings?

| Configuration | Prompt tokens/s | Generated tokens/s | First token | Last token |
|---|---:|---:|---:|---:|
| Stock, original settings | 310 | 30.58 | 13.63 s | 30.41 s |
| Pascal patch, original settings | 357 | 33.44 | 11.84 s | 27.11 s |
| Stock, tuned pipeline | 682 | 31.63 | 6.21 s | 22.17 s |
| Pascal patch, tuned pipeline | 808 | 34.31 | 5.24 s | 20.10 s |
| **Full Lazarus, including compact tail** | **1,009** | **34.05** | **4.20 s** | **19.26 s** |

- **Configuration alone** increased stock prompt throughput by 2.20 times. The [full fork](https://github.com/Bigshooter/llama.cpp/tree/6e2dc9309553b6fd5af0ce3d6b022aa1d11b9407) added another 48% over tuned stock.
- **At fixed settings**, the [Pascal patch](https://github.com/Bigshooter/llama.cpp/commit/afc5f5a3c39de1e55dc866c11f1cf6eecf9de4dd) improved generation by 9.4% with the original schedule and 8.5% with the pipeline. Generated text matched stock in all 20 comparisons. This is the cleanest measure of the code's effect on generation.
- **Compact tail** cut another 1.04 s from median time to first token by skipping one checkpoint near the end of long prompts. It leaves one fewer restore point for edits. Changing batch boundaries can also change generated text and speculative acceptance, even with greedy decoding.

Each configuration ran the same two uncached prompts (4,233 tokens of prose and 4,225 tokens for a coding task) five times each after warmup. One request ran at a time, with greedy decoding, one-token MTP and identical GPU power limits. Rates are aggregate throughput for each phase. Times are medians from request start. The pipeline changed `-b 2048 -ub 512` to `-b 4608 -ub 384`, removed the explicit CPU embedding override and set `CUDA_SCALE_LAUNCH_QUEUES=4x`.

### Other workloads

| Matched test | Stock, original settings | Full Lazarus |
|---|---:|---:|
| 4K prompts at temperature 1.0, 10 requests: generation | 30.05 tokens/s | 33.22 tokens/s |
| 32,753-token prompt, one request: first token | 150.56 s | 49.25 s |
| Same long prompt: generation | 21.82 tokens/s | 25.61 tokens/s |
| 1920 x 1080 image, three requests: median first token | 17.50 s | 13.51 s |

The configured 192K context window is capacity, not the benchmark prompt length.

## Building this fork

To use these changes, [build this branch from source](docs/build.md#cuda). The installation links and prebuilt binaries below are for upstream llama.cpp.

---

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
