# XEL-Linux

**XEL: Xbox Emulation Layer. A proof of concept: running Xbox Series X|S (GDK) titles natively on
Linux.**

The project was called xcl-linux until December 2026. Settings with the old `XCL_` prefix still work
(each is read as the `XEL_` setting of the same name when that is not set), and saves and caches in
`xcl-linux` folders are still found.

xel-linux loads a console title's executable and runs its x86-64 code directly on the host CPU. It
reimplements the console system libraries the title imports (kernel, CRT, GDK services, input,
audio), and translates its Direct3D 12 (D3D12.X) rendering to Vulkan. It does not emulate a CPU:
the Series X|S and a desktop PC share the x86-64 instruction set, so the work is in the operating
system, the APIs and the GPU.

**No Wine, Proton or vkd3d-proton is involved.** xel-linux is a native Linux program: it loads the
title's executable itself, implements the Windows and console functions the title calls in Rust on
top of Linux, and translates Direct3D 12 straight to Vulkan with its own backend. The one piece it
shares with that ecosystem is the shader translator
[dxil-spirv](https://github.com/HansKristian-Work/dxil-spirv) (MIT, vendored in `third_party/`),
which turns the title's shaders into Vulkan shaders.

> **Status: experimental.** This is research software meant to show that a Series X|S
> compatibility layer for Linux is feasible. Expect crashes, rendering bugs and missing features.
> It is not a product.

## What it does today

- Loads GDK PE executables and their DLLs, and patches imports to native Linux implementations.
- An NT-style process model: threads, TEB/TLS, SEH and C++ exceptions, waits and events, virtual
  memory, and a virtual file system that maps the title's package and its save/data folders.
- D3D12.X on Vulkan: command lists and queues, bindless descriptor heaps, root signatures, graphics,
  compute and mesh pipelines, ExecuteIndirect, and hardware ray tracing (an optional BVH builder).
- Shader translation from DXIL and console precompiled shaders to SPIR-V, with an on-disk cache.
- Console texture formats, including tiled layouts and BC formats.
- Keyboard, mouse and gamepad input mapped to GameInput.

## Requirements

- **Linux, x86-64**, with a recent kernel.
- **Plenty of system RAM: 32 GB or more for now.** Besides the title's own memory (about 10 GB),
  xel-linux currently keeps about 16 GB of GPU data in system RAM within the first minute. With
  less RAM the machine may start swapping and become unresponsive (see Known issues).
  The title's memory is shared with the GPU through `/dev/udmabuf`, which pins it (it cannot be
  swapped out). At startup xel-linux compares `MemAvailable` with what it needs and, when short,
  turns on a low-memory mode (smaller budgets, and a hard limit on title memory so that the title
  fails instead of the machine locking up); `XEL_LOW_MEMORY=1` forces it, `=0` keeps it off,
  `XEL_POOL_LIMIT_MB=<n>` sets the limit (0: none). See `crates/xl-gpu/src/lowmem.rs`.
- **A Vulkan 1.3 GPU and driver** with mesh shaders and ray tracing, which modern titles need:
  - **AMD** (RDNA2 or newer, Mesa RADV): the platform it is developed and tested on (RDNA3).
  - **NVIDIA** (RTX 20 series or newer, proprietary driver or NVK): meant to work, but **not tested
    yet**. The host ray-tracing builder (`XEL_BVH_BUILDER=1`) uses a RADV-only shader instruction,
    so ray-traced lighting is expected to be missing there for now.
  - **Intel Arc**: untested.

  **Test reports from NVIDIA and Intel users are very welcome**, whether it works or not (see
  [Reporting bugs](#reporting-bugs)).
- **Rust**: the toolchain is pinned in `rust-toolchain.toml`, and `rustup` installs it on the
  first build.
- **Build tools**: `clang` and `lld` (for `clang-cl`), `cmake`, `ninja`, and a C++ compiler. They
  build the vendored `dxil-spirv` (see `THIRD_PARTY.md`).
- **A title you own**: an unpacked GDK game folder that you dumped from your own console.
  **No game files, keys or console firmware are included or will be provided.**

## Building

```sh
git clone https://github.com/xel-linux/xel-linux.git
cd xel-linux
cargo build --release
```

The binary is `target/release/xel-linux`.

### Tests

```sh
cargo test --release -p xl-gpu vk::      # one module at a time is fastest
cargo test --release -p xl-shader
```

Some tests build small Windows test programs (`tests/pe/`) with `clang-cl`. They need an MSVC
sysroot, made with [xwin](https://github.com/Jake-Shadle/xwin). Point `XWIN_SYSROOT` at it, or put
it in `deps/msvc`:

```sh
xwin --accept-license splat --output deps/msvc
```

## Running a title

1. **Translate the shaders once** (optional, but it avoids long stutters on the first run):

   ```sh
   ./target/release/xel-linux warm /path/to/GameFolder
   ```

2. **Run the title's executable:**

   ```sh
   ./target/release/xel-linux run /path/to/GameFolder/<title>.exe
   ```

3. **Check what a title needs** (imports we implement, the title's own, and missing ones):

   ```sh
   ./target/release/xel-linux census /path/to/GameFolder
   ```

Saves and settings are kept in `~/.local/share/xel-linux/<title>/` (or `$XEL_DATA`). The shader
cache is in `~/.cache/xel-linux/<title>/shaders` (or `$XEL_SHADER_CACHE`).

### Useful settings

These are set as environment variables, for example `XEL_LOG=info ./target/release/xel-linux run ...`.

| Variable | What it does |
|---|---|
| `XEL_LOG=info` | Log level (`error`, `warn`, `info`, `debug`, `trace`, or a `tracing` filter). |
| `XEL_CONSOLE=series-x` | Console model the title sees: `series-x` (default) or `series-s` (less memory, 1080p, its own tiling and upscaler). |
| `XEL_RESOLUTION=1440p` | Output resolution: `4k`, `1440p`, `1080p`, `936p`, `720p` or `native` (the title's saved one). Default 1440p on Series X, 1080p on Series S (which is held to 1080p and below). `XEL_OUTPUT=<w>x<h>` is the older name. |
| `XEL_UI_SCALED=1` | Below 4K, lay the interface out at 4K and scale it down, so the HUD keeps its size. Off by default: it currently leaves the title on a black screen at start. |
| `XEL_SERIES_S_TAA=1` | On Series S, the title's own upscaler instead of FidelityFX (as on Series X). |
| `XEL_DATA=<dir>` | Where saves and settings are kept. |
| `XEL_SHADER_CACHE=<dir>` | Where translated shaders are cached. |
| `XEL_SKIP_BINK=1`, `XEL_SKIP_INTRO=1` | Skip pre-rendered movies and intros. |
| `XEL_BVH_BUILDER=1` | Build ray-tracing acceleration structures on the host GPU (enables ray-traced lighting). |
| `XEL_BENCH=1`, `XEL_BENCH_MINUTES=5` | Benchmark mode: logs fps per second and writes a summary on exit. |

#### Performance switches

These are newer and still being measured in play. Those on by default can be turned off one at a
time if something looks wrong; those off by default are opt-in for testing.

| Variable | Default | What it does |
|---|---|---|
| `XEL_F16_ROUND=native` | off (exact) | Half-precision shader maths on the GPU's own 16-bit conversion instead of the console's rounding spelled out. Faster, but it brings back the mouth bug in close-ups (teeth through the lip), so it is opt-in. |
| `XEL_VK_SLOT_INDEX=1` | off | View heap slots name descriptors made once each (4 bytes a slot write instead of a full descriptor). Opt-in: with it on, the intro lost the GPU device in two runs of two. Changing it rebuilds the shader cache. |
| `XEL_XMA_HOLD_MS` | 50 | How long an XMA voice that ran out of input waits for the game's next buffer before it ends. A voice that ended starts again when new input arrives. |
| `XEL_VK_MERGE_INDIRECT` | on | Runs of the title's single-draw `ExecuteIndirect`s (thousands a frame) go to the GPU as one multi-draw. `=0` turns it off. |
| `XEL_VK_DEPTH_TWIN` | on | A pass that cannot write depth no longer ends with a copy of the depth image into the copies shaders read it through. `=0` turns it off. |
| `XEL_VK_CLAMPS` | on | Fewer passes of the program that bounds the title's indirect arguments, and fewer barriers around them. `=0` turns it off. |
| `XEL_VK_PAGEMAP_WAIT` | new path | Texture-memory remaps run in order on the GPU lane instead of stalling everything. `=full` restores the old full wait. |
| `XEL_FENCE_WAIT_HOOK` | on | The title's busy-wait on GPU fences sleeps instead of spinning a CPU core. `=0` turns it off. |
| `XEL_VK_OVERLAP=1` | off | Records the title's command lists ahead while they wait on values the title writes, overlapping CPU recording with GPU work. Expected to be the largest frame-rate gain. |
| `XEL_VK_BARRIERS` | unset | Unset: the usual barriers. `=narrow`: barriers limited to the stages that need them. `=full`: a full barrier before everything (for bisecting rendering bugs). |
| `XEL_VK_TABLE_FILLS=1` | off | Descriptor tables are built when the title fills them, instead of mirrored per draw. |
| `XEL_MIP_EVENTS=1` | off | The title's mip streaming functions are replaced, so a texture's streamed levels are known final from swap-in to release instead of being watched for changes. |
| `XEL_HOST_RT=1` | off | Ray tracing on the host GPU: the title's acceleration structures are built with Vulkan, and 8 of its 13 trace programs use ray queries instead of walking the console layout (the other 5 still walk). Needs `VK_KHR_ray_query`; `XEL_VK_RT=0` turns the device features off. |
| `XEL_VK_TRANSFER_QUEUE=1` | off | First uploads of textures prepared ahead go on a transfer-only queue. |
| `XEL_HEAP_FEED=1` | off | The title's graphics heap is kept on the card. Partial. |
| `XEL_BCPACK_STORE=1` | off | Decoded BCPack textures are kept on disk across runs. |

Most fixes and optimisations have a switch that turns them off (for example
`XEL_VK_MESH_REFERENCE=0`). They are documented next to the code that reads them, so that a
regression can be bisected without rebuilding.

## Known issues

- **NVIDIA: the machine can freeze at startup** and need a reboot. Reported on an RTX 4070 Ti
  (proprietary driver 610.57, 32 GB RAM): shader warm-up worked, but the machine froze about a
  second after the title started using the GPU, with nothing in the kernel log. It was not out of
  memory. The suspect is how the title's memory is shared with the GPU (`/dev/udmabuf` dma-bufs
  imported into Vulkan), which has only been tested on AMD. `XEL_HOST_MEMORY` chooses how it is
  shared: `udmabuf`, `host_pointer` (`VK_EXT_external_memory_host`: our own mapping of the memory
  imported, no udmabuf) or `auto` (the default: udmabuf on RADV when it works, host pointers on
  every other driver). Each is used automatically only where the driver says it can import that
  memory into sparse buffers; when neither way can be used, xel-linux stops at startup and says why.
  `xel-linux gpu-check` prints the GPU, its driver and the way chosen without starting a title
  (`--round-trip` also binds a few pages and copies through them). If it happens to you, please
  report that output and the kernel log of the frozen session (`journalctl -k -b -1 | tail -200`).
- **`/dev/udmabuf` limits.** Some distributions (Ubuntu among them) limit udmabuf buffers to 64 MB
  (`/sys/module/udmabuf/parameters/size_limit_mb`), and xel-linux currently uses 1 GB buffers, so
  starting fails there. Until this is handled automatically, raise the limit (for example
  `sudo modprobe -r udmabuf && sudo modprobe udmabuf size_limit_mb=1024`) or check that
  `/dev/udmabuf` exists and is accessible to your user.
- **Black screen after the intro movies.** A title can sit on a black screen once its intro movies
  end, still running at full frame rate but drawing almost nothing. It has been seen less
  often with the movies skipped (`XEL_SKIP_BINK=1 XEL_SKIP_INTRO=1`), but not never.
- **Green flickers.** Short green flashes can appear on screen, seen during intros and after long
  play. They seem to coincide with GPU memory running over its budget, when textures are freed and
  uploaded again (and with warnings that the same memory is read as textures of different pixel
  sizes), but the cause is not confirmed.
- **Frame drops and growing memory in long sessions.** Short runs hold 30 fps, but after a few
  minutes of play the frame rate falls to 10-20 fps (down to single digits while running through
  the city), and GPU memory keeps growing until the card is full. Known causes, with fixes in
  progress and not yet fully tested:
  - freed image memory is kept instead of being returned to the driver;
  - when a title reuses texture memory for a texture of another format, the old image stays alive
    and keeps being re-uploaded (likely also behind the green flickers above);
  - tracking of texture memory pages only grows, so per-frame bookkeeping gets slower over time.

## Reporting bugs

Please open an issue with:

- **Your system:** GPU model and VRAM, driver and version (Mesa version for AMD and Intel), kernel
  version, distribution, and desktop session (Wayland or X11, and whether you run inside gamescope).
- **The full `vulkaninfo` output**, saved to a file (`vulkaninfo > vulkaninfo.txt`).
- **The exact command and environment variables** you used.
- **How far it got:** crash at startup, black screen, menu, or in game, and whether it happens
  every time.
- **The log from `XEL_LOG=info`.** The first warnings and errors are the most useful part,
  especially missing-extension or missing-feature lines and "device lost".
- **The kernel log** from around a crash (`sudo dmesg | tail -100`), which shows GPU resets and
  page faults.
- **A screenshot** if the bug is visual.
- **Frame rate**, if it is a performance problem: with `XEL_BENCH=1 XEL_BENCH_DIR=<folder>`, a
  summary (`bench_stats.txt`) and an fps-per-second timeline (`timeline.tsv`) are written to that
  folder. Benchmark mode closes the game after `XEL_BENCH_MINUTES` (5 by default, at most 240).

### NVIDIA and Intel Arc

These GPUs are not tested yet, so a report is useful even if all you see is a crash at startup.
In addition to the list above:

- **NVIDIA:** say whether you use the proprietary driver or NVK (Mesa), and its version
  (`nvidia-smi` shows the proprietary driver's version).
- **Intel Arc:** say whether the kernel driver is `i915` or `xe`.
- **Check `vulkaninfo` for the features xel-linux depends on**, and say if any is missing:
  - descriptor buffers (`VK_EXT_descriptor_buffer`);
  - mesh shaders (`VK_EXT_mesh_shader`);
  - `VK_EXT_robustness2`;
  - `VK_KHR_shader_maximal_reconvergence`, `VK_KHR_shader_quad_control` and
    `VK_KHR_shader_subgroup_uniform_control_flow`.
- **Say whether you set `XEL_BVH_BUILDER=1`.** That ray-tracing builder uses a shader instruction
  only AMD's Mesa driver has, so on NVIDIA or Intel it is expected to fail or to show no
  ray-traced lighting.

## Layout

| Path | Contents |
|---|---|
| `apps/xel-linux` | The command-line program. |
| `crates/xl-pe` | PE loader. |
| `crates/xl-nt` | NT process model: threads, memory, sync, exceptions, file system. |
| `crates/xl-crt`, `crates/xl-hle` | C runtime and console system libraries (GDK, input, audio, ...). |
| `crates/xl-gpu` | D3D12.X objects and the Vulkan backend. |
| `crates/xl-shader`, `crates/xl-spirv` | Shader translation to SPIR-V. |
| `crates/xl-formats` | Console texture formats and tiling. |
| `crates/xl-window`, `crates/xl-vk` | Window, presentation and Vulkan loading. |
| `docs/` | Design notes. |
| `third_party/` | Vendored code (see `THIRD_PARTY.md`). |

## Legal

xel-linux is an independent project. It is not affiliated with, endorsed by or sponsored by
Microsoft or any game publisher. "Xbox" and "Xbox Series X|S" are trademarks of their owners and
are used here only to describe compatibility. The project contains no proprietary code, keys or
game assets; run only software that you legally own.

## Licence

GPL-3.0-or-later (see `LICENSE`). Vendored third-party code keeps its own licence (see
`THIRD_PARTY.md`). Several of the title-specific GPU hooks (fence wait, mip streaming, descriptor
table fills, the graphics heap) are adapted from LarpCity (larpcity/larp, GPL-3.0-or-later); each
source file says what it follows.
