//! List calls written down ([`Recording`]) and run on Vulkan ([`run`]).
//!
//! A title list records [`Cmd`]s; a submission replays its lists in order
//! into one Vulkan command buffer, submits it and waits for it (first
//! version: the title's fences and memory waits then see the work done).
//! Every piece of work is fenced off from the one before by a full memory
//! barrier: the console orders work with its own sync packets, which are
//! not translated yet.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use xl_shader::emit::ROOT_CBV_SPACE;
use xl_shader::native::{RootType, VERTEX_TABLE_ENTRIES, VERTEX_TABLE_SPACE};
use xl_spirv::ResourceClass;
use xl_vk::Gpu;
use xl_vk::ash::vk;

use super::heaps::{self, HEAP_SETS, VkHeap};
use super::images::{self, Image};
use super::pipes::Pipe;
use crate::descriptor::{RtvRecord, View};
use crate::object::This;

/// A render target or depth view as the title described it.
#[derive(Clone, Copy)]
pub(crate) struct Target {
    pub resource: This,
    pub desc: Option<[u32; 6]>,
    pub depth: bool,
}

// SAFETY: a resource pointer the title keeps alive while lists use it.
unsafe impl Send for Target {}

impl Target {
    pub(crate) fn of(record: &RtvRecord, depth: bool) -> Target {
        Target { resource: record.resource, desc: record.described(), depth }
    }
}

/// One side of a texture copy.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Location {
    /// Subresource `sub` of a texture.
    Texture { resource: usize, sub: u32 },
    /// Rows in title memory: (DXGI format, width, height, depth, row pitch).
    Footprint { address: u64, shape: (u32, u32, u32, u32, u32) },
}

#[derive(Clone)]
pub(crate) enum Cmd {
    Pipeline(usize),
    Heaps(Vec<usize>),
    Table { compute: bool, slot: u32, handle: u64 },
    Constants { compute: bool, slot: u32, offset: u32, values: Vec<u32> },
    RootView { compute: bool, slot: u32, address: u64 },
    Topology(u32),
    Viewports(Vec<[f32; 6]>),
    Scissors(Vec<[i32; 4]>),
    BlendFactor([f32; 4]),
    StencilRef(u32),
    DepthBounds(f32, f32),
    /// The quad sample mask (`super::quad`), until the next pipeline set.
    QuadMask(u64),
    Index { address: u64, size: u32, format: u32 },
    Vertex { start: u32, views: Vec<(u64, u32, u32)> },
    /// Color targets by slot (`None`: no target there, as D3D12's null
    /// handle: later slots keep their places), and the depth target.
    Targets { colors: Vec<Option<Target>>, depth: Option<Target> },
    Draw { vertices: u32, instances: u32, first: u32, first_instance: u32 },
    DrawIndexed { indices: u32, instances: u32, first: u32, base: i32, first_instance: u32 },
    Dispatch(u32, u32, u32),
    /// `DispatchX` with the console's "thread dimensions" flag: the counts
    /// are threads, not groups (the ray-tracing structure builder's).
    DispatchThreads(u32, u32, u32),
    Mesh(u32, u32, u32),
    /// `rects` (left, top, right, bottom): only those; none, the whole view.
    ClearColor { target: Target, color: [f32; 4], rects: Vec<[i32; 4]> },
    ClearDepth { target: Target, flags: u32, depth: f32, stencil: u8, rects: Vec<[i32; 4]> },
    /// Title addresses.
    CopyMemory { dst: u64, src: u64, len: u64 },
    /// A value written when the work before it has run.
    Write { address: u64, value: u64, bytes: u32 },
    Barrier,
    CopyTexture { dst: Location, src: Location, at: [u32; 3], source: Option<[u32; 6]> },
    /// Whole textures.
    CopyImage { dst: usize, src: usize },
    /// `ExecuteIndirect` of a one-argument signature: `kind` 0 draw, 1
    /// indexed draw, 2 dispatch, 3 mesh dispatch; `max` records `stride`
    /// bytes apart at title address `args`, their count at title address
    /// `count` (0: `max`).
    Indirect { kind: u32, stride: u32, max: u32, args: u64, count: u64 },
    /// What follows waits for a title memory value (`WaitForValue`).
    WaitValue { address: u64, comparison: u32, reference: u64, wide: bool, mask: u32 },
    /// Host ray-tracing structures built, rehydrated or copied
    /// (`crate::rt`, `XEL_HOST_RT=1`).
    Rt(Arc<crate::rt::Op>),
}

impl Cmd {
    /// One line about it (diagnostics).
    pub(crate) fn brief(&self) -> String {
        match self {
            Cmd::Pipeline(p) => format!("pipeline {p:x}"),
            Cmd::Heaps(h) => format!("heaps {h:x?}"),
            Cmd::Table { compute, slot, handle } => format!("table c={compute} {slot} {handle:x}"),
            Cmd::Constants { compute, slot, offset, values } => format!("constants c={compute} {slot}+{offset} {:x?}", &values[..values.len().min(8)]),
            Cmd::RootView { compute, slot, address } => format!("view c={compute} {slot} {address:x}"),
            Cmd::Topology(t) => format!("topology {t}"),
            Cmd::QuadMask(m) => format!("quad mask {m:#018x}"),
            Cmd::Indirect { kind, stride, max, args, count } => format!("indirect kind {kind} {max}x{stride} at {args:x} count {count:x}"),
            Cmd::WaitValue { address, comparison, reference, .. } => format!("wait {address:x} cmp {comparison} ref {reference:x}"),
            Cmd::Vertex { start, views } => format!("vertex {start} {views:x?}"),
            Cmd::Index { address, size, format } => format!("index {address:x} {size} {format}"),
            Cmd::Draw { vertices, instances, first, first_instance } => format!("draw {vertices}x{instances} from {first} inst {first_instance}"),
            Cmd::DrawIndexed { indices, instances, first, base, first_instance } => format!("drawindexed {indices}x{instances} from {first} base {base} inst {first_instance}"),
            Cmd::Dispatch(x, y, z) => format!("dispatch {x}x{y}x{z}"),
            Cmd::DispatchThreads(x, y, z) => format!("dispatch threads {x}x{y}x{z}"),
            Cmd::Targets { colors, depth } => format!("targets {} depth {}", colors.len(), depth.is_some()),
            Cmd::ClearColor { color, .. } => format!("clear {color:?}"),
            Cmd::CopyMemory { dst, src, len } => format!("copy {src:x} -> {dst:x} {len}"),
            Cmd::Write { address, value, .. } => format!("write {address:x} = {value:x}"),
            Cmd::Barrier => "barrier".into(),
            Cmd::CopyTexture { dst, src, .. } => format!("copy texture {src:x?} -> {dst:x?}"),
            Cmd::CopyImage { dst, src } => format!("copy image {src:x} -> {dst:x}"),
            _ => "other".into(),
        }
    }
}

/// What a list has written down since its reset.
#[derive(Default, Clone)]
pub(crate) struct Recording {
    pub cmds: Vec<Cmd>,
    pub pipeline: usize,
}

impl Recording {
    pub(crate) fn reset(&mut self, pipeline: This) {
        self.cmds.clear();
        self.pipeline = pipeline as usize;
        if !pipeline.is_null() {
            self.cmds.push(Cmd::Pipeline(pipeline as usize));
        }
    }
}

/// Root arguments as the title set them, by root parameter slot.
#[derive(Default, Clone)]
struct Roots {
    constants: HashMap<u32, Vec<u32>>,
    tables: HashMap<u32, u64>,
    views: HashMap<u32, u64>,
}

/// One full memory barrier: everything before, before everything after.
pub(crate) fn full_barrier(gpu: &Gpu, cb: vk::CommandBuffer) {
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    // SAFETY: recording into `cb`.
    unsafe { gpu.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
}

/// Kinds of work run since a replay's last barrier ([`Work`]), as bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Ran(u8);

impl Ran {
    const COMPUTE: Ran = Ran(1);
    const GRAPHICS: Ran = Ran(2);
    const TRANSFER: Ran = Ran(4);
    /// Host ray-tracing structures (`crate::rt::host::run`): builds and copies of structures
    /// (ACCELERATION_STRUCTURE_BUILD), their size queries, dispatches and copies.
    const RT: Ran = Ran(8);

    const fn with(self, other: Ran) -> Ran {
        Ran(self.0 | other.0)
    }

    pub(crate) fn add(&mut self, w: Work) {
        self.0 |= match w {
            Work::None => 0,
            Work::Compute => 1,
            Work::Graphics => 2,
            Work::Transfer => 4,
        };
    }

    /// The stages and writes of what ran: the first scope of the barrier after it. Nothing
    /// known: everything.
    pub(crate) fn scope(self) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
        if self.0 == 0 {
            return (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_WRITE);
        }
        let (mut stages, mut access) = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        if self.0 & 1 != 0 {
            // Dispatches (and the arguments of indirect ones, read before them).
            stages |= vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::DRAW_INDIRECT;
            access |= vk::AccessFlags2::SHADER_WRITE;
        }
        if self.0 & 2 != 0 {
            stages |= vk::PipelineStageFlags2::ALL_GRAPHICS;
            access |= vk::AccessFlags2::MEMORY_WRITE;
        }
        if self.0 & 4 != 0 {
            stages |= vk::PipelineStageFlags2::ALL_TRANSFER;
            access |= vk::AccessFlags2::TRANSFER_WRITE;
        }
        if self.0 & 8 != 0 {
            // Mixed work, a few times a frame, between full barriers of its own: everything
            // (ACCELERATION_STRUCTURE_BUILD is only valid where the device has the feature).
            return (vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_WRITE);
        }
        (stages, access)
    }

    /// The kinds of work replaying `cmd` may record, for the barrier after it: every
    /// command, with no catch-all (a new command does not compile until it is placed here).
    ///
    /// - State (pipelines, tables, constants, views, dynamic state, targets): none.
    /// - Draws: graphics (every graphics stage: shaders, colour and depth attachments, the
    ///   indirect arguments), and copies (index and vertex ranges over a piece's end staged
    ///   into the ring).
    /// - Dispatches: compute.
    /// - Indirect work: its arguments are read at DRAW_INDIRECT (in both the compute and the
    ///   graphics scopes) after the clamp program (compute) bounds them; draws then graphics.
    /// - Clears: through the view inside rendering (attachment stages: graphics) or of the
    ///   whole image (CLEAR: copies). Resolves are not recorded off Windows.
    /// - Copies and value writes (`Write`, also what the title's query resolves become):
    ///   copies (ALL_TRANSFER: COPY and CLEAR for fills).
    /// - Barriers: none themselves. Waits for a value: none (the submission is cut there; the
    ///   wait is on the CPU). Page mappings (`CopyPageMappings`) are not commands: the queue
    ///   applies them once the work before them has run.
    /// - Host ray-tracing structures: [`Ran::RT`].
    pub(crate) fn of(cmd: &Cmd) -> Ran {
        match cmd {
            Cmd::Pipeline(_)
            | Cmd::Heaps(_)
            | Cmd::Table { .. }
            | Cmd::Constants { .. }
            | Cmd::RootView { .. }
            | Cmd::Topology(_)
            | Cmd::Viewports(_)
            | Cmd::Scissors(_)
            | Cmd::BlendFactor(_)
            | Cmd::StencilRef(_)
            | Cmd::DepthBounds(..)
            | Cmd::QuadMask(_)
            | Cmd::Index { .. }
            | Cmd::Vertex { .. }
            | Cmd::Targets { .. } => Ran::default(),
            Cmd::Draw { .. } | Cmd::DrawIndexed { .. } | Cmd::Mesh(..) => Ran::GRAPHICS.with(Ran::TRANSFER),
            Cmd::Dispatch(..) | Cmd::DispatchThreads(..) => Ran::COMPUTE,
            Cmd::Indirect { kind: 2, .. } => Ran::COMPUTE,
            Cmd::Indirect { .. } => Ran::COMPUTE.with(Ran::GRAPHICS).with(Ran::TRANSFER),
            Cmd::ClearColor { .. } | Cmd::ClearDepth { .. } => Ran::GRAPHICS.with(Ran::TRANSFER),
            Cmd::CopyMemory { .. } | Cmd::Write { .. } | Cmd::CopyTexture { .. } | Cmd::CopyImage { .. } => Ran::TRANSFER,
            Cmd::Barrier | Cmd::WaitValue { .. } => Ran::default(),
            Cmd::Rt(_) => Ran::RT,
        }
    }
}

/// The barrier after work of the kinds `ran`: with `XEL_VK_BARRIERS=narrow`, after those
/// kinds only; otherwise (the default, and `full`) a [`full_barrier`]. Narrowed: its stages and writes before everything after. Everything after, as a full barrier: a later
/// barrier's first scope then always meets this one's second, so the chain reaches back to
/// all work before (Vulkan's execution dependency chains), and a GPU that waited for one kind
/// of work does not also drain and flush what no work since used (the colour and depth
/// caches after dispatches, the pixel stages after copies).
pub(crate) fn barrier_after(gpu: &Gpu, cb: vk::CommandBuffer, ran: Ran) {
    if barriers() != Barriers::Narrow {
        full_barrier(gpu, cb);
        return;
    }
    NARROWED.with(|n| n.set(n.get() + 1));
    let (stages, access) = ran.scope();
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(stages)
        .src_access_mask(access)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    // SAFETY: recording into `cb`.
    unsafe { gpu.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
}

/// Per-draw data (the vertex table's constants), handed out from a ring
/// reset at each submission.
struct Ring {
    buffer: xl_vk::HostBuffer,
    address: u64,
    used: u64,
}

/// A command buffer and per-draw ring of one submission in flight.
struct Slot {
    cb: vk::CommandBuffer,
    /// Its two timestamps' first query in the runner's pool.
    query: u32,
    ring: Ring,
    /// The timeline value its last submission signals (0: none yet).
    value: u64,
    /// Recorded ahead and not submitted yet ([`Held`]): not reused.
    held: bool,
}

/// Submissions in flight at most: the title records the next while the GPU
/// runs the last ones (`XEL_VK_SYNC=1`: each is waited for, as before;
/// `XEL_VK_IN_FLIGHT=<n>` sets how many). With ~210 submissions a frame,
/// 3 made the CPU wait for the GPU most of the time; 16 took the world
/// scene from 134 to 125 ms a frame (runs 55, 56).
fn in_flight() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("XEL_VK_IN_FLIGHT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(16).clamp(1, 64))
}

struct Runner {
    pool: vk::CommandPool,
    slots: Vec<Slot>,
    /// Two timestamps a slot (start, end): GPU time per frame (none if the
    /// queue has no timestamps).
    queries: Option<vk::QueryPool>,
    next: usize,
    /// For a replay cutting its submission short ([`Replay::flush`]).
    fence: vk::Fence,
}

// SAFETY: used under its lock only.
unsafe impl Send for Runner {}

static RUNNER: Mutex<Option<Runner>> = Mutex::new(None);

/// The timeline every submission of title work signals, one value each.
static TIMELINE: std::sync::OnceLock<vk::Semaphore> = std::sync::OnceLock::new();
/// The value of the last submission of title work.
static SUBMITTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn timeline(gpu: &Gpu) -> vk::Semaphore {
    *TIMELINE.get_or_init(|| {
        let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        // SAFETY: a plain semaphore of our device.
        unsafe { gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None) }.expect("a timeline semaphore")
    })
}

/// Submissions being recorded and not yet submitted.
static RECORDING: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A submission being recorded, until it is submitted (or given up).
struct Unsubmitted;

impl Unsubmitted {
    fn begin() -> Self {
        RECORDING.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Unsubmitted
    }
}

impl Drop for Unsubmitted {
    fn drop(&mut self) {
        RECORDING.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Whether a submission is being recorded and not yet submitted: what its
/// commands use must live until it has run, and [`submitted`] does not
/// count it yet (`XEL_VK_GONE_OLD=1`: never, as before).
pub(crate) fn recording() -> bool {
    static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OLD.get_or_init(|| std::env::var_os("XEL_VK_GONE_OLD").is_some_and(|v| v == "1")) && RECORDING.load(std::sync::atomic::Ordering::Acquire) != 0
}

/// The timeline value of the last submission of title work: once
/// [`completed`] reaches it, everything submitted so far has run.
pub(crate) fn submitted() -> u64 {
    SUBMITTED.load(std::sync::atomic::Ordering::Acquire)
}

/// The timeline value the GPU has reached.
pub(crate) fn completed(gpu: &Gpu) -> u64 {
    // SAFETY: our semaphore.
    unsafe { gpu.device.get_semaphore_counter_value(timeline(gpu)) }.unwrap_or(0)
}

/// Waits until the GPU has run the submission of timeline value `value`.
/// A device lost (or ten seconds without progress) ends the process, as
/// nothing would run after it.
pub(crate) fn wait_for(gpu: &Gpu, value: u64) {
    if value == 0 || completed(gpu) >= value {
        return;
    }
    let sems = [timeline(gpu)];
    let values = [value];
    // SAFETY: our semaphore.
    let waited = unsafe { gpu.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&values), 10_000_000_000) };
    if let Err(e) = waited {
        eprintln!("xel-linux: vulkan: {e} in a submission of frame {} (XEL_VK_EACH=<frame> names the draw)", crate::queue::frames_now());
        std::process::exit(3);
    }
}

fn runner(gpu: &Gpu) -> Result<Runner> {
    let d = &gpu.device;
    // SAFETY: our objects.
    unsafe {
        let pool = d.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )?;
        let n = in_flight();
        let cbs = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(n as u32))?;
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        let queries = if gpu.properties.limits.timestamp_compute_and_graphics == vk::TRUE {
            d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2 * n as u32), None).ok()
        } else {
            None
        };
        let mut slots = Vec::with_capacity(n);
        for (i, cb) in cbs.into_iter().enumerate() {
            // `XEL_VK_RING=card` (an experiment): in the card's memory.
            let buffer = gpu.host_buffer_in(
                16 << 20,
                vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::UNIFORM_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::INDEX_BUFFER
                    | vk::BufferUsageFlags::VERTEX_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST,
                std::env::var("XEL_VK_RING").is_ok_and(|v| v == "card"),
            )?;
            let address = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer.buffer));
            slots.push(Slot { cb, query: 2 * i as u32, ring: Ring { buffer, address, used: 0 }, value: 0, held: false });
        }
        Ok(Runner { pool, slots, queries, next: 0, fence })
    }
}

impl Ring {
    /// `len` bytes of the ring for the GPU to fill: their offset in its
    /// buffer, `None` if it is full.
    fn reserve(&mut self, len: u64) -> Option<u64> {
        let at = self.used.next_multiple_of(256);
        if at + len > self.buffer.size {
            super::once("ring", format_args!("the per-draw ring is full"));
            return None;
        }
        self.used = at + len;
        Some(at)
    }

    /// GPU address of `bytes` copied into the ring.
    fn put(&mut self, bytes: &[u8]) -> u64 {
        let at = self.used.next_multiple_of(256);
        if at + bytes.len() as u64 > self.buffer.size {
            super::once("ring", format_args!("the per-draw ring is full"));
            return 0;
        }
        self.used = at + bytes.len() as u64;
        // SAFETY: inside our mapping.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.buffer.ptr.add(at as usize), bytes.len()) };
        self.address + at
    }
}

/// Time in descriptor syncs, so recording's own time can leave it out.
static DESCRIPTOR_NANOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The piece of the space holding `len` bytes at space offset `at`, and
/// `at` in it, for a binding or copy that cannot be cut (an index or
/// vertex buffer, an image copy's buffer side). One over a piece's end is
/// bound from its start, which is only right on drivers that read past a
/// buffer's end into the next one's addresses; said once.
fn piece(space: &xl_vk::space::Space, at: u64, len: u64, what: &'static str) -> (vk::Buffer, u64) {
    if !space.in_one_piece(at, len) {
        super::once(what, format_args!("{what} crosses the end of a 2 GiB piece of the space at {at:#x}+{len:#x}"));
    }
    space.at(at)
}

/// What ran since the last barrier in a replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Work {
    None,
    Compute,
    Graphics,
    Transfer,
}

/// Whether work of kind `next` needs a full barrier before it after
/// `last`. Work of one kind after the same kind relies on the title's
/// barriers (D3D12 asks a title for one between dependent dispatches, and
/// those are replayed); a change of kind, and every copy, write or clear,
/// gets one, as titles leave those to the driver. `full`
/// (`XEL_VK_BARRIERS=full`): before everything, as before.
pub(crate) fn needs_barrier(full: bool, last: Work, next: Work) -> bool {
    match (last, next) {
        (Work::None, _) => false,
        _ if full => true,
        (_, Work::Transfer) | (Work::Transfer, _) => true,
        (a, b) => a != b,
    }
}

/// Which barriers replays record (`XEL_VK_BARRIERS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Barriers {
    /// Unset (the default): a [`full_barrier`] where [`needs_barrier`] asks for one and one
    /// between every two lists of a submission.
    Kind,
    /// `narrow`: each barrier waits for the kinds of work run since the last one only
    /// ([`barrier_after`], [`Ran::scope`]), and lists that end with a barrier get none
    /// between them. Off until compared in game: no test shows a scope that is too narrow.
    Narrow,
    /// `full`: a full barrier before everything.
    Full,
}

impl Barriers {
    fn parse(v: Option<&str>) -> Barriers {
        match v {
            Some("narrow") => Barriers::Narrow,
            Some("full") => Barriers::Full,
            _ => Barriers::Kind,
        }
    }
}

/// `XEL_VK_BARRIERS` ([`Barriers`]).
fn barriers() -> Barriers {
    #[cfg(test)]
    if let Some(b) = TEST_BARRIERS.with(std::cell::Cell::get) {
        return b;
    }
    static MODE: std::sync::OnceLock<Barriers> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| Barriers::parse(std::env::var("XEL_VK_BARRIERS").ok().as_deref()))
}

/// `XEL_VK_BARRIERS=full`: a full barrier before everything.
fn full_barriers() -> bool {
    barriers() == Barriers::Full
}

thread_local! {
    /// Barriers replays on this thread recorded (tests).
    static BARRIERS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// A test's choice for [`barriers`], for its thread.
    #[cfg(test)]
    static TEST_BARRIERS: std::cell::Cell<Option<Barriers>> = const { std::cell::Cell::new(None) };
    /// Barriers on this thread narrowed to the work before them (tests).
    static NARROWED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Barriers between the lists of a submission on this thread (tests).
    static LIST_BARRIERS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// What a replay has bound into its command buffer, so a draw binds only
/// what changed: every pipeline layout has the same push constant range
/// ([`super::pipes::same_push`]), so heap sets 0-8 stay bound across
/// pipelines and only the static samplers' set 9 follows the pipeline.
/// Rebinding everything at each draw (9,200 heap binds a frame) was most of
/// the recording time. `XEL_VK_REBIND=1`: all of it at each draw again.
#[derive(Default)]
struct Sent {
    /// The descriptor buffers bound (resources, samplers).
    buffers: Option<(u64, u64)>,
    /// Sets 0-8 for graphics and compute: the heaps' addresses.
    sets: [Option<(u64, u64)>; 2],
    /// Set 9: the layout it was set with, and its offset.
    statics: [Option<(vk::PipelineLayout, u64)>; 2],
    /// A digest of the dynamic state last set.
    dynamic: Option<u64>,
}

fn rebind_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_REBIND").is_ok_and(|v| v == "1") || !super::pipes::same_push())
}

/// Whether draws and dispatches of the pipeline named `name` are left out
/// (`XEL_VK_SKIP_PIPE=<name prefix>,...`: diagnostics).
/// Names are matched as the profile gives them (`compute:<hash>`,
/// `vertex:<hash>+pixel:<hash>`): any listed piece found in it.
fn skipped(pipeline: usize) -> bool {
    static SKIP: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let skip = SKIP.get_or_init(|| std::env::var("XEL_VK_SKIP_PIPE").map(|v| v.split(',').filter(|p| !p.is_empty()).map(str::to_owned).collect()).unwrap_or_default());
    let live = live_skip();
    if (skip.is_empty() && live.is_empty()) || pipeline == 0 {
        return false;
    }
    let name = crate::pipeline::describe(pipeline as This);
    skip.iter().chain(live.iter()).any(|p| name.contains(p.as_str()))
}

/// Submissions the CPU waits for the GPU to run, each as it is made
/// (diagnostics: which work the title's or our CPU side reads too early).
/// `XEL_VK_SYNC_ON=<part>,...` and, with `XEL_CONTROL=<dir>`, the file
/// `<dir>/sync` (read again when it changes): parts of pipeline names as
/// the profile gives them (`compute:<hash>`, `pixel:<hash>`, a bare hash
/// prefix; `compute:` is every dispatch), and the words `all` (every
/// submission, as `XEL_VK_SYNC=1`), `copies` (submissions whose copies
/// and readbacks write title memory), `waits` (the part of a queue's
/// lists before a value wait not met) and `frame` (everything submitted,
/// once at each present: [`sync_frame`]).
fn sync_on() -> Arc<Vec<String>> {
    static ENV: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    static AT: Mutex<Option<(std::time::Instant, Option<std::time::SystemTime>, Arc<Vec<String>>)>> = Mutex::new(None);
    let env = ENV.get_or_init(|| sync_parts(&std::env::var("XEL_VK_SYNC_ON").unwrap_or_default()));
    let dir = control_dir();
    let mut g = AT.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let now = std::time::Instant::now();
    if let Some((t, _, list)) = g.as_ref()
        && (dir.is_none() || now.duration_since(*t) < std::time::Duration::from_millis(250))
    {
        return list.clone();
    }
    let path = dir.map(|d| std::path::Path::new(&d).join("sync"));
    let mtime = path.as_ref().and_then(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
    if let Some((_, m, list)) = g.as_ref()
        && *m == mtime
    {
        let list = list.clone();
        *g = Some((now, mtime, list.clone()));
        return list;
    }
    let mut list = env.clone();
    list.extend(sync_parts(&path.and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default()));
    if !list.is_empty() || g.is_some() {
        tracing::info!(frame = crate::queue::frames_now(), ?list, "control: waiting for the GPU after submissions of these");
    }
    let list = Arc::new(list);
    *g = Some((now, mtime, list.clone()));
    list
}

/// The parts of a [`sync_on`] list: comma or line separated, trimmed.
fn sync_parts(text: &str) -> Vec<String> {
    text.split([',', '\n']).map(str::trim).filter(|p| !p.is_empty()).map(str::to_owned).collect()
}

/// Whether `pipeline`'s name holds one of the [`sync_on`] parts (the
/// words of that list name no pipeline).
fn sync_names(parts: &[String], pipeline: usize) -> bool {
    if pipeline == 0 {
        return false;
    }
    sync_named(parts, &crate::pipeline::describe(pipeline as This))
}

fn sync_named(parts: &[String], name: &str) -> bool {
    parts.iter().any(|p| !matches!(p.as_str(), "all" | "copies" | "waits" | "frame") && name.contains(p.as_str()))
}

/// At a present, with `frame` in the [`sync_on`] list: the GPU has run
/// everything submitted before the next frame's first work is recorded.
pub(crate) fn sync_frame(gpu: &Gpu) {
    if sync_on().iter().any(|p| p == "frame") {
        wait_for(gpu, SUBMITTED.load(std::sync::atomic::Ordering::Acquire));
    }
}

/// The title memory a readback into a footprint at `address` may write:
/// its rows of `pitch` bytes, for its height and depth (no less than the
/// copy writes: blocks of compressed formats take fewer rows).
fn readback_range(address: u64, shape: (u32, u32, u32, u32, u32)) -> (u64, u64) {
    let (_, _, h, depth, pitch) = shape;
    (address, address + u64::from(pitch) * u64::from(h.max(1)) * u64::from(depth.max(1)))
}

/// The environment as the replay reads it for each draw and dispatch
/// (`XEL_CONTROL`, `XEL_VK_DRAWS`): read once. Four lookups a command
/// (some 3,000 commands a frame) took the environment's lock and walked
/// it each time. `XEL_VK_ENV_ONCE=0`: looked up each time, as before.
fn env_once(name: &'static str, cell: &'static std::sync::OnceLock<Option<std::ffi::OsString>>) -> Option<&'static std::ffi::OsStr> {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ONCE.get_or_init(|| std::env::var("XEL_VK_ENV_ONCE").map_or(true, |v| v.trim() != "0")) {
        // (Leaked: only with the switch, for comparing.)
        return std::env::var_os(name).map(|v| &*Box::leak(v.into_boxed_os_str()));
    }
    cell.get_or_init(|| std::env::var_os(name)).as_deref()
}

/// `XEL_CONTROL`'s folder ([`env_once`]).
fn control_dir() -> Option<&'static std::ffi::OsStr> {
    static DIR: std::sync::OnceLock<Option<std::ffi::OsString>> = std::sync::OnceLock::new();
    env_once("XEL_CONTROL", &DIR)
}

/// Whether `XEL_VK_DRAWS` is set ([`env_once`]).
fn draws_logged() -> bool {
    static SET: std::sync::OnceLock<Option<std::ffi::OsString>> = std::sync::OnceLock::new();
    env_once("XEL_VK_DRAWS", &SET).is_some()
}

/// `XEL_CONTROL=<dir>`, the file `<dir>/skip`: pipeline name parts, one
/// per line or comma-separated, skipped like `XEL_VK_SKIP_PIPE` while the
/// file says so (read again when it changes; diagnostics).
fn live_skip() -> Arc<Vec<String>> {
    static AT: Mutex<Option<(std::time::Instant, Option<std::time::SystemTime>, Arc<Vec<String>>)>> = Mutex::new(None);
    static EMPTY: std::sync::OnceLock<Arc<Vec<String>>> = std::sync::OnceLock::new();
    let Some(dir) = control_dir() else {
        return EMPTY.get_or_init(|| Arc::new(Vec::new())).clone();
    };
    let mut g = AT.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let now = std::time::Instant::now();
    if let Some((t, _, list)) = g.as_ref()
        && now.duration_since(*t) < std::time::Duration::from_millis(250)
    {
        return list.clone();
    }
    let path = std::path::Path::new(&dir).join("skip");
    let mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
    if let Some((_, m, list)) = g.as_ref()
        && *m == mtime
    {
        let list = list.clone();
        *g = Some((now, mtime, list.clone()));
        return list;
    }
    let list: Vec<String> = std::fs::read_to_string(&path)
        .unwrap_or_default()
        .split([',', '\n'])
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(str::to_owned)
        .collect();
    tracing::info!(frame = crate::queue::frames_now(), ?list, "control: skipping pipelines");
    let list = Arc::new(list);
    *g = Some((now, mtime, list.clone()));
    list
}

/// `XEL_CONTROL=<dir>`: a file `<dir>/<name>` asks for something in a coming
/// frame. Its first sight picks the frame (two on from now) and takes the
/// file away; the call gives its text while that frame is recorded.
/// A `snap` request has taken its picture (for `wait`).
static SNAP_TOOK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn live_ask(name: &'static str) -> Option<(u64, String)> {
    static ASKED: Mutex<Option<HashMap<&'static str, (u64, String, std::time::Instant)>>> = Mutex::new(None);
    let dir = control_dir()?;
    let now = crate::queue::frames_now();
    let mut g = ASKED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let all = g.get_or_insert_with(HashMap::new);
    // A list covers two frames: a frame's commands straddle its present.
    // (`snap` too: a frame's later command lists are recorded after its count went on)
    let span = if name == "list" { 1 } else if name == "snap" { 2 } else { 0 };
    if let Some((f, text, _)) = all.get(name)
        && now <= *f + span
    {
        return (now >= *f).then(|| (*f, text.clone()));
    }
    // `snap ... wait`: the request stays until it has taken a picture.
    if name == "snap"
        && let Some((f, text, t)) = all.get_mut(name)
        && text.split_whitespace().any(|w| w == "wait")
        && !SNAP_TOOK.load(std::sync::atomic::Ordering::Relaxed)
        && now > *f
    {
        *f = now;
        *t = std::time::Instant::now();
        return Some((now, text.clone()));
    }
    let polled = all.get(name).map(|x| x.2);
    if polled.is_some_and(|t| t.elapsed() < std::time::Duration::from_millis(100)) {
        return None;
    }
    let path = std::path::Path::new(&dir).join(name);
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            let _ = std::fs::remove_file(&path);
            tracing::info!(frame = now + 2, name, text = text.trim(), "control: asked for a frame");
            if name == "snap" {
                SNAP_TOOK.store(false, std::sync::atomic::Ordering::Relaxed);
            }
            all.insert(name, (now + 2, text.trim().to_string(), std::time::Instant::now()));
        }
        Err(_) => {
            let (f, t) = all.get(name).map(|x| (x.0, x.1.clone())).unwrap_or_default();
            all.insert(name, (f, t, std::time::Instant::now()));
        }
    }
    None
}

/// `XEL_CONTROL=<dir>`, the file `<dir>/list`: every draw and dispatch of a
/// coming frame, in order, with what it writes, into `<dir>/list-<frame>.txt`.
fn live_list(line: impl FnOnce() -> String) {
    let Some((frame, _)) = live_ask("list") else { return };
    let Some(dir) = control_dir() else { return };
    use std::io::Write;
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(std::path::Path::new(&dir).join(format!("list-{frame}.txt"))) {
        let _ = writeln!(f, "{n} {}", line());
    }
}

/// Logs a pipeline left out because it is not made yet, once per pipeline,
/// with the frame (`XEL_VK_LEFT_OUT=1`: diagnostics).
fn left_out(pipeline: usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("XEL_VK_LEFT_OUT").is_ok_and(|v| v == "1")) {
        return;
    }
    static SEEN: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());
    if SEEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(pipeline) {
        let name = crate::pipeline::describe(pipeline as This);
        tracing::info!(frame = crate::queue::frames_now(), name = %name, "pipeline left out until it is made");
    }
}

/// The state of a replay.
struct Replay<'a> {
    /// While a dispatch counted in threads is recorded: its threads along X.
    threads_x: Option<u32>,
    gpu: &'a Gpu,
    cb: vk::CommandBuffer,
    ring: &'a mut Ring,
    pipeline: usize,
    bound: Option<(usize, Option<Vec<vk::Format>>)>,
    heaps: [Option<Arc<VkHeap>>; 2],
    heaps_bound: bool,
    /// What this command buffer has bound already ([`Sent`]).
    sent: Sent,
    synced: Vec<usize>,
    compute: Roots,
    graphics: Roots,
    topology: u32,
    viewports: Vec<vk::Viewport>,
    scissors: Vec<vk::Rect2D>,
    blend: [f32; 4],
    stencil: u32,
    /// The bound pipeline's own reference in place of `stencil` (`Fixed::stencil_value`).
    stencil_value: Option<u32>,
    bounds: (f32, f32),
    /// The quad sample mask set since the pipeline (`super::quad`).
    quad: Option<u64>,
    /// The mask the pipeline being drawn with is given (its variant's).
    quad_drawn: u64,
    index: Option<(u64, u32, u32)>,
    vertex: [(u64, u32, u32); VERTEX_TABLE_ENTRIES as usize],
    targets: (Vec<Option<Target>>, Option<Target>),
    /// Inside `vkCmdBeginRendering` (for the targets in `targets`).
    rendering: bool,
    /// The depth image of the pass begun, with twins ([`images::Image::twins`])
    /// given its contents when the pass ends: mip, first layer, layers.
    depth_twin: Option<(Arc<Image>, u32, u32, u32)>,
    /// A draw of the pass begun may have written its depth target
    /// ([`super::depthtwin`]): only then are the twins given its contents.
    depth_drawn: bool,
    /// The group counts of the dispatch being recorded (`snap_roots`).
    snap_groups: [u32; 3],
    /// The bound targets: color formats, depth format, extent.
    formats: super::pipes::Targets,
    work: u64,
    dropped: u64,
    fence: vk::Fence,
    /// What ran since the last barrier.
    last: Work,
    /// Every kind of work run since the last barrier (`last` is the latest).
    ran: Ran,
    /// Arguments of the indirect draws ahead in this run of draws, clamped
    /// together ([`Replay::clamp_run`]): their ring addresses in order, or
    /// why they are dropped.
    clamped: std::collections::VecDeque<Result<u64, &'static str>>,
    /// Commands of the list before this index are covered by `clamped`.
    clamp_until: usize,
    /// As `clamped`, for the indirect dispatches between two title barriers.
    clamped_dispatches: std::collections::VecDeque<Result<u64, &'static str>>,
    /// Commands of the list before this index are covered by `clamped_dispatches`.
    dispatch_until: usize,
    /// The next indirect draw takes this many more records of `clamped`
    /// with it, this many bytes apart ([`super::merge`]).
    merge: Option<(u32, u32)>,
    /// Vertex views over a piece's end copied into the ring this
    /// submission: (title address, bytes, ring buffer, offset) by slot.
    staged: [Option<(u64, u32, vk::Buffer, u64)>; VERTEX_TABLE_ENTRIES as usize],
    /// Title memory this list's readbacks write (`images::gpu_wrote`).
    title_writes: Vec<(u64, u64)>,
    /// Values this submission's lists write into title memory on the GPU
    /// (`Cmd::Write`), in order: (address, value, bytes). For waits of
    /// later lists that these meet ([`met_by_order`]).
    value_writes: Vec<(u64, u64, u32)>,
    /// Recorded ahead, to be submitted later ([`Held`]): diagnostics that
    /// submit what was recorded so far ([`Replay::flush`]) do not.
    held: bool,
}

/// Render passes begun per color image (diagnostics).
pub(crate) static PASSES: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);

/// Work dropped since the last report, by reason.
static WHY: Mutex<Option<HashMap<&'static str, u64>>> = Mutex::new(None);

fn drop_why(why: &'static str) {
    *WHY.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The reasons work was dropped since the last call, most first.
pub(crate) fn take_why() -> Vec<(&'static str, u64)> {
    let mut v: Vec<_> = WHY.lock().unwrap_or_else(|e| e.into_inner()).take().into_iter().flatten().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    v
}

/// A footprint's row length in texels (Vulkan's `bufferRowLength`) from
/// its pitch, and the format's block side.
fn footprint_row(format: u32, pitch: u32) -> (u32, u32) {
    let (element, block) = footprint_element(format);
    (pitch / element * block, block)
}

/// Where a copy of `extent` texels out of a texture goes in a footprint at
/// `offset` (`shape`: format, width, height, depth, row pitch), placed at
/// `at` in it (`CopyTextureRegion`'s DstX/DstY/DstZ): the start in the space
/// and the extent cut to what the footprint holds; `None` when nothing fits.
/// (The whole image used to be written at the footprint's start, past its
/// end when the footprint was smaller, over the title's own data.)
fn readback_place(offset: u64, shape: (u32, u32, u32, u32, u32), at: [u32; 3], extent: vk::Extent3D) -> Option<(u64, vk::Extent3D)> {
    let (format, w, h, depth, pitch) = shape;
    let (element, block) = footprint_element(format);
    let extent = vk::Extent3D {
        width: extent.width.min(w.checked_sub(at[0])?),
        height: extent.height.min(h.checked_sub(at[1])?),
        depth: extent.depth.max(1).min(depth.max(1).checked_sub(at[2])?),
    };
    if extent.width == 0 || extent.height == 0 || extent.depth == 0 {
        return None;
    }
    let slice = u64::from(pitch) * u64::from(h.div_ceil(block));
    let start = offset + u64::from(at[2]) * slice + u64::from(at[1] / block) * u64::from(pitch) + u64::from(at[0] / block) * u64::from(element);
    Some((start, extent))
}

/// A format's bytes per element (texel, or 4x4 block) and block side.
fn footprint_element(format: u32) -> (u32, u32) {
    let block = if matches!(format, 70..=84 | 94..=99) { 4 } else { 1 };
    let element = match format {
        70..=72 | 79..=81 => 8,
        73..=78 | 82..=84 | 94..=99 => 16,
        f => super::formats::element_bytes(f).unwrap_or(4),
    };
    (element, block)
}

/// A part of a texture copy's buffer side that lies in one piece of the
/// space: slice `z`, block rows `row..row + rows`, blocks `x.0..x.1` of
/// each, from space offset `at`.
#[derive(Debug, PartialEq, Eq)]
struct RowPart {
    at: u64,
    z: u32,
    row: u32,
    rows: u32,
    x: (u32, u32),
    /// A row cut inside an element: cannot be split, read from `at`'s piece.
    whole: bool,
}

/// The buffer side of a texture copy cut where pieces of `piece` bytes
/// end: `depth` slices `slice` bytes apart, `rows` block rows `pitch` bytes
/// apart in each, `blocks` elements of `element` bytes read in each row,
/// from space offset `start`. Rows that fit in a piece go together; a row
/// over a piece's end is cut between its elements.
fn row_parts(piece: u64, start: u64, slice: u64, depth: u32, pitch: u64, rows: u32, blocks: u32, element: u64) -> Vec<RowPart> {
    let row_bytes = u64::from(blocks) * element;
    let mut out = Vec::new();
    for z in 0..depth {
        let mut r = 0;
        while r < rows {
            let at = start + u64::from(z) * slice + u64::from(r) * pitch;
            let end = (at / piece + 1) * piece;
            if at + row_bytes <= end {
                // This row and the next ones that end before the piece does.
                let fit = if pitch == 0 { u64::from(rows - r) } else { (end - at - row_bytes) / pitch + 1 };
                let n = fit.min(u64::from(rows - r)) as u32;
                out.push(RowPart { at, z, row: r, rows: n, x: (0, blocks), whole: false });
                r += n;
            } else {
                let before = end - at;
                if before % element == 0 {
                    let k = (before / element) as u32;
                    out.push(RowPart { at, z, row: r, rows: 1, x: (0, k), whole: false });
                    out.push(RowPart { at: end, z, row: r, rows: 1, x: (k, blocks), whole: false });
                } else {
                    out.push(RowPart { at, z, row: r, rows: 1, x: (0, blocks), whole: true });
                }
                r += 1;
            }
        }
    }
    out
}

/// A buffer-image copy whose buffer side starts at space offset `start`
/// (`row` texels a row, `height` texel rows a slice in the buffer), of the
/// image box at `offset` sized `extent`, cut where the space's pieces end:
/// (piece, region) each.
#[allow(clippy::too_many_arguments)]
fn texture_regions(
    space: &xl_vk::space::Space,
    start: u64,
    format: u32,
    pitch: u32,
    row: u32,
    height: u32,
    layers: vk::ImageSubresourceLayers,
    offset: vk::Offset3D,
    extent: vk::Extent3D,
) -> Vec<(vk::Buffer, vk::BufferImageCopy)> {
    let (element, block) = footprint_element(format);
    let rows = extent.height.div_ceil(block);
    let blocks = extent.width.div_ceil(block);
    let slice = u64::from(pitch) * u64::from(height.div_ceil(block));
    let total = slice * u64::from(extent.depth.max(1) - 1) + u64::from(pitch) * u64::from(rows.saturating_sub(1)) + u64::from(blocks) * u64::from(element);
    let region = |at: u64, o: vk::Offset3D, e: vk::Extent3D, h: u32| {
        let (b, off) = space.at(at);
        (b, vk::BufferImageCopy::default().buffer_offset(off).buffer_row_length(row).buffer_image_height(h).image_subresource(layers).image_offset(o).image_extent(e))
    };
    if space.in_one_piece(start, total) {
        return vec![region(start, offset, extent, height.div_ceil(block) * block)];
    }
    row_parts(xl_vk::space::PIECE, start, slice, extent.depth.max(1), u64::from(pitch), rows, blocks, u64::from(element))
        .into_iter()
        .map(|p| {
            if p.whole {
                super::once("texture-cut", format_args!("a texture copy's row crosses the end of a 2 GiB piece inside an element"));
            }
            let (x0, y0) = (p.x.0 * block, p.row * block);
            let o = vk::Offset3D { x: offset.x + x0 as i32, y: offset.y + y0 as i32, z: offset.z + p.z as i32 };
            let e = vk::Extent3D {
                width: ((p.x.1 - p.x.0) * block).min(extent.width - x0),
                height: (p.rows * block).min(extent.height - y0),
                depth: 1,
            };
            region(p.at, o, e, p.rows * block)
        })
        .collect()
}

/// `XEL_VK_EACH`: each draw and dispatch submitted and waited for alone.
/// The buffer the patched culling shaders (`xl_shader::emit::write_pages`)
/// mark the 64 KiB pages they write in: one bit a page. Nothing reads it
/// here (textures are reloaded by fingerprint), but the shaders need it.
fn pages_sink(gpu: &Gpu) -> u64 {
    static SINK: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SINK.get_or_init(|| heaps::scratch(gpu, 1 << 20))
}

/// Where shaders reading title memory by address note pages they found no
/// copy of (`xl_shader::emit::SLOT_FAULTS`): every page has one here, so
/// nothing is ever noted, but the shaders need the buffer.
fn faults_sink(gpu: &Gpu) -> u64 {
    faults_mapped(gpu).0
}

fn faults_mapped(gpu: &Gpu) -> (u64, usize) {
    static SINK: std::sync::OnceLock<(u64, usize)> = std::sync::OnceLock::new();
    *SINK.get_or_init(|| heaps::scratch_mapped(gpu, u64::from(xl_shader::emit::MEMORY_FAULTS) * 4))
}

/// `XEL_VK_FAULTS=1`: the title pages shaders reached by address and found
/// no copy of (their loads read zeros, their stores were dropped), each
/// logged once with the frame, after the work that hit them has run.
fn faults_log(gpu: &Gpu, what: &str) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("XEL_VK_FAULTS").is_ok_and(|v| v == "1")) {
        return;
    }
    static SEEN: std::sync::Mutex<BTreeSet<u32>> = std::sync::Mutex::new(BTreeSet::new());
    let (_, ptr) = faults_mapped(gpu);
    if ptr == 0 {
        return;
    }
    let n = xl_shader::emit::MEMORY_FAULTS as usize;
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    for i in 1..n {
        // SAFETY: our mapping of `n` dwords; the GPU work writing it has finished.
        let page = unsafe { (ptr as *const u32).add(i).read_volatile() };
        if page != 0 && seen.insert(page) {
            tracing::warn!(frame = crate::queue::frames_now(), page = format_args!("{page:#x}"), address = format_args!("{:#x}", u64::from(page) << 16), after = what, "vulkan: a shader reached title memory with no copy (reads zero, stores dropped)");
        }
    }
}

/// What [`record_clamp`] bounds: GPU addresses of the title's records, of
/// ours and of the count (0: none), then as `shaders/clamp.comp`'s push
/// constants.
#[derive(Clone, Copy)]
pub(crate) struct Clamp {
    pub src: u64,
    pub dst: u64,
    pub count: u64,
    pub max: u32,
    pub stride: u32,
    pub words: u32,
    pub kind: u32,
    pub groups: u32,
}

/// Records the clamp program over `c` into `cb` (a barrier before reading
/// its output is the caller's).
pub(crate) fn record_clamp(gpu: &Gpu, cb: vk::CommandBuffer, (pipeline, layout): (vk::Pipeline, vk::PipelineLayout), c: Clamp) {
    let mut push = Vec::with_capacity(48);
    for v in [c.src, c.dst, c.count] {
        push.extend_from_slice(&v.to_le_bytes());
    }
    for v in [c.max, c.stride, c.words, c.kind, c.groups, 0] {
        push.extend_from_slice(&v.to_le_bytes());
    }
    // SAFETY: recording into `cb`; our program and layout.
    unsafe {
        gpu.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
        gpu.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
        gpu.device.cmd_dispatch(cb, c.max.div_ceil(64), 1, 1);
    }
}

/// The program that bounds indirect arguments (`shaders/clamp.comp`) and
/// its layout (48 bytes of push constants, no sets).
pub(crate) fn clamp_pipeline(gpu: &Gpu) -> Option<(vk::Pipeline, vk::PipelineLayout)> {
    static P: std::sync::OnceLock<Option<(vk::Pipeline, vk::PipelineLayout)>> = std::sync::OnceLock::new();
    *P.get_or_init(|| clamp_program(gpu, include_bytes!("shaders/clamp.spv")))
}

/// The program that bounds a run's records in one pass
/// (`shaders/clamp_batch.comp`: 16 bytes of push constants).
pub(crate) fn clamp_batch_pipeline(gpu: &Gpu) -> Option<(vk::Pipeline, vk::PipelineLayout)> {
    static P: std::sync::OnceLock<Option<(vk::Pipeline, vk::PipelineLayout)>> = std::sync::OnceLock::new();
    *P.get_or_init(|| clamp_program(gpu, include_bytes!("shaders/clamp_batch.spv")))
}

/// A job of [`record_clamp_batch`]: one record, as `clamp_batch.comp`'s
/// `Job` (GPU addresses).
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct ClampJob {
    pub src: u64,
    pub dst: u64,
    pub count: u64,
    pub index: u32,
    pub shape: u32,
}

/// The records of one command clamped in a batch at most: longer ones are
/// clamped on their own ([`record_clamp`]).
const BATCH_RECORDS: u32 = 64;

/// `XEL_VK_CLAMP_BATCH=0`: each command of a run clamped by a pass of its
/// own, as before.
fn clamp_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_CLAMP_BATCH").map_or(true, |v| v != "0"))
}

/// Records one pass of the batch program over the `n` jobs at GPU address
/// `jobs` (a barrier before reading its output is the caller's).
pub(crate) fn record_clamp_batch(gpu: &Gpu, cb: vk::CommandBuffer, (pipeline, layout): (vk::Pipeline, vk::PipelineLayout), jobs: u64, n: u32) {
    let groups = gpu.properties.limits.max_compute_work_group_count[0].min(65535);
    let mut push = Vec::with_capacity(16);
    push.extend_from_slice(&jobs.to_le_bytes());
    push.extend_from_slice(&n.to_le_bytes());
    push.extend_from_slice(&groups.to_le_bytes());
    // SAFETY: recording into `cb`; our program and layout.
    unsafe {
        gpu.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
        gpu.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
        gpu.device.cmd_dispatch(cb, n.div_ceil(64), 1, 1);
    }
}

fn clamp_program(gpu: &Gpu, bytes: &[u8]) -> Option<(vk::Pipeline, vk::PipelineLayout)> {
    {
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let d = &gpu.device;
        // SAFETY: our objects; the module is valid SPIR-V (spirv-val).
        unsafe {
            let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(48)];
            let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None).ok()?;
            let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).ok()?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let made = d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None);
            d.destroy_shader_module(module, None);
            match made {
                Ok(p) => Some((p[0], layout)),
                Err((_, e)) => {
                    super::once("clamp", format_args!("the indirect clamp program was not made: {e}"));
                    None
                }
            }
        }
    }
}

/// `XEL_VK_EACH=<frame>`: from that presented frame on (`1`: from the
/// start), each draw and dispatch is submitted and waited for alone.
/// `XEL_VK_INDIRECT_LOG=<frame>:<hash>,<hash>...`: from that frame, the
/// group counts of the first 30 indirect dispatches of those pipelines are
/// logged (each run alone to read them).
fn indirect_logged(name: &str) -> bool {
    static WANT: std::sync::OnceLock<Option<(u64, Vec<String>)>> = std::sync::OnceLock::new();
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let Some((frame, names)) = WANT.get_or_init(|| {
        let v = std::env::var("XEL_VK_INDIRECT_LOG").ok()?;
        let (f, n) = v.split_once(':')?;
        Some((f.trim().parse().ok()?, n.split(',').map(|x| x.trim().to_string()).collect()))
    }) else {
        return false;
    };
    crate::queue::frames_now() >= *frame
        && names.iter().any(|n| name.starts_with(n.as_str()))
        && N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 300
}

fn each() -> bool {
    static FROM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let from = *FROM.get_or_init(|| std::env::var("XEL_VK_EACH").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(u64::MAX));
    from != u64::MAX && crate::queue::frames_now() >= from
}

fn topology(t: u32) -> vk::PrimitiveTopology {
    use vk::PrimitiveTopology as P;
    match t {
        1 => P::POINT_LIST,
        2 => P::LINE_LIST,
        3 => P::LINE_STRIP,
        5 => P::TRIANGLE_STRIP,
        _ => P::TRIANGLE_LIST,
    }
}

/// A shader view of a texture: the view, whether it is unordered access,
/// and its image (a descriptor slot keeps it while it shows it).
pub(crate) fn texture_view(gpu: &Gpu, v: &View) -> Option<(vk::ImageView, bool, Arc<Image>)> {
    use super::timing::{Part, sampled};
    let (image, desc, unordered) = sampled(Part::TexFind, || texture_image(gpu, v))?;
    if unordered {
        image.mark_written();
    } else {
        sampled(Part::TexLoad, || images::load(gpu, &image));
    }
    sampled(Part::TexView, || texture_view_of(gpu, image, desc, unordered))
}

/// The image a texture view shows now, its view words and whether it is
/// unordered access (a resource made again under the same view record is
/// another image: the heap's made views check this).
pub(crate) fn texture_image(gpu: &Gpu, v: &View) -> Option<(Arc<Image>, Option<[u32; 10]>, bool)> {
    match v {
        View::Shader(r, d) => Some((images::of_resource(gpu, *r as This)?, *d, false)),
        View::Unordered(r, _, d) => Some((images::of_resource(gpu, *r as This)?, *d, true)),
        View::Placed(u, rd, d) => {
            let desc = crate::resource::ResourceDesc::from_words(rd);
            if desc.dimension() < 2 {
                return None;
            }
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let mut w = [0u32; 10];
            w.copy_from_slice(&d[..10]);
            Some((images::of_placed(gpu, address, &desc)?, Some(w), *u))
        }
        _ => None,
    }
}

/// The twin a shader view of a depth image is of ([`Image::twins`]): the
/// twin, the view's format, whether it is of the stencil. A view is of the
/// stencil by its plane (word 3 of a 2D storage view, 5 of an array; 6 and
/// 8 of a shader view) or its format (an 8-bit integer one, or D3D's
/// stencil formats).
fn twin_view(gpu: &Gpu, image: &Arc<Image>, desc: Option<[u32; 10]>, unordered: bool) -> Option<(Arc<Image>, vk::Format, bool)> {
    use vk::Format as F;
    if !super::formats::is_depth(image.format) {
        return None;
    }
    let twins = image.twins(gpu);
    let depth = twins[0].clone()?;
    let (dxgi, plane) = match desc {
        None => (0, 0),
        Some(d) => (
            d[0],
            match (unordered, d[1]) {
                (true, 4) => d[3],
                (true, 5) => d[5],
                (false, 4) => d[6],
                (false, 5) => d[8],
                _ => 0,
            },
        ),
    };
    let format = if dxgi == 0 { F::UNDEFINED } else { super::formats::vk(dxgi) };
    let stencil = super::formats::has_stencil(image.format) && (plane == 1 || matches!(dxgi, 22 | 47 | 120) || matches!(format, F::R8_UINT | F::R8_SINT));
    if stencil {
        return Some((twins[1].clone()?, F::R8_UINT, true));
    }
    let fits = match depth.format {
        F::R16_UNORM => matches!(format, F::R16_UNORM | F::R16_UINT | F::R16_SINT | F::R16_SNORM | F::R16_SFLOAT),
        _ => matches!(format, F::R32_SFLOAT | F::R32_UINT | F::R32_SINT),
    };
    let format = if fits { format } else { depth.format };
    Some((depth, format, false))
}

fn texture_view_of(gpu: &Gpu, image: Arc<Image>, desc: Option<[u32; 10]>, unordered: bool) -> Option<(vk::ImageView, bool, Arc<Image>)> {
    // A depth image's shader views are of its twins; D3D reads stencil in G.
    let (image, twin) = match twin_view(gpu, &image, desc, unordered) {
        Some((t, format, stencil)) => {
            if unordered {
                t.note_stored();
            }
            (t, Some((format, stencil)))
        }
        None => (image, None),
    };
    const STENCIL_IN_RG: u32 = 4 << 6 | 5 << 9;
    let Some(d) = desc else {
        let mapping = match twin {
            Some((_, true)) if !unordered => STENCIL_IN_RG,
            _ if unordered => images::IDENTITY,
            _ => images::swizzle(images::IDENTITY, image.dxgi() == Some(65)),
        };
        let format = twin.map_or(vk::Format::UNDEFINED, |t| t.0);
        return image.view_as(gpu, format, None, 0, image.mips, 0, image.layers, true, mapping).map(|v| (v, unordered, image.clone()));
    };
    // The view's channel mapping (word 2), over A8_UNORM's (stored as R8,
    // read as alpha). Storage views take none.
    let mapping = match twin {
        _ if unordered => images::IDENTITY,
        Some((_, true)) => STENCIL_IN_RG,
        _ => images::swizzle(d[2], d[0] == 65),
    };
    let format = twin.map_or_else(|| super::formats::vk(d[0]), |t| t.0);
    use vk::ImageViewType as T;
    let (ty, mip, mips, layer, layers) = if unordered {
        match d[1] {
            2 => (T::TYPE_1D, d[2], 1, 0, 1),
            3 => (T::TYPE_1D_ARRAY, d[2], 1, d[3], d[4]),
            5 => (T::TYPE_2D_ARRAY, d[2], 1, d[3], d[4]),
            8 => (T::TYPE_3D, d[2], 1, 0, 1),
            _ => (T::TYPE_2D, d[2], 1, 0, 1),
        }
    } else {
        let mips = |m: u32| if m == u32::MAX { 32 } else { m };
        match d[1] {
            2 => (T::TYPE_1D, d[4], mips(d[5]), 0, 1),
            3 => (T::TYPE_1D_ARRAY, d[4], mips(d[5]), d[6], d[7]),
            5 => (T::TYPE_2D_ARRAY, d[4], mips(d[5]), d[6], d[7]),
            // Texture2DMSArray: first slice and count only (words 4, 5).
            7 => (T::TYPE_2D_ARRAY, 0, 1, d[4], d[5]),
            // Texture2DMS: nothing in the union.
            6 => (T::TYPE_2D, 0, 1, 0, 1),
            8 => (T::TYPE_3D, d[4], mips(d[5]), 0, 1),
            9 => (T::CUBE, d[4], mips(d[5]), 0, 6),
            10 => (T::CUBE_ARRAY, d[4], mips(d[5]), d[6], d[7] * 6),
            _ => (T::TYPE_2D, d[4], mips(d[5]), 0, 1),
        }
    };
    if (ty == T::CUBE || ty == T::CUBE_ARRAY) && image.layers < 6 {
        return None;
    }
    if ty == T::TYPE_3D && image.kind != vk::ImageType::TYPE_3D {
        return None;
    }
    let mips = if unordered { 1 } else { mips.min(image.mips.saturating_sub(mip)).max(1) };
    image.view_as(gpu, format, Some(ty), mip, mips, layer, layers, true, mapping).map(|v| (v, unordered, image.clone()))
}

/// The image and view of a render target or depth view.
fn target_view(gpu: &Gpu, t: &Target) -> Option<(Arc<Image>, vk::ImageView, vk::Format)> {
    target_view_mip(gpu, t).map(|(i, v, f, _)| (i, v, f))
}

/// The size of mip `mip` of `image`.
fn mip_extent(image: &Image, mip: u32) -> vk::Extent2D {
    vk::Extent2D { width: (image.extent.width >> mip).max(1), height: (image.extent.height >> mip).max(1) }
}

/// [`target_view`], and the view's mip. Rendering is to the view's
/// first slice.
fn target_view_mip(gpu: &Gpu, t: &Target) -> Option<(Arc<Image>, vk::ImageView, vk::Format, u32)> {
    let image = images::of_resource(gpu, t.resource)?;
    image.mark_written();
    let r = target_range(&image, t);
    let view = image.view(gpu, r.format, Some(vk::ImageViewType::TYPE_2D), r.mip, 1, r.first, 1, false)?;
    Some((image, view, r.format, r.mip))
}

/// What a render target or depth view covers of its image.
#[derive(Debug, PartialEq)]
struct TargetRange {
    format: vk::Format,
    mip: u32,
    /// Slices: array layers, or a 3D image's depth slices at `mip`.
    first: u32,
    count: u32,
}

/// The format, mip and slices of `t`'s view of `image`, clamped to the
/// image. D3D12's view descriptions (words after format and dimension):
/// render targets 1D (2) mip; 1D array (3) mip, first, size; 2D (4) mip,
/// plane; 2D array (5) mip, first, size, plane; 2D MS (6) none; 2D MS array
/// (7) first, size; 3D (8) mip, first W slice, W size. Depth views have
/// flags in word 2, then 1D (1) mip; 1D array (2) mip, first, size; 2D (3)
/// mip; 2D array (4) mip, first, size; 2D MS (5) none; 2D MS array (6)
/// first, size. No description: mip 0, every slice.
fn target_range(image: &Image, t: &Target) -> TargetRange {
    let (format, mip, first, count) = match t.desc {
        None => (image.format, 0, 0, u32::MAX),
        Some(d) => {
            let w = if t.depth { &d[3..] } else { &d[2..] };
            let (mip, first, count) = match (t.depth, d[1]) {
                (false, 3 | 5 | 8) | (true, 2 | 4) => (w[0], w[1], w[2]),
                (false, 7) | (true, 6) => (0, w[0], w[1]),
                (false, 6) | (true, 5) => (0, 0, 1),
                _ => (w[0], 0, 1),
            };
            (super::formats::vk(d[0]), mip, first, count)
        }
    };
    let format = if format == vk::Format::UNDEFINED { image.format } else { format };
    let mip = mip.min(image.mips.saturating_sub(1));
    let slices = if image.kind == vk::ImageType::TYPE_3D { (image.extent.depth >> mip).max(1) } else { image.layers.max(1) };
    let first = first.min(slices - 1);
    // -1 (or 0, as no size): to the end.
    let count = if count == 0 || count == u32::MAX { slices - first } else { count.min(slices - first) };
    TargetRange { format, mip, first, count }
}

/// The aspects a depth view's clear `flags` name (1 depth, 2 stencil) of
/// those `format` has.
fn depth_aspect(flags: u32, format: vk::Format) -> vk::ImageAspectFlags {
    let mut aspect = vk::ImageAspectFlags::empty();
    if flags & 1 != 0 {
        aspect |= vk::ImageAspectFlags::DEPTH;
    }
    if flags & 2 != 0 && super::formats::has_stencil(format) {
        aspect |= vk::ImageAspectFlags::STENCIL;
    }
    aspect
}

impl Replay<'_> {
    fn d(&self) -> &xl_vk::ash::Device {
        &self.gpu.device
    }

    /// Submits what is recorded, waits for it and begins anew; logs and
    /// panics if the device was lost (`XEL_VK_EACH`).
    /// `XEL_VK_WRITER=<frame>:<W>x<H>:<format>` (format as Vulkan's Debug
    /// name, e.g. `R16_SFLOAT`): in that frame, after each draw and dispatch,
    /// the work so far is run and every image of that size and format read
    /// back; one that changed is logged with the command and pipeline that
    /// changed it, and a picture of it after that command saved in
    /// `XEL_VK_SHOT`'s folder (`w<frame>-<n>-<image>.ppm`).
    fn watch(&mut self, what: impl FnOnce() -> String) -> bool {
        struct Want {
            frame: u64,
            extent: (u32, u32),
            format: String,
            /// Check every `stride`th command, from command `from` of a frame.
            stride: u64,
            from: u64,
        }
        static WANT: std::sync::OnceLock<Option<Want>> = std::sync::OnceLock::new();
        static SEEN: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);
        static STEP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let want = WANT.get_or_init(|| {
            let v = std::env::var("XEL_VK_WRITER").ok()?;
            let mut it = v.split(':');
            let frame = it.next()?.trim().parse().ok()?;
            let (w, h) = it.next()?.split_once('x')?;
            let format = it.next()?.trim().to_string();
            let stride = it.next().and_then(|v| v.trim().parse().ok()).unwrap_or(1u64).max(1);
            let from = it.next().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
            Some(Want { frame, extent: (w.parse().ok()?, h.parse().ok()?), format, stride, from })
        });
        let Some(want) = want else { return false };
        let frame = crate::queue::frames_now();
        if frame < want.frame {
            return false;
        }
        // Each frame: its commands counted from 0, checked from where the
        // last frame's second ran out. The first one checked in a frame only
        // takes the images' sums (unchecked commands before it changed them).
        struct Walk {
            frame: u64,
            index: u64,
            resume: u64,
            until: std::time::Instant,
            baseline: bool,
            done: bool,
            /// The stride now; after a change seen at a stride above 1, the
            /// commands between the last check and it, one by one.
            stride: u64,
            fine: Option<(u64, u64)>,
            /// The frame refinement began in.
            fine_frame: u64,
        }
        static WALK: Mutex<Option<Walk>> = Mutex::new(None);
        let baseline;
        let index;
        {
            let mut w = WALK.lock().unwrap_or_else(|e| e.into_inner());
            let w = w.get_or_insert_with(|| Walk { frame, index: 0, resume: want.from, until: std::time::Instant::now() + std::time::Duration::from_secs(1), baseline: true, done: false, stride: want.stride, fine: None, fine_frame: 0 });
            if w.frame != frame {
                if w.index <= w.resume && !w.done {
                    w.done = true;
                    tracing::warn!(frame = w.frame, commands = w.index, "vulkan: every command of the frame watched");
                }
                tracing::warn!(frame = w.frame, commands = w.index, resume = w.resume, "vulkan: watched up to");
                *w = Walk { frame, index: 0, resume: w.resume, until: std::time::Instant::now() + std::time::Duration::from_secs(1), baseline: true, done: w.done, stride: w.stride, fine: w.fine, fine_frame: w.fine_frame };
            }
            w.index += 1;
            if w.frame > w.fine_frame && w.fine.is_some_and(|(_, hi)| w.index > hi) {
                w.done = true;
            }
            if w.done || w.index <= w.resume || w.index % w.stride != 0 || std::time::Instant::now() > w.until {
                return false;
            }
            w.resume = w.index;
            index = w.index;
            baseline = std::mem::replace(&mut w.baseline, false);
        }
        if !each() {
            self.flush("a watched command");
        }
        let what = what();
        if std::env::var_os("XEL_VK_WRITER_LOG").is_some() {
            tracing::warn!(frame, index, "vulkan: watched command {what}");
        }
        let dir = std::env::var("XEL_VK_SHOT").unwrap_or_else(|_| ".".into());
        use xl_vk::ash::vk::Handle;
        for i in super::images::all_of_resources() {
            if (i.extent.width, i.extent.height) != want.extent || format!("{:?}", i.format) != want.format || i.kind != vk::ImageType::TYPE_2D {
                continue;
            }
            let Some((sum, pixels)) = super::present::image_sum(self.gpu, &i) else { continue };
            let key = i.image.as_raw();
            let before = SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(key, sum);
            if !baseline && before.is_none_or(|b| b != sum) {
                let n = STEP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let path = std::path::Path::new(&dir).join(format!("w{frame}-{n:05}-{key:x}.ppm"));
                let _ = std::fs::write(&path, pixels);
                if std::env::var_os("XEL_VK_RAW").is_some()
                    && let Ok(raw) = super::present::raw_bytes(self.gpu, &i)
                {
                    let _ = std::fs::write(path.with_extension("bin"), raw);
                }
                tracing::warn!(frame, image = format_args!("{key:x}"), step = n, first = before.is_none(), "vulkan: watched image changed after command {index} {what}");
                let mut w = WALK.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(w) = w.as_mut()
                    && w.stride > 1
                    && w.fine.is_none()
                {
                    let lo = index.saturating_sub(w.stride + 2);
                    tracing::warn!(lo, hi = index, "vulkan: watch refines: each command from here, the next frames");
                    w.fine = Some((lo, index + 2));
                    w.fine_frame = frame;
                    w.stride = 1;
                    w.resume = lo;
                    w.until = std::time::Instant::now();
                }
            }
        }
        true
    }

    fn flush(&mut self, what: &str) {
        if self.held {
            return;
        }
        self.end_rendering();
        let d = &self.gpu.device;
        // SAFETY: our command buffer and fence.
        unsafe {
            let _ = d.end_command_buffer(self.cb);
            // Uploads asked for while recording what came before go first.
            let ahead = super::ahead::take(self.gpu);
            let cbs: Vec<vk::CommandBuffer> = ahead.as_ref().map(super::ahead::Taken::cb).into_iter().chain([self.cb]).collect();
            let submitted = {
                let q = self.gpu.queue.lock().unwrap_or_else(|e| e.into_inner());
                submit_behind_binds(self.gpu, *q, &cbs, None, self.fence)
            };
            let waited = submitted.and_then(|_| d.wait_for_fences(&[self.fence], true, 5_000_000_000));
            // Run by now, and everything submitted before it.
            if let Some(a) = ahead {
                a.submitted(SUBMITTED.load(std::sync::atomic::Ordering::Acquire));
            }
            let _ = d.reset_fences(&[self.fence]);
            faults_log(self.gpu, what);
            if let Err(e) = waited {
                eprintln!("xel-linux: vulkan: {e} after {what}");
                std::process::exit(3);
            }
            let _ = d.reset_command_buffer(self.cb, vk::CommandBufferResetFlags::empty());
            let _ = d.begin_command_buffer(self.cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT));
        }
        self.sent = Sent::default();
    }

    #[track_caller]
    fn end_rendering(&mut self) {
        if self.rendering {
            super::timing::counted("pass ended at record.rs", std::panic::Location::caller().line());
            // SAFETY: inside rendering begun by us.
            unsafe { self.d().cmd_end_rendering(self.cb) };
            self.rendering = false;
            if let Some((image, mip, first, count)) = self.depth_twin.take() {
                if self.depth_drawn || !super::depthtwin::on() {
                    self.to_twins(&image, Some((mip, first, count)));
                } else {
                    super::timing::counted("depth twin copies left out", 0);
                }
            }
        }
    }

    /// A depth image's contents into its twins (after a pass, clear or
    /// copy wrote it), outside rendering.
    fn to_twins(&mut self, image: &Image, part: Option<(u32, u32, u32)>) {
        if let Some(twins) = image.made_twins() {
            super::profile::gap(self.gpu, self.cb, "+twins to", || images::twin_copy(self.gpu, self.cb, image, twins, true, part));
        }
    }

    /// Its twins' contents into a depth image (before a copy reads it).
    fn from_twins(&mut self, image: &Image) {
        if let Some(twins) = image.made_twins()
            && image.twins_stored()
        {
            super::profile::gap(self.gpu, self.cb, "+twins from", || images::twin_copy(self.gpu, self.cb, image, twins, false, None));
        }
    }

    /// Ends rendering and fences what came before off from what follows.
    /// Ends rendering and fences what ran before off from what follows
    /// (nothing to fence if nothing ran since the last barrier).
    /// Clamps one indirect command's records into the ring (outside
    /// rendering, after what wrote them, and a barrier before they are
    /// read); their ring address.
    fn clamp_one(&mut self, src: u64, counted: u64, max: u32, stride: u32, words: u32, kind: u32) -> Result<u64, &'static str> {
        let dst = self.clamp_record(src, counted, max, stride, words, kind)?;
        // Its output is read as indirect arguments.
        self.ran_as(Work::Compute);
        self.barrier();
        Ok(dst)
    }

    /// Records the clamp of one command, ending rendering first; no barrier.
    fn clamp_record(&mut self, src: u64, counted: u64, max: u32, stride: u32, words: u32, kind: u32) -> Result<u64, &'static str> {
        let Some((clamp, layout)) = clamp_pipeline(self.gpu) else { return Err("indirect: no clamp program") };
        let Some(off) = self.ring.reserve(u64::from(max * words * 4)) else { return Err("indirect: the ring is full") };
        let dst = self.ring.address + off;
        // Bound outside rendering, after what wrote the records.
        self.between();
        let groups = self.gpu.properties.limits.max_compute_work_group_count[0].min(65535);
        record_clamp(self.gpu, self.cb, (clamp, layout), Clamp { src, dst, count: counted, max, stride, words, kind, groups });
        // Its own layout and push range: the compute sets and the title
        // pipeline are bound again at the next dispatch.
        self.forget_compute();
        Ok(dst)
    }

    /// The indirect draws of a run of draws (`cmds`, nothing in it writing
    /// memory) clamped at once before it, one barrier after them all: each
    /// clamped on its own ended rendering, ran a pass and a barrier and
    /// began rendering again, 4,752 times a frame in the world for 86 ms of
    /// GPU time (run 54).
    ///
    /// With `dispatches`, the indirect dispatches of a run of dispatches
    /// instead ([`dispatch_run_end`]): each clamped alone had a barrier
    /// before and after its pass, 1,930 of 2,600 barriers a frame in the
    /// world (run 87).
    fn clamp_run(&mut self, cmds: &[Cmd], dispatches: bool) {
        let mut out = std::mem::take(if dispatches { &mut self.clamped_dispatches } else { &mut self.clamped });
        out.clear();
        let mut any = false;
        // The short ones (all the title's draws are of one record) go in
        // one pass, a job a record.
        let batch = if clamp_batch() { clamp_batch_pipeline(self.gpu) } else { None };
        let mut jobs: Vec<ClampJob> = Vec::new();
        // The pipeline each command runs with.
        let mut pipeline = self.pipeline;
        for c in cmds {
            if let Cmd::Pipeline(p) = *c {
                pipeline = p;
            }
            let Cmd::Indirect { kind, stride, max, args, count } = *c else { continue };
            if (kind == 2) != dispatches {
                continue;
            }
            // Dropped whatever its records say: not clamped ([`super::clamps`]).
            if let Some(why) = super::clamps::dropped(pipeline) {
                super::timing::counted("clamps left out", 0);
                out.push_back(Err(why));
                continue;
            }
            let words: u32 = match kind {
                0 => 4,
                1 => 5,
                _ => 3,
            };
            let (src, counted) = (super::address(args), super::address(count));
            let one = if max == 0 || src == 0 || (count != 0 && counted == 0) || stride % 4 != 0 {
                Err("indirect: arguments not in the space")
            } else if batch.is_some() && max <= BATCH_RECORDS {
                match self.ring.reserve(u64::from(max * words * 4)) {
                    Some(off) => {
                        let dst = self.ring.address + off;
                        jobs.extend((0..max).map(|i| ClampJob {
                            src: src + u64::from(i) * u64::from(stride),
                            dst: dst + u64::from(i * words * 4),
                            count: counted,
                            index: i,
                            shape: words | kind << 8,
                        }));
                        Ok(dst)
                    }
                    None => Err("indirect: the ring is full"),
                }
            } else {
                self.clamp_record(src, counted, max.min(1 << 16), stride, words, kind)
            };
            any |= one.is_ok();
            out.push_back(one);
        }
        if let Some(program) = batch
            && !jobs.is_empty()
        {
            // SAFETY: plain data, read as bytes.
            let bytes = unsafe { std::slice::from_raw_parts(jobs.as_ptr().cast::<u8>(), std::mem::size_of_val(&jobs[..])) };
            let table = self.ring.put(bytes);
            if table == 0 {
                // No room for the table: those records are not drawn.
                for one in out.iter_mut() {
                    if one.is_ok_and(|dst| jobs.iter().any(|j| j.dst == dst)) {
                        *one = Err("indirect: the ring is full");
                    }
                }
            } else {
                self.between();
                record_clamp_batch(self.gpu, self.cb, program, table, jobs.len() as u32);
                // Its own layout and push range: the compute sets and the title
                // pipeline are bound again at the next dispatch.
                self.forget_compute();
            }
        }
        if any {
            self.ran_as(Work::Compute);
            self.barrier();
            self.sent = Sent::default();
        }
        *(if dispatches { &mut self.clamped_dispatches } else { &mut self.clamped }) = out;
    }

    /// Plans the merge of the indirect draw `cmds[at]` with those after
    /// it ([`super::merge`]): where the main loop goes on, after the state
    /// between them (which changes nothing a draw sees) is applied.
    fn merge_from(&mut self, cmds: &[Cmd], at: usize) -> Option<usize> {
        let most = super::merge::MOST.min(self.gpu.properties.limits.max_draw_indirect_count);
        let m = super::merge::plan(cmds, at, self.clamp_until, &self.clamped, most, |c| self.keeps_draw(c))?;
        for c in &cmds[at + 1..m.end] {
            if !matches!(c, Cmd::Indirect { .. }) {
                self.run(c);
            }
        }
        self.merge = Some((m.extra, m.stride));
        Some(m.end)
    }

    /// Whether `c` leaves what a draw sees as it is: state set to what it
    /// is, or roots of the compute side.
    fn keeps_draw(&self, c: &Cmd) -> bool {
        let g = &self.graphics;
        match c {
            Cmd::Table { compute: true, .. } | Cmd::Constants { compute: true, .. } | Cmd::RootView { compute: true, .. } => true,
            Cmd::Pipeline(p) => *p == self.pipeline && self.quad.is_none(),
            Cmd::QuadMask(m) => self.quad == Some(*m),
            Cmd::Table { slot, handle, .. } => g.tables.get(slot) == Some(handle),
            Cmd::Constants { slot, offset, values, .. } => g.constants.get(slot).and_then(|c| c.get(*offset as usize..*offset as usize + values.len())) == Some(&values[..]),
            Cmd::RootView { slot, address, .. } => g.views.get(slot) == Some(address),
            Cmd::Topology(t) => *t == self.topology,
            Cmd::BlendFactor(b) => b.map(f32::to_bits) == self.blend.map(f32::to_bits),
            Cmd::StencilRef(s) => *s == self.stencil,
            Cmd::DepthBounds(a, b) => (a.to_bits(), b.to_bits()) == (self.bounds.0.to_bits(), self.bounds.1.to_bits()),
            Cmd::Index { address, size, format } => self.index == Some((*address, *size, *format)),
            Cmd::Vertex { start, views } => views.iter().enumerate().all(|(i, v)| self.vertex.get(*start as usize + i).is_none_or(|s| s == v)),
            _ => false,
        }
    }

    fn between(&mut self) {
        self.end_rendering();
        if self.last != Work::None {
            self.barrier();
        }
    }

    #[track_caller]
    fn barrier(&mut self) {
        super::timing::counted("barrier at record.rs", std::panic::Location::caller().line());
        barrier_after(self.gpu, self.cb, self.ran);
        BARRIERS.with(|b| b.set(b.get() + 1));
        self.last = Work::None;
        self.ran = Ran::default();
    }

    /// Before work of kind `next` (outside rendering): a barrier if
    /// [`needs_barrier`] says so; the work is noted.
    fn before(&mut self, next: Work) {
        if needs_barrier(full_barriers(), self.last, next) {
            self.barrier();
        }
        self.ran_as(next);
    }

    /// Work of kind `w` is (about to be) recorded.
    fn ran_as(&mut self, w: Work) {
        self.last = w;
        self.ran.add(w);
    }

    /// Before a copy, write or clear.
    fn transfer(&mut self) {
        self.end_rendering();
        self.before(Work::Transfer);
    }

    fn sync_heaps(&mut self) {
        for h in self.heaps.iter().flatten() {
            let key = Arc::as_ptr(h) as usize;
            if !self.synced.contains(&key) {
                let start = std::time::Instant::now();
                h.sync(self.gpu);
                let spent = start.elapsed();
                DESCRIPTOR_NANOS.fetch_add(spent.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                super::timing::add(super::timing::Phase::Descriptors, spent);
                self.synced.push(key);
            }
        }
    }

    fn bind_heaps(&mut self, bind: vk::PipelineBindPoint, pipe: &Pipe) {
        super::timing::counted("heaps bound", 0);
        let gpu = self.gpu;
        let resources = self.heaps[0].as_deref().unwrap_or_else(|| heaps::empty(gpu, false));
        let samplers = self.heaps[1].as_deref().unwrap_or_else(|| heaps::empty(gpu, true));
        let statics = super::pipes::statics(gpu);
        let infos = [
            vk::DescriptorBufferBindingInfoEXT::default()
                .address(resources.address)
                .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS),
            vk::DescriptorBufferBindingInfoEXT::default()
                .address(samplers.address)
                .usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS),
            vk::DescriptorBufferBindingInfoEXT::default()
                .address(statics.address)
                .usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS),
        ];
        let mut buffers = [0u32; HEAP_SETS + 1];
        let mut offsets = [0u64; HEAP_SETS + 1];
        for set in 0..HEAP_SETS {
            if set == 0 {
                buffers[set] = 1;
                offsets[set] = samplers.offsets[0];
            } else {
                buffers[set] = 0;
                offsets[set] = resources.offsets[set];
            }
        }
        buffers[HEAP_SETS] = 2;
        offsets[HEAP_SETS] = pipe.statics_offset;
        let point = usize::from(bind == vk::PipelineBindPoint::COMPUTE);
        let heaps = (resources.address, samplers.address);
        if rebind_all() {
            self.sent = Sent::default();
        }
        // SAFETY: recording into our command buffer; buffers live for the run.
        unsafe {
            if self.sent.buffers != Some(heaps) {
                gpu.descriptors.cmd_bind_descriptor_buffers(self.cb, &infos);
                // New buffers: every set's offsets again.
                self.sent = Sent { buffers: Some(heaps), dynamic: self.sent.dynamic, ..Sent::default() };
            }
            if self.sent.sets[point] != Some(heaps) {
                gpu.descriptors.cmd_set_descriptor_buffer_offsets(self.cb, bind, pipe.layout, 0, &buffers, &offsets);
                self.sent.sets[point] = Some(heaps);
                self.sent.statics[point] = Some((pipe.layout, pipe.statics_offset));
            } else if self.sent.statics[point] != Some((pipe.layout, pipe.statics_offset)) {
                gpu.descriptors.cmd_set_descriptor_buffer_offsets(self.cb, bind, pipe.layout, HEAP_SETS as u32, &buffers[HEAP_SETS..], &offsets[HEAP_SETS..]);
                self.sent.statics[point] = Some((pipe.layout, pipe.statics_offset));
            }
        }
    }

    /// The push constants `pipe` takes from the root arguments.
    fn push(&mut self, pipe: &Pipe, compute: bool, base_vertex: u32) {
        let roots = if compute { &self.compute } else { &self.graphics };
        let mut bytes = vec![0u8; pipe.push_bytes as usize];
        let heap_start = |samplers: bool| self.heaps[usize::from(samplers)].as_ref().map_or(0, |h| h.start);
        let mut table_constants: Option<u64> = None;
        for (i, r) in pipe.roots.iter().enumerate() {
            let value = match (r.0, r.1) {
                (ResourceClass::Srv, s) if s == ROOT_CBV_SPACE && r.2 == u32::from(xl_shader::emit::SLOT_STRIDES) => {
                    self.heaps[0].as_ref().and_then(|h| h.strides.as_ref()).map_or(0, |(_, a)| *a)
                }
                (ResourceClass::Uav, s) if s == ROOT_CBV_SPACE && r.2 == u32::from(xl_shader::emit::write_pages::SLOT) => pages_sink(self.gpu),
                (ResourceClass::Srv, s) if s == ROOT_CBV_SPACE && r.2 == u32::from(xl_shader::emit::SLOT_MEMORY) => heaps::memory_directory(self.gpu),
                (ResourceClass::Uav, s) if s == ROOT_CBV_SPACE && r.2 == u32::from(xl_shader::emit::SLOT_FAULTS) => faults_sink(self.gpu),
                // A host ray-tracing structure a trace program queries (`crate::rt::bind`).
                (ResourceClass::Srv, s) if s == ROOT_CBV_SPACE && crate::rt::bind::is_structure(r.2) => {
                    crate::rt::bind::bound(r.2, pipe.user.iter().flat_map(|(s, _)| s.user_data.iter()), |slot, dword| {
                        let table = roots.tables.get(&slot).copied().filter(|&t| t != 0)?;
                        crate::descriptor::view(heaps::table_view_handle(table, dword)).as_ref().and_then(heaps::structure_address)
                    })
                }
                (class, s) if s == ROOT_CBV_SPACE => {
                    let va = roots.views.get(&r.2).copied().unwrap_or(0);
                    if class == ResourceClass::Uav {
                        super::cache::unordered_seen(va, 0);
                    }
                    super::address(va)
                }
                (ResourceClass::Srv, s) if s == VERTEX_TABLE_SPACE => super::address(self.vertex.get(r.2 as usize).map_or(0, |v| v.0)),
                (ResourceClass::Cbv, s) if s == VERTEX_TABLE_SPACE => *table_constants.get_or_insert_with(|| {
                    let mut c = vec![0u8; 8 * VERTEX_TABLE_ENTRIES as usize];
                    for (k, v) in self.vertex.iter().enumerate() {
                        c[8 * k..8 * k + 4].copy_from_slice(&v.2.to_le_bytes());
                        c[8 * k + 4..8 * k + 8].copy_from_slice(&v.1.to_le_bytes());
                    }
                    self.ring.put(&c)
                }),
                _ => 0,
            };
            bytes[8 * i..8 * i + 8].copy_from_slice(&value.to_le_bytes());
        }
        let base = 8 * pipe.roots.len();
        for (shader, at) in &pipe.user {
            for u in &shader.user_data {
                let v: u32 = match u.root {
                    RootType::Constants => roots.constants.get(&u32::from(u.slot)).and_then(|c| c.get(u.dword as usize)).copied().unwrap_or(0),
                    RootType::Table => {
                        let handle = roots.tables.get(&u32::from(u.slot)).copied().unwrap_or(0);
                        let samplers = self.heaps[1].as_ref().is_some_and(|h| handle >= h.start && handle < h.start + u64::from(h.count) * 16);
                        handle.wrapping_sub(heap_start(samplers)) as u32
                    }
                    RootType::Descriptor => {
                        let a = super::address(roots.views.get(&u32::from(u.slot)).copied().unwrap_or(0));
                        if u.dword == 0 { a as u32 } else { (a >> 32) as u32 }
                    }
                    RootType::VertexOffset => base_vertex,
                    RootType::Other(code) => self.host_word(roots, code, u32::from(u.slot), u.dword),
                    _ => 0,
                };
                let o = base + 4 * (*at + u.index) as usize;
                if o + 4 <= bytes.len() {
                    bytes[o..o + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        if each() && std::env::var_os("XEL_VK_PIPES").is_some() {
            let words: Vec<String> = bytes.chunks(4).map(|c| format!("{:x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect();
            let mut views = Vec::new();
            for (slot, &t) in &roots.tables {
                for k in 0..4u64 {
                    views.push(format!("t{slot}+{k}: {:?}", crate::descriptor::view(t + 32 * k)));
                }
            }
            tracing::info!(pipe = %pipe.name, push = ?words, ?views, "vulkan: push");
        }
        if let Some(at) = pipe.quad_at {
            let at = at as usize;
            if at + 8 <= bytes.len() {
                bytes[at..at + 8].copy_from_slice(&self.quad_drawn.to_le_bytes());
            }
        }
        // SAFETY: recording into our command buffer with the pipeline's layout.
        unsafe { self.d().cmd_push_constants(self.cb, pipe.layout, vk::ShaderStageFlags::ALL, 0, &bytes) };
    }

    /// The words the translator asks the host for (`xl_shader::emit::shader`'s
    /// `USER_*` codes).
    fn host_word(&self, roots: &Roots, code: u32, slot: u32, dword: u32) -> u32 {
        use xl_shader::emit as k;
        match code {
            k::USER_VIEW_HEAP_START => self.heaps[0].as_ref().map_or(0, |h| h.start as u32),
            k::USER_SAMPLER_HEAP_START => self.heaps[1].as_ref().map_or(0, |h| h.start as u32),
            k::USER_MEMORY_BASE => self.heaps[0].as_ref().map_or(0, |h| h.memory_base),
            // A dispatch in threads says how many run along X; else all of
            // every group.
            k::USER_DISPATCH_THREADS_X => self.threads_x.unwrap_or(0),
            // Root views are device addresses of exactly the title's byte.
            k::USER_VIEW_BIAS => 0,
            c if c == k::USER_ROOT_ADDRESS || c == k::USER_ROOT_ADDRESS + 1 => {
                let a = roots.views.get(&slot).copied().unwrap_or(0);
                if c == k::USER_ROOT_ADDRESS { a as u32 } else { (a >> 32) as u32 }
            }
            c if c == k::USER_VIEW_ADDRESS || c == k::USER_VIEW_ADDRESS + 1 => {
                let table = roots.tables.get(&slot).copied().unwrap_or(0);
                // (`dword` counts dwords of the table: `32 * dword` named the
                // view eight times as far in, so a tracer walked whatever
                // buffer lay there, or address 0, and every ray missed.)
                // (`XEL_VK_STRUCTURE_FIX=0`: as before, for comparing.)
                static OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let a = if *OLD.get_or_init(|| std::env::var_os("XEL_VK_STRUCTURE_FIX").is_some_and(|v| v == "0")) {
                    crate::descriptor::view(table + 32 * u64::from(dword)).as_ref().and_then(heaps::buffer_view).map_or(0, |b| b.address)
                } else {
                    if table == 0 { None } else { crate::descriptor::view(heaps::table_view_handle(table, dword)) }
                        .as_ref()
                        .and_then(heaps::view_address)
                        .unwrap_or(0)
                };
                if c == k::USER_VIEW_ADDRESS { a as u32 } else { (a >> 32) as u32 }
            }
            // (named for the host's binding of a structure; never read)
            c if crate::rt::bind::is_user_code(c) => 0,
            _ => {
                super::once(&format!("host word {code:#x}"), format_args!("a shader asks for host word {code:#x} (slot {slot}, dword {dword}); given 0"));
                0
            }
        }
    }

    fn begin_rendering(&mut self) -> bool {
        if self.rendering {
            return true;
        }
        super::timing::counted("pass begun", 0);
        let gpu = self.gpu;
        let mut colors = Vec::new();
        let mut formats = Vec::new();
        let mut extent = vk::Extent2D { width: u32::MAX, height: u32::MAX };
        let (targets, depth) = self.targets.clone();
        for t in &targets {
            // A slot without a target, or whose image cannot be made, stays
            // in its place unused: the shader's later outputs go to their
            // own slots (they went one slot down each before).
            let Some((image, view, format, mip)) = t.as_ref().and_then(|t| target_view_mip(gpu, t)) else {
                if t.is_some() {
                    super::once("target without image", format_args!("vulkan: a color target has no image: its slot left unused"));
                }
                formats.push(vk::Format::UNDEFINED);
                colors.push(vk::RenderingAttachmentInfo::default().image_view(vk::ImageView::null()).image_layout(vk::ImageLayout::GENERAL));
                continue;
            };
            {
                use xl_vk::ash::vk::Handle;
                *PASSES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).entry(image.image.as_raw()).or_default() += 1;
            }
            // The view's mip: the area may not pass its edges.
            let e = mip_extent(&image, mip);
            extent.width = extent.width.min(e.width);
            extent.height = extent.height.min(e.height);
            formats.push(format);
            colors.push(
                vk::RenderingAttachmentInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE),
            );
        }
        let mut depth_info = None;
        let mut depth_format = vk::Format::UNDEFINED;
        if let Some(t) = depth {
            let Some((image, view, format, mip)) = target_view_mip(gpu, &t) else { return false };
            if let Some(twins) = image.made_twins() {
                let r = target_range(&image, &t);
                let part = (r.mip, r.first, r.count);
                // What shaders wrote to the twins, the pass's to start from.
                if image.twins_stored() {
                    super::profile::gap(gpu, self.cb, "+twins from, pass", || images::twin_copy(gpu, self.cb, &image, twins, false, Some(part)));
                }
                self.depth_twin = Some((image.clone(), part.0, part.1, part.2));
                self.depth_drawn = false;
            }
            let e = mip_extent(&image, mip);
            extent.width = extent.width.min(e.width);
            extent.height = extent.height.min(e.height);
            depth_format = format;
            depth_info = Some(
                vk::RenderingAttachmentInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE),
            );
        }
        if extent.width == u32::MAX {
            // No target at all: D3D12 rasterizes for the pixel shader's
            // unordered writes alone (the title bins its lights so: a
            // 54x30 grid of light lists the lit surfaces read). Vulkan
            // renders without attachments too, over an area its limits
            // allow (the viewport and scissor do the clipping).
            if !targets.iter().all(Option::is_none) || depth.is_some() {
                return false;
            }
            let limits = &gpu.properties.limits;
            extent = vk::Extent2D { width: limits.max_framebuffer_width, height: limits.max_framebuffer_height };
        }
        let stencil_info = depth_info.filter(|_| super::formats::has_stencil(depth_format));
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent })
            .layer_count(1)
            .color_attachments(&colors);
        if let Some(d) = depth_info.as_ref() {
            info = info.depth_attachment(d);
        }
        if let Some(s) = stencil_info.as_ref() {
            info = info.stencil_attachment(s);
        }
        // SAFETY: recording into our command buffer; views live for the run.
        unsafe { self.d().cmd_begin_rendering(self.cb, &info) };
        self.rendering = true;
        self.formats = super::pipes::Targets { colors: formats, depth: depth_format, rects: false, quad: false };
        true
    }

    /// A program of ours ran on the compute bind point.
    fn forget_compute(&mut self) {
        self.sent.sets[1] = None;
        self.sent.statics[1] = None;
        self.bound = None;
    }

    fn dynamic_state(&mut self) {
        let d = &self.gpu.device;
        let cb = self.cb;
        let mut viewports = self.viewports.clone();
        if viewports.is_empty() {
            viewports.push(vk::Viewport { x: 0.0, y: 0.0, width: 1.0, height: 1.0, min_depth: 0.0, max_depth: 1.0 });
        }
        // D3D's y points down: a negative height flips it.
        for v in &mut viewports {
            v.y += v.height;
            v.height = -v.height;
        }
        let mut scissors = self.scissors.clone();
        scissors.resize(viewports.len(), vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: 16384, height: 16384 } });
        scissors.truncate(viewports.len());
        let digest = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            for v in &viewports {
                [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits).hash(&mut h);
            }
            for s in &scissors {
                (s.offset.x, s.offset.y, s.extent.width, s.extent.height).hash(&mut h);
            }
            (self.topology, self.blend.map(f32::to_bits), self.stencil, self.stencil_value, self.bounds.0.to_bits(), self.bounds.1.to_bits()).hash(&mut h);
            h.finish()
        };
        if self.sent.dynamic == Some(digest) && !rebind_all() {
            return;
        }
        self.sent.dynamic = Some(digest);
        // SAFETY: recording into our command buffer.
        unsafe {
            d.cmd_set_viewport_with_count(cb, &viewports);
            d.cmd_set_scissor_with_count(cb, &scissors);
            d.cmd_set_primitive_topology(cb, topology(self.topology));
            d.cmd_set_blend_constants(cb, &self.blend);
            d.cmd_set_stencil_reference(cb, vk::StencilFaceFlags::FRONT_AND_BACK, self.stencil_value.unwrap_or(self.stencil));
            d.cmd_set_depth_bounds(cb, self.bounds.0, self.bounds.1.max(self.bounds.0));
        }
    }

    /// The bound title pipeline's Vulkan pipeline for compute or for the
    /// bound targets.
    fn pipe(&mut self, compute: bool) -> Option<Arc<Pipe>> {
        if self.pipeline == 0 {
            return None;
        }
        let targets = (!compute).then(|| super::pipes::Targets { rects: self.topology == 17, ..self.formats.clone() });
        // Left out until it is made (a wait for each new compute pipeline
        // held the frames for seconds, and the title's watchdog ended it);
        // `XEL_VK_PIPE_WAIT_MS` lets dispatches wait that long once.
        static WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let ms = *WAIT.get_or_init(|| std::env::var("XEL_VK_PIPE_WAIT_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
        // Work the title does once (its one-time passes), and all of its
        // work while it loads, waits until its pipeline is made, with the
        // title's watchdog fed (`pipeline::wait`, after LarpCity);
        // `XEL_VK_WAIT_PIPES=0` leaves it out as before.
        use crate::pipeline::{Wait, wait};
        let up = if compute { std::time::Duration::from_millis(ms) } else { std::time::Duration::ZERO };
        let mut wait = Wait::Up(up);
        let mode = wait::mode();
        if mode != wait::Mode::Off && !crate::pipeline::vk_pipe_made(self.pipeline as This, targets.as_ref()) {
            let once = crate::pipeline::is_once(self.pipeline as This);
            if wait::waits(mode, once, wait::loading()) {
                wait = Wait::Made;
            }
        }
        // The quad sample mask leaving pixels out: the pipeline's variant
        // that keeps the others (`super::quad`), made for this pipeline
        // the first time; until it is made, drawn whole (as before), or
        // left out when the mask keeps no pixel.
        if !compute
            && let Some(pixels) = super::quad::masked(self.quad)
            && super::quad::on()
        {
            let variant = targets.as_ref().map(|t| super::pipes::Targets { quad: true, ..t.clone() });
            let wait_variant = if matches!(wait, Wait::Made) && !crate::pipeline::vk_pipe_made(self.pipeline as This, variant.as_ref()) { Wait::Made } else { Wait::Up(std::time::Duration::ZERO) };
            if let Some(pipe) = crate::pipeline::vk_pipe(self.pipeline as This, variant.as_ref(), wait_variant) {
                super::quad::count(super::quad::VARIANT);
                self.quad_drawn = self.quad.unwrap_or(u64::MAX);
                return Some(pipe);
            }
            if pixels == 0 {
                super::quad::count(super::quad::LEFT_OUT);
                return None;
            }
            super::quad::count(super::quad::WHOLE);
        }
        let made = crate::pipeline::vk_pipe(self.pipeline as This, targets.as_ref(), wait);
        if made.is_none() {
            left_out(self.pipeline);
        }
        made
    }

    /// `XEL_VK_DESC_LOG=<frame>:<name prefix>`: the first slots of each
    /// root table (`XEL_VK_DESC_LOG_SLOTS`) of that pipeline's first dispatches from that
    /// frame (diagnostics): the title's view and our image of it.
    fn desc_log(&self, name: &str, compute: bool) {
        static WANT: std::sync::OnceLock<Option<(u64, String)>> = std::sync::OnceLock::new();
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let Some((frame, want)) = WANT.get_or_init(|| {
            let v = std::env::var("XEL_VK_DESC_LOG").ok()?;
            let (f, n) = v.split_once(':')?;
            Some((f.trim().parse().ok()?, n.trim().to_string()))
        }) else {
            return;
        };
        if crate::queue::frames_now() < *frame || !name.starts_with(want.as_str()) || N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 3 {
            return;
        }
        let roots = if compute { &self.compute } else { &self.graphics };
        // `XEL_VK_DESC_LOG_SLOTS=<n>`: slots of each table (40).
        let reach: u64 = std::env::var("XEL_VK_DESC_LOG_SLOTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(40);
        for (slot, table) in &roots.tables {
            for k in 0..reach {
                let at = table + 32 * k;
                let Some(view) = crate::descriptor::view(at) else {
                    tracing::warn!(name, slot, k, "vulkan: desc log: no view");
                    continue;
                };
                let image = match &view {
                    crate::descriptor::View::Shader(r, _) | crate::descriptor::View::Unordered(r, _, _) => super::images::of_resource(self.gpu, *r as This).map(|i| {
                        use xl_vk::ash::vk::Handle;
                        let at = crate::resource::texture_memory(*r as This).map(|(a, _)| a as u64).unwrap_or(0);
                        format!("{:?} {:?} mips {} layers {} image {:x} memory {at:#x}", i.format, i.extent, i.mips, i.layers, i.image.as_raw())
                    }),
                    _ => None,
                };
                tracing::warn!(name, slot, k, ?view, ?image, "vulkan: desc log");
            }
        }
    }

    /// The images a command writes, for the control file `list`.
    fn written(&self, compute: bool) -> String {
        use xl_vk::ash::vk::Handle;
        let say = |i: &Image| format!("{:x}:{}x{}:{:?}", i.image.as_raw() & 0xffff_ffff, i.extent.width, i.extent.height, i.format);
        let mut out = Vec::new();
        {
            let roots = if compute { &self.compute } else { &self.graphics };
            for (slot, table) in &roots.tables {
                for k in 0..256u64 {
                    match crate::descriptor::view(table + 32 * k) {
                        Some(crate::descriptor::View::Unordered(r, _, _)) => {
                            if let Some(i) = images::of_resource(self.gpu, r as This) {
                                out.push(format!("u{slot}.{k}={}", say(&i)));
                            }
                        }
                        Some(crate::descriptor::View::Placed(true, rd, d)) => {
                            let desc = crate::resource::ResourceDesc::from_words(&rd);
                            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
                            if desc.dimension() >= 2
                                && let Some(i) = images::of_placed(self.gpu, address, &desc)
                            {
                                out.push(format!("pu{slot}.{k}={}", say(&i)));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if !compute {
            for (n, t) in self.targets.0.iter().enumerate() {
                if let Some(t) = t
                    && let Some(i) = images::of_resource(self.gpu, t.resource)
                {
                    out.push(format!("o{n}={}", say(&i)));
                }
            }
            if let Some(t) = &self.targets.1
                && let Some(i) = images::of_resource(self.gpu, t.resource)
            {
                out.push(format!("d={}", say(&i)));
            }
        }
        out.join(" ")
    }

    /// `XEL_VK_WRITERS=<frame>:<W>x<H>:<FORMAT>`: in that frame, each draw
    /// or dispatch that writes an image of that size and format (a render
    /// target, or unordered access in a compute table's first 16 slots),
    /// in order, with the image (diagnostics).
    fn writers_log(&self, name: &str, compute: bool) {
        static WANT: std::sync::OnceLock<Option<(u64, (u32, u32), String)>> = std::sync::OnceLock::new();
        let Some((frame, extent, format)) = WANT.get_or_init(|| {
            let v = std::env::var("XEL_VK_WRITERS").ok()?;
            let mut it = v.split(':');
            let f = it.next()?.trim().parse().ok()?;
            let (w, h) = it.next()?.split_once('x')?;
            Some((f, (w.parse().ok()?, h.parse().ok()?), it.next()?.to_string()))
        }) else {
            return;
        };
        if crate::queue::frames_now() != *frame {
            return;
        }
        use xl_vk::ash::vk::Handle;
        let matches = |i: &Image| (i.extent.width, i.extent.height) == *extent && format!("{:?}", i.format) == *format;
        let mut hit = Vec::new();
        if compute {
            for (slot, table) in &self.compute.tables {
                for k in 0..16u64 {
                    if let Some(crate::descriptor::View::Unordered(r, _, _)) = crate::descriptor::view(table + 32 * k)
                        && let Some(i) = images::of_resource(self.gpu, r as This)
                        && matches(&i)
                    {
                        hit.push(format!("uav slot {slot} k {k} image {:x}", i.image.as_raw()));
                    }
                }
            }
        } else {
            for (n, t) in self.targets.0.iter().enumerate() {
                if let Some(t) = t
                    && let Some(i) = images::of_resource(self.gpu, t.resource)
                    && matches(&i)
                {
                    hit.push(format!("target {n} image {:x}", i.image.as_raw()));
                }
            }
        }
        if !hit.is_empty() {
            tracing::warn!(compute, "vulkan: writes the watched kind: {name}: {}", hit.join(", "));
        }
    }

    /// `XEL_VK_SNAP=<frame>:<pipeline name prefix>[,<prefix>...]`: in that
    /// frame, after each draw or dispatch of a named pipeline, every 2D image
    /// its tables (the first 32 slots) or its render targets show, saved full
    /// size as `s<frame>-<n>-<pipeline>-<image>-<W>x<H>-<format>.ppm` beside
    /// the shots, with the raw texels as `.bin` (diagnostics).
    /// `XEL_VK_SNAP_ROOT=<frame>:<name prefix>:<bytes>`: the title memory
    /// at each compute root view of matching dispatches, before and after.
    fn snap_roots(&mut self, name: &str, when: &str) {
        static WANT: std::sync::OnceLock<Option<(u64, String, usize)>> = std::sync::OnceLock::new();
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let Some((frame, prefix, bytes)) = WANT.get_or_init(|| {
            let v = std::env::var("XEL_VK_SNAP_ROOT").ok()?;
            let mut it = v.splitn(3, ':');
            Some((it.next()?.parse().ok()?, it.next()?.to_string(), it.next()?.parse().ok()?))
        }) else {
            return;
        };
        if crate::queue::frames_now() != *frame || !prefix.split(',').any(|p| name.starts_with(p)) {
            return;
        }
        self.flush("a root snap");
        let n = if when == "pre" { N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) } else { N.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(1) };
        let dir = std::env::var("XEL_VK_SHOT").unwrap_or_else(|_| ".".into());
        let Ok(f) = std::fs::File::open("/proc/self/mem") else { return };
        let mut views: Vec<(u32, u64)> = self.compute.views.iter().map(|(k, v)| (*k, *v)).collect();
        views.sort();
        for (slot, address) in views {
            let mut data = vec![0u8; *bytes];
            use std::os::unix::fs::FileExt;
            let read = f.read_at(&mut data, address).unwrap_or(0);
            let short = &name[..name.len().min(8)];
            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("r{frame}-{n:03}-{short}-{when}-root{slot}-{address:x}.bin")), &data[..read]);
        }
        let consts: Vec<String> = self.compute.constants.iter().map(|(k, v)| format!("{k}:{v:x?}")).collect();
        tracing::warn!(frame, n, when, shader = %name, groups = ?self.snap_groups, "vulkan: root snap: views {:x?} constants {}", self.compute.views, consts.join(" "));
    }

    fn snap(&mut self, name: &str, compute: bool) {
        // `XEL_VK_WATCH_MEM=<hex>:<frame>:<bytes>`: that memory checked after
        // every compute command of that frame, the commands changing it logged.
        static WMEM: std::sync::OnceLock<Option<(u64, u64, usize)>> = std::sync::OnceLock::new();
        static WLAST: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());
        if let Some((at, fr, len)) = *WMEM.get_or_init(|| {
            let v = std::env::var("XEL_VK_WATCH_MEM").ok()?;
            let mut it = v.split(':');
            Some((u64::from_str_radix(it.next()?.trim_start_matches("0x"), 16).ok()?, it.next()?.parse().ok()?, it.next()?.parse().ok()?))
        }) && compute && crate::queue::frames_now() == fr
        {
            self.flush("a watched command");
            if let Ok(f) = std::fs::File::open("/proc/self/mem")
                && let Some(now) = title_bytes(&f, at, len)
            {
                let mut last = WLAST.lock().unwrap_or_else(|e| e.into_inner());
                if *last != now {
                    let changed = if last.len() == now.len() { now.chunks(4).zip(last.chunks(4)).filter(|(a, b)| a != b).count() } else { usize::MAX };
                    let fl: Vec<f32> = now.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                    let floaty = fl.iter().filter(|x| x.is_finite() && x.abs() > 1e-4 && x.abs() < 1e6).count();
                    tracing::warn!(frame = fr, shader = %name, changed, floaty, "vulkan: watch mem");
                    *last = now;
                }
            }
        }
        // `XEL_VK_WATCH_AT=<hex>[:<from frame>]`: the header and root node of
        // the ray-tracing structure there, checked after every command from
        // that frame on (a flush each), logged where they change.
        static WATCH: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
        static LAST: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());
        if let Some((at, from)) = *WATCH.get_or_init(|| {
            let v = std::env::var("XEL_VK_WATCH_AT").ok()?;
            let (a, f) = v.split_once(':').unwrap_or((v.as_str(), "0"));
            Some((u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()?, f.parse().ok()?))
        }) && compute && crate::queue::frames_now() >= from
        {
            self.flush("a watched command");
            if let Ok(f) = std::fs::File::open("/proc/self/mem")
                && let Some(h) = title_bytes(&f, at, 64)
            {
                let root = u32::from_le_bytes(h[48..52].try_into().unwrap());
                let node = title_bytes(&f, at + 64 * u64::from(root >> 3), 64).unwrap_or_default();
                let now = [h.clone(), node.clone()].concat();
                let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
                if *last != now {
                    let w = |b: &[u8]| b.chunks(4).map(|c| format!("{:x}", u32::from_le_bytes(c.try_into().unwrap()))).collect::<Vec<_>>().join(" ");
                    tracing::warn!(frame = crate::queue::frames_now(), shader = %name, "vulkan: watch: header [{}] root node [{}]", w(&h), w(&node));
                    *last = now;
                }
            }
        }
        self.snap_images(name, compute);
    }

    /// Snapshots a command's images when `XEL_VK_SNAP` or the control file
    /// `snap` (`<prefix>,... [WxH]`) asks for this frame.
    fn snap_images(&mut self, name: &str, compute: bool) {
        static WANT: std::sync::OnceLock<Option<(u64, Vec<String>)>> = std::sync::OnceLock::new();
        static STEP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let fixed = WANT.get_or_init(|| {
            let v = std::env::var("XEL_VK_SNAP").ok()?;
            let (f, n) = v.split_once(':')?;
            Some((f.trim().parse().ok()?, n.split(',').map(|s| s.trim().to_string()).collect()))
        });
        let mut size = std::env::var("XEL_VK_SNAP_SIZE").ok().map(|v| v.trim().to_string());
        let mut slots: Option<u64> = None;
        // `fmt=<F>[,<F>...]`: only images of those formats (`R16G16B16A16_SFLOAT`)
        let mut formats: Vec<String> = Vec::new();
        let (frame, names) = match fixed {
            Some((f, n)) if crate::queue::frames_now() == *f => (*f, n.clone()),
            _ => {
                let Some((f, text)) = live_ask("snap") else { return };
                let mut words = text.split_whitespace();
                let names: Vec<String> = words.next().unwrap_or("").split(',').map(|s| s.trim().to_string()).collect();
                // Then `WxH` (only images of that size) and `slots=<n>`.
                for w in words {
                    if let Some(n) = w.strip_prefix("slots=") {
                        slots = n.parse().ok();
                    } else if let Some(f) = w.strip_prefix("fmt=") {
                        formats = f.split(',').map(|f| f.trim().to_string()).collect();
                    } else if w == "wait" {
                    } else {
                        size = Some(w.to_string());
                    }
                }
                (f, names)
            }
        };
        // `<prefix>@<k>`: only that prefix's k-th command (from 0) of the frame.
        static SEEN_N: Mutex<Option<(u64, HashMap<String, u64>)>> = Mutex::new(None);
        let hit = names.iter().any(|n| {
            let (p, k) = match n.split_once('@') {
                Some((p, k)) => (p, k.parse::<u64>().ok()),
                None => (n.as_str(), None),
            };
            if !(p == "*" || name.starts_with(p)) {
                return false;
            }
            let Some(k) = k else { return true };
            let mut g = SEEN_N.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let (f, seen) = g.get_or_insert_with(|| (frame, HashMap::new()));
            if *f != frame {
                *f = frame;
                seen.clear();
            }
            let c = seen.entry(n.clone()).or_insert(0);
            *c += 1;
            *c - 1 == k
        });
        if !hit {
            return;
        }
        SNAP_TOOK.store(true, std::sync::atomic::Ordering::Relaxed);
        use xl_vk::ash::vk::Handle;
        let mut seen = BTreeSet::new();
        let mut images = Vec::new();
        let roots = if compute { &self.compute } else { &self.graphics };
        let reach: u64 = slots.or_else(|| std::env::var("XEL_VK_SNAP_SLOTS").ok().and_then(|v| v.trim().parse().ok())).unwrap_or(32);
        // `XEL_VK_SNAP_BUF=<bytes>[,<bytes>...]`: buffer views of those sizes
        // too, their bytes as they stand after the command.
        let buf_sizes: Vec<u64> = std::env::var("XEL_VK_SNAP_BUF").unwrap_or_default().split(',').filter_map(|v| v.trim().parse().ok()).collect();
        let mut buffers: Vec<(u64, u64, u64, bool)> = Vec::new();
        let all_tables: Vec<(u32, u64)> = roots.tables.iter().map(|(s, t)| (*s, *t)).collect();
        for (slot, table) in &roots.tables {
            for k in 0..reach {
                if let Some(v) = crate::descriptor::view(table + 32 * k)
                    && let Some(b) = super::heaps::buffer_view(&v)
                    && (buf_sizes.contains(&b.bytes) || (std::env::var("XEL_VK_SNAP_BUF").is_ok_and(|v| v == "all") && b.bytes <= 64 << 20))
                    && !buffers.iter().any(|x| x.0 == b.address)
                {
                    buffers.push((b.address, b.bytes, u64::from(*slot) * 1000 + k, b.unordered));
                }
            }
        }
        for (slot, table) in &roots.tables {
            for k in 0..reach {
                let found = match crate::descriptor::view(table + 32 * k) {
                    Some(crate::descriptor::View::Unordered(r, _, _)) => images::of_resource(self.gpu, r as This).map(|i| ("u", i)),
                    Some(crate::descriptor::View::Shader(r, _)) => images::of_resource(self.gpu, r as This).map(|i| ("t", i)),
                    Some(crate::descriptor::View::Placed(u, rd, d)) => {
                        let desc = crate::resource::ResourceDesc::from_words(&rd);
                        let address = u64::from(d[10]) | u64::from(d[11]) << 32;
                        if desc.dimension() < 2 { None } else { images::of_placed(self.gpu, address, &desc).map(|i| (if u { "pu" } else { "pt" }, i)) }
                    }
                    _ => None,
                };
                if let Some((how, i)) = found
                    && (i.kind == vk::ImageType::TYPE_2D || i.kind == vk::ImageType::TYPE_3D && std::env::var("XEL_VK_SNAP_3D").is_ok_and(|v| v == "1"))
                    && seen.insert(i.image.as_raw())
                {
                    images.push((format!("{how}{slot}.{k}"), i));
                }
            }
        }
        if !compute {
            for t in self.targets.0.iter().flatten().chain(self.targets.1.iter()) {
                if let Some(i) = images::of_resource(self.gpu, t.resource)
                    && seen.insert(i.image.as_raw())
                {
                    images.push(("o".to_string(), i));
                }
            }
        }
        // `XEL_VK_SNAP_SIZE=<W>x<H>`: only images of that size.
        if let Some(v) = &size {
            images.retain(|(_, i)| format!("{}x{}", i.extent.width, i.extent.height) == *v);
        }
        if !formats.is_empty() {
            images.retain(|(_, i)| formats.iter().any(|f| format!("{:?}", i.format) == *f));
        }
        self.flush("a snapped command");
        let n = STEP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::var("XEL_VK_SHOT").unwrap_or_else(|_| ".".into());
        let short = &name[..name.len().min(8)];
        // A depth image's twins too (what shaders read and wrote).
        let mut images = images;
        let twins: Vec<(String, Arc<Image>)> = images
            .iter()
            .filter_map(|(how, i)| i.made_twins().map(|t| (how.clone(), t.clone())))
            .flat_map(|(how, t)| t.into_iter().flatten().map(move |t| (format!("{how}T"), t)))
            .collect();
        images.extend(twins);
        for (how, i) in images {
            let (w, h) = (i.extent.width, i.extent.height);
            let dd = if i.kind == vk::ImageType::TYPE_3D { format!("x{}", i.extent.depth) } else { String::new() };
            let path = std::path::Path::new(&dir).join(format!("s{frame}-{n:03}-{short}-{how}-{:x}-{w}x{h}{dd}-{:?}.ppm", i.image.as_raw(), i.format));
            let (va, written, fed) = i.where_from();
            tracing::warn!(frame, step = n, pipe = %short, how = %how, image = format_args!("{:x}", i.image.as_raw()), address = ?va.map(|a| format!("{a:#x}")), written, fed, "vulkan: snapped image");
            // `XEL_VK_SNAP_PPM=0`: the raw bytes only (a long trace stays under the title's watchdog)
            if !std::env::var("XEL_VK_SNAP_PPM").is_ok_and(|v| v == "0")
                && i.kind == vk::ImageType::TYPE_2D
                && let Ok(b) = super::present::shot_bytes(self.gpu, &i, w, h, 0, 0)
            {
                let _ = std::fs::write(&path, b);
            }
            if let Ok(raw) = super::present::raw_bytes(self.gpu, &i) {
                let _ = std::fs::write(path.with_extension("bin"), raw);
            }
        }
        // `XEL_VK_SNAP_CBV=1`: every constant buffer view's bytes too.
        if std::env::var("XEL_VK_SNAP_CBV").is_ok_and(|v| v == "1") {
            for &(slot, table) in &all_tables {
                for k in 0..reach {
                    let Some(crate::descriptor::View::Constant(address, size)) = crate::descriptor::view(table + 32 * k) else { continue };
                    let mut data = vec![0u8; size as usize];
                    let got = std::fs::File::open("/proc/self/mem").and_then(|f| {
                        use std::os::unix::fs::FileExt;
                        f.read_at(&mut data, address)
                    });
                    if let Ok(read) = got {
                        let path = std::path::Path::new(&dir).join(format!("s{frame}-{n:03}-{short}-cbv{}-{size}-{address:x}.bin", u64::from(slot) * 1000 + k));
                        let _ = std::fs::write(&path, &data[..read]);
                    }
                }
            }
        }
        // `XEL_VK_SNAP_WALK=1`: walks each ray-tracing structure view the way
        // the title's tracer does, and logs what it finds.
        if std::env::var("XEL_VK_SNAP_WALK").is_ok_and(|v| v == "1") {
            for &(slot, table) in &all_tables {
                for k in 0..reach {
                    let Some(crate::descriptor::View::Shader(_, Some(d))) = crate::descriptor::view(table + 32 * k) else { continue };
                    if d[1] == 11 {
                        let address = u64::from(d[4]) | u64::from(d[5]) << 32;
                        let w = walk_structure(address);
                        tracing::warn!(frame, slot, k, address = format_args!("{address:#x}"), "vulkan: structure walk: {w}");
                    }
                }
            }
        }
        // `XEL_VK_SNAP_WALK_AT=<hex address>`: that structure is walked at
        // every snapped command, to follow a build stage by stage.
        if let Some(at) = std::env::var("XEL_VK_SNAP_WALK_AT").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()) {
            let w = walk_structure(at);
            let w_short: String = w.chars().take(400).collect();
            tracing::warn!(frame, n, shader = %name, "vulkan: walk at: {w_short}");
        }
        // `XEL_VK_SNAP_BVH=<bytes>`: that much title memory from the address of
        // each ray-tracing structure view (dimension 11), read through
        // /proc/self/mem (an unmapped page fails the read, not the process).
        if let Some(len) = std::env::var("XEL_VK_SNAP_BVH").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
            for &(slot, table) in &all_tables {
                for k in 0..reach {
                    let Some(crate::descriptor::View::Shader(_, Some(d))) = crate::descriptor::view(table + 32 * k) else { continue };
                    if d[1] != 11 {
                        continue;
                    }
                    let address = u64::from(d[4]) | u64::from(d[5]) << 32;
                    let mut data = vec![0u8; len];
                    let got = std::fs::File::open("/proc/self/mem").and_then(|f| {
                        use std::os::unix::fs::FileExt;
                        f.read_at(&mut data, address)
                    });
                    let path = std::path::Path::new(&dir).join(format!("s{frame}-{n:03}-{short}-bvh{}-{address:x}.bin", u64::from(slot) * 1000 + k));
                    match got {
                        Ok(read) => {
                            let _ = std::fs::write(&path, &data[..read]);
                        }
                        Err(e) => tracing::warn!(address = format_args!("{address:#x}"), "vulkan: snap of a ray-tracing structure failed: {e}"),
                    }
                }
            }
        }
        for (address, bytes, at, u) in buffers {
            // SAFETY: a buffer view's range of mapped memory; the work has run.
            let data = unsafe { std::slice::from_raw_parts(address as *const u8, bytes as usize) };
            let path = std::path::Path::new(&dir).join(format!("s{frame}-{n:03}-{short}-{}buf{at}-{bytes}-{address:x}.bin", if u { "u" } else { "t" }));
            let _ = std::fs::write(&path, data);
        }
        tracing::warn!(frame, step = n, "vulkan: snapped after {name}");
    }

    /// A builder stage left out while the builder runs: it rests (its
    /// stages run all or none).
    fn builder_dropped(&self, why: &'static str) {
        if crate::pipeline::is_builder(self.pipeline as crate::object::This) {
            crate::pipeline::builder_rests(why);
        }
    }

    /// A dispatch counted in threads: the groups of the program's size that
    /// hold them, the program told how many threads along X run (it masks
    /// the rest of the last group where it asks, `USER_DISPATCH_THREADS_X`).
    /// Taken as groups, the builder ran up to its group size times its
    /// threads, and the extra ones stored past its structures.
    fn dispatch_threads(&mut self, x: u32, y: u32, z: u32) {
        let Some(size) = crate::pipeline::group_size(self.pipeline as crate::object::This) else {
            self.dropped += 1;
            self.builder_dropped("dispatch in threads: no group size");
            drop_why("dispatch in threads: no group size");
            return;
        };
        let groups = [x, y, z].iter().zip(size).map(|(&t, s)| t.div_ceil(s.max(1))).collect::<Vec<_>>();
        super::once(&format!("dispatch threads {size:?}"), format_args!("vulkan: a dispatch counted in threads: {x}x{y}x{z} threads in groups of {size:?}: {groups:?} groups, builder {}", crate::pipeline::is_builder(self.pipeline as crate::object::This)));
        self.threads_x = Some(x);
        self.dispatch(groups[0], groups[1], groups[2]);
        self.threads_x = None;
    }

    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.end_rendering();
        if crate::pipeline::is_builder(self.pipeline as crate::object::This) && !crate::pipeline::builder_runs() {
            self.dropped += 1;
            drop_why("dispatch: the ray-tracing structure builder, which is off");
            return;
        }
        let Some(pipe) = self.pipe(true) else {
            self.dropped += 1;
            self.builder_dropped("dispatch: pipeline not made");
            drop_why(if self.pipeline == 0 { "dispatch: no pipeline" } else { "dispatch: pipeline not made" });
            return;
        };
        if pipe.bind != vk::PipelineBindPoint::COMPUTE {
            self.dropped += 1;
            drop_why("dispatch: a graphics pipeline");
            return;
        }
        if skipped(self.pipeline) {
            return;
        }
        self.snap_groups = [x, y, z];
        live_list(|| format!("C {} {x}x{y}x{z} {}", pipe.name, self.written(true)));
        self.snap_roots(&pipe.name, "pre");
        self.sync_heaps();
        self.desc_log(&pipe.name, true);
        self.writers_log(&pipe.name, true);
        self.before(Work::Compute);
        // SAFETY: recording into our command buffer.
        unsafe { self.d().cmd_bind_pipeline(self.cb, pipe.bind, pipe.pipeline) };
        self.bind_heaps(pipe.bind, &pipe);
        self.push(&pipe, true, 0);
        // SAFETY: as above.
        unsafe { self.d().cmd_dispatch(self.cb, x, y, z) };
        self.work += 1;
        if each() {
            self.flush(&format!("dispatch {x}x{y}x{z} of {}", pipe.name));
        }
        let _ = self.watch(|| format!("dispatch {x}x{y}x{z} of {}", pipe.name));
        self.snap_roots(&pipe.name, "post");
        self.snap(&pipe.name, true);
    }

    /// `ExecuteIndirect`: the title's records bounded into the ring by our
    /// clamp program, then executed from there.
    fn indirect(&mut self, kind: u32, stride: u32, max: u32, args: u64, count: u64) {
        super::timing::counted("indirect of kind", kind);
        // Taken before anything returns: the run's records go in order.
        let pre = if kind != 2 { self.clamped.pop_front() } else { self.clamped_dispatches.pop_front() };
        let batched = pre.is_some();
        // The records of the draws merged into this one ([`super::merge`]),
        // taken with it whatever becomes of it.
        let merged = self.merge.take().filter(|_| kind != 2);
        if let Some((extra, _)) = merged {
            self.clamped.drain(..(extra as usize).min(self.clamped.len()));
            self.dropped += u64::from(extra);
            super::timing::counted("indirect draws merged", extra);
        }
        if crate::pipeline::is_builder(self.pipeline as crate::object::This) {
            super::once(&format!("builder indirect {kind}"), format_args!("vulkan: the structure builder runs an indirect command of kind {kind} (stride {stride}, max {max})"));
        }
        if crate::pipeline::is_builder(self.pipeline as crate::object::This) && !crate::pipeline::builder_runs() {
            self.dropped += 1;
            drop_why("indirect: the ray-tracing structure builder, which is off");
            return;
        }
        let words: u32 = match kind {
            0 => 4,
            1 => 5,
            _ => 3,
        };
        let (src, counted) = (super::address(args), super::address(count));
        if max == 0 || src == 0 || (count != 0 && counted == 0) || stride % 4 != 0 {
            self.dropped += 1;
            drop_why("indirect: arguments not in the space");
            return;
        }
        let max = max.min(1 << 16);
        let dst = match pre {
            // Clamped with the rest of its run, before rendering began.
            Some(Ok(dst)) => dst,
            Some(Err(why)) => {
                self.dropped += 1;
                drop_why(why);
                return;
            }
            None => {
                let Some(dst) = self.clamp_one(src, counted, max, stride, words, kind).ok() else {
                    self.dropped += 1;
                    drop_why("indirect: the ring is full or no clamp program");
                    return;
                };
                // The title's own pipeline, heaps and roots are bound again below.
                self.sent = Sent::default();
                dst
            }
        };
        let buffer = self.ring.buffer.buffer;
        let offset = dst - self.ring.address;
        let step = words * 4;
        // Drawn: the merged ones are not dropped after all.
        let (max, step) = match merged {
            Some((extra, stride)) => {
                self.dropped -= u64::from(extra);
                (1 + extra, stride)
            }
            None => (max, step),
        };
        match kind {
            2 => {
                let Some(pipe) = self.pipe(true) else {
                    self.dropped += 1;
                    self.builder_dropped("indirect dispatch: pipeline not made");
                    drop_why("indirect dispatch: pipeline not made");
                    return;
                };
                if pipe.bind != vk::PipelineBindPoint::COMPUTE {
                    self.dropped += 1;
                    drop_why("indirect dispatch: a graphics pipeline");
                    return;
                }
                if skipped(self.pipeline) {
                    return;
                }
                self.snap_groups = [u32::MAX; 3];
                live_list(|| format!("C {} indirect {}", pipe.name, self.written(true)));
                self.snap_roots(&pipe.name, "pre");
                self.sync_heaps();
                self.desc_log(&pipe.name, true);
                self.writers_log(&pipe.name, true);
                self.ran_as(Work::Compute);
                // SAFETY: recording; the records are in our ring.
                unsafe { self.d().cmd_bind_pipeline(self.cb, pipe.bind, pipe.pipeline) };
                self.bind_heaps(pipe.bind, &pipe);
                self.push(&pipe, true, 0);
                for i in 0..max {
                    // SAFETY: as above.
                    unsafe { self.d().cmd_dispatch_indirect(self.cb, buffer, offset + u64::from(i * step)) };
                }
                self.work += 1;
                self.snap_roots(&pipe.name, "post");
                if each() {
                    self.flush(&format!("indirect dispatch of {}", pipe.name));
                }
                if self.watch(|| format!("indirect dispatch of {}", pipe.name)) && std::env::var_os("XEL_VK_WRITER_LOG").is_some() || indirect_logged(&pipe.name) && {
                    self.flush("a logged indirect dispatch");
                    true
                } {
                    // SAFETY: the ring's mapping; the work that wrote the records has run.
                    let groups: Vec<[u32; 3]> = (0..max.min(8))
                        .map(|i| unsafe {
                            let p = (self.ring.buffer.ptr as *const u8).add((offset + u64::from(i * step)) as usize) as *const u32;
                            [p.read_volatile(), p.add(1).read_volatile(), p.add(2).read_volatile()]
                        })
                        .collect();
                    // The title's own first record now, after the work before it ran.
                    // SAFETY: title memory, mapped in this process at its own addresses.
                    let title = unsafe {
                        let p = args as *const u32;
                        [p.read_volatile(), p.add(1).read_volatile(), p.add(2).read_volatile()]
                    };
                    let counted_now = if count != 0 {
                        // SAFETY: as above.
                        Some(unsafe { (count as *const u32).read_volatile() })
                    } else {
                        None
                    };
                    // SAFETY: as above (the dwords around the record).
                    let around: Vec<u32> = (0..16u64).map(|k| unsafe { ((args - 32 + 4 * k) as *const u32).read_volatile() }).collect();
                    tracing::warn!(max, ?groups, ?title, ?around, ?counted_now, args = format_args!("{args:#x}"), stride, batched = batched, "vulkan: watched indirect dispatch groups of {}", pipe.name);
                }
                self.snap(&pipe.name, true);
            }
            0 => self.draw(move |d, cb| unsafe { d.cmd_draw_indirect(cb, buffer, offset, max, step) }, 0),
            1 => {
                let Some((address, size, format)) = self.index else {
                    self.dropped += 1;
                    drop_why("indirect draw: no index buffer");
                    return;
                };
                let space = crate::vk_memory::space().expect("space");
                let ty = if format == 57 { vk::IndexType::UINT16 } else { vk::IndexType::UINT32 };
                // What the records read is not known here: the whole view.
                let Some((index_buffer, at)) = self.bindable(super::address(address).wrapping_sub(space.address), u64::from(size), "an index buffer") else {
                    self.dropped += 1;
                    drop_why("indirect draw: the ring is full");
                    return;
                };
                // SAFETY: inside rendering with a pipeline bound.
                self.draw(
                    move |d, cb| unsafe {
                        d.cmd_bind_index_buffer(cb, index_buffer, at, ty);
                        d.cmd_draw_indexed_indirect(cb, buffer, offset, max, step);
                    },
                    0,
                );
            }
            _ => {
                let Some(mesh) = self.gpu.mesh.clone() else {
                    self.dropped += 1;
                    drop_why("mesh: no mesh shaders");
                    return;
                };
                // SAFETY: inside rendering with a mesh pipeline bound.
                self.draw(move |_, cb| unsafe { mesh.cmd_draw_mesh_tasks_indirect(cb, buffer, offset, max, step) }, 0);
            }
        }
    }

    /// `len` bytes at space offset `at`, bound whole (an index or vertex
    /// buffer): the piece holding them, or, over a piece's end, a copy of
    /// them in the ring (outside rendering: the draw begins it again after
    /// a barrier). `None`: the ring is full.
    fn bindable(&mut self, at: u64, len: u64, what: &'static str) -> Option<(vk::Buffer, u64)> {
        let space = crate::vk_memory::space()?;
        if space.in_one_piece(at, len) {
            return Some(space.at(at));
        }
        super::once(what, format_args!("{what} crosses the end of a 2 GiB piece of the space at {at:#x}+{len:#x}: copied first"));
        let off = self.ring.reserve(len)?;
        self.transfer();
        let ring = self.ring.buffer.buffer;
        for (piece, from, done, n) in space.parts(at, len) {
            // SAFETY: recording a copy from the space into our ring.
            unsafe { self.d().cmd_copy_buffer(self.cb, piece, ring, &[vk::BufferCopy { src_offset: from, dst_offset: off + done, size: n }]) };
        }
        Some((ring, off))
    }

    /// Copies the bound vertex views over a piece's end into the ring,
    /// once a submission each (before rendering begins).
    fn stage_vertices(&mut self) {
        let Some(space) = crate::vk_memory::space() else { return };
        for s in 0..self.vertex.len() {
            let (address, size, _) = self.vertex[s];
            let inside = address as usize >= xl_nt::um::SPACE.0 && (address as usize) < xl_nt::um::SPACE.1;
            if !inside || size == 0 {
                continue;
            }
            let at = address - xl_nt::um::SPACE.0 as u64;
            if space.in_one_piece(at, u64::from(size)) || self.staged[s].is_some_and(|(a, n, ..)| a == address && n == size) {
                continue;
            }
            self.staged[s] = self.bindable(at, u64::from(size), "a vertex buffer").map(|(b, o)| (address, size, b, o));
        }
    }

    fn draw(&mut self, f: impl FnOnce(&xl_vk::ash::Device, vk::CommandBuffer), base_vertex: u32) {
        self.stage_vertices();
        if !self.rendering {
            // A render pass after anything: Vulkan orders attachment
            // access across passes only through a barrier.
            if self.last != Work::None || full_barriers() {
                self.barrier();
            }
            self.sync_heaps();
            if !self.begin_rendering() {
                self.dropped += 1;
                drop_why("draw: a target has no image");
                return;
            }
        }
        let Some(pipe) = self.pipe(false) else {
            self.dropped += 1;
            drop_why(if self.pipeline == 0 { "draw: no pipeline" } else { "draw: pipeline not made" });
            return;
        };
        if pipe.bind != vk::PipelineBindPoint::GRAPHICS {
            self.dropped += 1;
            drop_why("draw: a compute pipeline");
            return;
        }
        if skipped(self.pipeline) {
            return;
        }
        self.writers_log(&pipe.name, false);
        live_list(|| {
            let f = &pipe.fixed;
            let (control, mask, back) = f.stencil_registers;
            let stencil = if f.stencil || self.targets.1.is_some() {
                format!(
                    " stencil={} ref={:#x} control={control:#x} refmask={mask:#x} back={back:#x} depth={}{} masks={:x}/{:x} front={:?}/{:?}/{:?}/{:?} back={:?}/{:?}/{:?}/{:?} cull={:?} {}",
                    u8::from(f.stencil),
                    self.stencil,
                    u8::from(f.depth_test),
                    u8::from(f.depth_write),
                    f.stencil_masks.0,
                    f.stencil_masks.1,
                    f.front_face.fail,
                    f.front_face.depth_fail,
                    f.front_face.pass,
                    f.front_face.compare,
                    f.back_face.fail,
                    f.back_face.depth_fail,
                    f.back_face.pass,
                    f.back_face.compare,
                    f.cull,
                    crate::pipeline::describe(self.pipeline as This)
                )
            } else {
                String::new()
            };
            format!("D {} {}{stencil}", pipe.name, self.written(false))
        });
        if draws_logged() {
            let big = self.targets.0.iter().flatten().filter_map(|t| images::of_resource(self.gpu, t.resource)).any(|i| i.extent.width >= 3840);
            if big {
                super::once(&format!("draw {} {:?}", pipe.name, self.viewports.first().map(|v| v.width as i32)), format_args!(
                    "draw into a 4K target: pipe {} viewports {:?} targets {} depth {} fixed {:?}",
                    pipe.name, self.viewports.first(), self.targets.0.len(), self.targets.1.is_some(), pipe.fixed));
            }
        }
        // SAFETY: recording into our command buffer.
        unsafe { self.d().cmd_bind_pipeline(self.cb, pipe.bind, pipe.pipeline) };
        self.bind_heaps(pipe.bind, &pipe);
        self.stencil_value = pipe.fixed.stencil_value;
        self.dynamic_state();
        self.vertex_buffers(&pipe);
        self.push(&pipe, false, base_vertex);
        f(self.d(), self.cb);
        self.depth_drawn |= super::depthtwin::writes_depth(&pipe.fixed);
        self.ran_as(Work::Graphics);
        self.work += 1;
        if each() {
            self.flush(&format!("draw of {}", pipe.name));
        }
        let _ = self.watch(|| format!("draw of {}", pipe.name));
        self.desc_log(&pipe.name, false);
        self.snap(&pipe.name, false);
    }

    /// The image, mip, layer and aspect of subresource `sub` of `resource`.
    fn subresource(&self, resource: usize, sub: u32) -> Option<(Arc<Image>, vk::ImageSubresourceLayers)> {
        let image = images::of_resource(self.gpu, resource as This)?;
        images::load(self.gpu, &image);
        let mip = sub % image.mips;
        let rest = sub / image.mips;
        let layer = rest % image.layers;
        let plane = rest / image.layers;
        let mut aspect = image.aspect();
        if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            aspect = if plane == 1 { vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH };
        }
        let layers = vk::ImageSubresourceLayers::default().aspect_mask(aspect).mip_level(mip).base_array_layer(layer).layer_count(1);
        Some((image, layers))
    }

    fn copy_texture(&mut self, dst: Location, src: Location, at: [u32; 3], source: Option<[u32; 6]>) {
        self.transfer();
        let d = self.d().clone();
        let space = crate::vk_memory::space().expect("space");
        let in_space = |a: u64| (a as usize >= xl_nt::um::SPACE.0 && (a as usize) < xl_nt::um::SPACE.1).then(|| a - xl_nt::um::SPACE.0 as u64);
        let extent_of = |image: &Image, l: &vk::ImageSubresourceLayers| {
            let m = l.mip_level;
            vk::Extent3D {
                width: (image.extent.width >> m).max(1),
                height: (image.extent.height >> m).max(1),
                depth: (image.extent.depth >> m).max(1),
            }
        };
        let boxed = |full: vk::Extent3D| match source {
            Some(b) => (
                vk::Offset3D { x: b[0] as i32, y: b[1] as i32, z: b[2] as i32 },
                vk::Extent3D { width: b[3].saturating_sub(b[0]), height: b[4].saturating_sub(b[1]), depth: b[5].saturating_sub(b[2]).max(1) },
            ),
            None => (vk::Offset3D::default(), full),
        };
        let to = vk::Offset3D { x: at[0] as i32, y: at[1] as i32, z: at[2] as i32 };
        // SAFETY: recording copies into our command buffer; images GENERAL,
        // buffer ranges inside the space buffer.
        unsafe {
            match (dst, src) {
                (Location::Texture { resource: dr, sub: ds }, Location::Texture { resource: sr, sub: ss }) => {
                    let (Some((di, dl)), Some((si, sl))) = (self.subresource(dr, ds), self.subresource(sr, ss)) else { return };
                    live_list(|| {
                        use xl_vk::ash::vk::Handle;
                        format!("X copy_texture d={:x}:{}x{}:{:?} sub {ds} aspect {:?} <- s={:x}:{}x{}:{:?} sub {ss} aspect {:?} at {at:?} box {source:?}", di.image.as_raw() & 0xffff_ffff, di.extent.width, di.extent.height, di.format, dl.aspect_mask, si.image.as_raw() & 0xffff_ffff, si.extent.width, si.extent.height, si.format, sl.aspect_mask)
                    });
                    self.from_twins(&si);
                    self.from_twins(&di);
                    let (from, mut extent) = boxed(extent_of(&si, &sl));
                    let room = extent_of(&di, &dl);
                    extent.width = extent.width.min(room.width.saturating_sub(at[0]));
                    extent.height = extent.height.min(room.height.saturating_sub(at[1]));
                    extent.depth = extent.depth.min(room.depth.saturating_sub(at[2])).max(1);
                    di.mark_written();
                    let region = vk::ImageCopy { src_subresource: sl, src_offset: from, dst_subresource: dl, dst_offset: to, extent };
                    d.cmd_copy_image(self.cb, si.image, vk::ImageLayout::GENERAL, di.image, vk::ImageLayout::GENERAL, &[region]);
                    self.to_twins(&di, None);
                }
                (Location::Texture { resource, sub }, Location::Footprint { address, shape }) => {
                    let Some((image, layers)) = self.subresource(resource, sub) else { return };
                    let Some(offset) = in_space(address) else { return };
                    let (format, w, h, depth, pitch) = shape;
                    let (row, block) = footprint_row(format, pitch);
                    let (from, extent) = boxed(vk::Extent3D { width: w, height: h, depth: depth.max(1) });
                    let element = super::formats::element_bytes(format).map_or(4, u64::from);
                    let start = offset + u64::from(from.z as u32) * u64::from(pitch) * u64::from(h.div_ceil(block)) + u64::from(from.y as u32 / block) * u64::from(pitch) + u64::from(from.x as u32 / block) * element.max(if block > 1 { 8 } else { 1 });
                    image.mark_written();
                    self.from_twins(&image);
                    for (b, region) in texture_regions(space, start, format, pitch, row, h, layers, to, extent) {
                        d.cmd_copy_buffer_to_image(self.cb, b, image.image, vk::ImageLayout::GENERAL, &[region]);
                    }
                    self.to_twins(&image, None);
                }
                (Location::Footprint { address, shape }, Location::Texture { resource, sub }) => {
                    // The GPU writes title memory: no card copy of it (one
                    // there is written back after this submission).
                    super::cache::unordered_seen(address, u64::from(shape.4) * u64::from(shape.2.max(1)) * u64::from(shape.3.max(1)));
                    let Some((image, layers)) = self.subresource(resource, sub) else { return };
                    let Some(offset) = in_space(address) else { return };
                    let (format, _, h, _, pitch) = shape;
                    let (row, _) = footprint_row(format, pitch);
                    let (from, extent) = boxed(extent_of(&image, &layers));
                    // Into the footprint at `at`, no further than its end: the
                    // memory after it is the title's own.
                    let Some((start, extent)) = readback_place(offset, shape, at, extent) else { return };
                    // Title memory the GPU writes: a texture over it is
                    // loaded again once this has run, as after a copy.
                    // (`XEL_VK_READBACK_WRITES=0`: not told, as before.)
                    if !std::env::var("XEL_VK_READBACK_WRITES").is_ok_and(|v| v == "0") {
                        self.title_writes.push(readback_range(address, shape));
                    }
                    self.from_twins(&image);
                    for (b, region) in texture_regions(space, start, format, pitch, row, h, layers, from, extent) {
                        d.cmd_copy_image_to_buffer(self.cb, image.image, vk::ImageLayout::GENERAL, b, &[region]);
                    }
                }
                _ => {}
            }
        }
    }

    fn copy_image(&mut self, dst: usize, src: usize) {
        self.transfer();
        let (Some(di), Some(si)) = (images::of_resource(self.gpu, dst as This), images::of_resource(self.gpu, src as This)) else { return };
        live_list(|| {
            use xl_vk::ash::vk::Handle;
            format!("X copy_image d={:x}:{}x{}:{:?} <- s={:x}:{}x{}:{:?}", di.image.as_raw() & 0xffff_ffff, di.extent.width, di.extent.height, di.format, si.image.as_raw() & 0xffff_ffff, si.extent.width, si.extent.height, si.format)
        });
        images::load(self.gpu, &si);
        di.mark_written();
        let mips = di.mips.min(si.mips);
        let regions: Vec<_> = (0..mips)
            .map(|m| {
                let l = vk::ImageSubresourceLayers::default().aspect_mask(di.aspect()).mip_level(m).layer_count(di.layers.min(si.layers));
                vk::ImageCopy {
                    src_subresource: l,
                    src_offset: vk::Offset3D::default(),
                    dst_subresource: l,
                    dst_offset: vk::Offset3D::default(),
                    extent: vk::Extent3D {
                        width: (di.extent.width.min(si.extent.width) >> m).max(1),
                        height: (di.extent.height.min(si.extent.height) >> m).max(1),
                        depth: (di.extent.depth.min(si.extent.depth) >> m).max(1),
                    },
                }
            })
            .collect();
        self.from_twins(&si);
        // SAFETY: recording a copy between two GENERAL images of ours.
        unsafe { self.d().cmd_copy_image(self.cb, si.image, vk::ImageLayout::GENERAL, di.image, vk::ImageLayout::GENERAL, &regions) };
        self.to_twins(&di, None);
    }

    /// Binds the vertex buffers a PC pipeline's input layout reads: title
    /// memory, through the space buffer.
    fn vertex_buffers(&mut self, pipe: &Pipe) {
        if pipe.slots == 0 {
            return;
        }
        let Some(space) = crate::vk_memory::space() else { return };
        let (mut buffers, mut offsets, mut sizes, mut strides) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let last = 32 - pipe.slots.leading_zeros();
        for s in 0..last {
            let (address, size, stride) = self.vertex[s as usize];
            let inside = address as usize >= xl_nt::um::SPACE.0 && (address as usize) < xl_nt::um::SPACE.1;
            if inside && size > 0 {
                let (b, at) = match self.staged[s as usize] {
                    Some((a, n, b, o)) if a == address && n == size => (b, o),
                    _ => piece(space, address - xl_nt::um::SPACE.0 as u64, u64::from(size), "a vertex buffer"),
                };
                buffers.push(b);
                offsets.push(at);
                sizes.push(u64::from(size));
            } else {
                // Nothing bound: a null buffer reads zeros (nullDescriptor).
                buffers.push(vk::Buffer::null());
                offsets.push(0);
                sizes.push(vk::WHOLE_SIZE);
            }
            strides.push(u64::from(stride));
        }
        // SAFETY: recording into our command buffer; ranges inside the space buffer.
        unsafe { self.d().cmd_bind_vertex_buffers2(self.cb, 0, &buffers, &offsets, Some(&sizes), Some(&strides)) };
    }

    /// D3D12's clear of a render target or depth view: of `rects` of
    /// it, or the whole view; every slice of it, at its one mip.
    fn clear(&mut self, target: &Target, color: Option<[f32; 4]>, depth: Option<(u32, f32, u8)>, rects: &[[i32; 4]]) {
        let Some(image) = images::of_resource(self.gpu, target.resource) else { return };
        let r = target_range(&image, target);
        live_list(|| {
            use xl_vk::ash::vk::Handle;
            format!("X clear {:x}:{}x{}:{:?} color={color:?} depth={depth:?} rects={}", image.image.as_raw() & 0xffff_ffff, image.extent.width, image.extent.height, image.format, rects.len())
        });
        // A clear of one plane, or of rects, keeps the rest: what shaders
        // stored through the twins goes into the image first, or the copy
        // back after the clear puts the image's stale planes over it.
        if depth.is_some() {
            self.end_rendering();
            self.from_twins(&image);
        }
        // Through the image (no render pass) when that is exactly the view:
        // a clear color is read in the image's format, and a 3D image's
        // depth slices are not layers to it.
        if rects.is_empty() && r.format == image.format && image.kind != vk::ImageType::TYPE_3D {
            self.clear_image(&image, &r, color, depth);
        } else {
            let all = [[0, 0, i32::MAX, i32::MAX]];
            self.clear_view(&image, &r, color, depth, if rects.is_empty() { &all } else { rects });
        }
        if depth.is_some() {
            self.to_twins(&image, Some((r.mip, r.first, r.count)));
        }
    }

    fn clear_image(&mut self, image: &Image, r: &TargetRange, color: Option<[f32; 4]>, depth: Option<(u32, f32, u8)>) {
        self.transfer();
        image.mark_written();
        let mut range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: r.mip, level_count: 1, base_array_layer: r.first, layer_count: r.count };
        let d = self.d();
        // SAFETY: recording into our command buffer; the image is GENERAL.
        unsafe {
            if let Some(c) = color {
                d.cmd_clear_color_image(self.cb, image.image, vk::ImageLayout::GENERAL, &super::formats::clear_color(image.format, c), &[range]);
            } else if let Some((flags, depth, stencil)) = depth {
                let aspect = depth_aspect(flags, image.format);
                if aspect.is_empty() {
                    return;
                }
                range.aspect_mask = aspect;
                d.cmd_clear_depth_stencil_image(self.cb, image.image, vk::ImageLayout::GENERAL, &vk::ClearDepthStencilValue { depth, stencil: u32::from(stencil) }, &[range]);
            }
        }
    }

    /// A clear through the view, inside rendering to it alone: of `rects`
    /// (clipped to the mip) on each of its slices, the clear color read in
    /// the view's format.
    fn clear_view(&mut self, image: &Arc<Image>, r: &TargetRange, color: Option<[f32; 4]>, depth: Option<(u32, f32, u8)>, rects: &[[i32; 4]]) {
        self.end_rendering();
        // As before a draw's render pass: ordered after what came before.
        if self.last != Work::None || full_barriers() {
            self.barrier();
        }
        self.ran_as(Work::Graphics);
        image.mark_written();
        let ty = if r.count > 1 { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D };
        let Some(view) = image.view(self.gpu, r.format, Some(ty), r.mip, 1, r.first, r.count, false) else { return };
        let e = mip_extent(image, r.mip);
        let (w, h) = (e.width as i32, e.height as i32);
        let clear_rects: Vec<vk::ClearRect> = rects
            .iter()
            .filter_map(|&[l, t, rr, b]| {
                let (l, t, rr, b) = (l.clamp(0, w), t.clamp(0, h), rr.clamp(0, w), b.clamp(0, h));
                (rr > l && b > t).then(|| vk::ClearRect {
                    rect: vk::Rect2D { offset: vk::Offset2D { x: l, y: t }, extent: vk::Extent2D { width: (rr - l) as u32, height: (b - t) as u32 } },
                    base_array_layer: 0,
                    layer_count: r.count,
                })
            })
            .collect();
        if clear_rects.is_empty() {
            return;
        }
        let attachment = vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: e };
        let colors = [attachment];
        let mut info = vk::RenderingInfo::default().render_area(area).layer_count(r.count);
        let clear = if let Some(c) = color {
            info = info.color_attachments(&colors);
            vk::ClearAttachment { aspect_mask: vk::ImageAspectFlags::COLOR, color_attachment: 0, clear_value: vk::ClearValue { color: super::formats::clear_color(r.format, c) } }
        } else if let Some((flags, d, s)) = depth {
            let aspect = depth_aspect(flags, r.format);
            if aspect.is_empty() {
                return;
            }
            info = info.depth_attachment(&colors[0]);
            if super::formats::has_stencil(r.format) {
                info = info.stencil_attachment(&colors[0]);
            }
            vk::ClearAttachment { aspect_mask: aspect, color_attachment: 0, clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: d, stencil: u32::from(s) } } }
        } else {
            return;
        };
        let d = self.d();
        // SAFETY: recording into our command buffer, outside rendering; the
        // view lives with its image.
        unsafe {
            d.cmd_begin_rendering(self.cb, &info);
            d.cmd_clear_attachments(self.cb, &[clear], &clear_rects);
            d.cmd_end_rendering(self.cb);
        }
    }

    fn run(&mut self, cmd: &Cmd) {
        self.run_cmd(cmd);
        // What the command may have recorded since the last barrier is in the next one's
        // first scope, whatever kinds its own code noted ([`Ran::of`]).
        // (Nothing when it ended with a barrier of its own, as clamps and host ray-tracing
        // structures do.)
        if self.last != Work::None {
            self.ran = self.ran.with(Ran::of(cmd));
        }
    }

    fn run_cmd(&mut self, cmd: &Cmd) {
        match cmd {
            Cmd::Pipeline(p) => {
                self.pipeline = *p;
                // A pipeline set puts its own sample mask back.
                self.quad = None;
            }
            Cmd::QuadMask(m) => self.quad = Some(*m),
            Cmd::Heaps(hs) => {
                self.heaps = [None, None];
                for &h in hs {
                    if let Some(m) = heaps::mirror(self.gpu, h as This) {
                        let i = usize::from(m.samplers);
                        self.heaps[i] = Some(m);
                    }
                }
                self.sent = Sent::default();
            }
            Cmd::Table { compute, slot, handle } => {
                (if *compute { &mut self.compute } else { &mut self.graphics }).tables.insert(*slot, *handle);
            }
            Cmd::Constants { compute, slot, offset, values } => {
                let r = if *compute { &mut self.compute } else { &mut self.graphics };
                let c = r.constants.entry(*slot).or_default();
                let end = *offset as usize + values.len();
                if c.len() < end {
                    c.resize(end, 0);
                }
                c[*offset as usize..end].copy_from_slice(values);
            }
            Cmd::RootView { compute, slot, address } => {
                (if *compute { &mut self.compute } else { &mut self.graphics }).views.insert(*slot, *address);
            }
            Cmd::Topology(t) => self.topology = *t,
            Cmd::Viewports(v) => {
                self.viewports = v.iter().map(|v| vk::Viewport { x: v[0], y: v[1], width: v[2], height: v[3], min_depth: v[4], max_depth: v[5] }).collect();
            }
            Cmd::Scissors(r) => {
                self.scissors = r
                    .iter()
                    .map(|r| vk::Rect2D {
                        offset: vk::Offset2D { x: r[0].max(0), y: r[1].max(0) },
                        extent: vk::Extent2D { width: (r[2] - r[0].max(0)).max(0) as u32, height: (r[3] - r[1].max(0)).max(0) as u32 },
                    })
                    .collect();
            }
            Cmd::BlendFactor(b) => self.blend = *b,
            Cmd::StencilRef(s) => self.stencil = *s,
            Cmd::DepthBounds(a, b) => self.bounds = (*a, *b),
            Cmd::Index { address, size, format } => self.index = Some((*address, *size, *format)),
            Cmd::Vertex { start, views } => {
                for (i, v) in views.iter().enumerate() {
                    if let Some(slot) = self.vertex.get_mut(*start as usize + i) {
                        *slot = *v;
                    }
                }
            }
            Cmd::Targets { colors, depth } => {
                self.end_rendering();
                self.targets = (colors.clone(), *depth);
            }
            Cmd::Draw { vertices, instances, first, first_instance } => {
                let (v, i, f, fi) = (*vertices, *instances, *first, *first_instance);
                // SAFETY: inside rendering with a pipeline bound.
                self.draw(|d, cb| unsafe { d.cmd_draw(cb, v, i, f, fi) }, f);
            }
            Cmd::DrawIndexed { indices, instances, first, base, first_instance } => {
                let Some((address, size, format)) = self.index else {
                    self.dropped += 1;
                    drop_why("draw: no index buffer");
                    return;
                };
                let space = crate::vk_memory::space().expect("space");
                let ty = if format == 57 { vk::IndexType::UINT16 } else { vk::IndexType::UINT32 };
                let (n, i, f, b, fi) = (*indices, *instances, *first, *base, *first_instance);
                // Bound at the first index read: only what the draw reads
                // must lie in one piece.
                let width = if format == 57 { 2 } else { 4 };
                let at = super::address(address).wrapping_sub(space.address) + u64::from(f) * width;
                let _ = size;
                let Some((buffer, offset)) = self.bindable(at, u64::from(n) * width, "an index range") else {
                    self.dropped += 1;
                    drop_why("draw: the ring is full");
                    return;
                };
                self.draw(
                    // SAFETY: inside rendering with a pipeline bound; the index
                    // buffer is the title's memory in the space.
                    |d, cb| unsafe {
                        d.cmd_bind_index_buffer(cb, buffer, offset, ty);
                        d.cmd_draw_indexed(cb, n, i, 0, 0, fi);
                    },
                    b as u32,
                );
            }
            Cmd::Dispatch(x, y, z) => self.dispatch(*x, *y, *z),
            Cmd::DispatchThreads(x, y, z) => self.dispatch_threads(*x, *y, *z),
            Cmd::Indirect { kind, stride, max, args, count } => self.indirect(*kind, *stride, *max, *args, *count),
            // Cut there by `run_part` when not met yet.
            Cmd::WaitValue { .. } => {}
            Cmd::Mesh(x, y, z) => {
                let (x, y, z) = (*x, *y, *z);
                let Some(mesh) = self.gpu.mesh.clone() else {
                    self.dropped += 1;
                    drop_why("mesh: no mesh shaders");
                    return;
                };
                // SAFETY: inside rendering with a mesh pipeline bound.
                self.draw(move |_, cb| unsafe { mesh.cmd_draw_mesh_tasks(cb, x, y, z) }, 0);
            }
            Cmd::ClearColor { target, color, rects } => self.clear(target, Some(*color), None, rects),
            Cmd::ClearDepth { target, flags, depth, stencil, rects } => self.clear(target, None, Some((*flags, *depth, *stencil)), rects),
            Cmd::CopyTexture { dst, src, at, source } => self.copy_texture(*dst, *src, *at, *source),
            Cmd::CopyImage { dst, src } => self.copy_image(*dst, *src),
            Cmd::CopyMemory { dst, src, len } => {
                self.transfer();
                let space = crate::vk_memory::space().expect("space");
                let (to, from) = (super::address(*dst), super::address(*src));
                if to != 0 && from != 0 && *len != 0 {
                    // Cut where the space's pieces end.
                    for (sb, db, region) in space.copies(from - space.address, to - space.address, *len) {
                        // SAFETY: recording a copy within the space.
                        unsafe { self.d().cmd_copy_buffer(self.cb, sb, db, &[region]) };
                    }
                    // Onto the PC's pages too where the card has copies.
                    for (pc, at, part, n) in super::cache::gpu_writes(*dst, *len) {
                        let (sb, so) = space.at(from - space.address + part);
                        // SAFETY: as above; `pc` covers the page's chunk.
                        unsafe { self.d().cmd_copy_buffer(self.cb, sb, pc, &[vk::BufferCopy { src_offset: so, dst_offset: at, size: n }]) };
                    }
                }
            }
            Cmd::Write { address, value, bytes } => {
                self.transfer();
                let space = crate::vk_memory::space().expect("space");
                let at = super::address(*address);
                if at != 0 {
                    let off = at - space.address;
                    // SAFETY: recording a write within the space.
                    unsafe {
                        // Words never cross a piece's end (pieces are 2 GiB).
                        let (b, o) = space.at(off);
                        self.value_writes.push((*address, *value, *bytes));
                        self.d().cmd_fill_buffer(self.cb, b, o, 4, *value as u32);
                        if *bytes == 8 {
                            let (b, o) = space.at(off + 4);
                            self.d().cmd_fill_buffer(self.cb, b, o, 4, (*value >> 32) as u32);
                        }
                        // Onto the PC's page too where the card has a copy.
                        for (pc, at, part, n) in super::cache::gpu_writes(*address, u64::from(*bytes)) {
                            for k in (0..n).step_by(4) {
                                let w = if part + k == 0 { *value as u32 } else { (*value >> 32) as u32 };
                                self.d().cmd_fill_buffer(self.cb, pc, at + k, 4, w);
                            }
                        }
                    }
                }
            }
            Cmd::Barrier => self.between(),
            Cmd::Rt(op) => {
                self.end_rendering();
                self.barrier();
                crate::rt::host::run(self.gpu, self.cb, op, &crate::rt::Space);
                self.ran = self.ran.with(Ran::RT);
                self.barrier();
                self.forget_compute();
            }
        }
    }
}

/// Lists run so far, and pieces of work run and dropped.
pub(crate) static RUN: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Runs the recordings of a submission, in order, and waits for them.
/// Runs `lists` in order on the GPU, without waiting for them. A list's
/// wait for a memory value not there yet cuts the submission: what came
/// before goes to the GPU, the wait is done with nothing held (so other
/// threads submit, and the CPU or another queue's work writes the value),
/// and the rest follows in a submission of its own.
pub(crate) fn run(gpu: &Gpu, lists: &[&Recording]) -> Result<()> {
    let mut from = (0, 0);
    while let Some((list, cmd, wait)) = run_part(gpu, lists, from)? {
        let start = std::time::Instant::now();
        super::timing::time(super::timing::Phase::Wait, || {
            while !wait.met() && !met_by_order(gpu, &wait, &[]) && start.elapsed() < VALUE_WAIT_LIMIT {
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
        });
        super::timing::value_wait(start.elapsed());
        static WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if !wait.met() && !met_by_order(gpu, &wait, &[]) {
            super::once("value-wait", format_args!("a list's wait for a memory value was not met in {VALUE_WAIT_LIMIT:?}; went on"));
        } else if n < 8 || n.is_power_of_two() {
            tracing::info!(waits = n + 1, waited_ms = start.elapsed().as_secs_f64() * 1e3, "vulkan: a list waited for a memory value, with nothing held");
        }
        from = (list, cmd + 1);
    }
    Ok(())
}

/// A value a submission not yet run writes into title memory on the GPU
/// (`Cmd::Write`), and that submission's timeline value.
struct PendingWrite {
    address: u64,
    value: u64,
    bytes: u32,
    submission: u64,
}

/// The value writes of submissions the GPU has not run yet, in submission
/// order.
static PENDING_WRITES: Mutex<Vec<PendingWrite>> = Mutex::new(Vec::new());

/// The title's pages at `ranges` (`(va, bytes)`) are moving with value
/// writes of submissions not yet run pending there: those land in the pages
/// that were there, so they no longer tell what the memory will hold
/// ([`met_by_order`]); a wait there is met only by what is in the memory.
pub(crate) fn forget_writes_in(ranges: &[(u64, u64)]) {
    PENDING_WRITES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|w| !ranges.iter().any(|&(at, n)| w.address < at + n && at < w.address + u64::from(w.bytes)));
}

/// `XEL_VK_WAIT_ORDER=0`: a list's wait for a memory value is waited for
/// until the memory holds it, as before.
fn wait_order() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_WAIT_ORDER").map_or(true, |v| v.trim() != "0"))
}

/// Whether `wait`, not met in memory yet, is met by the order of
/// submission alone: a value write already given to the GPU (or `ahead`,
/// those of the submission being recorded: address, value, bytes) makes
/// the memory hold what is waited for once it has run, and whatever is
/// submitted from now on runs after it, every submission going to the one
/// host queue in order. On the console the waiting queue goes on when
/// the other queue's list has written the value; here its work is then
/// recorded and submitted at once instead of after the GPU has caught up
/// (the title's five queues wait for each other's values some ten times a
/// frame: the thread recording them stood idle 15 of a frame's 29 ms,
/// run fps-tl). Values only the title's CPU writes are waited for as
/// before.
pub(crate) fn met_by_order(gpu: &Gpu, wait: &crate::list::ValueWait, ahead: &[(u64, u64, u32)]) -> bool {
    if !wait_order() {
        return false;
    }
    let mut pending = PENDING_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    if pending.is_empty() && ahead.is_empty() {
        return false;
    }
    // Those the GPU has run are in memory (and were looked at there).
    let done = completed(gpu);
    pending.retain(|w| w.submission > done);
    let (at, len) = wait.at();
    // The memory as it is, then as each write in order leaves it.
    let mut raw = [0u8; 8];
    if !crate::host::read_into(at as *const u8, &mut raw[..len as usize]) {
        return false;
    }
    let writes = pending.iter().map(|w| (w.address, w.value, w.bytes)).chain(ahead.iter().copied());
    writes_meet(wait, raw, writes)
}

/// Whether `wait` holds after one of `writes` (address, value, bytes; in
/// order) over memory that holds `raw` at the wait's address now.
fn writes_meet(wait: &crate::list::ValueWait, mut raw: [u8; 8], writes: impl Iterator<Item = (u64, u64, u32)>) -> bool {
    let (at, len) = wait.at();
    for (address, value, bytes) in writes {
        let bytes = u64::from(bytes.min(8));
        if address >= at + len || address + bytes <= at {
            continue;
        }
        let v = value.to_le_bytes();
        for k in 0..bytes {
            let a = address + k;
            if a >= at && a < at + len {
                raw[(a - at) as usize] = v[k as usize];
            }
        }
        if wait.holds_for(u64::from_le_bytes(raw)) {
            return true;
        }
    }
    false
}

/// How long a list's wait for a memory value is waited for before going
/// on (the console waits for ever; a title that never writes it would
/// hang).
const VALUE_WAIT_LIMIT: std::time::Duration = std::time::Duration::from_secs(10);

/// `XEL_VK_CLAMP_RUNS=0`: each indirect command clamped on its own.
fn clamp_runs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_CLAMP_RUNS").map_or(true, |v| v != "0"))
}

/// `XEL_VK_CLAMP_DISPATCH_RUNS=0`: each indirect dispatch clamped on its own.
fn clamp_dispatch_runs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_CLAMP_DISPATCH_RUNS").map_or(true, |v| v != "0"))
}

/// Where the run of dispatches starting at `from` ends: at the title's
/// next barrier, or at other work (a draw, a copy, a write, a clear, a
/// wait). A dispatch's writes reach a later `ExecuteIndirect`'s arguments
/// only through a barrier (D3D12's INDIRECT_ARGUMENT state), so the
/// records of a run are all written before it starts.
fn dispatch_run_end(cmds: &[Cmd], from: usize) -> usize {
    cmds.iter()
        .enumerate()
        .skip(from)
        .find(|(_, c)| match c {
            Cmd::Dispatch(..) | Cmd::DispatchThreads(..) => false,
            Cmd::Indirect { kind, .. } => *kind != 2,
            Cmd::Barrier => true,
            c => is_work(c),
        })
        .map_or(cmds.len(), |(i, _)| i)
}

/// Where the run of draws starting at `from` ends: at the first command
/// that may write memory an indirect draw reads (a dispatch, a copy, a
/// write, a clear, a wait for a value the CPU writes).
fn draw_run_end(cmds: &[Cmd], from: usize) -> usize {
    cmds.iter()
        .enumerate()
        .skip(from)
        .find(|(_, c)| match c {
            Cmd::Draw { .. } | Cmd::DrawIndexed { .. } | Cmd::Mesh(..) | Cmd::Barrier => false,
            Cmd::Indirect { kind, .. } => *kind == 2,
            c => is_work(c),
        })
        .map_or(cmds.len(), |(i, _)| i)
}

/// Whether a command records work (or a wait), not state: the commands
/// before where a part starts are replayed for their state alone.
fn is_work(c: &Cmd) -> bool {
    !matches!(
        c,
        Cmd::Pipeline(_)
            | Cmd::Heaps(_)
            | Cmd::Table { .. }
            | Cmd::Constants { .. }
            | Cmd::RootView { .. }
            | Cmd::Topology(_)
            | Cmd::Viewports(_)
            | Cmd::Scissors(_)
            | Cmd::BlendFactor(_)
            | Cmd::StencilRef(_)
            | Cmd::DepthBounds(..)
            | Cmd::QuadMask(_)
            | Cmd::Index { .. }
            | Cmd::Vertex { .. }
            | Cmd::Targets { .. }
    )
}

/// Records and submits `lists` from `from` (list, command) on, up to a
/// wait for a memory value not met: then what came before is submitted,
/// and where the wait is (list, command) and the wait are returned.
///
/// The lists of one `ExecuteCommandLists` go in one submission, a full
/// barrier between each two (as when each was a submission of its own,
/// behind full barriers): the scan of the title's descriptor writes, the
/// texture checks and the queue call are made once a call, not once a
/// list (212 submissions a frame in the world scene, for ~20 calls).
/// When the per-draw ring is half used the submission is cut between
/// lists and the rest goes in the next.
pub(super) fn run_part(gpu: &Gpu, lists: &[&Recording], mut from: (usize, usize)) -> Result<Option<(usize, usize, crate::list::ValueWait)>> {
    loop {
        match run_some(gpu, lists, from, false)? {
            Part::Done => return Ok(None),
            Part::Wait(list, cmd, wait) => return Ok(Some((list, cmd, wait))),
            Part::Full(list) => from = (list, 0),
            Part::Held(_) => unreachable!("recorded ahead only when asked"),
        }
    }
}

/// `XEL_VK_OVERLAP=1`: the lists a queue holds behind a wait for a value
/// not there yet are recorded while it waits, and only their submission
/// waits for the value ([`prepare`], `lane`). Off by default.
///
/// The title gates each frame's lists on a value its CPU writes once the
/// GPU has run the frame before the last (runs fps-tl900/905: the lane went
/// on 0.5-6 ms after that fence). Recorded only then, a frame's 50-60 ms of
/// recording came after the GPU's 35-40 ms instead of beside them. On the
/// console (and on Windows, `list::cut`) the lists are built before the
/// wait too; what recording reads of title memory (descriptors, textures to
/// load) is read when the lists are given, as for any list given with
/// nothing to wait for.
pub(crate) fn overlap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if tests::OVERLAP.with(std::cell::Cell::get) {
        return true;
    }
    *ON.get_or_init(|| std::env::var("XEL_VK_OVERLAP").is_ok_and(|v| v.trim() == "1"))
}

/// Parts recorded ahead so far.
static PREPARED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Parts recorded ahead so far (tests; `XEL_VK_TIMELINE` has each).
#[cfg(test)]
pub(crate) fn prepared() -> u64 {
    PREPARED.load(std::sync::atomic::Ordering::Acquire)
}

/// Parts recorded ahead and not submitted yet.
static HELD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Parts recorded ahead and not submitted yet.
pub(crate) fn held() -> usize {
    HELD.load(std::sync::atomic::Ordering::Acquire)
}

/// The frames parts held were recorded in, one entry a part.
static HELD_FRAMES: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The frame the oldest part held was recorded in: images let go of in
/// that frame or later are not destroyed until it is submitted (it may use
/// them; `images::collect`).
pub(crate) fn oldest_held_frame() -> Option<u64> {
    HELD_FRAMES.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().min()
}

/// Whether a part may be recorded ahead now: at most half the command
/// buffers held (the others keep submissions going), and none of the
/// diagnostics that wait for or submit a part as it is recorded.
pub(crate) fn may_hold() -> bool {
    static PLAIN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let plain = *PLAIN.get_or_init(|| {
        !super::profile::on() && !std::env::var("XEL_VK_SYNC").is_ok_and(|v| v == "1") && sync_on().is_empty() && std::env::var_os("XEL_VK_EACH").is_none()
    });
    plain && in_flight() >= 4 && held() < in_flight() / 2
}

/// A part of a submission recorded ahead of its submission: its command
/// buffer, held until [`submit_held`].
pub(crate) struct Held {
    slot: usize,
    /// The frame it was recorded in ([`oldest_held_frame`]).
    frame: u64,
    cb: vk::CommandBuffer,
    value_writes: Vec<(u64, u64, u32)>,
    wrote: Vec<(u64, u64)>,
    work: u64,
    dropped: u64,
    lists: u64,
    /// Where it ends: every list recorded, a wait (the next part's gate),
    /// or a full ring.
    end: Part,
    /// What it uses lives until it is submitted ([`recording`]).
    _recording: Unsubmitted,
}

impl Held {
    /// Where the next part starts and the wait it stands behind; `None`:
    /// this part ends the lists.
    pub(crate) fn next(&self) -> Option<((usize, usize), Option<crate::list::ValueWait>)> {
        match &self.end {
            Part::Done | Part::Held(_) => None,
            Part::Wait(li, ci, w) => Some(((*li, ci + 1), Some(*w))),
            Part::Full(li) => Some(((*li, 0), None)),
        }
    }
}

/// Records `lists` from `from` (list, command) on, up to a wait for a value
/// not met (or a full ring), without submitting it ([`overlap`]); `None`:
/// not now (too many held, or diagnostics on).
pub(crate) fn prepare(gpu: &Gpu, lists: &[&Recording], from: (usize, usize)) -> Result<Option<Held>> {
    if !may_hold() {
        return Ok(None);
    }
    match run_some(gpu, lists, from, true)? {
        Part::Held(h) => {
            PREPARED.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            Ok(Some(*h))
        }
        _ => unreachable!("a part recorded ahead is held"),
    }
}

/// Submits a part recorded ahead, behind everything submitted so far.
pub(crate) fn submit_held(gpu: &Gpu, h: Held) -> Result<()> {
    let mut guard = RUNNER.lock().unwrap_or_else(|e| e.into_inner());
    let r = guard.as_mut().expect("a held part's runner");
    let Held { slot, frame, cb, mut value_writes, wrote, work, dropped, lists, _recording, .. } = h;
    {
        let mut frames = HELD_FRAMES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = frames.iter().position(|f| *f == frame) {
            frames.swap_remove(i);
        }
    }
    let slot = &mut r.slots[slot];
    super::timing::submitted();
    // SAFETY: our command buffer, ended; under the runner's lock.
    let value = unsafe { submit_recorded(gpu, cb, &mut value_writes, wrote, work) };
    slot.held = false;
    HELD.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    slot.value = value?;
    use std::sync::atomic::Ordering::Relaxed;
    RUN[0].fetch_add(lists, Relaxed);
    RUN[1].fetch_add(work, Relaxed);
    RUN[2].fetch_add(dropped, Relaxed);
    Ok(())
}

/// Submits `cb` behind the work recorded ahead of it (uploads), signalling
/// the next timeline value, which it returns. Under the runner's lock.
unsafe fn submit_recorded(gpu: &Gpu, cb: vk::CommandBuffer, value_writes: &mut Vec<(u64, u64, u32)>, wrote: Vec<(u64, u64)>, work: u64) -> Result<u64> {
    // Texture clears and uploads asked for up to now go first.
    let ahead = super::ahead::take(gpu);
    let cbs: Vec<vk::CommandBuffer> = ahead.as_ref().map(super::ahead::Taken::cb).into_iter().chain([cb]).collect();
    let q = gpu.queue.lock().unwrap_or_else(|e| e.into_inner());
    let value = SUBMITTED.load(std::sync::atomic::Ordering::Relaxed) + 1;
    // SAFETY: the caller's command buffer; the queue under its lock, the
    // timeline's values given in order under it.
    unsafe { submit_behind_binds(gpu, *q, &cbs, Some(value), vk::Fence::null())? };
    SUBMITTED.store(value, std::sync::atomic::Ordering::Release);
    drop(q);
    if !value_writes.is_empty() {
        PENDING_WRITES.lock().unwrap_or_else(|e| e.into_inner()).extend(value_writes.drain(..).map(|(address, v, bytes)| PendingWrite { address, value: v, bytes, submission: value }));
    }
    super::timing::event("submitted to the GPU: timeline value, work", value, work);
    #[cfg(test)]
    tests::SUBMITS.with(|c| c.set(c.get() + 1));
    if !wrote.is_empty() && super::images::gpu_wrote_on() {
        super::images::gpu_wrote(value, wrote);
    }
    if let Some(a) = ahead {
        a.submitted(value);
    }
    Ok(value)
}

/// Submits `cbs` on `q` (the caller holds the queue's lock) behind a bind
/// of the title's pages queued before and not run yet
/// ([`xl_vk::space::gate`]), setting the timeline to `signal` and `fence`
/// (may be null) once run.
///
/// # Safety
/// `cbs` are ended command buffers of our device; `signal` is the next
/// timeline value, given under the queue's lock.
unsafe fn submit_behind_binds(gpu: &Gpu, q: vk::Queue, cbs: &[vk::CommandBuffer], signal: Option<u64>, fence: vk::Fence) -> xl_vk::ash::prelude::VkResult<()> {
    let gate = xl_vk::space::gate(gpu);
    let waits: Vec<vk::Semaphore> = gate.iter().map(|g| g.0).collect();
    let wait_values: Vec<u64> = gate.iter().map(|g| g.1).collect();
    let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
    let signals: Vec<vk::Semaphore> = signal.iter().map(|_| timeline(gpu)).collect();
    let signal_values: Vec<u64> = signal.into_iter().collect();
    let mut values = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values).signal_semaphore_values(&signal_values);
    let mut info = vk::SubmitInfo::default().command_buffers(cbs);
    if gate.is_some() || signal.is_some() {
        info = info.wait_semaphores(&waits).wait_dst_stage_mask(&stages).signal_semaphores(&signals).push_next(&mut values);
    }
    // SAFETY: as the caller says.
    unsafe { gpu.device.queue_submit(q, &[info], fence) }
}

/// Binds runs of the title's pages in the space (`(space offset, chunk,
/// chunk offset, bytes)`, [`xl_vk::space::Space::bind_on`]) on the GPU's
/// timeline: once the GPU has run every submission made so far, and before
/// any made after it (they wait for the timeline value it sets, which it
/// returns). The caller does not wait: the title's page moves
/// (`CopyPageMappings`, `lane::remap`).
pub(crate) fn bind_in_order(gpu: &Gpu, runs: &[(u64, Option<usize>, u64, u64)]) -> Result<u64> {
    let space = crate::vk_memory::space().ok_or_else(|| anyhow::anyhow!("no space"))?;
    let sem = timeline(gpu);
    let q = gpu.queue.lock().unwrap_or_else(|e| e.into_inner());
    let before = SUBMITTED.load(std::sync::atomic::Ordering::Relaxed);
    let value = before + 1;
    let waits: Vec<(vk::Semaphore, u64)> = if before > 0 { vec![(sem, before)] } else { Vec::new() };
    space.bind_on(gpu, *q, runs, &waits, &[(sem, value)], vk::Fence::null())?;
    SUBMITTED.store(value, std::sync::atomic::Ordering::Release);
    xl_vk::space::set_gate(sem, value);
    drop(q);
    super::timing::event("page binds queued on the GPU: timeline value, runs", value, runs.len() as u64);
    Ok(value)
}

/// How a submission of [`run_some`] ended.
pub(crate) enum Part {
    /// Every list recorded.
    Done,
    /// At a wait for a memory value not met: (list, command), the wait.
    Wait(usize, usize, crate::list::ValueWait),
    /// The ring half used: the rest starts at this list.
    Full(usize),
    /// Recorded and not submitted ([`prepare`]).
    Held(Box<Held>),
}

/// Whether a submission has room for another list: the ring is at most
/// half used (one list's draws use far less).
fn room_for_a_list(used: u64, size: u64) -> bool {
    #[cfg(test)]
    if tests::CUT_EACH.with(std::cell::Cell::get) {
        return false;
    }
    used <= size / 2
}

/// Starts the thread that mirrors the marked heap's slots ahead of the
/// submission that syncs it (`heaps::presync`, only with `XEL_VK_PRESYNC=1`),
/// once: every millisecond or so while no submission is being recorded
/// (it holds the recorder meanwhile, as a submission does; one that comes
/// waits for work it would have done itself), less often while it finds
/// nothing. Not in the tests: theirs count what a sync finds.
fn presync_start() {
    #[cfg(not(test))]
    {
        static STARTED: std::sync::Once = std::sync::Once::new();
        if !heaps::presync_on() {
            return;
        }
        STARTED.call_once(|| {
            let serve = || {
                let mut wait = std::time::Duration::from_millis(1);
                loop {
                    std::thread::sleep(wait);
                    let Some(gpu) = super::gpu() else { continue };
                    let guard = match RUNNER.try_lock() {
                        Ok(g) => g,
                        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                        Err(std::sync::TryLockError::WouldBlock) => {
                            wait = std::time::Duration::from_millis(1);
                            continue;
                        }
                    };
                    super::timing::event("slots mirrored ahead: begins", 0, 0);
                    let changed = heaps::presync(gpu);
                    super::timing::event("slots mirrored ahead: ends, slots", u64::from(changed), 0);
                    drop(guard);
                    wait = presync_wait(wait, changed);
                }
            };
            if let Err(e) = std::thread::Builder::new().name("xel-presync".into()).spawn(serve) {
                tracing::warn!("vulkan: no thread to mirror descriptor slots ahead: {e}");
            }
        });
    }
}

/// How long the thread of [`presync_start`] sleeps after a round that
/// found `changed` slots, having slept `wait` before it: a millisecond
/// while the title writes slots, twice as long each quiet round up to 8 ms
/// (a title that writes none costs it a look at the marks 125 times a
/// second).
fn presync_wait(wait: std::time::Duration, changed: u32) -> std::time::Duration {
    const SHORT: std::time::Duration = std::time::Duration::from_millis(1);
    const LONG: std::time::Duration = std::time::Duration::from_millis(8);
    if changed > 0 { SHORT } else { (wait * 2).min(LONG) }
}

fn run_some(gpu: &Gpu, lists: &[&Recording], from: (usize, usize), hold: bool) -> Result<Part> {
    super::timing::event("recording a submission begins: lists, from", lists.len() as u64, from.0 as u64);
    presync_start();
    let mut guard = super::timing::spotted(super::timing::Spot::RecorderLock, || RUNNER.lock().unwrap_or_else(|e| e.into_inner()));
    if guard.is_none() {
        *guard = Some(runner(gpu)?);
    }
    let r = guard.as_mut().expect("runner");
    let d = &gpu.device;
    let fence = r.fence;
    let _ = r.pool;
    let queries = r.queries;
    // (Past those recorded ahead and not submitted yet.)
    let n = r.slots.len();
    let mut index = r.next;
    while r.slots[index].held {
        index = (index + 1) % n;
        anyhow::ensure!(index != r.next, "every command buffer is held");
    }
    r.next = (index + 1) % n;
    let slot = &mut r.slots[index];
    // The slot's last submission has run before its buffers are reused.
    super::timing::time(super::timing::Phase::Wait, || wait_for(gpu, slot.value));
    if let Some(pool) = queries
        && slot.value != 0
    {
        let mut t = [0u64; 2];
        // SAFETY: the slot's queries, written by its last submission (run).
        if unsafe { d.get_query_pool_results(pool, slot.query, &mut t, vk::QueryResultFlags::TYPE_64) }.is_ok() && t[1] > t[0] {
            let ns = (t[1] - t[0]) as f64 * f64::from(gpu.properties.limits.timestamp_period);
            super::timing::gpu_busy(std::time::Duration::from_nanos(ns as u64));
        }
    }
    slot.ring.used = 0;
    let cb = slot.cb;
    // Title writes to descriptors since the last submission, before the
    // work that may read them. Texture memory is scanned once a frame
    // (`queue::present`): a scan of all of it (gigabytes) before each of
    // ~250 submissions a frame cost seconds a frame while loading.
    #[cfg(not(windows))]
    super::timing::time(super::timing::Phase::Textures, crate::dirty::poll_eager);
    super::timing::time(super::timing::Phase::Textures, || images::recheck(gpu, 32));
    super::timing::part(super::timing::Part::Card, || super::cache::prepare(gpu));
    let recording = std::time::Instant::now();
    let descriptors_before = DESCRIPTOR_NANOS.load(std::sync::atomic::Ordering::Relaxed);
    // What this submission records is not submitted until the end of this
    // call: what it uses lives until then ([`recording`]).
    let _recording = Unsubmitted::begin();
    // SAFETY: our command buffer, not in flight (its last submission ran).
    unsafe {
        d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
        d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        if let Some(pool) = queries {
            d.cmd_reset_query_pool(cb, pool, slot.query, 2);
            d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::TOP_OF_PIPE, pool, slot.query);
        }
        {
            super::cache::record_updates(gpu, cb, hold);
        }
    }
    // After everything submitted before (barriers reach back in
    // submission order).
    full_barrier(gpu, cb);
    let (mut work, mut dropped) = (0, 0);
    let mut cut = None;
    // Title memory the GPU's copies write: textures over it are loaded
    // again once this has run (`images::gpu_wrote`).
    let mut wrote: Vec<(u64, u64)> = Vec::new();
    // `XEL_VK_SYNC_ON`: whether this submission is one to wait for.
    let sync_on = sync_on();
    let mut sync_hit = sync_on.iter().any(|p| p == "all");
    // `XEL_VK_PROFILE=<frame>`: that frame's work between timestamps.
    let mut marks = if super::profile::on() { super::profile::Marks::new(gpu, cb) } else { None };
    // The submission whole, for what lies between its commands (barriers,
    // passes begun and ended, copies of twins).
    // (Marks of its own: a pair's queries are taken when it ends.)
    let mut whole = if marks.is_some() { super::profile::Marks::new(gpu, cb) } else { None };
    let whole_mark = whole.as_mut().and_then(|m| m.begin(gpu, cb));
    super::profile::gaps_begin(gpu, cb);
    let mut full = None;
    // Heaps synced in this submission: once each (the title writes no
    // descriptors between the lists of one call).
    let mut synced = Vec::new();
    // Values the lists recorded so far write on the GPU ([`met_by_order`]).
    let mut value_writes: Vec<(u64, u64, u32)> = Vec::new();
    // What ran since the last barrier at the end of the list before (`XEL_VK_BARRIERS=narrow`).
    let mut carried = (Work::None, Ran::default());
    for (li, list) in lists.iter().enumerate().skip(from.0) {
        if li > from.0 {
            if !room_for_a_list(slot.ring.used, slot.ring.buffer.size) {
                full = Some(li);
                break;
            }
            // What the lists before did is done and seen. Narrowed: a barrier after what ran
            // since the last one (none if the list ended with one, as most do with their
            // transitions); every list's own work then begins ordered after it.
            if barriers() != Barriers::Narrow {
                full_barrier(gpu, cb);
                LIST_BARRIERS.with(|b| b.set(b.get() + 1));
            } else if carried.1 != Ran::default() {
                barrier_after(gpu, cb, carried.1);
                LIST_BARRIERS.with(|b| b.set(b.get() + 1));
            }
            carried = (Work::None, Ran::default());
        }
        let mut replay = Replay {
            threads_x: None,
            gpu,
            cb,
            ring: &mut slot.ring,
            pipeline: list.pipeline,
            bound: None,
            heaps: [None, None],
            heaps_bound: false,
            sent: Sent::default(),
            synced: std::mem::take(&mut synced),
            compute: Roots::default(),
            graphics: Roots::default(),
            topology: 4,
            viewports: Vec::new(),
            scissors: Vec::new(),
            blend: [1.0; 4],
            stencil: 0,
            stencil_value: None,
            bounds: (0.0, 1.0),
            quad: None,
            quad_drawn: u64::MAX,
            index: None,
            vertex: [(0, 0, 0); VERTEX_TABLE_ENTRIES as usize],
            targets: (Vec::new(), None),
            rendering: false,
            depth_twin: None,
            depth_drawn: false,
            snap_groups: [0; 3],
            formats: super::pipes::Targets { colors: Vec::new(), depth: vk::Format::UNDEFINED, rects: false, quad: false },
            work: 0,
            dropped: 0,
            fence,
            last: carried.0,
            ran: carried.1,
            clamped: std::collections::VecDeque::new(),
            clamp_until: 0,
            clamped_dispatches: std::collections::VecDeque::new(),
            dispatch_until: 0,
            merge: None,
            staged: [None; VERTEX_TABLE_ENTRIES as usize],
            title_writes: Vec::new(),
            value_writes: std::mem::take(&mut value_writes),
            held: hold,
        };
        let _ = (&replay.bound, replay.heaps_bound);
        static LISTS: std::sync::OnceLock<Option<std::ffi::OsString>> = std::sync::OnceLock::new();
        if env_once("XEL_VK_LISTS", &LISTS).is_some() && list.cmds.iter().any(|c| matches!(c, Cmd::Draw { .. } | Cmd::DrawIndexed { .. })) {
            static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
                let lines: Vec<String> = list.cmds.iter().map(Cmd::brief).collect();
                tracing::info!("vulkan: a list:\n  {}", lines.join("\n  "));
            }
        }
        // Commands before this one were drawn with an indirect draw before
        // them ([`super::merge`]).
        let mut merged_to = 0;
        // A run of draws is clamped at its first draw after this title
        // barrier ([`super::clamps::Start::After`]).
        let mut draws_wait: Option<usize> = None;
        for (ci, c) in list.cmds.iter().enumerate() {
            if li == from.0 && ci < from.1 {
                // Before where this part starts: state only.
                if !is_work(c) {
                    replay.run(c);
                }
                continue;
            }
            if ci < merged_to {
                continue;
            }
            if let Cmd::WaitValue { address, comparison, reference, wide, mask } = c {
                let wait = crate::list::ValueWait::new(*address, *comparison, *reference, *wide).masked(*mask);
                if !wait.met() && !met_by_order(gpu, &wait, &replay.value_writes) {
                    cut = Some((li, ci, wait));
                    break;
                }
                continue;
            }
            // Clamped before the run's first draw or dispatch ([`super::clamps`]).
            let hoisted = super::clamps::on();
            if super::clamps::draws_from(c, hoisted)
                && ci >= replay.clamp_until
                && draws_wait.is_none_or(|b| ci > b)
                && clamp_runs()
            {
                let end = draw_run_end(&list.cmds, ci);
                match if hoisted { super::clamps::draw_run_start(&list.cmds, ci, end) } else { super::clamps::Start::Here } {
                    super::clamps::Start::Nothing => replay.clamp_until = end,
                    super::clamps::Start::After(b) => draws_wait = Some(b),
                    super::clamps::Start::Here => {
                        let cb = replay.cb;
                        super::profile::gap(gpu, cb, "+clamp draws", || replay.clamp_run(&list.cmds[ci..end], false));
                        replay.clamp_until = end;
                    }
                }
            }
            if super::clamps::dispatches_from(c, hoisted)
                && ci >= replay.dispatch_until
                && clamp_runs()
                && clamp_dispatch_runs()
                && !full_barriers()
            {
                let end = dispatch_run_end(&list.cmds, ci);
                if super::clamps::any_indirect_dispatch(&list.cmds[ci..end]) {
                    let cb = replay.cb;
                    super::profile::gap(gpu, cb, "+clamp dispatches", || replay.clamp_run(&list.cmds[ci..end], true));
                }
                replay.dispatch_until = end;
            }
            let kind = match c {
                Cmd::Draw { .. } | Cmd::DrawIndexed { .. } => Some("draw"),
                Cmd::Dispatch(..) | Cmd::DispatchThreads(..) => Some("dispatch"),
                Cmd::Mesh(..) => Some("mesh"),
                Cmd::Indirect { .. } => Some("indirect"),
                Cmd::CopyMemory { .. } | Cmd::CopyTexture { .. } | Cmd::CopyImage { .. } => Some("copy"),
                Cmd::ClearColor { .. } | Cmd::ClearDepth { .. } => Some("clear"),
                _ => None,
            };
            let mark = match (&mut marks, kind) {
                (Some(m), Some(_)) => m.begin(gpu, replay.cb),
                _ => None,
            };
            if !sync_on.is_empty() && !sync_hit && matches!(kind, Some("draw" | "dispatch" | "mesh" | "indirect")) {
                sync_hit = sync_names(&sync_on, replay.pipeline);
            }
            if let Cmd::Indirect { kind: 0 | 1 | 3, .. } = c
                && ci < replay.clamp_until
                && super::merge::on()
                && !each()
                && let Some(end) = replay.merge_from(&list.cmds, ci)
            {
                merged_to = end;
            }
            replay.run(c);
            if let (Some(m), Some(at), Some(kind)) = (&mut marks, mark, kind) {
                let mut label = if matches!(kind, "copy" | "clear") { String::new() } else { crate::pipeline::describe(replay.pipeline as crate::object::This) };
                if let Cmd::Indirect { max, count, .. } = c {
                    // How many records it may run, and whether a count says how many do.
                    label = format!("max {:>5}{} {label}", max.next_power_of_two(), if *count != 0 { " counted" } else { "" });
                }
                m.end(gpu, replay.cb, at, label, kind);
            }
            if let Cmd::CopyMemory { dst, len, .. } = c
                && *len != 0
            {
                #[cfg(not(windows))]
                if xl_nt::marks::touches(*dst, *len) {
                    super::once("gpu-copies-descriptors", format_args!("the GPU copies {len} bytes into the marked descriptor heap at {dst:#x} (no mark tells of it)"));
                }
                super::images::note_copy(*dst, *len);
                wrote.push((*dst, dst + len));
            }
        }
        replay.end_rendering();
        if barriers() == Barriers::Narrow {
            carried = (replay.last, replay.ran);
        }
        wrote.append(&mut replay.title_writes);
        work += replay.work;
        dropped += replay.dropped;
        synced = std::mem::take(&mut replay.synced);
        value_writes = std::mem::take(&mut replay.value_writes);
        if cut.is_some() {
            break;
        }
    }
    super::cache::record_write_backs(gpu, cb);
    full_barrier(gpu, cb);
    // Recording, less the descriptor syncs inside it (charged on their own).
    let synced = DESCRIPTOR_NANOS.load(std::sync::atomic::Ordering::Relaxed) - descriptors_before;
    super::timing::add(super::timing::Phase::Record, recording.elapsed().saturating_sub(std::time::Duration::from_nanos(synced)));
    let waiting = std::time::Instant::now();
    // SAFETY: our command buffer, being recorded.
    unsafe {
        if let Some(pool) = queries {
            d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, pool, slot.query + 1);
        }
        if let (Some(m), Some(at)) = (&mut whole, whole_mark) {
            m.end(gpu, cb, at, String::new(), "whole");
        }
        d.end_command_buffer(cb)?;
    }
    let last = cut.as_ref().map_or(full.unwrap_or(lists.len()), |c| c.0 + 1);
    let end = match cut {
        Some((li, ci, w)) => Part::Wait(li, ci, w),
        None => full.map_or(Part::Done, Part::Full),
    };
    if hold {
        // Submitted later ([`submit_held`]); its slot is not reused until.
        slot.held = true;
        HELD.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let frame = crate::queue::frames_now();
        HELD_FRAMES.lock().unwrap_or_else(|e| e.into_inner()).push(frame);
        super::timing::event("recorded ahead, held: work", work, 0);
        let lists = last.saturating_sub(from.0) as u64;
        return Ok(Part::Held(Box::new(Held { slot: index, frame, cb, value_writes, wrote, work, dropped, lists, end, _recording })));
    }
    super::timing::submitted();
    sync_hit |= !wrote.is_empty() && sync_on.iter().any(|p| p == "copies");
    sync_hit |= matches!(end, Part::Wait(..)) && sync_on.iter().any(|p| p == "waits");
    // SAFETY: our command buffer, ended; under the runner's lock.
    slot.value = unsafe { submit_recorded(gpu, cb, &mut value_writes, wrote, work)? };
    if let Some(m) = marks {
        wait_for(gpu, slot.value);
        m.read(gpu);
        if let Some(w) = whole {
            w.read(gpu);
        }
        super::profile::gaps_read(gpu);
    }
    static SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *SYNC.get_or_init(|| std::env::var("XEL_VK_SYNC").is_ok_and(|v| v == "1")) || each() || sync_hit {
        if sync_hit {
            super::timing::counted("sync on", 0);
        }
        wait_for(gpu, slot.value);
    }
    super::timing::add(super::timing::Phase::Wait, waiting.elapsed());
    use std::sync::atomic::Ordering::Relaxed;
    RUN[0].fetch_add(last.saturating_sub(from.0) as u64, Relaxed);
    RUN[1].fetch_add(work, Relaxed);
    RUN[2].fetch_add(dropped, Relaxed);
    Ok(end)
}

/// Submits our command buffer `cb` behind everything submitted so far,
/// the work ahead in front of it (uploads to what it reads), signalling
/// the next timeline value, which it returns; nothing waits for it (the
/// textures copied back at a present, `images::write_back_async`).
pub(crate) fn submit_alone(gpu: &Gpu, cb: vk::CommandBuffer) -> Result<u64> {
    let ahead = super::ahead::take(gpu);
    let cbs: Vec<vk::CommandBuffer> = ahead.as_ref().map(super::ahead::Taken::cb).into_iter().chain([cb]).collect();
    let value;
    // SAFETY: the queue under its lock, the timeline's values in order.
    unsafe {
        let q = gpu.queue.lock().unwrap_or_else(|e| e.into_inner());
        value = SUBMITTED.load(std::sync::atomic::Ordering::Relaxed) + 1;
        submit_behind_binds(gpu, *q, &cbs, Some(value), vk::Fence::null())?;
        SUBMITTED.store(value, std::sync::atomic::Ordering::Release);
    }
    if let Some(a) = ahead {
        a.submitted(value);
    }
    Ok(value)
}

/// Submits the work ahead of submissions alone (when something must see
/// it before the next submission, such as a read back), and waits for it.
pub(crate) fn flush_ahead(gpu: &Gpu) -> Result<()> {
    let Some(ahead) = super::ahead::take(gpu) else {
        // What another thread took and has not submitted yet is still
        // ahead of us: waited for, submitted and run.
        if super::ahead::taken_submitted() {
            wait_for(gpu, SUBMITTED.load(std::sync::atomic::Ordering::Acquire));
        }
        return Ok(());
    };
    let value;
    // SAFETY: the queue under its lock, the timeline's values in order.
    unsafe {
        let cbs = [ahead.cb()];
        let q = gpu.queue.lock().unwrap_or_else(|e| e.into_inner());
        value = SUBMITTED.load(std::sync::atomic::Ordering::Relaxed) + 1;
        submit_behind_binds(gpu, *q, &cbs, Some(value), vk::Fence::null())?;
        SUBMITTED.store(value, std::sync::atomic::Ordering::Release);
    }
    ahead.submitted(value);
    // (And what others took before it, submitted behind it maybe.)
    let others = super::ahead::taken_submitted();
    wait_for(gpu, if others { SUBMITTED.load(std::sync::atomic::Ordering::Acquire).max(value) } else { value });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `XEL_VK_SYNC_ON`: parts of pipeline names pick submissions; its
    /// words (`all`, `copies`, `waits`, `frame`) name no pipeline.
    #[test]
    fn sync_parts_match_pipeline_names_and_words_do_not() {
        let parts = sync_parts(" f0c91b4d, pixel:1d2c\ncopies ,,frame\n");
        assert_eq!(parts, ["f0c91b4d", "pixel:1d2c", "copies", "frame"]);
        assert!(sync_named(&parts, "compute:f0c91b4d00112233"));
        assert!(sync_named(&parts, "vertex:aa+pixel:1d2c9707"));
        assert!(!sync_named(&parts, "vertex:1d2c9707+pixel:bb"));
        assert!(!sync_named(&parts, "compute:copies-frame-all-waits"));
        assert!(sync_named(&sync_parts("compute:"), "compute:0123"));
        assert!(!sync_names(&parts, 0));
        assert!(sync_parts("").is_empty());
    }

    /// A readback's title memory, for the watches: from its address over
    /// every row of every slice (never less than the copy writes).
    #[test]
    fn a_readback_names_the_title_memory_it_writes() {
        // (format, width, height, depth, pitch)
        assert_eq!(readback_range(0x1000, (28, 64, 16, 1, 256)), (0x1000, 0x1000 + 256 * 16));
        assert_eq!(readback_range(0x1000, (28, 64, 16, 0, 256)), (0x1000, 0x1000 + 256 * 16));
        assert_eq!(readback_range(0x2000, (28, 8, 4, 3, 64)), (0x2000, 0x2000 + 64 * 4 * 3));
    }

    /// Each view kind's mip and slices, clamped to the image.
    #[test]
    fn target_views_cover_their_mip_and_slices() {
        let name = "target_views_cover_their_mip_and_slices";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        // R8G8B8A8_UNORM 64x64, 6 slices (or 8 deep), 4 mips.
        let image = |dim: u32, depth: u32| {
            let mut w = [0u32; 14];
            (w[0], w[4], w[6], w[7], w[8], w[9]) = (dim, 64, 64, depth | 4 << 16, 28, 1);
            images::make_for_test(gpu, &crate::resource::ResourceDesc::from_words(&w)).expect("an image")
        };
        let (array, volume) = (image(3, 6), image(4, 8));
        let unorm = vk::Format::R8G8B8A8_UNORM;
        let r = |i: &Image, depth: bool, d: [u32; 6]| target_range(i, &Target { resource: std::ptr::null_mut(), desc: Some(d), depth });
        let range = |format, mip, first, count| TargetRange { format, mip, first, count };
        // RTV 2D array: mip 1, slices 2..5.
        assert_eq!(r(&array, false, [28, 5, 1, 2, 3, 0]), range(unorm, 1, 2, 3));
        // ArraySize -1: to the end; first past the end: the last.
        assert_eq!(r(&array, false, [28, 5, 0, 4, u32::MAX, 0]), range(unorm, 0, 4, 2));
        assert_eq!(r(&array, false, [28, 5, 0, 9, 1, 0]), range(unorm, 0, 5, 1));
        // RTV 2D: one slice. RTV 2D MS array: first, size in words 2, 3.
        assert_eq!(r(&array, false, [28, 4, 2, 0, 0, 0]), range(unorm, 2, 0, 1));
        assert_eq!(r(&array, false, [28, 7, 1, 2, 0, 0]), range(unorm, 0, 1, 2));
        // Mip past the chain: the last mip.
        assert_eq!(r(&array, false, [28, 4, 9, 0, 0, 0]), range(unorm, 3, 0, 1));
        // RTV 3D: W slices 2..6 of mip 0; at mip 2 the image is 2 deep.
        assert_eq!(r(&volume, false, [28, 8, 0, 2, 4, 0]), range(unorm, 0, 2, 4));
        assert_eq!(r(&volume, false, [28, 8, 2, 1, u32::MAX, 0]), range(unorm, 2, 1, 1));
        // DSV 2D array (flags in word 2): mip 1, slices 3..5. DSV 2D: mip.
        assert_eq!(r(&array, true, [28, 4, 0, 1, 3, 2]), range(unorm, 1, 3, 2));
        assert_eq!(r(&array, true, [28, 3, 0, 2, 0, 0]), range(unorm, 2, 0, 1));
        // A typed view of its own format; no description: mip 0, all.
        assert_eq!(r(&array, false, [10, 4, 0, 0, 0, 0]).format, vk::Format::R16G16B16A16_SFLOAT);
        assert_eq!(target_range(&array, &Target { resource: std::ptr::null_mut(), desc: None, depth: false }), range(unorm, 0, 0, 6));
    }

    #[test]
    fn a_readback_stays_inside_its_footprint_at_its_place() {
        let e = |width, height, depth| vk::Extent3D { width, height, depth };
        // R32G32_FLOAT (8 bytes), 64x32 footprint, pitch 512.
        let shape = (16, 64, 32, 1, 512);
        // A 256x256 image read back whole into it: cut to 64x32.
        assert_eq!(readback_place(0x1000, shape, [0, 0, 0], e(256, 256, 1)), Some((0x1000, e(64, 32, 1))));
        // Placed at (8, 4): starts 4 rows and 8 texels in, and holds 56x28.
        assert_eq!(readback_place(0x1000, shape, [8, 4, 0], e(256, 256, 1)), Some((0x1000 + 4 * 512 + 8 * 8, e(56, 28, 1))));
        // A smaller copy keeps its size.
        assert_eq!(readback_place(0x1000, shape, [0, 0, 0], e(16, 16, 1)), Some((0x1000, e(16, 16, 1))));
        // Placed past the end: nothing.
        assert_eq!(readback_place(0x1000, shape, [64, 0, 0], e(1, 1, 1)), None);
        assert_eq!(readback_place(0x1000, shape, [0, 0, 1], e(1, 1, 1)), None);
        // BC1 (8-byte 4x4 blocks), 64x64, pitch 128: (8, 8) is block (2, 2).
        assert_eq!(readback_place(0, (71, 64, 64, 1, 128), [8, 8, 0], e(64, 64, 1)), Some((2 * 128 + 2 * 8, e(56, 56, 1))));
    }
    use xl_nt::um::{self, GRANULE, SPACE};

    thread_local! {
        /// Every list after the first finds the ring full ([`room_for_a_list`]).
        pub(super) static CUT_EACH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// Submissions of title lists made by this thread.
        pub(super) static SUBMITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// [`overlap`] on for what this thread gives the lane.
        pub(crate) static OVERLAP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Title memory committed and on the GPU, or why the test is skipped.
    fn title_memory(name: &str, bytes: usize) -> Option<(&'static Gpu, u64)> {
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => {
                xl_vk::skip_test(name, e);
                return None;
            }
        };
        if !crate::vk_memory::install() {
            xl_vk::skip_test(name, "no space");
            return None;
        }
        let size = bytes.next_multiple_of(GRANULE);
        let va = um::reserve(0, size, GRANULE, um::HIGH, SPACE.1, 0x04, um::Kind::Private).unwrap();
        assert!(um::commit(va, size, 0x04));
        Some((gpu, va as u64))
    }

    fn put(va: u64, words: &[u32]) {
        // SAFETY: committed read-write title memory.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), va as *mut u32, words.len()) };
    }

    fn get(va: u64, n: usize) -> Vec<u32> {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts(va as *const u32, n).to_vec() }
    }

    /// A list's writes, copies and waits run through the replay and land
    /// in title memory, in order: a wait on a value the list itself wrote
    /// before it is met (the replay runs what came first).
    /// A wait is met by order when a write given to the GPU before it
    /// leaves the memory as it asks; not by writes elsewhere, or of values
    /// that do not meet it.
    #[test]
    fn the_thread_mirroring_slots_ahead_backs_off_while_quiet() {
        let ms = std::time::Duration::from_millis;
        assert_eq!(presync_wait(ms(1), 0), ms(2));
        assert_eq!(presync_wait(ms(4), 0), ms(8));
        assert_eq!(presync_wait(ms(8), 0), ms(8), "no longer than that");
        assert_eq!(presync_wait(ms(8), 3), ms(1), "at once again when slots change");
    }

    #[test]
    fn writes_ahead_meet_the_waits_they_satisfy() {
        let wait = |address, comparison, reference, wide| crate::list::ValueWait::new(address, comparison, reference, wide);
        let now = |v: u64| v.to_le_bytes();
        // >= 7, the memory at 5: a write of 7 meets it, of 6 does not.
        let w = wait(0x1000, 7, 7, true);
        assert!(writes_meet(&w, now(5), [(0x1000, 7, 8)].into_iter()));
        assert!(!writes_meet(&w, now(5), [(0x1000, 6, 8)].into_iter()));
        assert!(!writes_meet(&w, now(5), std::iter::empty()));
        // Met once in the order of the writes is met (the console's queue
        // went on then), whatever is written later.
        assert!(writes_meet(&wait(0x1000, 3, 7, true), now(5), [(0x1000, 7, 8), (0x1000, 9, 8)].into_iter()));
        // Another address: not met.
        assert!(!writes_meet(&w, now(5), [(0x1008, 7, 8), (0xff8, 7, 8)].into_iter()));
        // A 32-bit wait looks at its four bytes: the low half of a wide
        // write there, the high half of one four bytes below.
        let narrow = wait(0x1004, 3, 0x22, false);
        assert!(writes_meet(&narrow, now(0), [(0x1000, 0x22_0000_0011, 8)].into_iter()));
        assert!(!writes_meet(&narrow, now(0), [(0x1000, 0x11_0000_0022, 8)].into_iter()));
        assert!(writes_meet(&narrow, now(0), [(0x1004, 0x22, 4)].into_iter()));
        // Two 32-bit writes make up a 64-bit value.
        let wide = wait(0x1000, 3, 0x0000_0002_0000_0001, true);
        assert!(writes_meet(&wide, now(0), [(0x1000, 1, 4), (0x1004, 2, 4)].into_iter()));
        assert!(!writes_meet(&wide, now(0), [(0x1000, 1, 4)].into_iter()));
    }

    /// A list's wait for a value an earlier command of the submission
    /// writes does not cut the submission (`XEL_VK_WAIT_ORDER`): one
    /// submission, the writes in order, nothing waited for.
    #[test]
    fn a_wait_met_by_the_submissions_own_write_does_not_cut_it() {
        let Some((gpu, va)) = title_memory("a_wait_met_by_the_submissions_own_write_does_not_cut_it", 1 << 16) else { return };
        if !wait_order() {
            return;
        }
        put(va + 0x200, &[0, 0, 0, 0]);
        let first = Recording { cmds: vec![Cmd::Write { address: va + 0x200, value: 7, bytes: 4 }], pipeline: 0 };
        let second = Recording {
            cmds: vec![
                Cmd::WaitValue { address: va + 0x200, comparison: 7, reference: 7, wide: false, mask: u32::MAX },
                Cmd::Write { address: va + 0x208, value: 9, bytes: 4 },
                // Not met by anything written: this one cuts.
                Cmd::WaitValue { address: va + 0x20c, comparison: 3, reference: 1, wide: false, mask: u32::MAX },
                Cmd::Write { address: va + 0x204, value: 3, bytes: 4 },
            ],
            pipeline: 0,
        };
        let before = SUBMITS.with(std::cell::Cell::get);
        let cut = run_part(gpu, &[&first, &second], (0, 0)).unwrap();
        assert_eq!(SUBMITS.with(std::cell::Cell::get) - before, 1, "one submission up to the wait nothing meets");
        let (list, cmd, wait) = cut.expect("cut at the second wait");
        assert_eq!((list, cmd), (1, 2));
        // A later submission's wait for the first's value is met by order
        // too, run or not; one for a value nobody writes is not.
        assert!(wait_met_soon(gpu, &crate::list::ValueWait::new(va + 0x208, 3, 9, false)));
        assert!(!wait.met() && !met_by_order(gpu, &wait, &[]));
        wait_for(gpu, submitted());
        assert_eq!(get(va + 0x200, 1), [7]);
        assert_eq!(get(va + 0x208, 1), [9]);
        assert_eq!(get(va + 0x204, 1), [0], "what is behind the cut has not run");
        // Once run, nothing is pending: the memory says it.
        assert!(crate::list::ValueWait::new(va + 0x208, 3, 9, false).met());
    }

    /// In memory already or by order (the GPU may have run it by now).
    fn wait_met_soon(gpu: &Gpu, wait: &crate::list::ValueWait) -> bool {
        met_by_order(gpu, wait, &[]) || wait.met()
    }

    #[test]
    fn replayed_writes_copies_and_waits_reach_title_memory() {
        let Some((gpu, va)) = title_memory("replayed_writes_copies_and_waits_reach_title_memory", 1 << 16) else { return };
        put(va, &[0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444]);
        let list = Recording {
            cmds: vec![
                Cmd::CopyMemory { dst: va + 0x100, src: va, len: 16 },
                Cmd::Barrier,
                Cmd::Write { address: va + 0x200, value: 7, bytes: 4 },
                Cmd::WaitValue { address: va + 0x200, comparison: 7, reference: 7, wide: false, mask: u32::MAX },
                Cmd::Write { address: va + 0x208, value: 0x0123_4567_89ab_cdef, bytes: 8 },
            ],
            pipeline: 0,
        };
        run(gpu, &[&list]).unwrap();
        wait_for(gpu, submitted());
        assert_eq!(get(va + 0x100, 4), [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444]);
        assert_eq!(get(va + 0x200, 1), [7]);
        assert_eq!(get(va + 0x208, 2), [0x89ab_cdef, 0x0123_4567]);
    }

    /// The clamp program copies the title's indirect records (any stride)
    /// into packed ones, zeroes those past the title's count, and zeroes
    /// any asking for more than a device runs.
    #[test]
    fn indirect_records_are_bounded_on_the_gpu() {
        let Some((gpu, va)) = title_memory("indirect_records_are_bounded_on_the_gpu", 1 << 16) else { return };
        let Some(program) = clamp_pipeline(gpu) else { panic!("no clamp program") };
        let at = |v: u64| crate::vk_memory::gpu_address(v as usize).unwrap();
        // Indexed draws, 24 bytes apart (5 words and one the title keeps).
        let (src, count, dst) = (va, va + 0x1000, va + 0x2000);
        let records: [[u32; 6]; 4] = [
            [36, 1, 0, 0, 0, 0xdead],
            [u32::MAX, 1, 0, 0, 0, 0xdead], // four billion indices
            [6, 2, 3, 4, 5, 0xdead],
            [9, 9, 9, 9, 9, 0xdead], // past the count
        ];
        put(src, records.as_flattened());
        put(count, &[3]);
        put(dst, &[0xffff_ffff; 20]);
        let c = Clamp { src: at(src), dst: at(dst), count: at(count), max: 4, stride: 24, words: 5, kind: 1, groups: 65535 };
        gpu.run_once(|cb| {
            full_barrier(gpu, cb);
            record_clamp(gpu, cb, program, c);
            full_barrier(gpu, cb);
        })
        .unwrap();
        assert_eq!(get(dst, 20), [36, 1, 0, 0, 0, 0, 0, 0, 0, 0, 6, 2, 3, 4, 5, 0, 0, 0, 0, 0]);

        // Dispatches, no count: past the group limit is zeroed.
        put(src, &[4, 2, 1, 70000, 1, 1]);
        put(dst, &[0xffff_ffff; 6]);
        let c = Clamp { src: at(src), dst: at(dst), count: 0, max: 2, stride: 12, words: 3, kind: 2, groups: 65535 };
        gpu.run_once(|cb| {
            full_barrier(gpu, cb);
            record_clamp(gpu, cb, program, c);
            full_barrier(gpu, cb);
        })
        .unwrap();
        assert_eq!(get(dst, 6), [4, 2, 1, 0, 0, 0]);
    }

    /// A run's records bounded in one pass come out as each clamped alone:
    /// copied, zeroed past the count, zeroed when they ask for too much.
    #[test]
    fn a_batch_bounds_records_as_one_by_one() {
        let Some((gpu, va)) = title_memory("a_batch_bounds_records_as_one_by_one", 1 << 16) else { return };
        let Some(program) = clamp_batch_pipeline(gpu) else { panic!("no batch clamp program") };
        let at = |v: u64| crate::vk_memory::gpu_address(v as usize).unwrap();
        let (src, count, dst, table) = (va, va + 0x1000, va + 0x2000, va + 0x3000);
        let records: [[u32; 6]; 4] = [
            [36, 1, 0, 0, 0, 0xdead],
            [u32::MAX, 1, 0, 0, 0, 0xdead], // four billion indices
            [6, 2, 3, 4, 5, 0xdead],
            [9, 9, 9, 9, 9, 0xdead], // past the count
        ];
        put(src, records.as_flattened());
        put(count, &[3]);
        put(dst, &[0xffff_ffff; 32]);
        // Four indexed draws under the count, a dispatch too wide and a
        // mesh dispatch with no count.
        put(src + 0x100, &[4, 70000, 1, 7, 8, 9]);
        let mut jobs: Vec<ClampJob> = (0..4).map(|i| ClampJob { src: at(src) + 24 * i, dst: at(dst) + 20 * i, count: at(count), index: i as u32, shape: 5 | 1 << 8 }).collect();
        jobs.push(ClampJob { src: at(src + 0x100), dst: at(dst) + 80, count: 0, index: 0, shape: 3 | 2 << 8 });
        jobs.push(ClampJob { src: at(src + 0x10c), dst: at(dst) + 92, count: 0, index: 0, shape: 3 | 3 << 8 });
        let words: Vec<u32> = jobs.iter().flat_map(|j| [j.src as u32, (j.src >> 32) as u32, j.dst as u32, (j.dst >> 32) as u32, j.count as u32, (j.count >> 32) as u32, j.index, j.shape]).collect();
        assert_eq!(std::mem::size_of::<ClampJob>(), 32);
        put(table, &words);
        gpu.run_once(|cb| {
            full_barrier(gpu, cb);
            record_clamp_batch(gpu, cb, program, at(table), jobs.len() as u32);
            full_barrier(gpu, cb);
        })
        .unwrap();
        assert_eq!(get(dst, 27), [36, 1, 0, 0, 0, 0, 0, 0, 0, 0, 6, 2, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 7, 8, 9, 0xffff_ffff]);
    }

    /// Card copies of a buffer's pages (`cache`): the GPU reads the title's
    /// bytes from the copy; CPU writes reach it before the next submission;
    /// replayed GPU copies into it reach the PC's pages too; once an
    /// unordered view is seen over a page, the copy goes and the GPU's
    /// writes through it are in the PC's page.
    #[test]
    fn card_copies_stay_the_titles_bytes() {
        let Some((gpu, va)) = title_memory("card_copies_stay_the_titles_bytes", 1 << 20) else { return };
        if crate::dirty::available().is_err() {
            xl_vk::skip_test("card_copies_stay_the_titles_bytes", "no kernel write tracking");
            return;
        }
        super::super::cache::force_on();
        let buffer = va; // 256 KiB, read only
        let other = va + (512 << 10); // not a buffer: the PC's pages
        put(buffer, &(0..65536u32).collect::<Vec<_>>());
        super::super::cache::buffer_made(buffer, 256 << 10, 0, 1);
        let copy = |dst: u64, src: u64, len: u64| {
            let list = Recording { cmds: vec![Cmd::CopyMemory { dst, src, len }], pipeline: 0 };
            run(gpu, &[&list]).unwrap();
            wait_for(gpu, SUBMITTED.load(std::sync::atomic::Ordering::Acquire));
        };
        // The first submission copies the pages; the GPU reads them.
        copy(other, buffer + 0x100, 16);
        assert!(super::super::cache::copied(buffer), "the buffer's first page is on the card");
        copy(other, buffer + 0x100, 16);
        assert_eq!(get(other, 4), [0x40, 0x41, 0x42, 0x43], "read from the copy");
        // A CPU write reaches the copy before the next submission reads it.
        put(buffer + 0x100, &[7, 8, 9, 10]);
        copy(other + 0x40, buffer + 0x100, 16);
        assert_eq!(get(other + 0x40, 4), [7, 8, 9, 10], "a CPU write copied up");
        // A replayed GPU copy into the buffer lands in the PC's page, and
        // the GPU reads it back from the card.
        put(other + 0x80, &[0xa1, 0xa2]);
        copy(buffer + 0x2000, other + 0x80, 8);
        assert_eq!(get(buffer + 0x2000, 2), [0xa1, 0xa2], "the GPU's copy in the PC's page");
        copy(other + 0xc0, buffer + 0x2000, 8);
        assert_eq!(get(other + 0xc0, 2), [0xa1, 0xa2], "and on the card");
        // An unordered view over the first page: written back, given up.
        super::super::cache::unordered_seen(buffer, 0x1000);
        copy(other + 0x100, buffer + 0x100, 4);
        copy(other + 0x100, buffer + 0x100, 4);
        assert!(!super::super::cache::copied(buffer), "given up");
        assert_eq!(get(buffer + 0x100, 4), [7, 8, 9, 10], "the PC's page as it was");
        assert!(super::super::cache::copied(buffer + 0x10000), "the buffer's other pages stay");
    }

    /// Card copies with a part recorded ahead (`XEL_VK_OVERLAP`): the
    /// part copies up the CPU's writes it sees, but is submitted only
    /// later; a submission made meanwhile copies them up too, and reads
    /// the bytes the CPU wrote, not the card's stale copy.
    #[test]
    fn card_copies_see_cpu_writes_while_a_part_is_held() {
        let Some((gpu, va)) = title_memory("card_copies_see_cpu_writes_while_a_part_is_held", 1 << 20) else { return };
        if crate::dirty::available().is_err() {
            xl_vk::skip_test("card_copies_see_cpu_writes_while_a_part_is_held", "no kernel write tracking");
            return;
        }
        super::super::cache::force_on();
        let buffer = va;
        let other = va + (512 << 10);
        put(buffer, &(0..16384u32).collect::<Vec<_>>());
        super::super::cache::buffer_made(buffer, 64 << 10, 0, 1);
        let copy = |dst: u64, src: u64, len: u64| {
            let list = Recording { cmds: vec![Cmd::CopyMemory { dst, src, len }], pipeline: 0 };
            run(gpu, &[&list]).unwrap();
            wait_for(gpu, SUBMITTED.load(std::sync::atomic::Ordering::Acquire));
        };
        copy(other, buffer + 0x100, 16);
        assert!(super::super::cache::copied(buffer), "the page is on the card");
        put(buffer + 0x100, &[7, 8, 9, 10]);
        // A part recorded ahead (another queue's), not submitted yet.
        let ahead = Recording { cmds: vec![Cmd::Write { address: other + 0x200, value: 1, bytes: 4 }], pipeline: 0 };
        let Some(held) = prepare(gpu, &[&ahead], (0, 0)).unwrap() else {
            xl_vk::skip_test("card_copies_see_cpu_writes_while_a_part_is_held", "no room to hold a part");
            return;
        };
        copy(other + 0x40, buffer + 0x100, 16);
        assert_eq!(get(other + 0x40, 4), [7, 8, 9, 10], "the CPU's write, though the held part took it first");
        submit_held(gpu, held).unwrap();
        wait_for(gpu, submitted());
        assert_eq!(get(other + 0x200, 1), [1]);
    }

    /// The graphics heap on the card (`XEL_HEAP_FEED=1`, `crate::heapfeed`):
    /// an upload-heap buffer there is copied (one elsewhere is not); the
    /// GPU reads the copy, and CPU writes reach it before the next
    /// submission.
    #[test]
    fn the_graphics_heap_is_fed_to_the_card() {
        let name = "the_graphics_heap_is_fed_to_the_card";
        let Some((gpu, va)) = title_memory(name, 1 << 20) else { return };
        if crate::dirty::available().is_err() {
            xl_vk::skip_test(name, "no kernel write tracking");
            return;
        }
        crate::heapfeed::force_on();
        let (heap, other, outside) = (va, va + (512 << 10), va + (256 << 10));
        // The title's graphics heap: XMem of attributes 0x27.
        xl_nt::um::note_origin(heap as usize, 256 << 10, "XMemVirtualAlloc", crate::heapfeed::GRAPHICS_HEAP, 4);
        put(heap, &(0..16384u32).collect::<Vec<_>>());
        // Upload heap (kind 2): copied in the graphics heap, not outside it.
        super::super::cache::buffer_made(heap, 64 << 10, 0, 2);
        super::super::cache::buffer_made(outside, 64 << 10, 0, 2);
        let copy = |dst: u64, src: u64, len: u64| {
            let list = Recording { cmds: vec![Cmd::CopyMemory { dst, src, len }], pipeline: 0 };
            run(gpu, &[&list]).unwrap();
            wait_for(gpu, SUBMITTED.load(std::sync::atomic::Ordering::Acquire));
        };
        copy(other, heap + 0x100, 16);
        assert!(super::super::cache::copied(heap), "the heap's page is on the card");
        assert!(!super::super::cache::copied(outside), "an upload buffer outside it is not");
        copy(other, heap + 0x100, 16);
        assert_eq!(get(other, 4), [0x40, 0x41, 0x42, 0x43], "read from the copy");
        put(heap + 0x100, &[5, 6, 7, 8]);
        copy(other + 0x40, heap + 0x100, 16);
        assert_eq!(get(other + 0x40, 4), [5, 6, 7, 8], "a CPU write copied up");
        super::super::cache::buffer_gone(heap, 64 << 10, 0, 2);
        super::super::cache::buffer_gone(outside, 64 << 10, 0, 2);
        copy(other, heap + 0x100, 4);
    }

    /// What keeping the graphics heap on the card costs a submission
    /// (`XEL_HEAP_FEED=1`): a 64 MiB upload-heap buffer in it, the CPU
    /// writing 0-32 MB of it between submissions (a page of writes each
    /// 64 KiB stride), each written page found and copied up before the
    /// next one. Against `reads_from_title_memory_against_the_card` (what
    /// shaders gain reading the card's copy). A measurement:
    /// `cargo test --release -p xl-gpu graphics_heap_feed_cost -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn graphics_heap_feed_cost() {
        let name = "graphics_heap_feed_cost";
        let Some((gpu, va)) = title_memory(name, 80 << 20) else { return };
        if crate::dirty::available().is_err() {
            return xl_vk::skip_test(name, "no kernel write tracking");
        }
        crate::heapfeed::force_on();
        let (heap, other, size) = (va, va + (64 << 20), 64u64 << 20);
        xl_nt::um::note_origin(heap as usize, size as usize, "XMemVirtualAlloc", crate::heapfeed::GRAPHICS_HEAP, 4);
        super::super::cache::buffer_made(heap, size, 0, 2);
        let submit = || {
            let list = Recording { cmds: vec![Cmd::CopyMemory { dst: other, src: heap + 0x100, len: 16 }], pipeline: 0 };
            run(gpu, &[&list]).unwrap();
            wait_for(gpu, SUBMITTED.load(std::sync::atomic::Ordering::Acquire));
        };
        // Every page copied before the timings.
        for _ in 0..(size / (64 << 10) / 4096 + 4) {
            submit();
        }
        let page = 64u64 << 10;
        for mb in [0u64, 1, 8, 32] {
            let pages = (mb << 20) / page;
            let frames = 20;
            let updated = super::super::cache::UPDATED_BYTES.load(std::sync::atomic::Ordering::Relaxed);
            let mut ms = Vec::new();
            for f in 0..frames {
                for p in 0..pages {
                    // SAFETY: the buffer's committed title memory.
                    unsafe { std::ptr::write_bytes((heap + (p * 2 % (size / page)) * page) as *mut u8, f as u8, page as usize) };
                }
                let t = std::time::Instant::now();
                submit();
                ms.push(t.elapsed().as_secs_f64() * 1e3);
            }
            ms.sort_by(f64::total_cmp);
            let up = super::super::cache::UPDATED_BYTES.load(std::sync::atomic::Ordering::Relaxed) - updated;
            eprintln!("{name}: {mb:2} MB written a frame: submission and wait {:.2} ms (median of {frames}), {:.1} MB copied up a frame", ms[frames / 2], up as f64 / 1e6 / f64::from(frames as u32));
        }
        super::super::cache::buffer_gone(heap, size, 0, 2);
    }

    /// How fast shaders read title memory (system memory over the bus,
    /// udmabuf) against the card's own: the clamp program reading 1M
    /// records densely and 4 KiB apart, 10 passes each. A measurement, not
    /// a check: `cargo test --release -p xl-gpu reads_from -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn reads_from_title_memory_against_the_card() {
        const N: u32 = 1 << 20;
        let Some((gpu, va)) = title_memory("reads_from_title_memory_against_the_card", 1 << 30) else { return };
        let Some(program) = clamp_pipeline(gpu) else { panic!("no clamp program") };
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let card = gpu.host_buffer_in(1 << 30, usage, true).unwrap();
        let out = gpu.host_buffer_in(u64::from(N) * 16, usage, true).unwrap();
        // SAFETY: our buffers.
        let address = |b: &xl_vk::HostBuffer| unsafe { gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b.buffer)) };
        // Records of a small draw everywhere (nothing clamped to zero).
        // SAFETY: committed title memory and our mapping, 1 GiB each.
        unsafe {
            let words = std::slice::from_raw_parts_mut(va as *mut u32, 1 << 28);
            words.iter_mut().enumerate().for_each(|(i, w)| *w = (i % 4) as u32 + 1);
            std::ptr::copy_nonoverlapping(va as *const u8, card.ptr, 1 << 30);
        }
        // The same title memory once the card has copies of it (`cache`).
        super::super::cache::force_on();
        super::super::cache::buffer_made(va, 1 << 30, 0, 1);
        for _ in 0..8 {
            super::super::cache::prepare(gpu);
        }
        let title = crate::vk_memory::gpu_address(va as usize).unwrap();
        for stride in [16u32, 1024] {
            for (name, src) in [("title copied", title), ("card", address(&card))] {
                let c = Clamp { src, dst: address(&out), count: 0, max: N, stride, words: 4, kind: 0, groups: 65535 };
                let passes = 10;
                // A warm-up, then the passes timed.
                gpu.run_once(|cb| record_clamp(gpu, cb, program, Clamp { ..c })).unwrap();
                let start = std::time::Instant::now();
                gpu.run_once(|cb| {
                    for _ in 0..passes {
                        record_clamp(gpu, cb, program, Clamp { ..c });
                        full_barrier(gpu, cb);
                    }
                })
                .unwrap();
                let per = start.elapsed().as_secs_f64() * 1e3 / f64::from(passes);
                let touched = f64::from(N) * f64::from(if stride == 16 { 16 } else { 64 }) / 1e6;
                eprintln!("stride {stride:5} from {name:12}: {per:7.3} ms a pass, {:7.1} GB/s of the {touched:.0} MB touched", touched / per);
            }
        }
    }

    /// Submissions do not wait for the GPU: `run` returns while the work
    /// runs, a queue signal made after it is set only once the work has
    /// run (its results are in title memory when the fence says so), and
    /// signals arrive in order.
    /// A list's wait for a value not there yet holds nothing: another
    /// thread's submission (which writes the value) runs meanwhile; what
    /// follows the wait sees the value, and what came before it ran once.
    #[test]
    fn a_wait_for_a_value_lets_others_submit_the_write() {
        let Some((gpu, va)) = title_memory("a_wait_for_a_value_lets_others_submit_the_write", 1 << 16) else { return };
        put(va + 0x100, &[0, 0]);
        put(va + 0x200, &[5, 0]);
        let waiting = Recording {
            cmds: vec![
                // Before the wait: moves the 5 at 0x200 to 0x208 and
                // clears 0x200 (run twice, 0x208 would end up 0).
                Cmd::CopyMemory { dst: va + 0x208, src: va + 0x200, len: 4 },
                Cmd::Write { address: va + 0x200, value: 0, bytes: 4 },
                Cmd::WaitValue { address: va + 0x100, comparison: 7, reference: 0x77, wide: false, mask: u32::MAX },
                Cmd::CopyMemory { dst: va + 0x300, src: va + 0x100, len: 4 },
            ],
            pipeline: 0,
        };
        let writer = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(200));
            let list = Recording { cmds: vec![Cmd::Write { address: va + 0x100, value: 0x77, bytes: 4 }], pipeline: 0 };
            run(gpu, &[&list]).unwrap();
        });
        let start = std::time::Instant::now();
        run(gpu, &[&waiting]).unwrap();
        writer.join().unwrap();
        wait_for(gpu, submitted());
        assert!(start.elapsed() < VALUE_WAIT_LIMIT, "met by the other thread's submission, not given up");
        assert_eq!(get(va + 0x300, 1), [0x77], "after the wait, the value is seen");
        // Run twice, the copy before the wait would have moved the 0.
        assert_eq!(get(va + 0x208, 1), [5], "what came before the wait ran once");
    }

    /// The title's way: it submits a list that waits for a value, and only
    /// then writes the value. The submission returns at once; what is
    /// submitted and signalled after it stays behind it; once the value is
    /// written, all of it runs, in order.
    #[test]
    fn submissions_behind_a_wait_return_at_once_and_keep_order() {
        let Some((gpu, va)) = title_memory("submissions_behind_a_wait_return_at_once_and_keep_order", 1 << 16) else { return };
        put(va + 0x100, &[0, 0, 0, 0, 0, 0, 0]);
        let waiting = Recording {
            cmds: vec![
                Cmd::Write { address: va + 0x108, value: 1, bytes: 4 },
                Cmd::WaitValue { address: va + 0x100, comparison: 7, reference: 5, wide: false, mask: u32::MAX },
                Cmd::Write { address: va + 0x10c, value: 2, bytes: 4 },
            ],
            pipeline: 0,
        };
        let behind = Recording { cmds: vec![Cmd::CopyMemory { dst: va + 0x110, src: va + 0x10c, len: 4 }], pipeline: 0 };
        let mut fence = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), crate::object::S_OK);

        let start = std::time::Instant::now();
        super::super::lane::submit(gpu, 1, &[&waiting]);
        super::super::lane::submit(gpu, 1, &[&behind]);
        super::super::lane::signal(1, fence, 1);
        // The value is only written below: a submit waiting for it would
        // never return. (Not a tighter bound: tests running at once keep
        // the GPU busy, and a submit waits for a free command buffer.)
        assert!(start.elapsed() < std::time::Duration::from_secs(5), "the submitting thread is not held");
        // (Run by the lane's thread when it takes every submission.)
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while get(va + 0x108, 1) != [1] && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
        wait_for(gpu, submitted());
        assert_eq!(get(va + 0x108, 1), [1], "what came before the wait ran");
        assert_eq!(get(va + 0x10c, 2), [0, 0], "nothing after the wait ran");
        assert_eq!(crate::fence::completed(fence), 0, "the signal stays behind");
        // Another queue is not held: its signal is set (the title waits for
        // it before it writes the value).
        let mut other = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut other), crate::object::S_OK);
        super::super::lane::submit(gpu, 2, &[&Recording { cmds: vec![Cmd::Write { address: va + 0x114, value: 9, bytes: 4 }], pipeline: 0 }]);
        super::super::lane::signal(2, other, 1);
        assert_eq!(crate::fence::block_until(other, 1), crate::object::S_OK);
        assert_eq!(get(va + 0x114, 1), [9]);
        assert_eq!(crate::fence::completed(fence), 0, "the first queue's still behind");

        put(va + 0x100, &[5]);
        assert_eq!(crate::fence::block_until(fence, 1), crate::object::S_OK);
        assert_eq!(get(va + 0x10c, 2), [2, 2], "the rest, then the submission behind it");
        super::super::lane::drain();
        assert!(super::super::lane::idle());
    }

    /// `XEL_VK_OVERLAP`: what a queue holds behind a wait for a value not
    /// there yet is recorded while it waits, and still runs only once the
    /// value is there, in order: nothing after a wait runs before it (the
    /// copies after each wait read the value the CPU wrote, not what was
    /// there before), the work given behind it on the queue runs after it,
    /// and the queue's fence is set only once all of it has run.
    #[test]
    fn recorded_ahead_runs_only_after_its_waits_and_in_order() {
        let Some((gpu, va)) = title_memory("recorded_ahead_runs_only_after_its_waits_and_in_order", 1 << 16) else { return };
        tests::OVERLAP.with(|c| c.set(true));
        put(va + 0x100, &[0; 16]);
        let waiting = Recording {
            cmds: vec![
                Cmd::Write { address: va + 0x108, value: 1, bytes: 4 },
                Cmd::WaitValue { address: va + 0x100, comparison: 7, reference: 5, wide: false, mask: u32::MAX },
                Cmd::CopyMemory { dst: va + 0x10c, src: va + 0x100, len: 4 },
                Cmd::Write { address: va + 0x104, value: 2, bytes: 4 },
                Cmd::WaitValue { address: va + 0x120, comparison: 7, reference: 7, wide: false, mask: u32::MAX },
                Cmd::CopyMemory { dst: va + 0x124, src: va + 0x120, len: 4 },
            ],
            pipeline: 0,
        };
        let behind = Recording { cmds: vec![Cmd::CopyMemory { dst: va + 0x114, src: va + 0x124, len: 4 }], pipeline: 0 };
        let mut fence = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), crate::object::S_OK);
        let before = prepared();
        let queue = 0x61;
        super::super::lane::submit(gpu, queue, &[&waiting]);
        super::super::lane::submit(gpu, queue, &[&behind]);
        super::super::lane::signal(queue, fence, 1);
        tests::OVERLAP.with(|c| c.set(false));
        // Recorded while it waits: the part after the first wait, the one
        // after the second and the list behind.
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while prepared() < before + 3 && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(prepared() >= before + 3, "recorded while the queue waits");
        std::thread::sleep(std::time::Duration::from_millis(50));
        wait_for(gpu, submitted());
        assert_eq!(get(va + 0x104, 1), [0], "nothing after the first wait ran");
        assert_eq!(get(va + 0x108, 2), [1, 0], "what came before it ran");
        assert_eq!(crate::fence::completed(fence), 0, "the signal stays behind");

        put(va + 0x100, &[5]);
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while get(va + 0x104, 1) != [2] && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        wait_for(gpu, submitted());
        assert_eq!(get(va + 0x10c, 1), [5], "the copy after the wait read the value written");
        assert_eq!(get(va + 0x104, 1), [2]);
        assert_eq!(get(va + 0x124, 1), [0], "nothing after the second wait ran");
        assert_eq!(get(va + 0x114, 1), [0], "nor the list behind it");
        assert_eq!(crate::fence::completed(fence), 0, "the signal stays behind");

        put(va + 0x120, &[7]);
        assert_eq!(crate::fence::block_until(fence, 1), crate::object::S_OK);
        // The fence seen set: all the work before it has run.
        assert_eq!(get(va + 0x124, 1), [7], "after the second wait, its value");
        assert_eq!(get(va + 0x114, 1), [7], "the list behind ran after it");
        super::super::lane::drain();
    }

    /// `XEL_VK_OVERLAP`: frames as the title gives them. Frame k waits on
    /// the GPU for a value the CPU writes once frame k-1's fence is set;
    /// frame k's lists are recorded while the GPU still runs frame k-1, and
    /// frame k runs only after it. `XEL_TEST_OVERLAP_BENCH=1` times frames
    /// with and without it (recording and GPU work of some 20-40 ms each).
    #[test]
    fn frames_are_recorded_while_the_gpu_runs_the_one_before() {
        const BIG: u64 = 128 << 20;
        let bench = std::env::var("XEL_TEST_OVERLAP_BENCH").is_ok_and(|v| v == "1");
        let Some((gpu, va)) = title_memory("frames_are_recorded_while_the_gpu_runs_the_one_before", (2 * BIG + (1 << 20)) as usize) else { return };
        let small = va + 2 * BIG;
        // The frame's GPU work: copies of 128 MB; its recording: small
        // copies and barriers (only in the benchmark: a test's frames
        // record in under a millisecond).
        let frame = |k: u64, gate: u64, copies: usize, filler: usize| {
            let mut cmds = vec![Cmd::WaitValue { address: gate, comparison: 7, reference: k, wide: true, mask: u32::MAX }];
            cmds.push(Cmd::CopyMemory { dst: small + 0x100 + 8 * k, src: gate, len: 8 });
            for _ in 0..copies {
                cmds.push(Cmd::CopyMemory { dst: va + BIG, src: va, len: BIG });
                cmds.push(Cmd::Barrier);
            }
            for i in 0..filler {
                cmds.push(Cmd::CopyMemory { dst: small + 0x8000 + 64 * (i as u64 % 1024), src: small + 0x40000, len: 64 });
                cmds.push(Cmd::Barrier);
            }
            cmds.push(Cmd::Write { address: small + 0x800 + 8 * k, value: k, bytes: 8 });
            Recording { cmds, pipeline: 0 }
        };
        // Frames 1..=n on `queue`; the frame period (ms), and how many
        // frames were recorded ahead while the GPU had not run the one
        // before.
        let run_frames = |queue: usize, base: u64, n: u64, on: bool, copies: usize, filler: usize| -> (f64, u64) {
            let gate = small + base;
            put(gate, &[0, 0]);
            let mut fence = std::ptr::null();
            assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), crate::object::S_OK);
            let mut alongside = 0;
            let start = std::time::Instant::now();
            for k in 1..=n {
                let list = frame(k, gate, copies, filler);
                let before = prepared();
                tests::OVERLAP.with(|c| c.set(on));
                super::super::lane::submit(gpu, queue, &[&list]);
                super::super::lane::signal(queue, fence, k);
                tests::OVERLAP.with(|c| c.set(false));
                if on && k > 1 {
                    // Recorded while frame k-1 runs (its 2-8 copies of
                    // 128 MB take far longer than this list's recording).
                    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
                    while prepared() == before && std::time::Instant::now() < until {
                        std::thread::sleep(std::time::Duration::from_micros(200));
                    }
                    if prepared() > before && crate::fence::completed(fence) < k - 1 {
                        alongside += 1;
                    }
                }
                // The title paces by its fence: frame k goes once k-1 ran.
                if k > 1 {
                    assert_eq!(crate::fence::block_until(fence, k - 1), crate::object::S_OK);
                }
                put(gate, &[k as u32, 0]);
            }
            assert_eq!(crate::fence::block_until(fence, n), crate::object::S_OK);
            let ms = start.elapsed().as_secs_f64() * 1e3 / n as f64;
            for k in 1..=n {
                assert_eq!(get(small + 0x100 + 8 * k, 1), [k as u32], "frame {k} ran after its value was written");
                assert_eq!(get(small + 0x800 + 8 * k, 1), [k as u32], "frame {k} ran");
            }
            (ms, alongside)
        };
        let (_, alongside) = run_frames(0x71, 0x10, 4, true, 8, 0);
        assert!(alongside >= 1, "a frame was recorded while the GPU ran the one before ({alongside} of 3)");
        super::super::lane::drain();
        if bench {
            // Comparable sizes: the GPU work and the recording of a frame.
            for (copies, filler) in [(2, 20_000), (4, 20_000), (2, 40_000), (6, 40_000)] {
                // A frame alone: its recording, then the GPU's run of it.
                put(small + 0x40, &[9, 0]);
                let list = frame(1, small + 0x40, copies, filler);
                wait_for(gpu, submitted());
                let t = std::time::Instant::now();
                let held = prepare(gpu, &[&list], (0, 0)).unwrap().expect("room to record ahead");
                let record = t.elapsed().as_secs_f64() * 1e3;
                let t = std::time::Instant::now();
                submit_held(gpu, held).unwrap();
                wait_for(gpu, submitted());
                let run = t.elapsed().as_secs_f64() * 1e3;
                let (off, _) = run_frames(0x72, 0x20, 6, false, copies, filler);
                let (on, n) = run_frames(0x73, 0x30, 6, true, copies, filler);
                eprintln!("overlap bench: {copies} copies of 128 MB, {filler} small copies a frame (recording {record:.1} ms, GPU {run:.1} ms): {off:.1} ms a frame without, {on:.1} ms with ({n} of 5 frames recorded alongside)");
            }
        }
    }

    /// A window of one 64 KiB page over two physical pages of the title's,
    /// the first mapped there; each page's words say which it is (1, 2).
    fn page_window() -> (u64, [u32; 2]) {
        let pages = um::alloc_physical(2).expect("two physical pages");
        for (k, &p) in pages.iter().enumerate() {
            let at = um::page_ptr(p).expect("our view of the page") as *mut u32;
            // SAFETY: our view of a whole page.
            unsafe { std::slice::from_raw_parts_mut(at, GRANULE / 4).fill(k as u32 + 1) };
        }
        let win = um::reserve(0, GRANULE, GRANULE, um::HIGH, SPACE.1, 0x04, um::Kind::Physical).expect("a window");
        assert!(um::map_physical(win, &[Some(pages[0])], 4));
        (win as u64, [pages[0], pages[1]])
    }

    /// Word `at` of physical page `page` (whatever maps it).
    fn page_word(page: u32, at: usize) -> u32 {
        // SAFETY: our view of a whole page.
        unsafe { *(um::page_ptr(page).unwrap() as *const u32).add(at / 4) }
    }

    /// One page move as `CopyPageMappings` makes it ([`lane::remap`]): the
    /// window shows `page`; what the GPU reached and what was submitted
    /// when the CPU's pages moved go to `seen`.
    fn move_window(gpu: &'static Gpu, queue: usize, win: u64, page: u32, seen: std::sync::Arc<Mutex<Option<(u64, u64)>>>) {
        super::super::lane::remap(
            gpu,
            queue,
            vec![(win, GRANULE as u64)],
            Box::new(move || {
                *seen.lock().unwrap() = Some((completed(gpu), submitted()));
                let (done, runs) = crate::vk_memory::binds_of(|| um::map_physical(win as usize, &[Some(page)], 4));
                assert!(done);
                runs
            }),
        );
    }

    /// GPU work that takes a while (copies of `BIG` bytes back and forth).
    fn slow_work(va: u64, big: u64, copies: usize) -> Vec<Cmd> {
        let mut cmds = Vec::new();
        for _ in 0..copies {
            cmds.push(Cmd::CopyMemory { dst: va + big, src: va, len: big });
            cmds.push(Cmd::Barrier);
        }
        cmds
    }

    /// `CopyPageMappings` without a wait (`lane::remap`): the lane does
    /// not wait for the GPU, and still the queue's work before the move
    /// reads and writes the pages that were there (though it runs on the
    /// GPU after the CPU's pages moved), and the work after it the new
    /// ones. `XEL_TEST_BREAK_PAGEMAP=1` (the moves made at the call, out of
    /// the queue's order) makes it fail.
    #[test]
    fn page_moves_are_ordered_on_the_gpu_without_holding_the_lane() {
        const BIG: u64 = 64 << 20;
        let Some((gpu, va)) = title_memory("page_moves_are_ordered_on_the_gpu_without_holding_the_lane", (2 * BIG + (1 << 20)) as usize) else { return };
        let small = va + 2 * BIG;
        let mut not_waited = 0;
        for round in 0..4u64 {
            let (win, pages) = page_window();
            let out = small + 0x1000 * round;
            // Before: long work, then the window read (old page: 1s) and
            // written (into the old page).
            // Odd rounds: the work before is held in the lane behind a value
            // the CPU writes only after the move was given.
            let held = round % 2 == 1;
            let gate = out + 0x800;
            put(gate, &[0]);
            let mut cmds = if held { vec![Cmd::WaitValue { address: gate, comparison: 7, reference: 3, wide: false, mask: u32::MAX }] } else { Vec::new() };
            cmds.extend(slow_work(va, BIG, 8));
            cmds.push(Cmd::CopyMemory { dst: out, src: win + 0x100, len: 16 });
            cmds.push(Cmd::Write { address: win + 0x40, value: 0xaa, bytes: 4 });
            let before = Recording { cmds, pipeline: 0 };
            // After: the window read (new page: 2s) and written (new page).
            let after = Recording {
                cmds: vec![Cmd::CopyMemory { dst: out + 0x100, src: win + 0x100, len: 16 }, Cmd::Write { address: win + 0x44, value: 0xbb, bytes: 4 }],
                pipeline: 0,
            };
            let queue = 0x81 + round as usize;
            let seen = std::sync::Arc::new(Mutex::new(None));
            super::super::lane::submit(gpu, queue, &[&before]);
            let before_value = submitted();
            move_window(gpu, queue, win, pages[1], seen.clone());
            super::super::lane::submit(gpu, queue, &[&after]);
            let mut early = false;
            if held {
                std::thread::sleep(std::time::Duration::from_millis(20));
                early = seen.lock().unwrap().is_some();
                put(gate, &[3]);
            }
            super::super::lane::drain();
            wait_for(gpu, submitted());
            assert_eq!(get(out, 4), [1; 4], "round {round}: the work before the move read the page that was there");
            assert_eq!(get(out + 0x100, 4), [2; 4], "round {round}: the work after it read the page moved in");
            assert_eq!(page_word(pages[0], 0x40), 0xaa, "round {round}: the work before wrote the old page");
            assert_eq!(page_word(pages[1], 0x40), 2, "round {round}: not the new one");
            assert_eq!(page_word(pages[1], 0x44), 0xbb, "round {round}: the work after wrote the new page");
            assert_eq!(page_word(pages[0], 0x44), 1, "round {round}: not the old one");
            assert!(!early, "round {round}: the move waited for the work before it to be given to the GPU");
            let (reached, given) = seen.lock().unwrap().expect("the move ran");
            assert!(given >= before_value, "the move came after the work before it was submitted");
            if reached < before_value {
                not_waited += 1;
            }
            um::free_physical(&pages);
        }
        assert!(not_waited >= 1, "the CPU's pages moved while the GPU still ran the work before ({not_waited} of 4)");
    }

    /// `XEL_VK_OVERLAP` past a page move: once the move has run (without
    /// waiting for the GPU), the queue's lists after it that wait for a
    /// value are recorded ahead while the GPU still runs the work before
    /// the move, and read the page moved in.
    #[test]
    fn lists_after_a_page_move_are_recorded_ahead_and_see_the_new_page() {
        const BIG: u64 = 64 << 20;
        let Some((gpu, va)) = title_memory("lists_after_a_page_move_are_recorded_ahead_and_see_the_new_page", (2 * BIG + (1 << 20)) as usize) else { return };
        let small = va + 2 * BIG;
        let mut alongside = 0;
        for round in 0..3u64 {
            let (win, pages) = page_window();
            let out = small + 0x1000 * round;
            let gate = out + 0x800;
            put(gate, &[0]);
            let mut cmds = slow_work(va, BIG, 8);
            cmds.push(Cmd::CopyMemory { dst: out, src: win + 0x100, len: 16 });
            let before = Recording { cmds, pipeline: 0 };
            let after = Recording {
                cmds: vec![
                    Cmd::WaitValue { address: gate, comparison: 7, reference: 3, wide: false, mask: u32::MAX },
                    Cmd::CopyMemory { dst: out + 0x100, src: win + 0x100, len: 16 },
                    Cmd::Write { address: win + 0x48, value: 0xcc, bytes: 4 },
                ],
                pipeline: 0,
            };
            let queue = 0x91 + round as usize;
            let seen = std::sync::Arc::new(Mutex::new(None));
            let prepared_before = prepared();
            super::super::lane::submit(gpu, queue, &[&before]);
            let before_value = submitted();
            move_window(gpu, queue, win, pages[1], seen.clone());
            tests::OVERLAP.with(|c| c.set(true));
            super::super::lane::submit(gpu, queue, &[&after]);
            tests::OVERLAP.with(|c| c.set(false));
            let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while prepared() == prepared_before && std::time::Instant::now() < until {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            if prepared() > prepared_before && completed(gpu) < before_value {
                alongside += 1;
            }
            assert_eq!(get(out + 0x100, 4), [0; 4], "round {round}: nothing after the wait ran");
            put(gate, &[3]);
            super::super::lane::drain();
            wait_for(gpu, submitted());
            assert!(seen.lock().unwrap().is_some());
            assert_eq!(get(out, 4), [1; 4], "round {round}: the work before the move read the old page");
            assert_eq!(get(out + 0x100, 4), [2; 4], "round {round}: the list recorded ahead read the new page");
            assert_eq!(page_word(pages[1], 0x48), 0xcc, "round {round}: and wrote it");
            assert_eq!(page_word(pages[0], 0x48), 1, "round {round}: not the old one");
            um::free_physical(&pages);
        }
        assert!(alongside >= 1, "a list after a page move was recorded while the GPU ran the work before it ({alongside} of 3)");
    }

    /// A value the GPU writes (`Cmd::Write`) in work before a page move
    /// goes to the page that was there: a list after the move waiting for
    /// that value at the address is not let through by the write's order
    /// ([`met_by_order`]); it waits until the page moved in holds it.
    #[test]
    fn a_value_written_before_a_page_move_does_not_meet_a_wait_after_it() {
        const BIG: u64 = 64 << 20;
        let Some((gpu, va)) = title_memory("a_value_written_before_a_page_move_does_not_meet_a_wait_after_it", (2 * BIG + (1 << 20)) as usize) else { return };
        let small = va + 2 * BIG;
        for round in 0..2u64 {
            let (win, pages) = page_window();
            let out = small + 0x1000 * round;
            put(out, &[0]);
            let mut cmds = slow_work(va, BIG, 8);
            cmds.push(Cmd::Write { address: win + 0x50, value: 7, bytes: 4 });
            let before = Recording { cmds, pipeline: 0 };
            let queue = 0xc1 + 2 * round as usize;
            super::super::lane::submit(gpu, queue, &[&before]);
            move_window(gpu, queue, win, pages[1], std::sync::Arc::new(Mutex::new(None)));
            super::super::lane::drain();
            // Another queue, after the move: waits for the 7 at the address.
            let waiting = Recording {
                cmds: vec![Cmd::WaitValue { address: win + 0x50, comparison: 3, reference: 7, wide: false, mask: u32::MAX }, Cmd::Write { address: out, value: 1, bytes: 4 }],
                pipeline: 0,
            };
            super::super::lane::submit(gpu, queue + 1, &[&waiting]);
            wait_for(gpu, submitted());
            std::thread::sleep(std::time::Duration::from_millis(20));
            wait_for(gpu, submitted());
            assert_eq!(page_word(pages[0], 0x50), 7, "round {round}: the value went to the page that was there");
            assert_eq!(get(out, 1), [0], "round {round}: the wait after the move is not met by it");
            put(win + 0x50, &[7]);
            super::super::lane::drain();
            wait_for(gpu, submitted());
            assert_eq!(get(out, 1), [1], "round {round}: met once the page moved in holds it");
            um::free_physical(&pages);
        }
    }

    /// The lane's time per page move with the GPU busy (some 50-100 ms of
    /// copies before it), waiting for the GPU (`XEL_VK_PAGEMAP_WAIT=full`,
    /// `lane::call`) and not (`lane::remap`). `XEL_TEST_PAGEMAP_BENCH=1`.
    #[test]
    fn page_move_bench() {
        if !std::env::var("XEL_TEST_PAGEMAP_BENCH").is_ok_and(|v| v == "1") {
            return;
        }
        const BIG: u64 = 64 << 20;
        let Some((gpu, va)) = title_memory("page_move_bench", (2 * BIG + (1 << 20)) as usize) else { return };
        for full in [true, false, true, false] {
            let mut took = Vec::new();
            for round in 0..5 {
                let (win, pages) = page_window();
                let before = Recording { cmds: slow_work(va, BIG, 8), pipeline: 0 };
                let queue = 0xa1 + round;
                super::super::lane::drain();
                wait_for(gpu, submitted());
                let (n0, t0, _) = super::super::lane::page_moves_took();
                super::super::lane::submit(gpu, queue, &[&before]);
                let gpu_from = std::time::Instant::now();
                if full {
                    let p = pages[1];
                    super::super::lane::call(gpu, queue, Box::new(move || assert!(um::map_physical(win as usize, &[Some(p)], 4))));
                } else {
                    move_window(gpu, queue, win, pages[1], std::sync::Arc::new(Mutex::new(None)));
                }
                super::super::lane::drain();
                let (n1, t1, _) = super::super::lane::page_moves_took();
                wait_for(gpu, submitted());
                let gpu_ms = gpu_from.elapsed().as_secs_f64() * 1e3;
                assert!(n1 > n0);
                took.push(((t1 - t0).as_secs_f64() * 1e3, gpu_ms));
                um::free_physical(&pages);
            }
            let mean = took.iter().map(|t| t.0).sum::<f64>() / took.len() as f64;
            let gpu_mean = took.iter().map(|t| t.1).sum::<f64>() / took.len() as f64;
            eprintln!(
                "page move bench: {}: lane held {mean:.3} ms a move (each: {:?}), GPU work before it {gpu_mean:.1} ms",
                if full { "full wait" } else { "on the GPU's timeline" },
                took.iter().map(|t| format!("{:.3}", t.0)).collect::<Vec<_>>()
            );
        }
    }

    /// A queue operation done on the CPU (the title's page moves) waits
    /// for the queue's work before it, without holding the caller, and the
    /// queue's work after it waits for it.
    #[test]
    fn a_page_move_runs_between_the_work_before_and_after_it() {
        let Some((gpu, va)) = title_memory("a_page_move_runs_between_the_work_before_and_after_it", 1 << 16) else { return };
        put(va + 0x200, &[0, 0, 0, 0, 0, 0]);
        // Queue 3: a write, then a wait for a value not there yet, then a write.
        let before = Recording {
            cmds: vec![
                Cmd::WaitValue { address: va + 0x200, comparison: 7, reference: 5, wide: false, mask: u32::MAX },
                Cmd::Write { address: va + 0x204, value: 7, bytes: 4 },
            ],
            pipeline: 0,
        };
        // After the move: copies what the move left at 0x208.
        let after = Recording { cmds: vec![Cmd::CopyMemory { dst: va + 0x20c, src: va + 0x208, len: 4 }], pipeline: 0 };
        let seen = std::sync::Arc::new(std::sync::Mutex::new(None));
        let start = std::time::Instant::now();
        super::super::lane::submit(gpu, 3, &[&before]);
        let (s, at) = (seen.clone(), va);
        super::super::lane::call(
            gpu,
            3,
            Box::new(move || {
                // What the work before it wrote, then the move's own change.
                *s.lock().unwrap() = Some(get(at + 0x204, 1)[0]);
                put(at + 0x208, &[9]);
            }),
        );
        super::super::lane::submit(gpu, 3, &[&after]);
        assert!(start.elapsed() < std::time::Duration::from_secs(5), "the caller is not held");
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert_eq!(*seen.lock().unwrap(), None, "not before the work queued ahead of it");
        put(va + 0x200, &[5]);
        super::super::lane::drain();
        wait_for(gpu, submitted());
        assert_eq!(*seen.lock().unwrap(), Some(7), "after the work before it had run");
        assert_eq!(get(va + 0x20c, 1), [9], "the work after it saw the move");
    }

    /// Work recorded ahead (a texture upload, from a staging buffer) goes
    /// out with the next submission, in front of its lists, without a wait;
    /// the staging buffer lives until it has run; a later submission's
    /// work sees what it wrote.
    #[test]
    fn work_ahead_goes_first_in_the_next_submission() {
        let Some((gpu, va)) = title_memory("work_ahead_goes_first_in_the_next_submission", 1 << 20) else { return };
        let space = crate::vk_memory::space().expect("space");
        let host = gpu.host_buffer(4096, vk::BufferUsageFlags::TRANSFER_SRC).expect("staging");
        // SAFETY: our mapping, 4096 bytes.
        unsafe { std::ptr::write_bytes(host.ptr, 0x3c, 4096) };
        let (dst, off) = space.at(va - xl_nt::um::SPACE.0 as u64);
        let src = host.buffer;
        super::super::ahead::record(
            gpu,
            // SAFETY: a copy between our buffers.
            |cb| unsafe { gpu.device.cmd_copy_buffer(cb, src, dst, &[vk::BufferCopy { src_offset: 0, dst_offset: off, size: 4096 }]) },
            Some(host),
        )
        .unwrap();
        // The list copies what the upload wrote: it must run after it.
        let list = Recording { cmds: vec![Cmd::CopyMemory { dst: va + 8192, src: va, len: 4096 }], pipeline: 0 };
        run(gpu, &[&list]).unwrap();
        wait_for(gpu, submitted());
        assert_eq!(get(va + 8192, 2), [0x3c3c_3c3c; 2]);
        assert_eq!(get(va + 8192 + 4092, 1), [0x3c3c_3c3c]);
        // The staging buffer is freed by a later batch, once run.
        super::super::ahead::record(gpu, |_| {}, None).unwrap();
        run(gpu, &[]).unwrap();
        wait_for(gpu, submitted());
    }

    #[test]
    fn submissions_run_behind_and_signals_wait_for_them() {
        const BIG: u64 = 256 << 20;
        let Some((gpu, va)) = title_memory("submissions_run_behind_and_signals_wait_for_them", (2 * BIG) as usize) else { return };
        // SAFETY: committed read-write title memory.
        unsafe { std::ptr::write_bytes(va as *mut u8, 0x5a, BIG as usize) };
        let mut cmds = Vec::new();
        for _ in 0..16 {
            cmds.push(Cmd::CopyMemory { dst: va + BIG, src: va, len: BIG });
            cmds.push(Cmd::Barrier);
        }
        cmds.push(Cmd::Write { address: va + BIG + BIG - 8, value: 0x600d, bytes: 8 });
        let list = Recording { cmds, pipeline: 0 };
        let mut fence = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), crate::object::S_OK);

        run(gpu, &[&list]).unwrap();
        let mine = submitted();
        assert!(completed(gpu) < mine, "run returned before the GPU ran it (16 copies of 256 MB)");
        crate::vk::completion::signal(fence, 1);
        assert_eq!(crate::fence::completed(fence), 0, "the signal waits for the work");
        assert!(crate::vk::completion::waiting() >= 1);
        crate::vk::completion::signal(fence, 2);

        assert_eq!(crate::fence::block_until(fence, 1), crate::object::S_OK);
        assert!(completed(gpu) >= mine, "the fence is set only after the work ran");
        assert_eq!(get(va + BIG + BIG - 8, 2), [0x600d, 0]);
        assert_eq!(get(va + BIG, 4), [0x5a5a_5a5a; 4]);
        assert_eq!(crate::fence::block_until(fence, 2), crate::object::S_OK);
        assert_eq!(crate::fence::completed(fence), 2, "in order: 2 is not overwritten by 1");

        // A signal after all of it is set too (at once when nothing is in
        // flight; tests running at once may have work in flight, so it is
        // waited for).
        wait_for(gpu, submitted());
        crate::vk::completion::signal(fence, 3);
        assert_eq!(crate::fence::block_until(fence, 3), crate::object::S_OK);
        assert_eq!(crate::fence::completed(fence), 3);
    }

    /// Title memory laid over the end of a 2 GiB piece of the space (at
    /// 80 GiB into it): copies and writes through the replay land on both
    /// sides, a copy whose source and destination both cross it included.
    #[test]
    fn replay_works_across_the_end_of_a_piece() {
        let name = "replay_works_across_the_end_of_a_piece";
        let Some((gpu, _)) = title_memory(name, 1 << 16) else { return };
        let piece = xl_vk::space::PIECE as usize;
        let end = SPACE.0 + 40 * piece;
        let Some(va) = um::reserve(end - 4 * GRANULE, 8 * GRANULE, GRANULE, 0, SPACE.1, 0x04, um::Kind::Private) else {
            return xl_vk::skip_test(name, "the range at 80 GiB is taken");
        };
        assert_eq!(va, end - 4 * GRANULE);
        assert!(um::commit(va, 8 * GRANULE, 0x04));
        let va = va as u64;
        let end = end as u64;
        let words: Vec<u32> = (0..2048u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
        // 8 KiB starting 4 KiB before the end: half on each side.
        put(end - 4096, &words);
        let list = Recording {
            cmds: vec![
                Cmd::CopyMemory { dst: end - 2 * GRANULE as u64 - 4096, src: end - 4096, len: 8192 },
                // From the first copy's result (not overlapping) onto the end.
                Cmd::CopyMemory { dst: end - 1000, src: end - 2 * GRANULE as u64 - 4096, len: 8192 },
                Cmd::Write { address: end - 4, value: 0x1111_2222_3333_4444, bytes: 8 },
            ],
            pipeline: 0,
        };
        let _ = va;
        run(gpu, &[&list]).unwrap();
        wait_for(gpu, submitted());
        assert_eq!(get(end - 2 * GRANULE as u64 - 4096, 2048), words, "a source across the end");
        // The second copy's destination crosses too (its source is the
        // first's result: the barrier between them holds); the write after
        // it takes the 8 bytes around the end.
        let mut want = words.clone();
        let w = (1000 - 4) / 4;
        want[w] = 0x3333_4444;
        want[w + 1] = 0x1111_2222;
        assert_eq!(get(end - 1000, 2048), want, "both sides across the end, then the write over it");
    }

    /// A texture copy's rows go together while they fit in a piece; a row
    /// over a piece's end is cut between elements, or read whole when the
    /// end falls inside one; slices are cut on their own.
    #[test]
    fn texture_rows_are_cut_where_pieces_end() {
        let part = |at, z, row, rows, x, whole| RowPart { at, z, row, rows, x, whole };
        // 16-byte rows 30 bytes apart from 90, pieces of 100: the first row
        // crosses inside an element (8 bytes: 10 before the end).
        assert_eq!(row_parts(100, 90, 0, 1, 30, 4, 2, 8), [part(90, 0, 0, 1, (0, 2), true), part(120, 0, 1, 3, (0, 2), false)]);
        // 5-byte elements: the end falls between the second and the third.
        assert_eq!(
            row_parts(100, 90, 0, 1, 40, 2, 4, 5),
            [part(90, 0, 0, 1, (0, 2), false), part(100, 0, 0, 1, (2, 4), false), part(130, 0, 1, 1, (0, 4), false)]
        );
        // Two slices, each in one piece.
        assert_eq!(row_parts(100_000, 0, 1000, 2, 10, 3, 1, 4), [part(0, 0, 0, 3, (0, 1), false), part(1000, 1, 0, 3, (0, 1), false)]);
    }

    /// Same kind after same kind relies on the title's barriers; a change
    /// of kind and every transfer get one; nothing before the first work;
    /// `full` puts one before everything after work.
    #[test]
    fn dispatch_runs_end_at_barriers_and_other_work() {
        let ind = |kind| Cmd::Indirect { kind, stride: 12, max: 1, args: 0x1000, count: 0 };
        let cmds = [
            ind(2),
            Cmd::Dispatch(1, 1, 1),
            ind(2),
            Cmd::Pipeline(0),
            ind(2),
            Cmd::Barrier,
            ind(2),
            Cmd::Draw { vertices: 3, instances: 1, first: 0, first_instance: 0 },
            ind(2),
            ind(0),
        ];
        assert_eq!(dispatch_run_end(&cmds, 0), 5, "state does not end a run; the title's barrier does");
        assert_eq!(dispatch_run_end(&cmds, 6), 7, "a draw ends it");
        assert_eq!(dispatch_run_end(&cmds, 8), 9, "an indirect draw ends it");
        assert_eq!(dispatch_run_end(&cmds[..9], 8), 9, "the list's end ends it");
    }

    #[test]
    fn barriers_go_where_titles_leave_them_out() {
        use Work::*;
        for next in [Compute, Graphics, Transfer] {
            assert!(!needs_barrier(false, None, next));
            assert!(!needs_barrier(true, None, next));
        }
        assert!(!needs_barrier(false, Compute, Compute), "the title's barriers order dispatches");
        assert!(!needs_barrier(false, Graphics, Graphics));
        assert!(needs_barrier(false, Compute, Graphics));
        assert!(needs_barrier(false, Graphics, Compute));
        assert!(needs_barrier(false, Transfer, Compute));
        assert!(needs_barrier(false, Transfer, Transfer));
        assert!(needs_barrier(false, Compute, Transfer));
        assert!(needs_barrier(true, Compute, Compute));
    }

    /// The lists of one call go in one submission and each sees what the
    /// ones before it wrote; cut between lists (ring full), the same.
    #[test]
    fn lists_of_one_call_go_in_one_submission_and_see_each_other() {
        let Some((gpu, va)) = title_memory("lists_of_one_call_go_in_one_submission_and_see_each_other", 1 << 20) else { return };
        let lists: Vec<Recording> = (0..4u64)
            .map(|i| Recording {
                cmds: vec![
                    // Each copies what the one before wrote, then adds its own.
                    Cmd::CopyMemory { dst: va + 0x1000 * (i + 1), src: va + 0x1000 * i, len: 4 * (i + 1) },
                    Cmd::Write { address: va + 0x1000 * (i + 1) + 4 * (i + 1), value: 10 + i, bytes: 4 },
                ],
                pipeline: 0,
            })
            .collect();
        put(va, &[7]);
        let refs: Vec<&Recording> = lists.iter().collect();
        let before = SUBMITS.with(std::cell::Cell::get);
        run(gpu, &refs).unwrap();
        wait_for(gpu, submitted());
        assert_eq!(SUBMITS.with(std::cell::Cell::get) - before, 1, "one submission for the call");
        assert_eq!(get(va + 0x4000, 5), [7, 10, 11, 12, 13]);

        // With the ring full at every list: one submission each, same result.
        CUT_EACH.with(|c| c.set(true));
        put(va + 0x4000, &[0; 5]);
        let before = SUBMITS.with(std::cell::Cell::get);
        run(gpu, &refs).unwrap();
        wait_for(gpu, submitted());
        CUT_EACH.with(|c| c.set(false));
        assert_eq!(SUBMITS.with(std::cell::Cell::get) - before, 4, "cut between lists");
        assert_eq!(get(va + 0x4000, 5), [7, 10, 11, 12, 13]);
        assert!(room_for_a_list(8 << 20, 16 << 20));
        assert!(!room_for_a_list((8 << 20) + 1, 16 << 20));
    }

    /// Copies and writes in a row see each other's results with no barrier
    /// from the title, and title barriers with nothing between them record
    /// one barrier, not one each.
    #[test]
    fn transfers_in_a_row_see_each_other_and_barriers_collapse() {
        let Some((gpu, va)) = title_memory("transfers_in_a_row_see_each_other_and_barriers_collapse", 1 << 20) else { return };
        put(va, &[1, 2, 3, 4]);
        let list = Recording {
            cmds: vec![
                Cmd::Write { address: va + 0x10, value: 0xabcd, bytes: 4 },
                Cmd::CopyMemory { dst: va + 0x1000, src: va, len: 0x20 },
                Cmd::CopyMemory { dst: va + 0x2000, src: va + 0x1000, len: 0x20 },
                Cmd::CopyMemory { dst: va + 0x3000, src: va + 0x2000, len: 0x20 },
            ],
            pipeline: 0,
        };
        let before = BARRIERS.with(|b| b.get());
        run(gpu, &[&list]).unwrap();
        wait_for(gpu, submitted());
        assert_eq!(get(va + 0x3000, 5), [1, 2, 3, 4, 0xabcd]);
        assert_eq!(BARRIERS.with(|b| b.get()) - before, 3, "one between each two transfers");

        let list = Recording { cmds: vec![Cmd::Barrier, Cmd::Write { address: va, value: 9, bytes: 4 }, Cmd::Barrier, Cmd::Barrier, Cmd::Barrier], pipeline: 0 };
        let before = BARRIERS.with(|b| b.get());
        run(gpu, &[&list]).unwrap();
        wait_for(gpu, submitted());
        assert_eq!(BARRIERS.with(|b| b.get()) - before, 1, "nothing before the first; three in a row are one");
        assert_eq!(get(va, 1), [9]);
    }

    /// Indirect work whose records are not in the title's space is dropped,
    /// not executed from address 0.
    /// A run of draws for clamping ends at the first command that may
    /// write what an indirect draw reads, not at draws, state or barriers.
    #[test]
    fn a_run_of_draws_ends_where_memory_may_be_written() {
        let ind = |kind| Cmd::Indirect { kind, stride: 16, max: 1, args: 0x10, count: 0 };
        let cmds = vec![
            ind(0),
            Cmd::Pipeline(1),
            Cmd::Draw { vertices: 3, instances: 1, first: 0, first_instance: 0 },
            Cmd::Barrier,
            ind(3),
            Cmd::Dispatch(1, 1, 1),
            ind(1),
            ind(2),
            ind(0),
        ];
        assert_eq!(draw_run_end(&cmds, 0), 5, "up to the dispatch");
        assert_eq!(draw_run_end(&cmds, 6), 7, "an indirect dispatch ends it");
        assert_eq!(draw_run_end(&cmds, 8), 9, "or the list's end");
    }

    #[test]
    fn indirect_outside_the_space_is_dropped() {
        let Some((gpu, _)) = title_memory("indirect_outside_the_space_is_dropped", 1 << 16) else { return };
        let list = Recording { cmds: vec![Cmd::Indirect { kind: 2, stride: 12, max: 1, args: 0x10, count: 0 }], pipeline: 0 };
        run(gpu, &[&list]).unwrap();
        assert!(take_why().iter().any(|(w, _)| w.starts_with("indirect")));
    }

    /// A narrowed barrier's first scope is the work that ran since the last one: dispatches
    /// (and indirect arguments), graphics, copies; nothing known: everything.
    /// Every command's kinds of work ([`Ran::of`]), and what the barrier after it then waits
    /// for: state none; draws their graphics stages (attachments, indirect arguments) and
    /// ring copies; dispatches compute; indirect work its arguments at DRAW_INDIRECT and the
    /// clamp (compute); clears the attachment stages or CLEAR; copies and value writes the
    /// transfer stages; barriers and waits none; host ray-tracing structures everything.
    #[test]
    fn every_command_has_its_kinds_of_work() {
        type S = vk::PipelineStageFlags2;
        let target = Target { resource: std::ptr::null_mut(), desc: None, depth: false };
        let at = Location::Footprint { address: 0x1000, shape: (28, 4, 4, 1, 16) };
        let ind = |kind| Cmd::Indirect { kind, stride: 16, max: 1, args: 0x10, count: 0 };
        let (none, c, g, t) = (Ran::default(), Ran::COMPUTE, Ran::GRAPHICS, Ran::TRANSFER);
        let cases: Vec<(Cmd, Ran)> = vec![
            (Cmd::Pipeline(1), none),
            (Cmd::Heaps(vec![1, 2]), none),
            (Cmd::Table { compute: true, slot: 0, handle: 0 }, none),
            (Cmd::Constants { compute: false, slot: 0, offset: 0, values: vec![1] }, none),
            (Cmd::RootView { compute: true, slot: 0, address: 0 }, none),
            (Cmd::Topology(4), none),
            (Cmd::Viewports(vec![[0.0; 6]]), none),
            (Cmd::Scissors(vec![[0; 4]]), none),
            (Cmd::BlendFactor([1.0; 4]), none),
            (Cmd::StencilRef(1), none),
            (Cmd::DepthBounds(0.0, 1.0), none),
            (Cmd::QuadMask(!0), none),
            (Cmd::Index { address: 0, size: 6, format: 42 }, none),
            (Cmd::Vertex { start: 0, views: vec![(0, 0, 0)] }, none),
            (Cmd::Targets { colors: vec![Some(target)], depth: None }, none),
            (Cmd::Draw { vertices: 3, instances: 1, first: 0, first_instance: 0 }, g.with(t)),
            (Cmd::DrawIndexed { indices: 3, instances: 1, first: 0, base: 0, first_instance: 0 }, g.with(t)),
            (Cmd::Mesh(1, 1, 1), g.with(t)),
            (Cmd::Dispatch(1, 1, 1), c),
            (Cmd::DispatchThreads(64, 1, 1), c),
            (ind(0), c.with(g).with(t)),
            (ind(1), c.with(g).with(t)),
            (ind(2), c),
            (ind(3), c.with(g).with(t)),
            (Cmd::ClearColor { target: target, color: [0.0; 4], rects: vec![] }, g.with(t)),
            (Cmd::ClearDepth { target: target, flags: 1, depth: 1.0, stencil: 0, rects: vec![] }, g.with(t)),
            (Cmd::CopyMemory { dst: 0x100, src: 0x200, len: 4 }, t),
            (Cmd::Write { address: 0x100, value: 1, bytes: 4 }, t),
            (Cmd::Barrier, none),
            (Cmd::CopyTexture { dst: at, src: at, at: [0; 3], source: None }, t),
            (Cmd::CopyImage { dst: 1, src: 2 }, t),
            (Cmd::WaitValue { address: 0x100, comparison: 0, reference: 1, wide: false, mask: u32::MAX }, none),
            (Cmd::Rt(Arc::new(crate::rt::Op::Copy { dest: 0x100, source: 0x200, mode: 0 })), Ran::RT),
        ];
        for (cmd, want) in &cases {
            assert_eq!(Ran::of(cmd), *want, "{}", cmd.brief());
        }
        // What the barrier after each waits for.
        let scope = |cmd: &Cmd| Ran::of(cmd).scope().0;
        for k in 0..4 {
            assert!(scope(&ind(k)).contains(S::DRAW_INDIRECT), "indirect {k}: its arguments");
        }
        let draw = scope(&Cmd::Draw { vertices: 3, instances: 1, first: 0, first_instance: 0 });
        assert!(draw.contains(S::ALL_GRAPHICS), "attachments, shaders, indirect arguments");
        let clear = scope(&cases[24].0);
        assert!(clear.contains(S::ALL_GRAPHICS | S::ALL_TRANSFER), "attachment clears and CLEAR");
        assert!(scope(&cases[27].0).contains(S::ALL_TRANSFER), "value writes: fills");
        assert_eq!(Ran::RT.scope(), (S::ALL_COMMANDS, vk::AccessFlags2::MEMORY_WRITE), "structures: everything");
        assert_eq!(cases.len(), 33, "a case for every command (and each indirect kind)");
    }

    #[test]
    fn a_barrier_waits_for_the_work_that_ran_only() {
        let scope = |kinds: &[Work]| {
            let mut r = Ran::default();
            for &k in kinds {
                r.add(k);
            }
            r.scope()
        };
        type S = vk::PipelineStageFlags2;
        type A = vk::AccessFlags2;
        assert_eq!(scope(&[]), (S::ALL_COMMANDS, A::MEMORY_WRITE));
        assert_eq!(scope(&[Work::None]), (S::ALL_COMMANDS, A::MEMORY_WRITE));
        let (s, a) = scope(&[Work::Compute]);
        assert_eq!(s, S::COMPUTE_SHADER | S::DRAW_INDIRECT);
        assert_eq!(a, A::SHADER_WRITE);
        assert!(!a.contains(A::COLOR_ATTACHMENT_WRITE), "no colour or depth flush after dispatches");
        let (s, a) = scope(&[Work::Transfer]);
        assert_eq!((s, a), (S::ALL_TRANSFER, A::TRANSFER_WRITE));
        let (s, a) = scope(&[Work::Graphics, Work::Compute, Work::Transfer]);
        assert!(s.contains(S::ALL_GRAPHICS | S::COMPUTE_SHADER | S::ALL_TRANSFER));
        assert!(a.contains(A::MEMORY_WRITE));
    }

    /// Hazards stay ordered through narrowed barriers, on the card: copies write what a
    /// dispatch reads (write -> read), the dispatch writes what a copy reads, a second
    /// dispatch writes over the first one's output after the copy read it (write -> write and
    /// read -> write), and the copy after it sees the second. (Run with the validation layer's
    /// synchronization checks to have each hazard checked too.)
    #[test]
    fn narrowed_barriers_order_copies_and_dispatches() {
        let Some((gpu, va)) = title_memory("narrowed_barriers_order_copies_and_dispatches", 1 << 16) else { return };
        let Some(program) = clamp_pipeline(gpu) else { panic!("no clamp program") };
        let space = crate::vk_memory::space().expect("space");
        let at = |v: u64| crate::vk_memory::gpu_address(v as usize).unwrap();
        let buf = |v: u64| space.at(v - xl_nt::um::SPACE.0 as u64);
        let (staged, src, dst, copy) = (va, va + 0x1000, va + 0x2000, va + 0x3000);
        put(staged, &[4, 2, 1, 70000, 1, 1, 5, 6, 7]);
        put(src, &[0; 9]);
        put(dst, &[0xffff_ffff; 6]);
        put(copy, &[0xffff_ffff; 12]);
        let clamp = |src: u64| Clamp { src: at(src), dst: at(dst), count: 0, max: 2, stride: 12, words: 3, kind: 2, groups: 65535 };
        let copy_words = |cb: vk::CommandBuffer, from: u64, to: u64, words: u64| {
            let ((sb, so), (db, d_o)) = (buf(from), buf(to));
            // SAFETY: recording a copy inside our title memory.
            unsafe { gpu.device.cmd_copy_buffer(cb, sb, db, &[vk::BufferCopy { src_offset: so, dst_offset: d_o, size: 4 * words }]) };
        };
        let (mut copies, mut dispatches) = (Ran::default(), Ran::default());
        copies.add(Work::Transfer);
        dispatches.add(Work::Compute);
        TEST_BARRIERS.with(|f| f.set(Some(Barriers::Narrow)));
        gpu.run_once(|cb| {
            full_barrier(gpu, cb);
            copy_words(cb, staged, src, 6); // write
            barrier_after(gpu, cb, copies);
            record_clamp(gpu, cb, program, clamp(src)); // read -> write dst
            barrier_after(gpu, cb, dispatches);
            copy_words(cb, dst, copy, 6); // read dst
            copy_words(cb, staged + 24, src, 3); // write over what the dispatch read
            barrier_after(gpu, cb, copies);
            record_clamp(gpu, cb, program, clamp(src)); // write dst again
            barrier_after(gpu, cb, dispatches);
            copy_words(cb, dst, copy + 24, 6);
            full_barrier(gpu, cb);
        })
        .unwrap();
        TEST_BARRIERS.with(|f| f.set(None));
        assert_eq!(get(copy, 6), [4, 2, 1, 0, 0, 0], "the first dispatch's output");
        assert_eq!(get(copy + 6 * 4, 6), [5, 6, 7, 0, 0, 0], "the second's, over it");
    }

    /// `XEL_VK_BARRIERS=narrow`: a list that ends with a barrier needs none before the next
    /// one; a list whose work runs to its end gets one (narrowed to that work), and the next
    /// list sees what it wrote (write -> read, write -> write across lists). Unset and `full`:
    /// a full one between every two, as before.
    #[test]
    fn lists_need_a_barrier_between_them_only_after_work() {
        let Some((gpu, va)) = title_memory("lists_need_a_barrier_between_them_only_after_work", 1 << 16) else { return };
        let list = |cmds: Vec<Cmd>| Recording { cmds, pipeline: 0 };
        let run_counted = |lists: &[&Recording], mode: Barriers| {
            TEST_BARRIERS.with(|f| f.set(Some(mode)));
            let before = LIST_BARRIERS.with(std::cell::Cell::get);
            run(gpu, lists).unwrap();
            wait_for(gpu, submitted());
            TEST_BARRIERS.with(|f| f.set(None));
            LIST_BARRIERS.with(std::cell::Cell::get) - before
        };
        // Ended with the title's barrier: nothing more between the lists.
        let a = list(vec![Cmd::Write { address: va, value: 5, bytes: 4 }, Cmd::Barrier]);
        let b = list(vec![Cmd::CopyMemory { dst: va + 0x100, src: va, len: 4 }, Cmd::Barrier]);
        let c = list(vec![Cmd::Write { address: va + 0x100, value: 6, bytes: 4 }]);
        let d = list(vec![Cmd::CopyMemory { dst: va + 0x200, src: va + 0x100, len: 4 }]);
        put(va, &[0]);
        put(va + 0x100, &[0]);
        put(va + 0x200, &[0]);
        assert_eq!(run_counted(&[&a, &b, &c, &d], Barriers::Narrow), 1, "narrow: only after the list ending in work");
        assert_eq!(get(va + 0x100, 1), [6], "c wrote over b's copy");
        assert_eq!(get(va + 0x200, 1), [6], "d copied what c wrote");
        for mode in [Barriers::Kind, Barriers::Full] {
            put(va + 0x100, &[0]);
            put(va + 0x200, &[0]);
            assert_eq!(run_counted(&[&a, &b, &c, &d], mode), 3, "{mode:?}: one between every two");
            assert_eq!(get(va + 0x200, 1), [6], "{mode:?}");
        }
    }

    /// The barriers of a synthetic frame shaped as the title's (lists that end with their
    /// transitions, a few that do not, copies, clears and writes between), in each mode of
    /// `XEL_VK_BARRIERS`, and title memory the same in all three. Unset: main's barriers
    /// before narrowing (as many, every one full). `narrow`: fewer between the lists, the same
    /// number inside them. `full`: one before everything.
    #[test]
    fn a_frame_of_lists_records_fewer_barriers() {
        let Some((gpu, va)) = title_memory("a_frame_of_lists_records_fewer_barriers", 1 << 20) else { return };
        let lists: Vec<Recording> = (0..200u64)
            .map(|i| {
                let at = va + 0x1000 * (i % 64);
                let mut cmds = vec![
                    Cmd::Write { address: at, value: i, bytes: 4 },
                    Cmd::CopyMemory { dst: at + 0x800, src: at, len: 4 },
                ];
                // 190 of the 200 end with the title's barrier.
                if i % 20 != 0 {
                    cmds.push(Cmd::Barrier);
                }
                Recording { cmds, pipeline: 0 }
            })
            .collect();
        let refs: Vec<&Recording> = lists.iter().collect();
        let mut counts = Vec::new();
        fn count(c: &'static std::thread::LocalKey<std::cell::Cell<u64>>) -> u64 {
            c.with(std::cell::Cell::get)
        }
        for mode in [Barriers::Kind, Barriers::Narrow, Barriers::Full] {
            for i in 0..64 {
                put(va + 0x1000 * i + 0x800, &[0xdead]);
            }
            TEST_BARRIERS.with(|f| f.set(Some(mode)));
            let (b0, l0, n0) = (count(&BARRIERS), count(&LIST_BARRIERS), count(&NARROWED));
            run(gpu, &refs).unwrap();
            wait_for(gpu, submitted());
            TEST_BARRIERS.with(|f| f.set(None));
            let (b, l, n) = (count(&BARRIERS) - b0, count(&LIST_BARRIERS) - l0, count(&NARROWED) - n0);
            for i in 0..64u64 {
                let last = (0..200u64).filter(|k| k % 64 == i).max().unwrap();
                assert_eq!(get(va + 0x1000 * i + 0x800, 1), [last as u32], "{mode:?}: slot {i}");
            }
            eprintln!("synthetic frame, {mode:?}: {b} barriers in lists, {l} between them, {n} narrowed");
            counts.push((b, l, n));
        }
        // Main before narrowing: 390 in the lists (a write, then a copy: one before each
        // after the first), one between every two lists, all full.
        assert_eq!(counts[0], (390, 199, 0), "unset: main's barriers, every one full");
        assert_eq!(counts[1].0, counts[0].0, "narrow: the same inside the lists");
        assert_eq!(counts[1].1, 10, "narrow: only after the 10 lists that end in work");
        assert_eq!(counts[1].2, counts[1].0 + counts[1].1, "narrow: every one narrowed");
        assert_eq!(counts[2].1, 199, "full: one between every two lists");
        assert_eq!(counts[2].2, 0, "full: every one full");
        assert!(counts[2].0 >= counts[0].0, "full: no fewer inside the lists");
    }

    /// `XEL_VK_BARRIERS`: unset (or anything else) main's barriers; `narrow`; `full`.
    #[test]
    fn barrier_modes_parse() {
        assert_eq!(Barriers::parse(None), Barriers::Kind);
        assert_eq!(Barriers::parse(Some("")), Barriers::Kind);
        assert_eq!(Barriers::parse(Some("narrow")), Barriers::Narrow);
        assert_eq!(Barriers::parse(Some("full")), Barriers::Full);
        assert!(!needs_barrier(full_barriers_for(Barriers::Kind), Work::Compute, Work::Compute));
        assert!(needs_barrier(full_barriers_for(Barriers::Full), Work::Compute, Work::Compute));
        assert!(!needs_barrier(full_barriers_for(Barriers::Narrow), Work::Compute, Work::Compute));
    }

    fn full_barriers_for(mode: Barriers) -> bool {
        TEST_BARRIERS.with(|f| f.set(Some(mode)));
        let full = full_barriers();
        TEST_BARRIERS.with(|f| f.set(None));
        full
    }
}


/// Title memory at `address`, read through /proc/self/mem (None: unmapped).
fn title_bytes(file: &std::fs::File, address: u64, len: usize) -> Option<Vec<u8>> {
    use std::os::unix::fs::FileExt;
    let mut b = vec![0u8; len];
    (file.read_at(&mut b, address).ok()? == len).then_some(b)
}

/// A walk of a top-level ray-tracing structure the way the title's tracer
/// (f22a76fc) walks it: root pointer at base+48, node = base + 64*(ptr>>3),
/// kinds 4/5 box (four child pointers), 6 instance (record at the TLAS base:
/// +48 mask, +56 BLAS root & 0x3fffffff, +60 BLAS base >> 8), 0-3 triangle.
fn walk_structure(tlas: u64) -> String {
    use std::collections::HashSet;
    let Ok(f) = std::fs::File::open("/proc/self/mem") else { return "no /proc/self/mem".into() };
    let u32_at = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let Some(h) = title_bytes(&f, tlas, 64) else { return "header unreadable".into() };
    let root = u32_at(&h, 48);
    let mut st = std::collections::BTreeMap::<&str, u64>::new();
    let mut bump = |st: &mut std::collections::BTreeMap<&str, u64>, k: &'static str| *st.entry(k).or_default() += 1;
    let mut blases: Vec<(u64, u32)> = Vec::new();
    let mut seen_blas = HashSet::new();
    // (base, pointer, top level)
    let mut stack: Vec<(u64, u32, bool)> = vec![(tlas, root, true)];
    let mut budget = 4_000_000u32;
    let mut sample_inst = String::new();
    let mut sample_tri = String::new();
    loop {
        if stack.is_empty() {
            let Some((bbase, broot)) = blases.pop() else { break };
            stack.push((bbase, broot, false));
        }
        let (base, ptr, top) = stack.pop().unwrap();
        if budget == 0 {
            bump(&mut st, "budget out");
            break;
        }
        budget -= 1;
        if ptr == u32::MAX {
            continue;
        }
        if (ptr as i32) <= 0 && ptr != 0 {
            bump(&mut st, "negative ptr");
            continue;
        }
        if ptr >> 28 & 1 == 1 {
            bump(&mut st, "ptr bit 28");
        }
        let kind = ptr & 7;
        let node = base + 64 * u64::from(ptr >> 3);
        match kind {
            4 | 5 => {
                let len = if kind == 5 { 128 } else { 64 };
                let Some(n) = title_bytes(&f, node, len) else { bump(&mut st, "box unreadable"); continue };
                bump(&mut st, if top { "tlas boxes" } else { "blas boxes" });
                for c in 0..4 {
                    let child = u32_at(&n, 4 * c);
                    if child != u32::MAX {
                        stack.push((base, child, top));
                    }
                }
            }
            6 => {
                if !top {
                    bump(&mut st, "instance in blas");
                    continue;
                }
                let r = tlas + 64 * u64::from(ptr >> 3);
                let Some(n) = title_bytes(&f, r, 128) else { bump(&mut st, "instance unreadable"); continue };
                bump(&mut st, "instances");
                let mask = u32_at(&n, 48) >> 24;
                if mask & 0xDA == 0 {
                    bump(&mut st, "instances masked out");
                }
                let broot = u32_at(&n, 56) & 0x3fff_ffff;
                let bbase = u64::from(u32_at(&n, 60)) << 8;
                let xf: Vec<f32> = (0..12).map(|i| f32::from_bits(u32_at(&n, 64 + 4 * i))).collect();
                if xf.iter().any(|v| !v.is_finite()) {
                    bump(&mut st, "instance transform not finite");
                }
                let good = mask & 0xDA != 0 && xf.iter().all(|v| v.is_finite()) && u32_at(&n, 56) & 0x3fff_ffff != 0x3fff_ffff;
                bump(&mut st, if good { "instances good" } else { "instances bad" });
                if good && sample_inst.len() < 900 {
                    sample_inst += &format!(" GOOD[ptr {ptr:#x} mask {mask:#x} r56 {:#x} base {:#x} t ({:.1},{:.1},{:.1}) m0 {:.3}]", u32_at(&n, 56), u64::from(u32_at(&n, 60)) << 8, xf[0], xf[1], xf[2], xf[3]);
                }
                if !good && sample_inst.len() < 300 {
                    sample_inst += &format!(" BAD[ptr {ptr:#x} mask {mask:#x} root {broot:#x} base {bbase:#x} t ({:.1},{:.1},{:.1})]", xf[0], xf[1], xf[2]);
                }
                if broot == 0x3fff_ffff {
                    bump(&mut st, "instances without blas");
                    continue;
                }
                if !good {
                    continue;
                }
                bump(&mut st, match broot & 7 { 4 | 5 => "good blas root box", 0..=3 => "good blas root triangle", _ => "good blas root other" });
                if seen_blas.len() < 4 && !seen_blas.contains(&(bbase, broot)) && let Ok(dir) = std::env::var("XEL_VK_SHOT") {
                    if let Some(bytes) = title_bytes(&f, bbase, 1 << 20).or_else(|| title_bytes(&f, bbase, 1 << 16)) {
                        let _ = std::fs::write(std::path::Path::new(&dir).join(format!("blas-{bbase:x}-root{broot:x}-inst{r:x}.bin")), bytes);
                    }
                }
                if seen_blas.insert((bbase, broot)) {
                    blases.push((bbase, broot));
                }
            }
            7 => bump(&mut st, "kind 7"),
            _ => {
                if top {
                    bump(&mut st, "triangle in tlas");
                    continue;
                }
                let Some(n) = title_bytes(&f, node, 64) else { bump(&mut st, "triangle unreadable"); continue };
                bump(&mut st, "triangles");
                let v: Vec<f32> = (0..12).map(|i| f32::from_bits(u32_at(&n, 4 * i))).collect();
                if v.iter().any(|x| !x.is_finite()) {
                    bump(&mut st, "triangle not finite");
                }
                if v.iter().all(|x| *x == 0.0) {
                    bump(&mut st, "triangle all zero");
                }
                if sample_tri.len() < 400 {
                    sample_tri += &format!(" [{:.2},{:.2},{:.2} / {:.2},{:.2},{:.2}]", v[0], v[1], v[2], v[3], v[4], v[5]);
                }
            }
        }
    }
    format!(
        "root {root:#x} hdr52 {:#x} hdr56 {:#x}; {st:?}; distinct blas {}; instances:{sample_inst}; triangles:{sample_tri}",
        u32_at(&h, 52),
        u32_at(&h, 56),
        seen_blas.len()
    )
}
