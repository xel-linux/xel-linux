//! The title's shader-visible descriptor heaps as Vulkan descriptor buffers.
//!
//! Translated shaders index `ResourceDescriptorHeap[]` and
//! `SamplerDescriptorHeap[]` at the title's slot; `xl-spirv` makes each
//! descriptor type its own unsized array (sets 0–8, [`xl_spirv::sets`]).
//! So a title view heap of `n` slots is a descriptor buffer with eight
//! arrays of `n` (one per type: uniform buffers, sampled images, texel
//! buffers, storage buffers, ...), and slot `i` of each array is made from
//! what the title wrote at slot `i`: a view of the kind of that array, or a
//! null descriptor. A sampler heap is one array of samplers.
//!
//! The title writes records (`crate::descriptor`: a tag, an index and a
//! generation per slot) and copies them as bytes, so the heap is compared
//! with what was mirrored last, slot by slot, before work that uses it.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use xl_spirv::sets;
use xl_vk::ash::vk;
use xl_vk::{Gpu, HostBuffer};

use crate::descriptor::View;
use crate::object::This;

/// Sets 0–8: the heap arrays (set 7, acceleration structures, has none yet).
pub(crate) const HEAP_SETS: usize = 9;
/// Slots of every view heap's arrays: the title's, then the windows title
/// memory by address is read through ([`VkHeap::memory_base`]), then a null
/// slot at [`NULL_SLOT`]. The translator clamps every heap index a shader
/// computes to the null slot (`set_view_heap_limit`), as on VIctoria: an
/// index past the arrays would read outside the descriptor buffer and
/// fault (VIctoria saw view slot 0xffff80 of a 1.5M heap on entering the
/// world). The title's view heap has 1,245,184.
pub(crate) const VIEW_SLOTS: u32 = 1 << 21;
/// The last view slot, kept null; heap indices are clamped to it.
pub(crate) const NULL_SLOT: u32 = VIEW_SLOTS - 1;
/// The view slot of the storage buffer view of a heap's table of slot
/// indices ([`slot_index_on`]): shaders read it at a constant index.
pub(crate) const INDEX_SLOT: u32 = NULL_SLOT - 1;
/// Descriptors an array may hold in the layout.
const MAX_SLOTS: u32 = VIEW_SLOTS;
const _: () = assert!(VIEW_SLOTS == xl_shader::emit::VIEW_SLOTS_MAX);
/// Slots of every sampler heap's array, at least: the translator clamps a
/// sampler index a shader computes to 2,047 (`xl_shader::emit`'s
/// `heap_handle_at`), not to the bound heap's count, so every sampler
/// buffer that may be bound holds that many (the title's has 128: an index
/// read from a table not set, or of the other heap, clamps to 2,047 and
/// read 30 KiB past a 2 KiB buffer, into whatever the driver had mapped
/// after it, or nothing: a GPU page fault, the device lost). Those past
/// the title's are the null (linear) sampler.
pub(crate) const SAMPLER_SLOTS: u32 = 2048;

/// A heap's (title slots mirrored, slots in its arrays, memory windows'
/// first slot).
fn slots_for(gpu: &Gpu, samplers: bool, title: u32) -> (u32, u32, u32) {
    if samplers {
        let n = title.min(MAX_SLOTS);
        return (n, n.max(SAMPLER_SLOTS), 0);
    }
    // (The slot before the null one is the table of slot indices'.)
    let base = INDEX_SLOT - 1 - memory_windows(gpu).1;
    (title.min(base), VIEW_SLOTS, base)
}

fn set_type(set: u32) -> Option<vk::DescriptorType> {
    Some(match set {
        sets::SAMPLER_HEAP => vk::DescriptorType::SAMPLER,
        sets::CBV_HEAP => vk::DescriptorType::UNIFORM_BUFFER,
        sets::SRV_IMAGE_HEAP => vk::DescriptorType::SAMPLED_IMAGE,
        sets::SRV_TEXEL_HEAP => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        sets::SSBO_HEAP => vk::DescriptorType::STORAGE_BUFFER,
        sets::UAV_IMAGE_HEAP => vk::DescriptorType::STORAGE_IMAGE,
        sets::UAV_TEXEL_HEAP | sets::UAV_COUNTER_HEAP => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        _ => return None,
    })
}

/// The set layouts of the heap arrays, shared by every pipeline.
pub(crate) struct Layouts {
    pub sets: [vk::DescriptorSetLayout; HEAP_SETS],
    /// Bytes of one descriptor of each set's type (0: none).
    pub size: [u64; HEAP_SETS],
    /// Descriptor bytes that are a null descriptor of each set's type.
    null: [Vec<u8>; HEAP_SETS],
    /// Buffer offsets must be multiples of this.
    pub align: u64,
}

pub(crate) fn layouts(gpu: &Gpu) -> &'static Layouts {
    static L: OnceLock<Layouts> = OnceLock::new();
    L.get_or_init(|| {
        let p = &gpu.descriptor_props;
        let mut sets = [vk::DescriptorSetLayout::null(); HEAP_SETS];
        let mut size = [0u64; HEAP_SETS];
        let mut null: [Vec<u8>; HEAP_SETS] = Default::default();
        for set in 0..HEAP_SETS {
            let ty = set_type(set as u32);
            let bindings: Vec<vk::DescriptorSetLayoutBinding> = ty
                .map(|t| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(0)
                        .descriptor_type(t)
                        .descriptor_count(MAX_SLOTS)
                        .stage_flags(vk::ShaderStageFlags::ALL)
                })
                .into_iter()
                .collect();
            let flags = [vk::DescriptorBindingFlags::PARTIALLY_BOUND];
            let mut binding_flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags[..bindings.len()]);
            let info = vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
                .bindings(&bindings)
                .push_next(&mut binding_flags);
            // SAFETY: a valid create info on our device.
            sets[set] = unsafe { gpu.device.create_descriptor_set_layout(&info, None) }.expect("heap set layout");
            let Some(t) = ty else { continue };
            size[set] = match t {
                vk::DescriptorType::SAMPLER => p.sampler_descriptor_size,
                vk::DescriptorType::UNIFORM_BUFFER => p.uniform_buffer_descriptor_size,
                vk::DescriptorType::SAMPLED_IMAGE => p.sampled_image_descriptor_size,
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER => p.uniform_texel_buffer_descriptor_size,
                vk::DescriptorType::STORAGE_BUFFER => p.storage_buffer_descriptor_size,
                vk::DescriptorType::STORAGE_IMAGE => p.storage_image_descriptor_size,
                _ => p.storage_texel_buffer_descriptor_size,
            } as u64;
            let mut bytes = vec![0u8; size[set] as usize];
            if t == vk::DescriptorType::SAMPLER {
                let s = super::samplers::sampler(gpu, &super::samplers::Desc::linear());
                get(gpu, t, Data::Sampler(s), &mut bytes);
            } else {
                get(gpu, t, Data::Null, &mut bytes);
            }
            null[set] = bytes;
        }
        tracing::info!(?size, align = p.descriptor_buffer_offset_alignment, "descriptor buffer layouts");
        Layouts { sets, size, null, align: p.descriptor_buffer_offset_alignment.max(1) }
    })
}

/// What a descriptor is made from.
pub(crate) enum Data {
    Null,
    Sampler(vk::Sampler),
    /// GPU address, bytes, format (texel buffers).
    Buffer(u64, u64, vk::Format),
    Image(vk::ImageView, vk::ImageLayout),
}

/// Writes the descriptor of type `t` from `data` into `out`.
pub(crate) fn get(gpu: &Gpu, t: vk::DescriptorType, data: Data, out: &mut [u8]) {
    let address;
    let image;
    let sampler;
    let mut info = vk::DescriptorGetInfoEXT::default().ty(t);
    match data {
        Data::Null => {
            info.data = match t {
                vk::DescriptorType::UNIFORM_BUFFER => vk::DescriptorDataEXT { p_uniform_buffer: std::ptr::null() },
                vk::DescriptorType::STORAGE_BUFFER => vk::DescriptorDataEXT { p_storage_buffer: std::ptr::null() },
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER => vk::DescriptorDataEXT { p_uniform_texel_buffer: std::ptr::null() },
                vk::DescriptorType::STORAGE_TEXEL_BUFFER => vk::DescriptorDataEXT { p_storage_texel_buffer: std::ptr::null() },
                vk::DescriptorType::SAMPLED_IMAGE => vk::DescriptorDataEXT { p_sampled_image: std::ptr::null() },
                vk::DescriptorType::STORAGE_IMAGE => vk::DescriptorDataEXT { p_storage_image: std::ptr::null() },
                _ => {
                    out.fill(0);
                    return;
                }
            };
        }
        Data::Sampler(s) => {
            sampler = s;
            info.data = vk::DescriptorDataEXT { p_sampler: &sampler };
        }
        Data::Buffer(at, range, format) => {
            if at == 0 || range == 0 {
                return get(gpu, t, Data::Null, out);
            }
            address = vk::DescriptorAddressInfoEXT::default().address(at).range(range).format(format);
            info.data = match t {
                vk::DescriptorType::UNIFORM_BUFFER => vk::DescriptorDataEXT { p_uniform_buffer: &address },
                vk::DescriptorType::STORAGE_BUFFER => vk::DescriptorDataEXT { p_storage_buffer: &address },
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER => vk::DescriptorDataEXT { p_uniform_texel_buffer: &address },
                _ => vk::DescriptorDataEXT { p_storage_texel_buffer: &address },
            };
        }
        Data::Image(view, layout) => {
            image = vk::DescriptorImageInfo::default().image_view(view).image_layout(layout);
            info.data = match t {
                vk::DescriptorType::STORAGE_IMAGE => vk::DescriptorDataEXT { p_storage_image: &image },
                _ => vk::DescriptorDataEXT { p_sampled_image: &image },
            };
        }
    }
    // SAFETY: `info` points at locals that live through the call; `out` is
    // the descriptor's size.
    unsafe { gpu.descriptors.get_descriptor(&info, out) };
}

/// `XEL_VK_SLOT_INDEX=1`: opt-in (off by default, never on Windows): two
/// runs in two lost the device with it on (an SQC read fault in the
/// descriptor buffers' window, 2026-12-11), none with it off. Off, a view
/// heap slot's descriptors are mirrored into each array at the slot. On,
/// each distinct record the title writes is made once into the arrays at an
/// index of its own (an id), kept while a slot or the records made before
/// name it, and a slot is mirrored by writing that id into the heap's table
/// of slot indices ([`Index`]), which translated shaders read before they
/// pick a view (`xl_shader::emit::set_slot_index`): 4 bytes a slot write
/// in place of a descriptor of 16 to 64 bytes per array the view is of,
/// and of the null descriptors of the arrays the slot was not null in.
///
/// Read once: the translator's setting and the heaps follow it for the run
/// (the shader cache keys on it).
pub(crate) fn slot_index_on() -> bool {
    #[cfg(test)]
    if let Some(on) = INDEX_HERE.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !cfg!(windows) && std::env::var("XEL_VK_SLOT_INDEX").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(test)]
thread_local! {
    /// For a test's thread alone: [`slot_index_on`] for the heaps it makes.
    static INDEX_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The translator's setting for [`slot_index_on`]: the view slot of the
/// table's storage buffer view, or 0.
pub(crate) fn slot_index_setting() -> u32 {
    if slot_index_on() { INDEX_SLOT } else { 0 }
}

/// A view heap's table of slot indices ([`slot_index_on`]) and its ids.
///
/// An id is a place in each of the heap's arrays below
/// [`VkHeap::memory_base`], holding what was made of one record
/// ([`Finished::id`]): its descriptors in the arrays of its view's kinds,
/// null in the others. An id is in use while a title slot's entry names it
/// or a record made before ([`Made`]) holds it; the others are found when
/// the free ones run short ([`VkHeap::sweep_ids`]), at the start of a
/// sync's slot writes (no write is under way then). An id taken again is
/// one no slot names: a shader can reach it only through a slot written
/// after it, as with a slot's own descriptors written over before.
///
/// Host slots (the memory windows, the table's own view, the null slot)
/// name themselves, and a slot of no view names the null slot.
pub(crate) struct Index {
    /// One dword per view slot ([`VIEW_SLOTS`]), what shaders read.
    pub buffer: HostBuffer,
    /// What each title slot's entry is (the buffer is not read back: it
    /// is write-combined memory).
    ids: Box<[std::sync::atomic::AtomicU32]>,
    /// The arrays each id's descriptors are not null in, a bit each.
    sets: Box<[std::sync::atomic::AtomicU16]>,
    /// The ids not in use, taken from the end.
    free: Mutex<Vec<u32>>,
    /// Sweeps so far (high 32 bits), and the ids the last left free.
    sweeps: std::sync::atomic::AtomicU64,
    /// Which table this is, for the threads' blocks of ids ([`IDS`]).
    serial: u64,
    /// Ids below this were taken at some time (the free ones are taken
    /// lowest first): a sweep looks at those alone.
    top: std::sync::atomic::AtomicU32,
}

/// Ids a thread takes from a table's free ones at a time ([`VkHeap::take_id`]):
/// the threads of a shared sync make records at once, and took turns at
/// the lock once a record.
const ID_BLOCK: usize = 256;

thread_local! {
    /// The thread's block of ids: the table's serial, the sweeps it was
    /// taken after, the ids left. A sweep makes the blocks taken before it
    /// stale (it finds their ids free again: no slot names them).
    static IDS: std::cell::RefCell<(u64, u64, Vec<u32>)> = const { std::cell::RefCell::new((0, 0, Vec::new())) };
}

/// Ids a sweep wants free at least ([`VkHeap::ensure_ids`]), besides those a
/// sync may take.
const IDS_SPARE: u32 = 1 << 16;

impl Index {
    /// A table for a heap of `count` title slots whose host slots start at
    /// `memory_base` (ids are below it); `zeros`: every entry 0 (the empty
    /// heap's, whose every slot is null), no ids.
    fn new(gpu: &Gpu, count: u32, memory_base: u32, zeros: bool) -> anyhow::Result<Index> {
        let buffer = gpu.host_buffer_in(u64::from(VIEW_SLOTS) * 4, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS, on_card())?;
        let (count, base) = if zeros { (0, 0) } else { (count, memory_base) };
        let p = buffer.ptr as *mut u32;
        for i in 0..VIEW_SLOTS {
            // Title slots (and those past them) null to begin with; host
            // slots name themselves.
            let v = if zeros {
                0
            } else if i < memory_base {
                NULL_SLOT
            } else {
                i
            };
            // SAFETY: inside the mapping of VIEW_SLOTS dwords.
            unsafe { p.add(i as usize).write(v) };
        }
        Ok(Index {
            buffer,
            ids: (0..count).map(|_| std::sync::atomic::AtomicU32::new(NULL_SLOT)).collect(),
            sets: (0..base).map(|_| std::sync::atomic::AtomicU16::new(0)).collect(),
            free: Mutex::new((0..base).rev().collect()),
            sweeps: std::sync::atomic::AtomicU64::new(0),
            serial: {
                static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
                SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            },
            top: std::sync::atomic::AtomicU32::new(0),
        })
    }

    /// The buffer's GPU address.
    fn address(&self, gpu: &Gpu) -> u64 {
        // SAFETY: our buffer.
        unsafe { gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(self.buffer.buffer)) }
    }

    /// Title slot `slot` names id `id` from now on.
    fn put(&self, slot: u32, id: u32) {
        let Some(e) = self.ids.get(slot as usize) else { return };
        if e.load(std::sync::atomic::Ordering::Relaxed) == id {
            return;
        }
        e.store(id, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: slot < count <= VIEW_SLOTS, inside the mapping.
        unsafe { (self.buffer.ptr as *mut u32).add(slot as usize).write_volatile(id) };
    }

    /// The id title slot `slot` names.
    #[cfg(test)]
    fn id(&self, slot: u32) -> u32 {
        self.ids.get(slot as usize).map_or(NULL_SLOT, |e| e.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// A free id, from the thread's block ([`ID_BLOCK`]).
    fn take(&self) -> Option<u32> {
        let epoch = self.sweeps.load(std::sync::atomic::Ordering::Relaxed) >> 32;
        IDS.with_borrow_mut(|(serial, swept, ids)| {
            if *serial != self.serial || *swept != epoch {
                // Another table's, or from before a sweep: those ids are
                // found again by a sweep (no slot names them).
                ids.clear();
                (*serial, *swept) = (self.serial, epoch);
            }
            if ids.is_empty() {
                let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
                let at = free.len().saturating_sub(ID_BLOCK);
                // Lowest first, as they come off the list (kept from the
                // highest down).
                if let Some(&high) = free.get(at) {
                    self.top.fetch_max(high + 1, std::sync::atomic::Ordering::Relaxed);
                }
                ids.extend(free.drain(at..));
            }
            ids.pop()
        })
    }

    /// Ids free now.
    fn free_now(&self) -> usize {
        self.free.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// A title heap's mirror.
pub(crate) struct VkHeap {
    pub buffer: HostBuffer,
    /// The buffer's GPU address.
    pub address: u64,
    /// Where each set's array starts in the buffer.
    pub offsets: [u64; HEAP_SETS],
    pub samplers: bool,
    pub start: u64,
    pub count: u32,
    step: u64,
    /// The table of buffer view strides and addresses by slot that shaders
    /// picking views at computed indices read (root SRV
    /// `t<xl_shader::emit::SLOT_STRIDES>`); none for a sampler heap.
    pub strides: Option<(HostBuffer, u64)>,
    /// The first of the slots after the title's (`count`) that shaders
    /// reading title memory by address use (`xl_shader::emit::SLOT_MEMORY`,
    /// `USER_MEMORY_BASE`): slot `memory_base` reads a zero buffer, slot
    /// `memory_base + 1 + w` is window `w` of the space buffer. 0 for a
    /// sampler heap.
    pub memory_base: u32,
    /// The table of slot indices ([`slot_index_on`]; none: a sampler heap,
    /// or off).
    pub index: Option<Index>,
    /// The record words last mirrored at each slot.
    shadow: Mutex<Vec<[u32; 3]>>,
    /// What the slots show besides their bytes ([`Slots`]).
    slots: Mutex<Slots>,
    /// The per-slot state in `shadow` and `slots` (never reallocated), for
    /// tables captured as they are filled ([`VkHeap::fill`]), which touch
    /// it while the [`VkHeap::gate`] is open, each slot under its page's
    /// lock ([`VkHeap::pages`]); a sync, the let-go pass and the fills of
    /// [`VkHeap::capture`] shut the gate first.
    raw: Raw,
    gate: fill::Gate,
    pages: Box<[Mutex<()>]>,
    /// The pages a sync reads with the gate open again ([`VkHeap::claim`]).
    claims: Box<[std::sync::atomic::AtomicU8]>,
    /// What fills made of records ([`fill::Cache`]).
    fills: fill::Cache,
    /// The kernel's record of writes to the slots' memory (`None`: not
    /// tracked; every sync reads every slot).
    #[cfg(not(windows))]
    tracked: Option<std::sync::Arc<crate::dirty::Watch>>,
    /// Its slots are told by the title's code that writes them
    /// (`xl_nt::marks`), not looked for on its pages.
    marked: bool,
    /// Not yet read whole (the first sync reads every slot).
    fresh: std::sync::atomic::AtomicBool,
    /// Where the next sync's share of the heap read anyway starts: a
    /// [`SWEEP`]th of it each sync, in case something the kernel does not
    /// see (the GPU) wrote a slot (a title's run saw 4 such slots).
    sweep: std::sync::atomic::AtomicU32,
}

/// Syncs a tracked heap is read whole over, a share each.
const SWEEP: u32 = 64;

/// Slots of a marked heap read whole at each sync, in turn, for writes no
/// mark told of (VIctoria's audit).
const AUDIT: u32 = 8192;

/// [`AUDIT`], or `XEL_DESC_AUDIT=<slots>` (diagnostics: a whole heap's
/// count reads it all at each sync).
fn audit() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("XEL_DESC_AUDIT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(AUDIT).max(1))
}

/// `XEL_DESC_PAGES=1`: a marked heap's pages are watched too, once a frame
/// (off by default: ~16.7 -> 13 fps in the intro, and it did not change
/// the black skin of 2026-12-09; unmarked writes are then found by the
/// audit alone).
fn marked_pages() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("XEL_DESC_PAGES").is_ok_and(|v| v == "1"));
    *ON
}

/// `XEL_DESC_CATCH=1`: slots found changed with no mark have their
/// writer caught ([`xl_nt::marks::catch_writer`]).
fn missed_wanted() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("XEL_DESC_CATCH").is_ok_and(|v| v == "1"));
    *ON
}

/// How many changed slots' views are looked up together, the view table
/// locked once for them: a lock a slot (some 40,000 to 90,000 slot writes
/// a frame) was a third of a slot write's time, more while the title's
/// threads make views. `XEL_VK_VIEW_BATCH=<n>` (1: one by one, as before).
fn view_batch() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("XEL_VK_VIEW_BATCH").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256).clamp(1, 4096))
}

/// Slots of marked heaps found changed by the audit alone (a writer not
/// hooked), since the start.
/// Whether the marked heap's slots are mirrored ahead of the submission
/// that syncs it, while nothing is being recorded ([`presync`]).
/// `XEL_VK_PRESYNC=1` turns it on. Off by default: it took 9 ms a frame
/// out of the syncs in the cutscenes (21,000 slots a frame), and the frame
/// rate stayed the same (14.0 and 14.2 fps against 13.8 and 14.4, runs
/// fps-r3-*): the GPU's own time bounds those frames, not the recording.
pub(crate) fn presync_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_PRESYNC").is_ok_and(|v| v.trim() == "1"))
}

/// Mirrors the slots marked so far of the heap whose slots are marked
/// (`xl_nt::marks`), as the next [`VkHeap::sync`] of it would: that one
/// then finds only what was marked since. Returns the slots changed.
///
/// The title fills next frame's tables while the GPU still draws this
/// one, then submits: mirrored only then, the first submission of a frame
/// stood 16-26 ms in the heap's sync with the GPU idle (cutscenes, run
/// fps-final-on2). A slot marked again later is mirrored again by the
/// sync, so the heap holds the same in the end; what a slot shows is
/// loaded at the same place in the GPU's order (ahead of the next
/// submission).
pub(crate) fn presync(gpu: &Gpu) -> u32 {
    let heap = {
        let all = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        all.as_ref().and_then(|all| all.values().find(|m| m.marked && !m.samplers).cloned())
    };
    let Some(m) = heap else { return 0 };
    m.sync_marked(gpu)
}

/// `XEL_VK_SLOT_LETGO=0`: a slot keeps showing a superseded image until
/// the title writes the slot again, as before.
fn slot_letgo_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_SLOT_LETGO").is_ok_and(|v| v.trim() == "1"))
}

/// What a pass of [`let_go_stale_slots`] let go of and looked at.
#[derive(Default, Debug)]
pub(crate) struct LetGo {
    /// Slots showing images replaced in their memory, and those images'
    /// bytes (each image once).
    pub replaced: (u32, u64),
    /// Slots whose record names a resource the title released.
    pub dead: (u32, u64),
    /// Slots looked at, and of them those that held an image.
    pub looked: u32,
    pub held: u32,
    /// The pass's time.
    pub ms: f64,
}

impl LetGo {
    pub(crate) fn slots(&self) -> u32 {
        self.replaced.0 + self.dead.0
    }
}

/// Passes over which [`let_go_stale_slots`] looks at a whole heap
/// ([`super::images::slot_stale_on`]): a share each, so one pass holds the
/// heap's locks for a few milliseconds at most.
const LETGO_SHARES: u32 = 4;

/// Slots left showing images that are not there for the title any more
/// are given the null descriptor, so those images may go:
/// - images another texture's memory now stands for
///   (`images::stale_shown`): such slots held 2.3 to 2.8 GB of the
///   8.6-11 GB that descriptor slots kept from going (run 093508-diagon).
///   Per D3D12 a stale descriptor over memory another placed resource
///   uses is not read;
/// - with [`super::images::slot_stale_on`], views of resources the title
///   released (the record no longer decodes, `descriptor::forget`): a
///   console title need not clear a descriptor when it releases what it
///   views, and nothing but the title writing the slot again let go of
///   such an image before.
///
/// With [`super::images::slot_stale_on`] the slot's shadow keeps the
/// record and the slot is marked let go of ([`Slots::gone`]): the title
/// writing the slot again (a mark, the kernel's record of writes) mirrors
/// it again, the same record or not, while the audit and sweep that read
/// slots nothing told of leave it null. (Spoiled, as before, the shadow
/// differed from the record at the next audit of that slot, a few frames
/// later, which mirrored it again: the image was looked up, no longer
/// superseded, and held again, or made anew and loaded from memory that
/// was another texture's by then.) Each pass looks at a share of each
/// heap ([`LETGO_SHARES`]). At frame `now`.
pub(crate) fn let_go_stale_slots(now: u64) -> LetGo {
    let mut out = LetGo::default();
    if !slot_letgo_on() {
        return out;
    }
    let began = std::time::Instant::now();
    let stale_on = super::images::slot_stale_on();
    let heaps: Vec<Arc<VkHeap>> = {
        let all = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        all.as_ref().map(|all| all.values().filter(|m| !m.samplers).cloned().collect()).unwrap_or_default()
    };
    let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for h in heaps {
        let mut shadow = h.shadow.lock().unwrap_or_else(|e| e.into_inner());
        let mut slots = h.slots.lock().unwrap_or_else(|e| e.into_inner());
        let _shut = h.gate.shut();
        let count = slots.held.len() as u32;
        let (from, to) = if stale_on {
            let from = slots.pass.min(count);
            let to = (from + count.div_ceil(LETGO_SHARES).max(1 << 16)).min(count);
            slots.pass = if to >= count { 0 } else { to };
            (from, to)
        } else {
            (0, count)
        };
        out.looked += to - from;
        // The held slots of the share, and whether their records still
        // decode (looked up together: the view table locked once a batch).
        let at: Vec<u32> = (from..to).filter(|&i| slots.held[i as usize].is_some()).collect();
        out.held += at.len() as u32;
        let mut alive: Vec<bool> = vec![true; at.len()];
        if stale_on {
            let words: Vec<[u32; 3]> = at.iter().map(|&i| shadow[i as usize]).collect();
            let mut views = Vec::with_capacity(words.len().min(4096));
            for (k, chunk) in words.chunks(4096).enumerate() {
                #[cfg(not(windows))]
                crate::descriptor::views_of(chunk, &mut views);
                #[cfg(windows)]
                {
                    views.clear();
                    views.extend(chunk.iter().map(|&w| crate::descriptor::view_of(w)));
                }
                for (j, (w, v)) in chunk.iter().zip(&views).enumerate() {
                    alive[k * 4096 + j] = w[0] != crate::descriptor::VIEW_TAG || v.is_some();
                }
            }
        }
        let Slots { held, sets, gone, .. } = &mut *slots;
        for (&i, &alive) in at.iter().zip(&alive) {
            let (Some(image), Some(shown)) = (held.get_mut(i as usize), sets.get_mut(i as usize)) else { continue };
            let dead = !alive;
            if !dead && !image.as_ref().is_some_and(|im| super::images::stale_shown(im, now)) {
                continue;
            }
            h.null_slot(i, shown);
            if stale_on {
                set_bit(gone, i, true);
            } else if let Some(w) = shadow.get_mut(i as usize) {
                *w = [u32::MAX; 3];
            }
            let bytes = swap_held(image, None).map_or(0, |im| if seen.insert(Arc::as_ptr(&im) as usize) { super::images::bytes_of(&im) } else { 0 });
            let c = if dead { &mut out.dead } else { &mut out.replaced };
            c.0 += 1;
            c.1 += bytes;
        }
    }
    out.ms = began.elapsed().as_secs_f64() * 1e3;
    out
}

/// A slot that held `held` holds `image` from now on: the images' counts
/// of slots showing them follow (`images::slot_shows`). Returns what it
/// held.
fn swap_held(held: &mut Option<Arc<super::images::Image>>, image: Option<Arc<super::images::Image>>) -> Option<Arc<super::images::Image>> {
    let same = match (&*held, &image) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    };
    if !same {
        if let Some(i) = &image {
            super::images::slot_shows(i, 1);
        }
        if let Some(i) = &*held {
            super::images::slot_shows(i, -1);
        }
    }
    std::mem::replace(held, image)
}

/// Bit `i` of `bits`.
fn bit(bits: &[u64], i: u32) -> bool {
    bits.get(i as usize / 64).is_some_and(|w| w >> (i % 64) & 1 != 0)
}

fn set_bit(bits: &mut [u64], i: u32, on: bool) {
    if let Some(w) = bits.get_mut(i as usize / 64) {
        if on {
            *w |= 1 << (i % 64);
        } else {
            *w &= !(1 << (i % 64));
        }
    }
}

pub(crate) static UNMARKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How a slot write of a record made before treats the texture it shows
/// ([`slot_fast`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fast {
    /// Each such write looks the view's image up again and has it loaded
    /// (`images::shown`), as before.
    Off,
    /// Once a sync per record: later writes of it in the same sync copy
    /// what was made and hold the image found then.
    On,
    /// [`Fast::On`], and each write it skips is looked up anyway: a
    /// different image is counted and logged ("slot fast: another image").
    Check,
}

/// `XEL_VK_SLOT_FAST`: `0` [`Fast::Off`], `check` [`Fast::Check`], else
/// [`Fast::On`]. With `XEL_CONTROL=<dir>`, a file `<dir>/fastslots`
/// (`0`, `1` or `check`) overrides it while it is there, read again a few
/// times a second (to compare both ways in one run).
///
/// The world (runs of 2026-12-10) wrote some 90,000 slots a frame, most
/// of them records made before, the same textures again and again in the
/// tables of a submission (material tables copied per draw): each such
/// write took the image maps' and the write tracker's locks (and hashed
/// with SipHash under them) to look up what one look-up in the sync had
/// already found.
fn slot_fast() -> Fast {
    fn parse(v: &str) -> Fast {
        match v.trim() {
            "0" | "off" => Fast::Off,
            "check" => Fast::Check,
            _ => Fast::On,
        }
    }
    static ENV: OnceLock<Fast> = OnceLock::new();
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    static LIVE: Mutex<Option<(std::time::Instant, Option<Fast>)>> = Mutex::new(None);
    let env = *ENV.get_or_init(|| std::env::var("XEL_VK_SLOT_FAST").map_or(Fast::On, |v| parse(&v)));
    let Some(dir) = DIR.get_or_init(|| std::env::var_os("XEL_CONTROL").map(|d| std::path::Path::new(&d).join("fastslots"))) else {
        return env;
    };
    let mut g = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    if let Some((t, f)) = *g
        && now.duration_since(t) < std::time::Duration::from_millis(250)
    {
        return f.unwrap_or(env);
    }
    let f = std::fs::read_to_string(dir).ok().map(|v| parse(&v));
    if g.as_ref().is_none_or(|(_, old)| *old != f) {
        tracing::info!(frame = crate::queue::frames_now(), fast = ?f.unwrap_or(env), "control: slot writes of records made before");
    }
    *g = Some((now, f));
    f.unwrap_or(env)
}

/// `XEL_VK_SLOT_LEAN=0`: slot writes as before. Else (the default) the
/// slot writes of a sync spend less on what is not the descriptors:
/// - a slot given no view (a record not a view's, or of a view gone: a
///   third of the world's 120,000 slot writes a frame, runs of
///   2026-12-10) is given the null descriptors at once, not made as a
///   view would be (an empty [`Finished`], its timers and counts);
/// - the descriptors made are timed one make in [`GET_SAMPLE`] (two clock
///   readings a make, ~40 ns, for 20,000 makes a frame, mostly constant
///   buffer views of new addresses), and their time and count are added
///   to the shared counts once a sync instead of once a make;
/// - a record made before is found with one hash look-up, not two;
/// - the newer generation of [`Made`] starts in the map the older one
///   left (cleared on a worker thread), not in a new one: some 10 MB
///   allocated and faulted in each time constants of new addresses
///   turned the generations (every 3 frames in the world).
///
/// The heap's bytes, strides table and the images slots hold are the same
/// either way (`lean_slot_writes_leave_the_heap_as_before`).
fn slot_lean() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_SLOT_LEAN").map_or(true, |v| v.trim() != "0"))
}

/// Makes of descriptors ([`VkHeap::make_in`]) per one timed, with
/// [`slot_lean`] (the time charged that many times over).
const GET_SAMPLE: u32 = 16;

/// Syncs of heaps so far (all heaps: [`Finished::checked`] compares them).
static SYNCS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Slot writes [`Fast::Check`] found would have shown another image.
pub(crate) static FAST_WRONG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The fewest slots a sync reads that it shares among threads
/// ([`VkHeap::sync_shared`]): fewer are done before helpers would wake.
const SHARE_MIN: u32 = 4096;

/// Chunks of a shared sync per thread (some take longer: more textures).
const CHUNKS_PER_THREAD: usize = 4;

/// The fewest slots of a chunk.
const CHUNK_MIN: u32 = 256;

/// A heap's per-slot state, for the chunks of a shared sync to write each
/// its own slots of ([`VkHeap::sync_chunk`]).
struct Raw {
    shadow: *mut [u32; 3],
    held: *mut Option<Arc<super::images::Image>>,
    shown: *mut u16,
    gone: *mut u64,
}

// SAFETY: each chunk touches only its own slots (`VkHeap::sync_chunk`);
// a heap's own ([`VkHeap::raw`]) is touched by fills alone, each its own
// slots' under their pages' locks, while no sync runs (`fill::Gate`).
unsafe impl Sync for Raw {}
// SAFETY: as above.
unsafe impl Send for Raw {}

#[path = "heaps_fill.rs"]
mod fill;

/// What a chunk of a shared sync did and left ([`VkHeap::sync_chunk`]).
#[derive(Default)]
struct Shared {
    changed: u32,
    read: u32,
    /// The changed slots read (step 1), and those of them left to the
    /// sync's own thread (by index, in order; whether always so).
    items: Vec<Item>,
    left: Vec<(u32, bool)>,
    /// Of those not always left, after step 1: the first of each record
    /// in the chunk, and the others.
    firsts: Vec<u32>,
    others: Vec<u32>,
    /// Keys found in the older generation of [`Slots::made`] and
    /// [`Slots::made_constants`] (brought to the newer, as [`Made::get`]
    /// does).
    older: Vec<u64>,
    older_constants: Vec<u64>,
    /// Records made in the chunk, to keep.
    made: Vec<([u32; 3], Finished)>,
    /// Images slots held before (let go of on this thread).
    release: Vec<Arc<super::images::Image>>,
    /// The view look-ups' time and count.
    view_ns: u64,
    views: u64,
    /// The descriptors got for records made: time and count.
    made_ns: u64,
    gets: u64,
}

/// A changed slot of a shared sync: the slot, its record and its view.
type Item = (u32, [u32; 3], Option<View>);

/// The fewest slots left after step 2 of [`VkHeap::sync_shared`] that are
/// shared among threads again (fewer are written on the sync's thread).
const REST_MIN: usize = 1024;

/// `ranges` of slots below `count`, sorted and merged where they meet.
fn merged(mut ranges: Vec<(u32, u32)>, count: u32) -> Vec<(u32, u32)> {
    ranges.retain_mut(|r| {
        r.1 = r.1.min(count);
        r.0 < r.1
    });
    ranges.sort_unstable();
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// `ranges` (sorted, apart) cut into chunks of about the same number of
/// slots for `threads` threads, each cut at a multiple of 64 (so no two
/// chunks share a word of [`Slots::gone`]).
fn chunked(ranges: &[(u32, u32)], threads: usize) -> Vec<Vec<(u32, u32)>> {
    let total: u64 = ranges.iter().map(|&(a, b)| u64::from(b - a)).sum();
    let want = (total / (threads * CHUNKS_PER_THREAD).max(1) as u64).max(u64::from(CHUNK_MIN));
    let mut chunks = Vec::new();
    let mut chunk: Vec<(u32, u32)> = Vec::new();
    let mut size = 0u64;
    for &(mut a, b) in ranges {
        while a < b {
            if size >= want && a % 64 == 0 {
                chunks.push(std::mem::take(&mut chunk));
                size = 0;
            }
            let room = want.saturating_sub(size);
            // Where this chunk would end: rounded up to a multiple of 64.
            let end = ((u64::from(a) + room).next_multiple_of(64).min(u64::from(b)) as u32).max(a + 1);
            chunk.push((a, end));
            size += u64::from(end - a);
            a = end;
        }
    }
    if !chunk.is_empty() {
        chunks.push(chunk);
    }
    chunks
}

/// What a view heap's slots show besides their bytes.
struct Slots {
    /// The image each slot shows, kept while it does: an image is let go of
    /// only when nothing shows it (`images::evict`).
    held: Vec<Option<Arc<super::images::Image>>>,
    /// The arrays each slot's descriptor is not null in, a bit each (all
    /// null to begin with).
    sets: Vec<u16>,
    /// The slots [`let_go_stale_slots`] gave the null descriptor, their
    /// shadow left as the record: a bit each.
    gone: Vec<u64>,
    /// Where its next pass begins.
    pass: u32,
    made: Made,
    /// Constant buffer views' records ([`split_made`]).
    made_constants: Made,
    /// The sync going on ([`SYNCS`]; 0: none yet) and how it treats
    /// records made before ([`slot_fast`]).
    sync: u64,
    fast: Fast,
    /// [`slot_lean`], read at the sync's start.
    lean: bool,
    /// With [`Slots::lean`], the descriptors made in this sync: their time
    /// (as [`VkHeap::make_in`] charges it) and count, added to the shared
    /// counts at its end.
    got: (u64, u64),
    /// Tests: [`Slots::fast`] whatever [`slot_fast`] says, and the
    /// puts kept or not whatever [`puts_later`] says.
    #[cfg(test)]
    forced: Option<Fast>,
    /// Tests: [`Slots::lean`] whatever [`slot_lean`] says.
    #[cfg(test)]
    forced_lean: Option<bool>,
    #[cfg(test)]
    forced_puts: Option<bool>,
    /// Tests: threads a sync runs on ([`super::slotpool::threads`]) and
    /// the fewest slots it shares out ([`SHARE_MIN`]).
    #[cfg(test)]
    forced_threads: Option<(usize, u32)>,
}

impl Slots {
    fn new(count: u32) -> Slots {
        Slots {
            held: vec![None; count as usize],
            sets: vec![0; count as usize],
            gone: vec![0; count.div_ceil(64) as usize],
            pass: 0,
            made: Made { kind: if split_made() { "views" } else { "all" }, ..Made::default() },
            made_constants: Made { kind: "constants", ..Made::default() },
            sync: 0,
            fast: Fast::Off,
            lean: false,
            got: (0, 0),
            #[cfg(test)]
            forced: None,
            #[cfg(test)]
            forced_lean: None,
            #[cfg(test)]
            forced_puts: None,
            #[cfg(test)]
            forced_threads: None,
        }
    }

    /// Threads a sync of these slots runs on, and the fewest slots it
    /// shares out among them.
    fn threads(&self) -> (usize, u32) {
        #[cfg(test)]
        if let Some(t) = self.forced_threads {
            return t;
        }
        (super::slotpool::threads(), SHARE_MIN)
    }

    /// [`puts_later`], or what a test forced.
    fn puts_later(&self) -> bool {
        #[cfg(test)]
        if let Some(p) = self.forced_puts {
            return p;
        }
        puts_later()
    }

    /// A new sync starts: what was checked in the last one is not checked
    /// in this one.
    fn begin(&mut self) {
        self.sync = SYNCS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        self.fast = slot_fast();
        self.lean = slot_lean();
        #[cfg(test)]
        if let Some(f) = self.forced {
            self.fast = f;
        }
        #[cfg(test)]
        if let Some(l) = self.forced_lean {
            self.lean = l;
        }
        for made in [&mut self.made, &mut self.made_constants] {
            made.lean = self.lean;
        }
    }

    /// The descriptors made and kept in [`Slots::got`] go to the shared
    /// counts.
    fn charge_got(&mut self) {
        let (ns, n) = std::mem::take(&mut self.got);
        if n > 0 {
            super::timing::part_add(super::timing::Part::GetDescriptor, std::time::Duration::from_nanos(ns), n);
        }
    }
}

/// What a slot write made of a record: the descriptors of the arrays it is
/// not null in, and what else the slot gets.
struct Finished {
    /// The sets whose descriptor is not the null one, a bit each.
    sets: u16,
    /// Their descriptors, in set order.
    bytes: Box<[u8]>,
    /// The strides-table word and address ([`stride_of`]).
    stride: (u32, u64),
    /// The image the descriptor is of, and whether as unordered access.
    /// Weak: the cache must not keep an image from going (`images::evict`);
    /// once it has gone its view goes with it, and the descriptor with them.
    image: Option<(std::sync::Weak<super::images::Image>, bool)>,
    /// The sync ([`Slots::sync`]) in which its image was last looked up
    /// and shown (made or copied): later writes in that sync need not
    /// again ([`slot_fast`]).
    checked: u64,
    /// Where its descriptors are in the arrays with [`slot_index_on`]
    /// ([`Index`]): the id a slot showing it names. [`NULL_SLOT`]: no
    /// descriptor but null ones (or no table).
    id: u32,
}

/// Where a slot write's descriptor bytes and held image go.
enum Sink {
    /// Into the heap's buffer and the slot at once.
    Now,
    /// Kept, and put in a batch's slots all at once at its end
    /// ([`Later::finish`], [`puts_later`]).
    Later(Later),
}

/// A batch's slot writes kept for [`Later::finish`].
#[derive(Default)]
struct Later {
    /// Each slot write: its slot, the arrays not null in it before and
    /// after, its strides-table entry, where its bytes start in `bytes`
    /// and its id ([`Finished::id`]).
    puts: Vec<(u32, u16, u16, (u32, u64), usize, u32)>,
    bytes: Vec<u8>,
    /// The images the slots hold now, in order.
    holds: Vec<(u32, Option<Arc<super::images::Image>>)>,
}

/// `XEL_VK_SLOT_PUTS=0`: each slot write puts its descriptors into the
/// heap's buffer at once, as before. Else a batch's ([`view_batch`]) go in
/// together at its end, after every look-up, and the images held change
/// after that.
///
/// The heap's buffer is write-combined memory (host-visible, not cached),
/// and an atomic operation (an image's reference count taken or let go, a
/// lock) waits for the write-combining buffers to drain: a slot write of
/// a record looked up before cost ~105 ns with one atomic between its
/// puts and the next slot's, ~30 without (`slot_write_cost`).
fn puts_later() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_SLOT_PUTS").map_or(true, |v| v.trim() != "0"))
}

impl Sink {
    /// [`VkHeap::put_finished`] of `f` at `slot`, now or kept.
    fn put(&mut self, heap: &VkHeap, slot: u32, f: &Finished, shown: &mut u16) {
        match self {
            Sink::Now => heap.put_finished(slot, f, shown),
            Sink::Later(l) => {
                l.puts.push((slot, *shown, f.sets, f.stride, l.bytes.len(), f.id));
                if heap.index.is_none() {
                    l.bytes.extend_from_slice(&f.bytes);
                }
                *shown = f.sets;
            }
        }
    }

    /// [`Sink::put`] of what is made of no view: the null descriptor in
    /// every array the slot was not null in, no stride.
    fn put_null(&mut self, heap: &VkHeap, slot: u32, shown: &mut u16) {
        match self {
            Sink::Now => heap.put_bytes(layouts(xl_vk::gpu().expect("device")), slot, *shown, 0, (0, 0), &[], NULL_SLOT),
            Sink::Later(l) => l.puts.push((slot, *shown, 0, (0, 0), l.bytes.len(), NULL_SLOT)),
        }
        *shown = 0;
    }

    /// The slot (`held`, its entry) holds `image` from now on, or once
    /// the batch's bytes are put.
    fn hold(&mut self, slot: u32, held: &mut Option<Arc<super::images::Image>>, image: Option<Arc<super::images::Image>>) {
        match self {
            Sink::Now => {
                swap_held(held, image);
            }
            Sink::Later(l) => {
                // Nothing held and nothing to hold: nothing to swap (no
                // null slot write needs an entry).
                if held.is_some() || image.is_some() {
                    l.holds.push((slot, image));
                }
            }
        }
    }
}

impl Later {
    /// Puts the kept bytes into `heap`'s buffer, then swaps the images the
    /// slots hold (what a slot showed before may go once it changed).
    fn finish(self, heap: &VkHeap, slots: &mut Slots) {
        let l = layouts(xl_vk::gpu().expect("device"));
        for &(slot, before, sets, stride, at, id) in &self.puts {
            heap.put_bytes(l, slot, before, sets, stride, &self.bytes[at..], id);
        }
        for (slot, image) in self.holds {
            if let Some(h) = slots.held.get_mut(slot as usize) {
                swap_held(h, image);
            }
        }
    }
}

/// Records already mirrored, by their words, and what was made of them:
/// the title copies the descriptors it made into its tables again and
/// again (some 100,000 slot writes a frame in the world), and most name
/// what a slot already named, so a slot write is mostly a copy of bytes
/// made before instead of a texture view looked up and a descriptor made
/// for each array (`slot_write_cost`: 300 ns a slot write before, 36
/// after, for textures and constant buffer views mixed).
///
/// The words name the same view as long as they decode to one (a table
/// entry freed with its resource comes back under a new generation; the
/// other kinds are named whole), and what is made of a view stays the
/// same: buffer addresses are fixed once the title's memory is on the
/// device (`spaced`), and a texture view is of the image that stands for
/// it while that lives (an image goes only when nothing holds it).
/// Two generations of [`MADE`] entries each: constant buffer views of new
/// addresses every frame do not grow it, and what is used stays.
#[derive(Default)]
struct Made {
    now: HashMap<u64, Finished, std::hash::BuildHasherDefault<Mix>>,
    before: HashMap<u64, Finished, std::hash::BuildHasherDefault<Mix>>,
    /// Whether the title's memory was on the device when they were made.
    spaced: bool,
    /// Keys let go of (only with `XEL_VK_COUNTS`).
    gone: std::collections::HashSet<u64>,
    /// Which records it keeps (said when its generations turn), and how
    /// many times they turned.
    kind: &'static str,
    turns: u64,
    /// [`slot_lean`] (set at each sync's start).
    lean: bool,
    /// With [`Made::lean`]: the map of the generation let go of last,
    /// emptied on a worker thread, for the next newer one.
    spare: Arc<Mutex<Option<HashMap<u64, Finished, std::hash::BuildHasherDefault<Mix>>>>>,
}

/// Entries of each of [`Made`]'s generations.
const MADE: usize = 1 << 16;

/// `XEL_VK_MADE_SPLIT=0`: constant buffer views' records share one
/// [`Made`] with the rest, as before. Else they have their own: the title
/// makes views of new constant addresses every frame (10,000-25,000 slot
/// writes made anew a frame in the play runs of 2026-12-10, "get
/// descriptor"), which turned the shared generations over every 2-6
/// frames, so a texture view's record not written for that long was made
/// again (4,300-5,500 texture views a frame, 2.5-46 ms with the look-ups
/// and loads that come with them).
fn split_made() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_MADE_SPLIT").map_or(true, |v| v.trim() != "0"))
}

/// Whether `words` are a constant buffer view's record (its kind in the
/// generation word's top bits, `descriptor::CONSTANT`).
fn constant_record(words: [u32; 3]) -> bool {
    words[0] == crate::descriptor::VIEW_TAG && words[2] >> 30 == 1
}

impl Made {
    /// The key of a record's words (the tag is always the view tag).
    fn key(words: [u32; 3]) -> u64 {
        u64::from(words[1]) | u64::from(words[2]) << 32
    }

    /// What was made of the record of `key`, if it was.
    fn get(&mut self, key: u64) -> Option<&mut Finished> {
        let spaced = crate::vk_memory::space().is_some();
        if spaced != self.spaced {
            // Buffer views made before were made without addresses.
            *self = Made { spaced, kind: self.kind, lean: self.lean, ..Made::default() };
            return None;
        }
        if self.lean && self.now.len() < MADE {
            // One look-up of the newer generation (not full: an entry
            // brought from the older one turns nothing, as in `insert`).
            return match self.now.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => Some(e.into_mut()),
                std::collections::hash_map::Entry::Vacant(e) => Some(e.insert(self.before.remove(&key)?)),
            };
        }
        if !self.now.contains_key(&key) {
            let f = self.before.remove(&key)?;
            self.insert(key, f);
        }
        self.now.get_mut(&key)
    }

    /// Whether `key` was let go of before (counted, `XEL_VK_COUNTS`).
    fn seen(&mut self, key: u64) -> bool {
        self.gone.contains(&key)
    }

    /// Keeps `f` as what was made of `key`, unless something is kept for
    /// it already (made by another chunk of a shared sync).
    fn keep(&mut self, key: u64, f: Finished) {
        if self.before.contains_key(&key) {
            return;
        }
        self.turn();
        self.now.entry(key).or_insert(f);
    }

    fn insert(&mut self, key: u64, f: Finished) {
        self.turn();
        self.now.insert(key, f);
    }

    /// The generations turn if the newer is full.
    fn turn(&mut self) {
        if self.now.len() >= MADE {
            super::timing::counted("made: generation turned", 0);
            self.turns += 1;
            if self.turns.is_power_of_two() {
                tracing::info!(records = self.kind, turns = self.turns, frame = crate::queue::frames_now(), "vulkan: records made before: a generation turned (XEL_VK_MADE_SPLIT=0: constants with the rest)");
            }
            if super::timing::counts_on() {
                self.gone.extend(self.before.keys().copied());
            }
            // (Room made at once: grown a doubling at a time, the newer was
            // copied over 16 times a generation.)
            let fresh = if self.lean { self.spare.lock().unwrap_or_else(|e| e.into_inner()).take() } else { None };
            let fresh = fresh.unwrap_or_else(|| HashMap::with_capacity_and_hasher(MADE, Default::default()));
            let now = std::mem::replace(&mut self.now, fresh);
            let old = std::mem::replace(&mut self.before, now);
            // Let go of on a worker thread: 65,536 entries and their bytes
            // freed took a millisecond of the sync.
            static DROPS: OnceLock<Arc<super::workers::Group>> = OnceLock::new();
            let spare = self.lean.then(|| self.spare.clone());
            super::workers::spawn(DROPS.get_or_init(super::workers::Group::new), move || {
                let mut old = old;
                match spare {
                    // Emptied, its room kept for the next generation.
                    Some(spare) => {
                        old.clear();
                        *spare.lock().unwrap_or_else(|e| e.into_inner()) = Some(old);
                    }
                    None => drop(old),
                }
            });
        }
    }
}

/// A hash of [`Made`]'s keys: a multiply and a fold (the default hash cost
/// more than the lookup it is for).
#[derive(Default)]
struct Mix(u64);

impl std::hash::Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u64(&mut self, v: u64) {
        let h = (self.0 ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = h ^ h >> 32;
    }
}

/// Tests: a mirror let go of frees its buffers (a test process makes many;
/// the runtime keeps its mirrors for the run).
#[cfg(test)]
impl Drop for VkHeap {
    fn drop(&mut self) {
        let Ok(gpu) = xl_vk::gpu() else { return };
        let mut buffers = vec![&self.buffer];
        buffers.extend(self.strides.as_ref().map(|(b, _)| b));
        buffers.extend(self.index.as_ref().map(|x| &x.buffer));
        for b in buffers {
            // SAFETY: our objects, which no work in flight uses (tests
            // let a mirror go once done with it).
            unsafe {
                gpu.device.destroy_buffer(b.buffer, None);
                gpu.device.free_memory(b.memory, None);
            }
        }
    }
}

// SAFETY: the mapping is ours and written under `shadow`'s lock.
unsafe impl Send for VkHeap {}
unsafe impl Sync for VkHeap {}

impl VkHeap {
    fn new(gpu: &Gpu, heap: &crate::descriptor::Heap) -> anyhow::Result<VkHeap> {
        let l = layouts(gpu);
        let samplers = heap.samplers();
        let (count, slots, memory_base) = slots_for(gpu, samplers, heap.count());
        if count < heap.count() {
            super::once("heap-cut", format_args!("a view heap of {} slots: only the first {count} are mirrored", heap.count()));
        }
        let mut offsets = [0u64; HEAP_SETS];
        let mut at = 0u64;
        for set in 0..HEAP_SETS {
            let used = if samplers { set as u32 == sets::SAMPLER_HEAP } else { set as u32 != sets::SAMPLER_HEAP };
            if !used || l.size[set] == 0 {
                continue;
            }
            at = at.next_multiple_of(l.align);
            offsets[set] = at;
            at += l.size[set] * u64::from(slots);
        }
        let usage = vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | if samplers { vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT } else { vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT };
        let buffer = gpu.host_buffer_in(at.max(256), usage, on_card())?;
        // SAFETY: our buffer.
        let address = unsafe { gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer.buffer)) };
        let strides = if samplers {
            None
        } else {
            let b = gpu.host_buffer_in(u64::from(xl_shader::emit::SLOT_STRIDES_BYTES), vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS, on_card())?;
            // SAFETY: our mapping; zeros: no view anywhere yet.
            unsafe { std::ptr::write_bytes(b.ptr, 0, b.size as usize) };
            // SAFETY: our buffer.
            let a = unsafe { gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b.buffer)) };
            Some((b, a))
        };
        // Adopted before the first sync reads every slot, so no write falls
        // between the two.
        #[cfg(not(windows))]
        // (Or adopted already: this heap mirrored anew.)
        let marked = !samplers && (xl_nt::marks::adopt(heap.start, count) || xl_nt::marks::adopted(heap.start));
        #[cfg(windows)]
        let marked = false;
        if marked {
            tracing::info!(start = format_args!("{:#x}", heap.start), count, "vulkan: the view heap's slots are told by the title's code that writes them, not looked for on its pages");
            // Its new textures prepared ahead of the lane (`texahead`).
            if let Ok(g) = xl_vk::gpu() {
                super::texahead::start_looking(g);
            }
        }
        let mut shadow = vec![[0; 3]; count as usize];
        let mut slot_state = Slots::new(count);
        let raw = Raw { shadow: shadow.as_mut_ptr(), held: slot_state.held.as_mut_ptr(), shown: slot_state.sets.as_mut_ptr(), gone: slot_state.gone.as_mut_ptr() };
        let h = VkHeap {
            raw,
            gate: fill::Gate::new(),
            pages: (0..count.div_ceil(fill::PAGE)).map(|_| Mutex::new(())).collect(),
            claims: (0..count.div_ceil(fill::PAGE)).map(|_| std::sync::atomic::AtomicU8::new(0)).collect(),
            fills: fill::Cache::new(),
            marked,
            buffer,
            address,
            offsets,
            samplers,
            start: heap.start,
            count,
            step: heap.step(),
            strides,
            memory_base,
            index: if samplers || !slot_index_on() { None } else { Some(Index::new(gpu, count, memory_base, false)?) },
            shadow: Mutex::new(shadow),
            slots: Mutex::new(slot_state),
            // Tracking starts before the first sync reads every slot, so no
            // write falls between the two.
            #[cfg(not(windows))]
            // A marked heap is still watched, once a frame (not before every
            // submission): the title writes some slots by code no mark is
            // in (inlined copies), which the audit alone found seconds late
            // (`XEL_DESC_PAGES=1`).
            tracked: if marked {
                if marked_pages() { crate::dirty::watch(heap.start, u64::from(count) * heap.step()) } else { None }
            } else {
                crate::dirty::watch_eager(heap.start, u64::from(count) * heap.step())
            },
            fresh: std::sync::atomic::AtomicBool::new(true),
            sweep: std::sync::atomic::AtomicU32::new(0),
        };
        // Every slot null to begin with.
        for set in 0..HEAP_SETS {
            if (set == 0) != samplers || l.size[set] == 0 {
                continue;
            }
            let n = &l.null[set];
            if n.is_empty() {
                continue;
            }
            for i in 0..u64::from(slots) {
                // SAFETY: inside the buffer laid out above.
                unsafe { std::ptr::copy_nonoverlapping(n.as_ptr(), h.buffer.ptr.add((offsets[set] + i * l.size[set]) as usize), n.len()) };
            }
        }
        if !samplers {
            h.put_memory_windows(gpu);
        }
        if let Some(x) = &h.index {
            let mut b = vec![0u8; l.size[sets::SSBO_HEAP as usize] as usize];
            get(gpu, vk::DescriptorType::STORAGE_BUFFER, Data::Buffer(x.address(gpu), u64::from(VIEW_SLOTS) * 4, vk::Format::UNDEFINED), &mut b);
            h.put(sets::SSBO_HEAP, INDEX_SLOT, &b);
            tracing::info!(ids = memory_base, "vulkan: view slots name their descriptors by index (XEL_VK_SLOT_INDEX=0: in place)");
        }
        tracing::info!(samplers, count, title_count = heap.count(), bytes = at, start = format_args!("{:#x}", heap.start), gpu = format_args!("{address:#x}"), "vulkan: a descriptor heap mirrored");
        Ok(h)
    }

    /// Puts what was made of a record, the descriptors `bytes` of the arrays
    /// `sets` (in set order), at id `id` ([`Index`]); the arrays its last
    /// record was of and this one is not get the null descriptor (a freed
    /// id keeps its descriptors until it is taken again: no slot names it).
    fn place(&self, l: &Layouts, id: u32, sets: u16, bytes: &[u8]) {
        if let Some(x) = &self.index
            && let Some(e) = x.sets.get(id as usize)
        {
            let stale = e.load(std::sync::atomic::Ordering::Relaxed) & !sets;
            for set in 1..HEAP_SETS {
                if stale & 1 << set != 0 {
                    self.put_in(l, set as u32, id, &l.null[set]);
                }
            }
        }
        let mut at = 0;
        for set in 1..HEAP_SETS {
            if sets & 1 << set != 0 {
                let n = l.size[set] as usize;
                self.put_in(l, set as u32, id, &bytes[at..at + n]);
                at += n;
            }
        }
        if let Some(x) = &self.index
            && let Some(e) = x.sets.get(id as usize)
        {
            e.store(sets, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Ids for a sync that may take `need`: the free ones are found again
    /// ([`VkHeap::sweep_ids`]) when fewer are left (and some were taken
    /// since the last time: with as many in use, another sweep finds no
    /// more).
    fn ensure_ids(&self, slots: &Slots, need: u32) {
        let Some(x) = &self.index else { return };
        let want = need.min(self.memory_base / 2) as usize + IDS_SPARE as usize;
        let free = x.free_now();
        if free >= want {
            return;
        }
        let last = x.sweeps.load(std::sync::atomic::Ordering::Relaxed);
        // (The free ids the last sweep left, in the low bits.)
        if last != 0 && (last & 0xFFFF_FFFF) as usize <= free + IDS_SPARE as usize / 4 {
            return;
        }
        // (No fill in meanwhile: none holds an id it has not put.)
        let _shut = self.gate.shut();
        self.sweep_ids(slots);
    }

    /// Finds the ids no title slot and no record made before names, and
    /// makes them free. Only between slot writes: every id taken is then a
    /// slot's or a record's (or in a thread's block, which the sweep makes
    /// stale).
    fn sweep_ids(&self, slots: &Slots) {
        let Some(x) = &self.index else { return };
        let began = std::time::Instant::now();
        let limit = self.memory_base;
        let mut used = vec![0u64; limit.div_ceil(64) as usize];
        let mut mark = |id: u32| {
            if id < limit {
                used[id as usize / 64] |= 1 << (id % 64);
            }
        };
        for e in x.ids.iter() {
            mark(e.load(std::sync::atomic::Ordering::Relaxed));
        }
        for m in [&slots.made, &slots.made_constants] {
            for f in m.now.values().chain(m.before.values()) {
                mark(f.id);
            }
        }
        // (The gate is shut: no fill holds an id it has not put yet.)
        self.fills.each_id(&mut mark);
        let mut free = x.free.lock().unwrap_or_else(|e| e.into_inner());
        let before = free.len();
        free.clear();
        let top = x.top.load(std::sync::atomic::Ordering::Relaxed).min(limit);
        // Highest first: never taken, then those taken and not in use.
        free.extend((top..limit).rev());
        free.extend((0..top).rev().filter(|&id| used[id as usize / 64] >> (id % 64) & 1 == 0));
        let in_use = top as usize - (free.len() - (limit - top) as usize);
        let n = x.sweeps.load(std::sync::atomic::Ordering::Relaxed) >> 32;
        x.sweeps.store((n + 1) << 32 | free.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let ms = began.elapsed().as_secs_f64() * 1e3;
        super::timing::counted("slot index: sweeps", 0);
        if (n + 1).is_power_of_two() {
            tracing::info!(sweeps = n + 1, free_before = before, free = free.len(), in_use, top, ms, frame = crate::queue::frames_now(), "vulkan: view slot ids swept");
        }
    }

    fn put(&self, set: u32, slot: u32, bytes: &[u8]) {
        self.put_in(layouts(xl_vk::gpu().expect("device")), set, slot, bytes);
    }

    fn put_in(&self, l: &Layouts, set: u32, slot: u32, bytes: &[u8]) {
        let at = self.offsets[set as usize] + u64::from(slot) * l.size[set as usize];
        // SAFETY: inside our mapping (slot < count).
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.buffer.ptr.add(at as usize), bytes.len()) };
    }

    /// Mirrors the slots the title changed since the last time.
    /// Mirrors the slots the title changed since the last sync; returns
    /// (slots changed, slots read). Only the slots on pages the kernel saw
    /// written are read, when it tracks the heap.
    pub(crate) fn sync(&self, gpu: &Gpu) -> (u32, u32) {
        // The texture uploads its slot writes ask for are filled by the
        // worker threads meanwhile, all by the time it returns.
        let _fills = super::ahead::fills();
        // (The heap's locks before the gate, as every sync takes them.)
        let mut shadow = self.shadow.lock().unwrap_or_else(|e| e.into_inner());
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let slots = &mut *slots;
        slots.begin();
        let fresh = self.fresh.swap(false, std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(windows))]
        if self.marked && !fresh {
            // Fills of tables ([`VkHeap::fill`]) are kept only from the
            // pages the sync reads ([`VkHeap::claim`]). (What it reads is
            // found before: a table a fill is capturing meanwhile, its
            // marks taken here, is done once its pages are claimed, and is
            // found unchanged.)
            let marked = xl_nt::marks::take(self.start).unwrap_or_default();
            let marked: Vec<(u32, u32)> = marked.into_iter().map(|(a, n)| (a, (a + n).min(self.count))).collect();
            // The pages the kernel saw written since the last frame's poll:
            // what no mark told of is found here, a frame late at most.
            let seen = self.tracked.as_ref().map(|t| slot_ranges(self.start, self.step, self.count, &t.take()));
            // A share read whole each time, for what no mark told
            // (VIctoria's audit, of as many slots).
            let share = audit().min(self.count);
            let from = self.sweep.fetch_add(share, std::sync::atomic::Ordering::Relaxed) % self.count.max(1);
            let mut claimed = Vec::new();
            for r in [&marked[..], seen.as_deref().unwrap_or_default(), &[(from, (from + share).min(self.count))]] {
                self.claim(r, &mut claimed);
            }
            let (mut changed, mut read) = self.sync_ranges(gpu, &mut shadow, slots, marked, true);
            if let Some(seen) = seen {
                let (c, r) = self.sync_ranges(gpu, &mut shadow, slots, seen, true);
                (changed, read) = (changed + c, read + r);
            }
            let before = if missed_wanted() { Some(shadow[from as usize..(from + share).min(self.count) as usize].to_vec()) } else { None };
            let (missed, swept) = self.sync_ranges(gpu, &mut shadow, slots, vec![(from, (from + share).min(self.count))], false);
            if let Some(before) = before
                && missed > 0
            {
                for (k, old) in before.iter().enumerate() {
                    if *old != shadow[from as usize + k] {
                        xl_nt::marks::catch_writer(self.start + (u64::from(from) + k as u64) * self.step);
                    }
                }
            }
            if missed > 0 {
                super::once("heap-unmarked", format_args!("{missed} descriptor slots changed that no mark told of (a writer not hooked?)"));
                UNMARKED.fetch_add(u64::from(missed), std::sync::atomic::Ordering::Relaxed);
            }
            self.unclaim(&claimed);
            return (changed + missed, read + swept);
        }
        // Read whole, or a heap not marked: no fill in meanwhile.
        let _shut = self.gate.shut();
        #[cfg(not(windows))]
        if self.marked {
            let _ = xl_nt::marks::take(self.start);
            if fresh {
                if let Some(t) = &self.tracked {
                    let _ = t.take();
                }
                return self.sync_ranges(gpu, &mut shadow, slots, vec![(0, self.count)], true);
            }
        }
        #[cfg(not(windows))]
        let ranges = match (&self.tracked, fresh) {
            (Some(t), false) => {
                // What the last [`crate::dirty::poll`] found (once a
                // submission, before recording it).
                // The written slots first, so what the sweep finds beyond
                // them is what the kernel did not see.
                let seen = slot_ranges(self.start, self.step, self.count, &t.take());
                let (changed, read) = self.sync_ranges(gpu, &mut shadow, slots, seen, true);
                let share = self.count.div_ceil(SWEEP).max(1);
                let from = self.sweep.fetch_add(share, std::sync::atomic::Ordering::Relaxed) % self.count.max(1);
                let (missed, swept) = self.sync_ranges(gpu, &mut shadow, slots, vec![(from, (from + share).min(self.count))], false);
                if missed > 0 {
                    super::once("heap-missed", format_args!("{missed} descriptor slots changed that the kernel did not see written (the GPU writes descriptors?)"));
                }
                return (changed + missed, read + swept);
            }
            (Some(t), true) => {
                // Taken so the next sync starts from now.
                crate::dirty::poll();
                let _ = t.take();
                vec![(0, self.count)]
            }
            (None, _) => vec![(0, self.count)],
        };
        #[cfg(windows)]
        let ranges = vec![(0, self.count)];
        self.sync_ranges(gpu, &mut shadow, slots, ranges, true)
    }

    /// Mirrors slots `first..end` now if the mirror is free ([`table_filled`]):
    /// a sync of its own, as [`presync`]'s, on the calling thread (a title
    /// thread: it never waits for the locks). Whether it did.
    pub(crate) fn capture(&self, gpu: &Gpu, first: u32, end: u32) -> bool {
        if self.samplers || first >= end || self.fresh.load(std::sync::atomic::Ordering::Relaxed) {
            return false;
        }
        // Never waited for: a title thread waiting on another's fill spent
        // more than the fills saved (`table_fill_cost`: on 8 threads
        // spinning up to 40 us, 151 ms of the fill threads a frame for 8 ms
        // of the sync's 17).
        let (Ok(mut shadow), Ok(mut slots)) = (self.shadow.try_lock(), self.slots.try_lock()) else {
            super::timing::counted("table fill: heap busy", 0);
            return false;
        };
        let Some(_shut) = self.gate.try_shut() else {
            super::timing::counted("table fill: heap busy", 0);
            return false;
        };
        let _fills = super::ahead::fills();
        slots.begin();
        self.ensure_ids(&slots, end - first);
        // Not shared among threads: a table is a few slots, and the
        // fills are many threads' already. (Timed apart from the syncs'
        // slot writes.)
        let time = std::time::Instant::now();
        // Read now, so not again by the next sync: their marks are cleared
        // first (a write after this marks its slot again).
        if self.marked {
            xl_nt::marks::unmark(self.start, first, end);
        }
        FILLING.set(true);
        let (changed, _) = self.sync_serial(gpu, &mut shadow, &mut slots, vec![(first, end)], true);
        FILLING.set(false);
        slots.charge_got();
        super::timing::fill_mirrored(time.elapsed(), changed);
        true
    }

    /// [`presync`] of this heap: its marked slots alone (no audit, no
    /// sweep: those belong to [`VkHeap::sync`]). Nothing before the heap's
    /// first sync, which reads it whole.
    fn sync_marked(&self, gpu: &Gpu) -> u32 {
        #[cfg(windows)]
        return 0;
        #[cfg(not(windows))]
        {
            if !self.marked || self.fresh.load(std::sync::atomic::Ordering::Relaxed) || !xl_nt::marks::adopted(self.start) {
                return 0;
            }
            let _fills = super::ahead::fills();
            let mut shadow = self.shadow.lock().unwrap_or_else(|e| e.into_inner());
            let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            let _shut = self.gate.shut();
            let marked = xl_nt::marks::take(self.start).unwrap_or_default();
            if marked.is_empty() {
                return 0;
            }
            slots.begin();
            let time = std::time::Instant::now();
            let ranges = marked.into_iter().map(|(a, n)| (a, (a + n).min(self.count))).collect();
            let (changed, _) = self.sync_ranges(gpu, &mut shadow, &mut slots, ranges, true);
            super::timing::presync(time.elapsed(), changed);
            changed
        }
    }

    /// Mirrors the slots of `ranges` whose record changed. `told`: the
    /// title wrote them (marks, the kernel's record of writes, a heap read
    /// whole), so a slot [`let_go_stale_slots`] let go of is mirrored again
    /// even with the same record; else (the audit, the sweep) it stays null.
    fn sync_ranges(&self, gpu: &Gpu, shadow: &mut [[u32; 3]], slots: &mut Slots, ranges: Vec<(u32, u32)>, told: bool) -> (u32, u32) {
        if self.index.is_some() {
            // At most an id a slot written.
            let need = ranges.iter().map(|&(a, b)| u64::from(b.saturating_sub(a))).sum::<u64>();
            self.ensure_ids(slots, need.min(u64::from(u32::MAX)) as u32);
        }
        let (threads, least) = slots.threads();
        let r = if threads > 1 && self.shareable(slots) {
            let ranges = merged(ranges, self.count.min(shadow.len() as u32));
            if ranges.iter().map(|&(a, b)| b - a).sum::<u32>() >= least {
                self.sync_shared(gpu, shadow, slots, ranges, told, threads)
            } else {
                self.sync_serial(gpu, shadow, slots, ranges, told)
            }
        } else {
            self.sync_serial(gpu, shadow, slots, ranges, told)
        };
        slots.charge_got();
        r
    }

    /// [`VkHeap::sync_ranges`] on this thread alone.
    fn sync_serial(&self, gpu: &Gpu, shadow: &mut [[u32; 3]], slots: &mut Slots, ranges: Vec<(u32, u32)>, told: bool) -> (u32, u32) {
        let mut changed = 0;
        let mut read = 0;
        // Timed as a whole (reading the slots that did not change is a
        // small share): timed one by one, the clock cost 40 ns a write.
        let time = std::time::Instant::now();
        // The changed slots' views are looked up a batch at a time
        // ([`view_batch`]), then written in the same order.
        let batch = view_batch();
        // (Room for no more than the slots read: a table's sync is a few.)
        let room = batch.min(ranges.iter().map(|&(a, b)| b.saturating_sub(a) as usize).sum());
        let mut at_slots: Vec<u32> = Vec::with_capacity(room);
        let mut records: Vec<[u32; 3]> = Vec::with_capacity(room);
        let mut views: Vec<Option<View>> = Vec::with_capacity(room);
        for i in ranges.into_iter().flat_map(|(a, b)| a..b) {
            read += 1;
            let at = self.start + u64::from(i) * self.step;
            // SAFETY: the heap's memory (ours or the title's, committed while
            // the heap lives).
            let words = unsafe { (at as *const [u32; 3]).read_unaligned() };
            if shadow[i as usize] == words {
                if !(told && bit(&slots.gone, i)) {
                    continue;
                }
                set_bit(&mut slots.gone, i, false);
            } else if bit(&slots.gone, i) {
                set_bit(&mut slots.gone, i, false);
            }
            shadow[i as usize] = words;
            changed += 1;
            if batch <= 1 {
                let view = super::timing::sampled(super::timing::Part::SlotView, || crate::descriptor::view_of(words));
                self.write(gpu, i, slots, words, view.as_ref());
                continue;
            }
            at_slots.push(i);
            records.push(words);
            if records.len() == batch {
                self.write_batch(gpu, slots, &mut at_slots, &mut records, &mut views);
            }
        }
        self.write_batch(gpu, slots, &mut at_slots, &mut records, &mut views);
        if changed > 0 && !FILLING.get() {
            super::timing::part_add(super::timing::Part::SlotWrite, time.elapsed(), u64::from(changed));
        }
        (changed, read)
    }

    /// Whether a sync of this heap may be shared among threads
    /// ([`VkHeap::sync_shared`]): a view heap, the fast copies on
    /// ([`Fast::On`]), puts kept ([`puts_later`]), no counts
    /// (`XEL_VK_COUNTS`), and the records made before made with the title's
    /// memory where it is now (else [`Made::get`] starts them again).
    fn shareable(&self, slots: &Slots) -> bool {
        let spaced = crate::vk_memory::space().is_some();
        !self.samplers
            && slots.sync != 0
            && slots.fast == Fast::On
            && slots.puts_later()
            && !super::timing::counts_on()
            && slots.made.spaced == spaced
            && slots.made_constants.spaced == spaced
    }

    /// [`VkHeap::sync_ranges`] of `ranges` (sorted, apart: [`merged`])
    /// shared among `threads` threads ([`super::slotpool`]); the heap
    /// is left as the serial sync leaves it.
    ///
    /// The slots are cut into chunks of whole 64-slot groups, so each
    /// thread writes its own slots' shadow, `gone` bits, arrays shown,
    /// images held and descriptor bytes (the buffer is write-combined
    /// memory: threads may write it at once, at different places). While
    /// chunks run, the records made before are only read.
    ///
    /// 1. In chunks: slots are read and compared with the shadow, their
    ///    views looked up, and a slot whose outcome does not depend on the
    ///    order of the writes is written: a record made before of no image
    ///    or of an image looked up and shown in this sync, or one made from
    ///    its view alone (constants, buffer views, null).
    /// 2. Here, in slot order: the first slot left of each record is
    ///    written as the serial sync writes it (a texture view made, or
    ///    its image looked up and loaded: images are found and made on one
    ///    thread), after what the chunks found (older entries used,
    ///    records made) went into the records made before.
    /// 3. In chunks again: the other slots left, now copies of what step 2
    ///    looked up in this sync.
    /// 4. Here, in slot order: what is still left (an image gone since, a
    ///    view not made, the card copies told of a slot).
    ///
    /// Records are made and looked up in another order than the serial
    /// sync's, but a record's outcome in a sync is the same whichever of
    /// its slots comes first, so the bytes and images are the same
    /// (`a_shared_sync_leaves_the_heap_as_the_serial_one`).
    fn sync_shared(&self, gpu: &Gpu, shadow: &mut [[u32; 3]], slots: &mut Slots, ranges: Vec<(u32, u32)>, told: bool, threads: usize) -> (u32, u32) {
        let time = std::time::Instant::now();
        let chunks = chunked(&ranges, threads);
        let raw = Raw { shadow: shadow.as_mut_ptr(), held: slots.held.as_mut_ptr(), shown: slots.sets.as_mut_ptr(), gone: slots.gone.as_mut_ptr() };
        let sync = slots.sync;
        // Step 1.
        let outs: Vec<Mutex<Shared>> = chunks.iter().map(|_| Mutex::new(Shared::default())).collect();
        {
            let (made, made_constants) = (&slots.made, &slots.made_constants);
            let job = |k: usize| {
                let mut out = outs[k].lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: the chunks' slots are apart, in whole 64-slot
                // groups (`chunked`), and below `count` (`merged`); `slots`
                // is not touched otherwise until all have run.
                unsafe {
                    let items = self.scan_chunk(&raw, &chunks[k], told, &mut out);
                    self.place_chunk(gpu, &raw, &items, 0..items.len() as u32, made, made_constants, sync, &mut out);
                    // The first slot left of each record, for step 2.
                    let mut seen: std::collections::HashSet<u64, std::hash::BuildHasherDefault<Mix>> = Default::default();
                    let Shared { left, firsts, others, .. } = &mut *out;
                    left.retain(|&(at, alone)| {
                        if alone {
                            return true;
                        }
                        if seen.insert(Made::key(items[at as usize].1)) { firsts.push(at) } else { others.push(at) }
                        false
                    });
                    out.items = items;
                }
            };
            super::slotpool::run(threads, chunks.len(), &job);
        }
        let mut outs: Vec<Shared> = outs.into_iter().map(|o| o.into_inner().unwrap_or_else(|e| e.into_inner())).collect();
        let (mut changed, mut read) = (0, 0);
        let mut release = Vec::new();
        // The constants' records made before take what the chunks found on
        // another thread while step 2 runs (no texture is a constant).
        let split = split_made();
        let mut constants: (Vec<u64>, Vec<([u32; 3], Finished)>) = Default::default();
        for out in &mut outs {
            changed += out.changed;
            read += out.read;
            self.charge(out, &mut release);
            if split {
                constants.0.append(&mut out.older_constants);
                let (c, other): (Vec<_>, Vec<_>) = std::mem::take(&mut out.made).into_iter().partition(|(w, _)| constant_record(*w));
                constants.1.extend(c);
                out.made = other;
            }
        }
        // Step 2. The slots left: those of each chunk for step 3, and those
        // for step 4 (chunk, index of the item).
        let mut later = Sink::Later(Later::default());
        let mut rest: Vec<Vec<u32>> = Vec::with_capacity(outs.len());
        let mut leftover: Vec<(u32, u32, u32)> = Vec::new();
        {
            let mut made_constants = std::mem::take(&mut slots.made_constants);
            let side = Mutex::new((&mut made_constants, constants));
            let side = || {
                let mut g = side.lock().unwrap_or_else(|e| e.into_inner());
                let (made, (older, records)) = &mut *g;
                for key in older.drain(..) {
                    let _ = made.get(key);
                }
                for (words, f) in records.drain(..) {
                    made.keep(Made::key(words), f);
                }
            };
            // On this thread: textures are found, made and loaded here (as
            // the serial sync does, with this thread's uploads kept for the
            // workers: `ahead::fills`).
            let main = || {
                let (slots, outs, later, rest, leftover) = (&mut *slots, &mut outs, &mut later, &mut rest, &mut leftover);
                let mut firsts: std::collections::HashSet<u64, std::hash::BuildHasherDefault<Mix>> = Default::default();
                for (k, out) in outs.iter_mut().enumerate() {
                    // What the chunk found, then the first slot left of each
                    // record, in slot order.
                    self.publish(slots, out);
                    let mut others = std::mem::take(&mut out.others);
                    for &(at, _) in &out.left {
                        leftover.push((out.items[at as usize].0, k as u32, at));
                    }
                    out.left.clear();
                    for &at in &out.firsts {
                        let (i, words, ref view) = out.items[at as usize];
                        if firsts.insert(Made::key(words)) {
                            self.write_to(gpu, i, slots, words, view.as_ref(), later);
                        } else {
                            others.push(at);
                        }
                    }
                    rest.push(others);
                }
            };
            super::slotpool::run_beside(&side, main);
            slots.made_constants = made_constants;
        }
        // Step 3.
        if rest.iter().map(Vec::len).sum::<usize>() >= REST_MIN {
            let again: Vec<Mutex<Shared>> = rest.iter().map(|_| Mutex::new(Shared::default())).collect();
            {
                let (made, made_constants, outs) = (&slots.made, &slots.made_constants, &outs);
                let job = |k: usize| {
                    let mut out = again[k].lock().unwrap_or_else(|e| e.into_inner());
                    // SAFETY: as in step 1: chunk `k`'s slots, which step 2
                    // did not write (it wrote others).
                    unsafe { self.place_chunk(gpu, &raw, &outs[k].items, rest[k].iter().copied(), made, made_constants, sync, &mut out) };
                };
                super::slotpool::run(threads, rest.len(), &job);
            }
            for (k, out) in again.into_iter().enumerate() {
                let mut out = out.into_inner().unwrap_or_else(|e| e.into_inner());
                self.charge(&mut out, &mut release);
                self.publish(slots, &mut out);
                leftover.extend(out.left.iter().map(|&(at, _)| (outs[k].items[at as usize].0, k as u32, at)));
            }
        } else {
            for (k, r) in rest.iter().enumerate() {
                leftover.extend(r.iter().map(|&at| (outs[k].items[at as usize].0, k as u32, at)));
            }
        }
        // Step 4.
        leftover.sort_unstable();
        for (_, k, at) in leftover {
            let (i, words, ref view) = outs[k as usize].items[at as usize];
            self.write_to(gpu, i, slots, words, view.as_ref(), &mut later);
        }
        if let Sink::Later(l) = later {
            l.finish(self, slots);
        }
        // Images let go of here, as the serial sync does.
        drop(release);
        if changed > 0 {
            super::timing::part_add(super::timing::Part::SlotWrite, time.elapsed(), u64::from(changed));
        }
        (changed, read)
    }

    /// The times a chunk of [`VkHeap::sync_shared`] took are charged, and
    /// the images it let go of go to `release`.
    fn charge(&self, out: &mut Shared, release: &mut Vec<Arc<super::images::Image>>) {
        super::timing::part_add(super::timing::Part::SlotView, std::time::Duration::from_nanos(out.view_ns), out.views);
        super::timing::part_add(super::timing::Part::GetDescriptor, std::time::Duration::from_nanos(out.made_ns), out.gets);
        (out.view_ns, out.views, out.made_ns, out.gets) = (0, 0, 0, 0);
        release.append(&mut out.release);
    }

    /// What a chunk of [`VkHeap::sync_shared`] found goes into the records
    /// made before: older entries used, records made.
    fn publish(&self, slots: &mut Slots, out: &mut Shared) {
        for key in out.older.drain(..) {
            let _ = slots.made.get(key);
        }
        for key in out.older_constants.drain(..) {
            let _ = slots.made_constants.get(key);
        }
        let split = split_made();
        for (words, f) in out.made.drain(..) {
            let made = if split && constant_record(words) { &mut slots.made_constants } else { &mut slots.made };
            made.keep(Made::key(words), f);
        }
    }

    /// Step 1 of [`VkHeap::sync_shared`] for one chunk: the slots of
    /// `chunk` that changed (their shadow and `gone` bits as the serial
    /// sync leaves them), with their records and views.
    ///
    /// # Safety
    /// No other thread touches `chunk`'s slots in `raw` meanwhile, nor the
    /// bits of `raw.gone` of their 64-slot groups; they are below the
    /// heap's count.
    unsafe fn scan_chunk(&self, raw: &Raw, chunk: &[(u32, u32)], told: bool, out: &mut Shared) -> Vec<Item> {
        let mut at: Vec<(u32, [u32; 3])> = Vec::new();
        for i in chunk.iter().flat_map(|&(a, b)| a..b) {
            out.read += 1;
            let p = self.start + u64::from(i) * self.step;
            // SAFETY: the heap's memory (ours or the title's, committed while
            // the heap lives).
            let words = unsafe { (p as *const [u32; 3]).read_unaligned() };
            // SAFETY: slot `i` is this chunk's (the caller).
            let (shadow, gone) = unsafe { (&mut *raw.shadow.add(i as usize), &mut *raw.gone.add(i as usize / 64)) };
            let was_gone = *gone >> (i % 64) & 1 != 0;
            if *shadow == words {
                if !(told && was_gone) {
                    continue;
                }
                *gone &= !(1 << (i % 64));
            } else if was_gone {
                *gone &= !(1 << (i % 64));
            }
            *shadow = words;
            at.push((i, words));
        }
        out.changed += at.len() as u32;
        if at.is_empty() {
            return Vec::new();
        }
        let time = std::time::Instant::now();
        let mut items = Vec::with_capacity(at.len());
        let mut views = Vec::with_capacity(view_batch());
        let mut records = Vec::with_capacity(view_batch());
        for c in at.chunks(view_batch()) {
            records.clear();
            records.extend(c.iter().map(|&(_, w)| w));
            crate::descriptor::views_of(&records, &mut views);
            items.extend(c.iter().zip(views.drain(..)).map(|(&(i, w), v)| (i, w, v)));
        }
        out.view_ns += time.elapsed().as_nanos() as u64;
        out.views += items.len() as u64;
        items
    }

    /// Steps 1 and 3 of [`VkHeap::sync_shared`] for one chunk: of the slots
    /// `which` of `items`, those whose outcome does not depend on the order
    /// of the writes are written; the others are left (`out.left`, in
    /// order).
    ///
    /// # Safety
    /// As [`VkHeap::scan_chunk`], for the slots of `items`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn place_chunk(&self, gpu: &Gpu, raw: &Raw, items: &[Item], which: impl Iterator<Item = u32>, made: &Made, made_constants: &Made, sync: u64, out: &mut Shared) {
        if items.is_empty() {
            return;
        }
        let l = layouts(gpu);
        let split = split_made();
        let cache = super::cache::on();
        // Each slot's descriptors: made before, or made here.
        enum From<'m> {
            Made(&'m Finished),
            Here(usize),
        }
        let null = Finished { sets: 0, bytes: Box::new([]), stride: (0, 0), image: None, checked: 0, id: NULL_SLOT };
        // Made here, and the record of each to be kept.
        let mut here: Vec<(Finished, Option<[u32; 3]>)> = Vec::new();
        let mut puts: Vec<(u32, From<'_>)> = Vec::with_capacity(items.len());
        let mut holds: Vec<(u32, Option<Arc<super::images::Image>>)> = Vec::new();
        for at in which {
            let (i, words, ref view) = items[at as usize];
            let Some(v) = view else {
                // What [`VkHeap::make`] makes of no view: null everywhere.
                puts.push((i, From::Made(&null)));
                holds.push((i, None));
                continue;
            };
            // The card copies are told of such a slot on the sync's thread.
            if cache && buffer_view(v).is_some_and(|b| b.unordered) {
                out.left.push((at, true));
                continue;
            }
            let constant = split && constant_record(words);
            let (m, older) = if constant { (made_constants, &mut out.older_constants) } else { (made, &mut out.older) };
            let key = Made::key(words);
            let f = match m.now.get(&key) {
                Some(f) => Some(f),
                None => m.before.get(&key).inspect(|_| older.push(key)),
            };
            if let Some(f) = f {
                match &f.image {
                    None => {
                        puts.push((i, From::Made(f)));
                        holds.push((i, None));
                        continue;
                    }
                    // Looked up and shown in this sync: copied (as the
                    // serial sync's fast copies).
                    Some((w, _)) if f.checked == sync => {
                        // SAFETY: slot `i` is this chunk's.
                        let held = unsafe { &*raw.held.add(i as usize) };
                        if held.as_ref().is_some_and(|h| std::ptr::eq(Arc::as_ptr(h), w.as_ptr())) {
                            puts.push((i, From::Made(f)));
                            continue;
                        }
                        if let Some(image) = w.upgrade() {
                            puts.push((i, From::Made(f)));
                            holds.push((i, Some(image)));
                            continue;
                        }
                    }
                    Some(_) => {}
                }
                out.left.push((at, false));
                continue;
            }
            // Not made before: made here when its view alone says what it
            // is (no texture).
            if !matches!(v, View::Constant(..)) && buffer_view(v).is_none() {
                out.left.push((at, false));
                continue;
            }
            let mut got = (out.made_ns, out.gets);
            let (mut f, image, keep) = self.make_in(gpu, Some(v), &mut got, false);
            (out.made_ns, out.gets) = got;
            debug_assert!(image.is_none());
            f.checked = sync;
            puts.push((i, From::Here(here.len())));
            holds.push((i, None));
            here.push((f, keep.then_some(words)));
        }
        // The bytes first, then the images held (an atomic operation waits
        // for the write-combined bytes to drain: [`puts_later`]).
        for &(i, ref from) in &puts {
            let f = match *from {
                From::Made(f) => f,
                From::Here(k) => &here[k].0,
            };
            // SAFETY: slot `i` is this chunk's.
            let shown = unsafe { &mut *raw.shown.add(i as usize) };
            self.put_bytes(l, i, *shown, f.sets, f.stride, &f.bytes, f.id);
            *shown = f.sets;
        }
        drop(puts);
        for (i, image) in holds {
            // SAFETY: slot `i` is this chunk's.
            let held = unsafe { &mut *raw.held.add(i as usize) };
            if held.is_none() && image.is_none() {
                continue;
            }
            if let Some(old) = swap_held(held, image) {
                out.release.push(old);
            }
        }
        // What was made here goes to the records made before.
        out.made.extend(here.into_iter().filter_map(|(f, w)| Some((w?, f))));
    }

    /// Writes the slots `at_slots` from their records (read already), in
    /// order; both are left empty.
    fn write_batch(&self, gpu: &Gpu, slots: &mut Slots, at_slots: &mut Vec<u32>, records: &mut Vec<[u32; 3]>, views: &mut Vec<Option<View>>) {
        if records.is_empty() {
            return;
        }
        let time = std::time::Instant::now();
        #[cfg(not(windows))]
        crate::descriptor::views_of(records, views);
        #[cfg(windows)]
        {
            views.clear();
            views.extend(records.iter().map(|&w| crate::descriptor::view_of(w)));
        }
        super::timing::part_add(super::timing::Part::SlotView, time.elapsed(), records.len() as u64);
        if self.samplers || !slots.puts_later() {
            for ((&i, &words), view) in at_slots.iter().zip(records.iter()).zip(views.iter()) {
                self.write(gpu, i, slots, words, view.as_ref());
            }
        } else {
            let mut later = Sink::Later(Later::default());
            for ((&i, &words), view) in at_slots.iter().zip(records.iter()).zip(views.iter()) {
                self.write_to(gpu, i, slots, words, view.as_ref(), &mut later);
            }
            if let Sink::Later(l) = later {
                l.finish(self, slots);
            }
        }
        at_slots.clear();
        records.clear();
        views.clear();
    }

    /// Writes slot `slot` from the record `words`, which name `view`.
    fn write(&self, gpu: &Gpu, slot: u32, slots: &mut Slots, words: [u32; 3], view: Option<&View>) {
        let mut now = Sink::Now;
        self.write_to(gpu, slot, slots, words, view, &mut now);
    }

    /// [`VkHeap::write`], its descriptor bytes and the image it holds
    /// given to `sink`.
    fn write_to(&self, gpu: &Gpu, slot: u32, slots: &mut Slots, words: [u32; 3], view: Option<&View>, sink: &mut Sink) {
        let l = layouts(gpu);
        if self.samplers {
            let desc = match view {
                Some(View::Sampler(w)) => super::samplers::Desc::from_words(w),
                // `CreateSamplerX`: the console's own description.
                Some(View::ConsoleSampler(w)) => super::samplers::Desc::from_console(w),
                _ => super::samplers::Desc::linear(),
            };
            let s = super::samplers::sampler(gpu, &desc);
            let mut b = vec![0u8; l.size[0] as usize];
            get(gpu, vk::DescriptorType::SAMPLER, Data::Sampler(s), &mut b);
            self.put(sets::SAMPLER_HEAP, slot, &b);
            return;
        }
        let Slots { held, sets: shown, made, made_constants, sync, fast, lean, got, .. } = slots;
        let (sync, fast, lean) = (*sync, *fast, *lean);
        let made = if split_made() && constant_record(words) { made_constants } else { made };
        let (Some(held), Some(shown)) = (held.get_mut(slot as usize), shown.get_mut(slot as usize)) else { return };
        if lean && view.is_none() && !super::timing::counts_on() {
            // What [`VkHeap::make`] makes of no view, put as it is.
            sink.put_null(self, slot, shown);
            sink.hold(slot, held, None);
            return;
        }
        let key = Made::key(words);
        // A writable buffer view tells the card copies (`cache`) each time a
        // slot is given it, made before or not: copies of its pages made
        // since the first time would miss the GPU's writes.
        if super::cache::on()
            && let Some(v) = view
            && let Some(b) = buffer_view(v)
            && b.unordered
        {
            super::cache::unordered_seen(b.address, b.bytes);
            if b.counter != 0 {
                super::cache::unordered_seen(b.counter, 4);
            }
        }
        if view.is_some()
            && let Some(f) = super::timing::sampled(super::timing::Part::SlotFind, || made.get(key))
        {
            // Looked up and shown already in this sync: copied, holding the
            // image found then (while it lives).
            if fast != Fast::Off && sync != 0 && f.checked == sync {
                // The slot holds that image already: nothing to take or let go.
                if fast == Fast::On
                    && let Some((w, _)) = &f.image
                    && held.as_ref().is_some_and(|h| std::ptr::eq(Arc::as_ptr(h), w.as_ptr()))
                {
                    super::timing::counted("slot write: fast", 1);
                    sink.put(self, slot, f, shown);
                    return;
                }
                let image = match &f.image {
                    Some((w, _)) => w.upgrade().map(Some),
                    None => Some(None),
                };
                if let Some(image) = image {
                    if fast == Fast::Check {
                        let now = view.and_then(|v| super::record::texture_image(gpu, v)).map(|(i, _, _)| i);
                        if let (Some(i), Some(now)) = (&image, &now)
                            && !Arc::ptr_eq(i, now)
                        {
                            FAST_WRONG.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            super::once("slot-fast-wrong", format_args!("slot fast: another image for a record checked in this sync (slot {slot})"));
                        }
                    }
                    super::timing::counted("slot write: fast", 0);
                    sink.put(self, slot, f, shown);
                    sink.hold(slot, held, image);
                    return;
                }
            }
            // Made before: copied, unless its image went (then made again).
            // Still the image the view's resource has: one made again
            // under the same record (a scene's targets remade at a load) is
            // another image, and the old view would show the old one.
            let image = match &f.image {
                Some((w, unordered)) => super::timing::sampled(super::timing::Part::SlotShown, || {
                    w.upgrade()
                        .filter(|i| view.and_then(|v| super::record::texture_image(gpu, v)).is_none_or(|(now, _, _)| Arc::ptr_eq(&now, i)))
                        .inspect(|i| super::images::shown(gpu, i, *unordered))
                })
                .map(Some),
                None => Some(None),
            };
            if image.is_none() {
                super::timing::counted("made again: image gone", 0);
            }
            if let Some(image) = image {
                f.checked = sync;
                super::timing::sampled(super::timing::Part::SlotPut, || sink.put(self, slot, f, shown));
                // Swapped after the slot changed: what it showed before may go.
                sink.hold(slot, held, image);
                return;
            }
        }
        if super::timing::counts_on() {
            let kind = match view {
                None => "made: no view",
                Some(View::Constant(..)) => "made: constants",
                Some(v) if buffer_view(v).is_some() => "made: buffer view",
                Some(_) => "made: texture view",
            };
            super::timing::counted(kind, u32::from(made.seen(key)));
        }
        let (mut f, image, keep) = if lean { self.make_in(gpu, view, got, true) } else { self.make(gpu, view) };
        // (Its image was looked up and shown in the making.)
        f.checked = sync;
        sink.put(self, slot, &f, shown);
        sink.hold(slot, held, image);
        if keep {
            made.insert(key, f);
        }
    }

    /// What is made of `view` for a slot: the descriptors, the image it
    /// shows, and whether it may be kept for the next slot given the same
    /// record (not when a texture view could not be made: memory may be
    /// short only now).
    fn make(&self, gpu: &Gpu, view: Option<&View>) -> (Finished, Option<Arc<super::images::Image>>, bool) {
        let mut got = (0, 0);
        let r = self.make_in(gpu, view, &mut got, false);
        super::timing::part_add(super::timing::Part::GetDescriptor, std::time::Duration::from_nanos(got.0), got.1);
        r
    }

    /// [`VkHeap::make`], the time and count of the descriptors got added
    /// to `got` (not to the shared counts: threads making at once would
    /// wait for each other's). `lean` ([`slot_lean`]): the time of one make
    /// in [`GET_SAMPLE`] is taken, charged that many times over.
    fn make_in(&self, gpu: &Gpu, view: Option<&View>, got: &mut (u64, u64), lean: bool) -> (Finished, Option<Arc<super::images::Image>>, bool) {
        // Read once: looked up for each of ~90,000 slot writes a frame, the
        // environment cost more than the writes.
        static DUMMY: OnceLock<bool> = OnceLock::new();
        static NULL: OnceLock<Option<String>> = OnceLock::new();
        let l = layouts(gpu);
        let mut shows = None;
        let stride = view.and_then(stride_of).unwrap_or((0, 0));
        let mut keep = view.is_some();
        // What each array gets: null unless the view is of its kind.
        let mut out: [Option<Data>; HEAP_SETS] = Default::default();
        match view {
            Some(View::Constant(address, size)) => {
                out[sets::CBV_HEAP as usize] = Some(Data::Buffer(super::address(*address), u64::from(*size), vk::Format::UNDEFINED));
            }
            Some(v) => {
                if let Some(b) = buffer_view(v) {
                    let (at, range) = (super::address(b.address), b.bytes);
                    out[sets::SSBO_HEAP as usize] = Some(Data::Buffer(at, range, vk::Format::UNDEFINED));
                    let format = if b.format == vk::Format::UNDEFINED { vk::Format::R32_UINT } else { b.format };
                    if b.unordered {
                        out[sets::UAV_TEXEL_HEAP as usize] = Some(Data::Buffer(at, range, format));
                        if b.counter != 0 {
                            out[sets::UAV_COUNTER_HEAP as usize] = Some(Data::Buffer(super::address(b.counter), 4, vk::Format::R32_UINT));
                        }
                    } else {
                        out[sets::SRV_TEXEL_HEAP as usize] = Some(Data::Buffer(at, range, format));
                    }
                } else if *DUMMY.get_or_init(|| std::env::var_os("XEL_VK_DUMMY").is_some()) {
                    let d = dummy(gpu);
                    out[sets::SRV_IMAGE_HEAP as usize] = Some(Data::Image(d, vk::ImageLayout::GENERAL));
                } else if let Some((view, unordered, image)) = super::timing::part(super::timing::Part::TextureView, || super::record::texture_view(gpu, v)) {
                    let set = if unordered { sets::UAV_IMAGE_HEAP } else { sets::SRV_IMAGE_HEAP };
                    out[set as usize] = Some(Data::Image(view, vk::ImageLayout::GENERAL));
                    shows = Some((image, unordered));
                } else {
                    keep = false;
                }
            }
            None => {}
        }
        if let Some(null) = NULL.get_or_init(|| std::env::var("XEL_VK_NULL").ok()) {
            for (name, set) in [("cbv", sets::CBV_HEAP), ("srv", sets::SRV_IMAGE_HEAP), ("uav", sets::UAV_IMAGE_HEAP), ("ssbo", sets::SSBO_HEAP)] {
                if null.contains(name) {
                    out[set as usize] = None;
                }
            }
        }
        let mut made = 0u16;
        let mut bytes = Vec::new();
        if lean {
            thread_local! {
                static N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
            }
            // The bytes allocated once, at their size.
            let size: u64 = (1..HEAP_SETS).filter(|&set| out[set].is_some() && set_type(set as u32).is_some()).map(|set| l.size[set]).sum();
            bytes = vec![0; size as usize];
            let timed = size > 0
                && N.with(|c| {
                    let n = c.get().wrapping_add(1);
                    c.set(n);
                    n % GET_SAMPLE == 0
                });
            let t0 = timed.then(std::time::Instant::now);
            let mut at = 0;
            for set in 1..HEAP_SETS {
                let Some(t) = set_type(set as u32) else { continue };
                if let Some(d) = out[set].take() {
                    let n = l.size[set] as usize;
                    get(gpu, t, d, &mut bytes[at..at + n]);
                    at += n;
                    got.1 += 1;
                    made |= 1 << set;
                }
            }
            if let Some(t0) = t0 {
                got.0 += t0.elapsed().as_nanos() as u64 * u64::from(GET_SAMPLE);
            }
        }
        for set in 1..HEAP_SETS {
            if lean {
                break;
            }
            let Some(t) = set_type(set as u32) else { continue };
            if let Some(d) = out[set].take() {
                let at = bytes.len();
                bytes.resize(at + l.size[set] as usize, 0);
                let b = &mut bytes[at..];
                let t0 = std::time::Instant::now();
                get(gpu, t, d, b);
                got.0 += t0.elapsed().as_nanos() as u64;
                got.1 += 1;
                made |= 1 << set;
            }
        }
        let image = shows.as_ref().map(|(i, unordered)| (Arc::downgrade(i), *unordered));
        // With a table of slot indices: put in the arrays once, at an id of
        // its own.
        let mut id = NULL_SLOT;
        if let Some(x) = &self.index
            && made != 0
        {
            match x.take() {
                Some(at) => {
                    self.place(l, at, made, &bytes);
                    id = at;
                }
                None => {
                    // Made again when next written (`ensure_ids` sweeps
                    // before the next sync's writes).
                    super::once("slot-ids", format_args!("a view heap's slot ids ran out: slots shown null until the next sync"));
                    fill::NO_ID.set(true);
                    super::timing::counted("slot index: no id", 0);
                    made = 0;
                    keep = false;
                }
            }
        }
        // (Its bytes are in the arrays at its id: none kept.)
        let bytes = if self.index.is_some() { Box::default() } else { bytes.into_boxed_slice() };
        (Finished { sets: made, bytes, stride, image, checked: 0, id }, shows.map(|(i, _)| i), keep)
    }

    /// Puts `f` in slot `slot`, whose arrays `shown` are not null (then
    /// `f`'s). An array that was null and stays so is not written: a view
    /// is of one or two kinds, and the other writes into the mapping cost
    /// some 60 ns a slot write.
    /// Gives slot `slot` the null descriptor in every array it was not
    /// null in.
    fn null_slot(&self, slot: u32, shown: &mut u16) {
        let l = layouts(xl_vk::gpu().expect("device"));
        self.put_stride_word(slot, (0, 0));
        if let Some(x) = &self.index {
            x.put(slot, NULL_SLOT);
            *shown = 0;
            return;
        }
        for set in 1..HEAP_SETS {
            if *shown & 1 << set != 0 {
                self.put(set as u32, slot, &l.null[set]);
            }
        }
        *shown = 0;
    }

    fn put_finished(&self, slot: u32, f: &Finished, shown: &mut u16) {
        let l = layouts(xl_vk::gpu().expect("device"));
        self.put_bytes(l, slot, *shown, f.sets, f.stride, &f.bytes, f.id);
        *shown = f.sets;
    }

    /// [`VkHeap::put_finished`] of a slot whose arrays `before` were not
    /// null, given the arrays `sets`, descriptors `bytes` (in set order)
    /// and strides-table entry `stride`; with a table of slot indices, only
    /// its id `id` goes in, at the slot ([`Index`]).
    #[allow(clippy::too_many_arguments)]
    fn put_bytes(&self, l: &Layouts, slot: u32, before: u16, sets: u16, stride: (u32, u64), bytes: &[u8], id: u32) {
        self.put_stride_word(slot, stride);
        if let Some(x) = &self.index {
            x.put(slot, id);
            return;
        }
        let mut at = 0;
        for set in 1..HEAP_SETS {
            let n = l.size[set] as usize;
            if sets & 1 << set != 0 {
                self.put_in(l, set as u32, slot, &bytes[at..at + n]);
                at += n;
            } else if before & 1 << set != 0 {
                self.put_in(l, set as u32, slot, &l.null[set]);
            }
        }
    }
}

impl VkHeap {
    /// Fills the slots after the title's that title memory by address is
    /// read through: a zero buffer, then the space buffer's windows.
    fn put_memory_windows(&self, gpu: &Gpu) {
        let l = layouts(gpu);
        let set = sets::SSBO_HEAP;
        let size = l.size[set as usize] as usize;
        if size == 0 {
            return;
        }
        let mut b = vec![0u8; size];
        get(gpu, vk::DescriptorType::STORAGE_BUFFER, Data::Buffer(zeros(gpu), ZEROS, vk::Format::UNDEFINED), &mut b);
        self.put(set, self.memory_base, &b);
        let Some(space) = crate::vk_memory::space() else { return };
        let (window, windows) = memory_windows(gpu);
        // As many as `slots_for` left room for: the title's memory may have
        // gone on the device since (more windows), and the rest would land
        // on the null slot and past it.
        let room = INDEX_SLOT.saturating_sub(self.memory_base + 1);
        for w in 0..windows.min(room) {
            let start = u64::from(w) * window;
            let range = window.min(space.size - start);
            get(gpu, vk::DescriptorType::STORAGE_BUFFER, Data::Buffer(space.address + start, range, vk::Format::UNDEFINED), &mut b);
            self.put(set, self.memory_base + 1 + w, &b);
        }
    }

    /// Enters slot `slot`'s view in the strides table: its bytes per
    /// element (with the integer-format bits) and its title address, as
    /// [`stride_of`] gives them ((0, 0): no buffer view).
    fn put_stride_word(&self, slot: u32, (word, address): (u32, u64)) {
        use xl_shader::emit::{SLOT_STRIDES_COUNT, VIEW_ADDRESSES};
        let Some((b, _)) = &self.strides else { return };
        if slot >= SLOT_STRIDES_COUNT {
            return;
        }
        // SAFETY: inside the table's mapping (slot < SLOT_STRIDES_COUNT).
        unsafe {
            let p = b.ptr as *mut u32;
            p.add(slot as usize).write_volatile(word);
            let a = p.add(VIEW_ADDRESSES as usize / 4 + 2 * slot as usize);
            a.write_volatile(address as u32);
            a.add(1).write_volatile((address >> 32) as u32);
        }
    }
}

/// The bytes of each window of the space buffer that title memory by
/// address is read through, and how many there are: storage buffer views
/// of at most 2 GiB (byte offsets in a window stay 32-bit) and at most the
/// device's limit.
pub(crate) fn memory_windows(gpu: &Gpu) -> (u64, u32) {
    let limit = u64::from(gpu.properties.limits.max_storage_buffer_range).max(1 << 16);
    let window = (1u64 << 31).min(1 << (63 - limit.leading_zeros()));
    let size = crate::vk_memory::space().map_or(0, |s| s.size);
    (window, size.div_ceil(window) as u32)
}

/// Bytes of the zero buffer ([`zeros`]): a 64 KiB page of title memory, and
/// room after it. A page the title has none of is read here at its own
/// offset in the page, and an access of several dwords that starts in the
/// page's last bytes (a pointer of all ones) ends past the page: past the
/// buffer, that was memory the card has none of.
const ZEROS: u64 = (1 << 16) + ZEROS_PAST;
/// The longest access by address: a node of 128 bytes; a page of the card.
const ZEROS_PAST: u64 = 4096;

/// A buffer of zeros shaders may read (and write: nothing reads it back).
pub(crate) fn zeros(gpu: &Gpu) -> u64 {
    static Z: OnceLock<u64> = OnceLock::new();
    *Z.get_or_init(|| {
        let a = scratch(gpu, ZEROS);
        tracing::info!(gpu = format_args!("{a:#x}"), bytes = ZEROS, "vulkan: the zero buffer that title memory by address reads where the title has none");
        a
    })
}

/// A zeroed device-addressable buffer of `bytes`, kept for the process's
/// life; its GPU address (0 if it could not be made).
pub(crate) fn scratch(gpu: &Gpu, bytes: u64) -> u64 {
    scratch_mapped(gpu, bytes).0
}

/// [`scratch`], with the host's mapping of it (null: none).
pub(crate) fn scratch_mapped(gpu: &Gpu, bytes: u64) -> (u64, usize) {
    match gpu.host_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) {
        Ok(b) => {
            // SAFETY: our mapping.
            unsafe { std::ptr::write_bytes(b.ptr, 0, bytes as usize) };
            // SAFETY: our buffer.
            let a = unsafe { gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b.buffer)) };
            let ptr = b.ptr as usize;
            std::mem::forget(b);
            (a, ptr)
        }
        Err(e) => {
            super::once("scratch", format_args!("no scratch buffer of {bytes} bytes: {e:#}"));
            (0, 0)
        }
    }
}

/// The directory of title memory by 64 KiB page that shaders reading it by
/// address look in (root SRV `t<xl_shader::emit::SLOT_MEMORY>`): two dwords
/// a page, the copy (window `w` is `w + 1`; 0: none) and the page's byte
/// in it. Fixed: all of the space is in the windows, always.
pub(crate) fn memory_directory(gpu: &Gpu) -> u64 {
    static D: OnceLock<u64> = OnceLock::new();
    *D.get_or_init(|| {
        use xl_shader::emit::MEMORY_PAGES;
        let bytes = u64::from(MEMORY_PAGES) * 8;
        let Ok(b) = gpu.host_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) else {
            return 0;
        };
        let (window, _) = memory_windows(gpu);
        let (first, end) = (xl_nt::um::SPACE.0 as u64, xl_nt::um::SPACE.1 as u64);
        let words = directory_words(window, first, end);
        // SAFETY: our mapping of `bytes`, which `words` fills exactly.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), b.ptr as *mut u32, words.len()) };
        // SAFETY: our buffer.
        let a = unsafe { gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b.buffer)) };
        std::mem::forget(b);
        a
    })
}

/// The directory's dwords for windows of `window` bytes over title space
/// `[first, end)`; the last entry stays empty (the shaders clamp to it).
/// The slots `[first, end)` (of `count`, `step` bytes apart from `start`)
/// that the written byte ranges touch, in order, without overlaps.
fn slot_ranges(start: u64, step: u64, count: u32, written: &[(u64, u64)]) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    let end = start + step * u64::from(count);
    for &(a, b) in written {
        let (a, b) = (a.max(start), b.min(end));
        if a >= b {
            continue;
        }
        let first = ((a - start) / step) as u32;
        let last = ((b - start).div_ceil(step) as u32).min(count);
        match out.last_mut() {
            Some(l) if l.1 >= first => l.1 = l.1.max(last),
            _ => out.push((first, last)),
        }
    }
    out
}

fn directory_words(window: u64, first: u64, end: u64) -> Vec<u32> {
    use xl_shader::emit::MEMORY_PAGES;
    let mut words = vec![0u32; 2 * MEMORY_PAGES as usize];
    for page in 0..u64::from(MEMORY_PAGES - 1) {
        let va = page << 16;
        if va < first || va >= end {
            continue;
        }
        let rel = va - first;
        words[2 * page as usize] = (rel / window) as u32 + 1;
        words[2 * page as usize + 1] = (rel % window) as u32;
    }
    words
}

/// A buffer view's strides-table word and title address (`None`: not a
/// buffer view). Structured: the stride; raw: 1 (the index is the byte);
/// typed: the format's bytes, with `VIEW_INTEGER` (and `VIEW_SIGNED`) for
/// integer formats.
fn stride_of(v: &View) -> Option<(u32, u64)> {
    use xl_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    // A ray-tracing structure's view is no buffer view, but the programs
    // that walk the structure read its address here all the same.
    if let Some(a) = structure_address(v) {
        return Some((0, a));
    }
    let b = buffer_view(v)?;
    let desc: Option<[u32; 10]> = match v {
        View::Shader(_, d) | View::Unordered(_, _, d) => *d,
        View::Placed(_, _, d) => {
            let mut w = [0u32; 10];
            w.copy_from_slice(&d[..10]);
            Some(w)
        }
        _ => None,
    };
    let Some(d) = desc else { return Some((1, b.address)) };
    let unordered = matches!(v, View::Unordered(..) | View::Placed(true, ..));
    let (stride, flags) = if unordered { (d[5], d[8]) } else { (d[7], d[8]) };
    let word = if stride != 0 {
        stride
    } else if flags & 1 != 0 {
        1
    } else {
        let kind = match d[0] {
            3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => VIEW_INTEGER,
            4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => VIEW_INTEGER | VIEW_SIGNED,
            _ => 0,
        };
        super::formats::element_bytes(d[0]).unwrap_or(0) | kind
    };
    Some((word, b.address))
}

/// A buffer view: start, bytes, texel format, whether unordered access,
/// and its counter's address.
pub(crate) struct BufferView {
    pub address: u64,
    pub bytes: u64,
    pub format: vk::Format,
    pub unordered: bool,
    pub counter: u64,
}

const BUFFER_DIMENSION: u32 = 1;
/// The view dimension of a ray-tracing structure
/// (`D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`).
const STRUCTURE_DIMENSION: u32 = 11;

/// The title address of the ray-tracing structure a structure's view names
/// (`None`: not such a view). It has no resource: its description holds the
/// address (dwords 4 and 5), and the program walks the structure from there
/// itself.
pub(crate) fn structure_address(v: &View) -> Option<u64> {
    match v {
        View::Shader(_, Some(d)) if d[1] == STRUCTURE_DIMENSION => Some(u64::from(d[4]) | u64::from(d[5]) << 32),
        _ => None,
    }
}

/// The address a program finds in a view's descriptor of title memory and
/// uses as a pointer (`xl_shader::emit::USER_VIEW_ADDRESS`): where a buffer
/// view starts, or the structure of a ray-tracing structure's view. `None`:
/// neither.
pub(crate) fn view_address(v: &View) -> Option<u64> {
    structure_address(v).or_else(|| buffer_view(v).map(|b| b.address))
}

/// The descriptor of a table that a user-data word of kind
/// `USER_VIEW_ADDRESS` names: `dword` counts the table's dwords (a
/// descriptor is eight of them, 32 bytes), not its descriptors.
pub(crate) fn table_view_handle(table: u64, dword: u32) -> u64 {
    table + 4 * u64::from(dword)
}

/// The buffer a view shows, if it is a buffer view.
pub(crate) fn buffer_view(v: &View) -> Option<BufferView> {
    let word64 = |w: &[u32], i: usize| u64::from(w[i]) | u64::from(w[i + 1]) << 32;
    // (base, whole bytes, view description words, unordered, counter base)
    let (base, whole, desc, unordered, counter): (u64, u64, Option<[u32; 10]>, bool, u64) = match v {
        View::Shader(r, d) => {
            let (p, n) = crate::resource::buffer_bytes(*r as This)?;
            (p as u64, n, *d, false, 0)
        }
        View::Unordered(r, c, d) => {
            let (p, n) = crate::resource::buffer_bytes(*r as This)?;
            let counter = crate::resource::buffer_bytes(*c as This).map_or(0, |(p, _)| p as u64);
            (p as u64, n, *d, true, counter)
        }
        View::Placed(u, resource, d) => {
            if resource[0] != BUFFER_DIMENSION {
                return None;
            }
            let mut w = [0u32; 10];
            w.copy_from_slice(&d[..10]);
            (word64(d, 10), word64(resource, 4), Some(w), *u, 0)
        }
        _ => return None,
    };
    let Some(d) = desc else {
        return Some(BufferView { address: base, bytes: whole, format: vk::Format::R32_UINT, unordered, counter: 0 });
    };
    if d[1] != BUFFER_DIMENSION {
        return None;
    }
    // SRV: first @4, count @6, stride @7, flags @8. UAV: first @2, count
    // @4, stride @5, counter offset @6, flags @8.
    let (first, count, stride, flags, counter_offset) =
        if unordered { (word64(&d, 2), d[4], d[5], d[8], word64(&d, 6)) } else { (word64(&d, 4), d[6], d[7], d[8], 0) };
    const RAW: u32 = 1;
    let element = if flags & RAW != 0 {
        4
    } else if stride != 0 {
        stride
    } else {
        super::formats::element_bytes(d[0]).unwrap_or(4)
    };
    let format = if flags & RAW != 0 || stride != 0 { vk::Format::R32_UINT } else { super::formats::vk(d[0]) };
    let start = base + first * u64::from(element);
    let bytes = u64::from(count) * u64::from(element);
    let room = whole.saturating_sub(first * u64::from(element));
    Some(BufferView {
        address: start,
        bytes: if whole != 0 { bytes.min(room) } else { bytes },
        format,
        unordered,
        counter: if counter != 0 { counter + counter_offset } else { 0 },
    })
}

static HEAPS: Mutex<Option<HashMap<usize, Arc<VkHeap>>>> = Mutex::new(None);

/// The view heap the title fills its descriptor tables in
/// ([`table_filled`]): the last large view heap mirrored, never let go of.
static FILLED_HEAP: std::sync::atomic::AtomicPtr<VkHeap> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

thread_local! {
    /// The thread mirrors a table it filled ([`VkHeap::capture`]): its slot
    /// writes are not the syncs'.
    static FILLING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The fewest slots of a heap tables are filled in ([`FILLED_HEAP`]): the
/// title's has 1.2M; small view heaps are a tool's.
const FILLED_HEAP_LEAST: u32 = 1 << 16;

/// The title has filled the descriptor table at `table` whole, `slots`
/// slots of 32 bytes (`super::tablefill`): they are mirrored now, on the
/// title's thread, unless the heap's mirror is busy (a sync, another
/// fill) or not read whole yet; then the sync mirrors them, as their
/// marks tell it. Whether they were.
pub(crate) fn table_filled(table: u64, slots: u32) -> bool {
    let p = FILLED_HEAP.load(std::sync::atomic::Ordering::Acquire);
    // SAFETY: an `Arc`'s pointer, never let go of.
    let Some(h) = (unsafe { p.as_ref() }) else { return false };
    if slots == 0 || table < h.start || (table - h.start) % h.step != 0 {
        return false;
    }
    let first = (table - h.start) / h.step;
    if first >= u64::from(h.count) {
        return false;
    }
    let first = first as u32;
    let Ok(gpu) = xl_vk::gpu() else { return false };
    let end = first.saturating_add(slots.min(1024)).min(h.count);
    if super::tablefill::locked() {
        return h.capture(gpu, first, end);
    }
    let time = std::time::Instant::now();
    let Some(f) = h.fill(gpu, first, end) else { return false };
    super::timing::fill_mirrored(time.elapsed(), f.changed);
    true
}

/// The mirror of title heap `heap`, made on first use; `None` for heaps
/// shaders do not see.
pub(crate) fn mirror(gpu: &Gpu, heap: This) -> Option<Arc<VkHeap>> {
    if heap.is_null() {
        return None;
    }
    let h = crate::descriptor::heap(heap);
    if !h.shader_visible() {
        return None;
    }
    let mut all = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    let all = all.get_or_insert_with(HashMap::new);
    if let Some(m) = all.get(&(heap as usize))
        && m.start == h.start
        && m.count == slots_for(gpu, h.samplers(), h.count()).0
    {
        return Some(m.clone());
    }
    match VkHeap::new(gpu, h) {
        Ok(m) => {
            let m = Arc::new(m);
            all.insert(heap as usize, m.clone());
            // Only when the fills are mirrored: else nothing reads it, and
            // each large heap's mirror (288 MiB of the 4 GiB descriptor
            // buffers may take) was kept for the run for nothing, the one
            // before it too once another was made.
            if !m.samplers && m.count >= FILLED_HEAP_LEAST && super::tablefill::on() {
                // Kept for the run (a fill may be reading it as another
                // mirror is made).
                FILLED_HEAP.store(Arc::into_raw(m.clone()).cast_mut(), std::sync::atomic::Ordering::Release);
            }
            Some(m)
        }
        Err(e) => {
            super::once("heap", format_args!("no descriptor buffer for a heap: {e:#}"));
            None
        }
    }
}

/// Where each set's array starts in an empty heap's buffer, and the
/// buffer's bytes. Every array has as many slots as a shader may index:
/// the translator clamps a view index to [`NULL_SLOT`] and a sampler index
/// to [`SAMPLER_SLOTS`]` - 1`, whatever heap is bound, so an empty heap
/// of 16 slots (as it was) was read up to megabytes past its 4 KiB. When
/// every view type's null descriptor is all zero bytes (`zero_nulls`) the
/// view arrays lie over each other in one zeroed array of the largest
/// descriptor (64 MiB instead of 288).
fn empty_layout(size: &[u64; HEAP_SETS], align: u64, samplers: bool, zero_nulls: bool) -> ([u64; HEAP_SETS], u64) {
    let slots = u64::from(if samplers { SAMPLER_SLOTS } else { VIEW_SLOTS });
    let mut offsets = [0u64; HEAP_SETS];
    let mut at = 0u64;
    for set in 0..HEAP_SETS {
        if (set == 0) != samplers || size[set] == 0 {
            continue;
        }
        if !samplers && zero_nulls {
            at = at.max(size[set] * slots);
            continue;
        }
        at = at.next_multiple_of(align.max(1));
        offsets[set] = at;
        at += size[set] * slots;
    }
    (offsets, at.max(256))
}

/// An empty heap of each kind, bound when the title binds none: every slot
/// a shader may read ([`empty_layout`]) is the null descriptor. Made when
/// first asked for.
pub(crate) fn empty(gpu: &Gpu, samplers: bool) -> &'static VkHeap {
    static E: [OnceLock<VkHeap>; 2] = [OnceLock::new(), OnceLock::new()];
    E[usize::from(samplers)].get_or_init(|| {
        let s = samplers;
        let l = layouts(gpu);
        let zero_nulls = !s && (1..HEAP_SETS).all(|set| l.null[set].iter().all(|&b| b == 0));
        let (offsets, bytes) = empty_layout(&l.size, l.align, s, zero_nulls);
        let slots = u64::from(if s { SAMPLER_SLOTS } else { VIEW_SLOTS });
        let usage = vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | if s { vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT } else { vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT };
        let buffer = gpu.host_buffer_in(bytes, usage, on_card()).expect("empty heap");
        if zero_nulls {
            // SAFETY: our mapping of `bytes`.
            unsafe { std::ptr::write_bytes(buffer.ptr, 0, bytes as usize) };
        } else {
            for set in 0..HEAP_SETS {
                if (set == 0) != s || l.size[set] == 0 || l.null[set].is_empty() {
                    continue;
                }
                for i in 0..slots {
                    // SAFETY: inside the buffer laid out above.
                    unsafe { std::ptr::copy_nonoverlapping(l.null[set].as_ptr(), buffer.ptr.add((offsets[set] + i * l.size[set]) as usize), l.null[set].len()) };
                }
            }
        }
        // SAFETY: our buffer.
        let address = unsafe { gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer.buffer)) };
        // Said once: a list that draws with no heap of this kind bound
        // reads nulls for every table (and where this buffer is, should a
        // GPU fault name an address near it).
        tracing::warn!(samplers = s, bytes, gpu = format_args!("{address:#x}"), frame = crate::queue::frames_now(), "vulkan: a list draws with no descriptor heap of this kind bound: an empty one (all null) is bound");
        // Its table of slot indices: every slot names slot 0, null.
        let index = (!s && slot_index_on()).then(|| Index::new(gpu, 0, 0, true).expect("empty heap's slot table"));
        if let Some(x) = &index {
            let set = sets::SSBO_HEAP as usize;
            let mut b = vec![0u8; l.size[set] as usize];
            get(gpu, vk::DescriptorType::STORAGE_BUFFER, Data::Buffer(x.address(gpu), u64::from(VIEW_SLOTS) * 4, vk::Format::UNDEFINED), &mut b);
            let at = offsets[set] + u64::from(INDEX_SLOT) * l.size[set];
            // SAFETY: inside the buffer laid out above (VIEW_SLOTS per array).
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), buffer.ptr.add(at as usize), b.len()) };
        }
        let mut shadow = vec![[0; 3]; 16];
        let mut slot_state = Slots::new(16);
        let raw = Raw { shadow: shadow.as_mut_ptr(), held: slot_state.held.as_mut_ptr(), shown: slot_state.sets.as_mut_ptr(), gone: slot_state.gone.as_mut_ptr() };
        VkHeap {
            raw,
            gate: fill::Gate::new(),
            pages: Box::default(),
            claims: Box::default(),
            fills: fill::Cache::new(),
            marked: false,
            buffer,
            address,
            offsets,
            samplers: s,
            start: 0,
            count: 16,
            step: 32,
            strides: None,
            memory_base: 0,
            index,
            slots: Mutex::new(slot_state),
            shadow: Mutex::new(shadow),
            #[cfg(not(windows))]
            tracked: None,
            fresh: std::sync::atomic::AtomicBool::new(false),
            sweep: std::sync::atomic::AtomicU32::new(0),
        }
    })
}

/// A 16x16 RGBA float image's view (diagnostics).
fn dummy(gpu: &Gpu) -> vk::ImageView {
    static D: OnceLock<usize> = OnceLock::new();
    let raw = *D.get_or_init(|| {
        let mut w = [0u32; 14];
        // dimension 3 (2D), width 16, height 16, depth 1, mips 1, format 2.
        w[0] = 3;
        w[4] = 16;
        w[6] = 16;
        w[7] = 1 | 1 << 16;
        w[8] = 2;
        w[9] = 1;
        let desc = crate::resource::ResourceDesc::from_words(&w);
        let i = super::images::of_placed(gpu, 0x1000, &desc).expect("dummy image");
        use xl_vk::ash::vk::Handle;
        i.view(gpu, vk::Format::UNDEFINED, Some(vk::ImageViewType::TYPE_2D), 0, 1, 0, 1, true).expect("view").as_raw() as usize
    });
    use xl_vk::ash::vk::Handle;
    vk::ImageView::from_raw(raw as u64)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// [`AHEAD`] for the tests of other modules that prepare textures
    /// ahead: the prepared ones are one table, which a test here empties
    /// (`textures_prepared_and_not_taken_go` drops what is not taken).
    ///
    /// Textures are prepared ahead (`texahead`, off in tests) while it is
    /// held, and no longer once it is let go of.
    pub(crate) fn hold_ahead() -> AheadTurn {
        let held = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
        super::super::texahead::set_for_test(true);
        AheadTurn(held)
    }

    /// A test's turn at the textures prepared ahead ([`hold_ahead`]).
    pub(crate) struct AheadTurn(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

    impl Drop for AheadTurn {
        fn drop(&mut self) {
            // Off again before the next test's turn.
            super::super::texahead::set_for_test(false);
        }
    }

    #[test]
    fn an_access_by_address_in_the_last_bytes_of_a_page_stays_in_the_zero_buffer() {
        // The widest: a 128-byte node, or sixteen dwords, from the page's
        // last byte.
        assert!(0xffff + 128 <= ZEROS);
        assert_eq!(ZEROS % 4096, 0);
    }

    /// A structure's view with no structure yet names address 0: the
    /// tracer then reads the zero buffer (no page below the space has a
    /// copy), never a stale address.
    #[test]
    fn a_view_of_no_structure_yet_names_no_address() {
        let mut d = [0u32; 10];
        d[1] = STRUCTURE_DIMENSION;
        assert_eq!(view_address(&View::Shader(0, Some(d))), Some(0));
        assert_eq!(stride_of(&View::Shader(0, Some(d))), Some((0, 0)));
        let words = directory_words(1 << 31, xl_nt::um::SPACE.0 as u64, xl_nt::um::SPACE.1 as u64);
        assert_eq!(&words[..2], &[0, 0]);
        assert_eq!(&words[words.len() - 2..], &[0, 0]);
    }

    /// The title's tracers (`CS_ScreenProbes_TraceRays_*`, f22a76fc) take
    /// their structures' addresses from the views at descriptors 1, 3 and 6
    /// of their table: user-data words of table dwords 8, 24 and 48. The
    /// word named descriptors 8, 24 and 48 once (a buffer of bin counts,
    /// and nothing), and a structure's view gave no address at all: every
    /// ray of the frame missed, and nothing indoors had indirect light.
    #[test]
    fn a_tracer_is_told_the_address_of_the_structure_its_view_names() {
        // Dwords of a table, eight to a descriptor of 32 bytes.
        let table = 0x7000_0000_1000u64;
        for (dword, descriptor) in [(0u32, 0u64), (8, 1), (24, 3), (48, 6)] {
            assert_eq!(table_view_handle(table, dword), table + 32 * descriptor);
        }
        // A structure's view: no resource, dimension 11, the address in
        // dwords 4 and 5 of its description.
        let mut d = [0u32; 10];
        d[1] = STRUCTURE_DIMENSION;
        (d[4], d[5]) = (0x37a9_2000, 0xe);
        let structure = View::Shader(0, Some(d));
        assert_eq!(structure_address(&structure), Some(0xe_37a9_2000));
        assert_eq!(view_address(&structure), Some(0xe_37a9_2000));
        // In the table of addresses by heap slot too (a structure picked at
        // a computed index), with no stride.
        assert_eq!(stride_of(&structure), Some((0, 0xe_37a9_2000)));
        // No structure: a view of another dimension, or without description.
        d[1] = 4;
        assert_eq!(structure_address(&View::Shader(0, Some(d))), None);
        assert_eq!(structure_address(&View::Shader(0, None)), None);
        assert_eq!(view_address(&View::Shader(0, None)), None);
    }

    /// Every array of an empty heap holds every slot a translated shader
    /// may index (view indices clamp to the null slot, sampler indices to
    /// 2,047), laid over each other or not.
    #[test]
    fn an_empty_heap_holds_every_slot_a_shader_may_read() {
        let size = [16u64, 16, 32, 16, 16, 32, 16, 0, 16];
        for zero_nulls in [false, true] {
            let (offsets, bytes) = empty_layout(&size, 4, false, zero_nulls);
            for set in 1..HEAP_SETS {
                assert!(offsets[set] + size[set] * (u64::from(NULL_SLOT) + 1) <= bytes, "set {set}, laid over: {zero_nulls}");
            }
            assert_eq!(bytes, if zero_nulls { 32 << 21 } else { 144 << 21 });
        }
        let (offsets, bytes) = empty_layout(&size, 4, true, false);
        assert_eq!((offsets[0], bytes), (0, 16 * 2048));
        // What the translator clamps a sampler index to (`heap_handle_at`).
        assert!(SAMPLER_SLOTS >= 2048);
    }

    /// The buffers bound as heaps are as large as what shaders may index
    /// in them: a title sampler heap of 128 has 2,048 slots, and the empty
    /// heaps bound when a list binds none are full size, all null.
    #[test]
    fn bound_heaps_are_as_large_as_shaders_index() {
        let Ok(gpu) = xl_vk::gpu() else { return };
        let l = layouts(gpu);
        assert_eq!(slots_for(gpu, true, 128), (128, 2048, 0));
        assert_eq!(slots_for(gpu, true, 4000), (4000, 4000, 0));
        let s = empty(gpu, true);
        assert!(s.buffer.size >= s.offsets[0] + l.size[0] * 2048, "{}", s.buffer.size);
        // SAFETY: inside the buffer (checked above).
        let last = unsafe { std::slice::from_raw_parts(s.buffer.ptr.add((s.offsets[0] + l.size[0] * 2047) as usize), l.size[0] as usize) };
        assert_eq!(last, &l.null[0][..], "the last sampler a shader may read is the null one");
        let v = empty(gpu, false);
        for set in 1..HEAP_SETS {
            if l.size[set] == 0 {
                continue;
            }
            assert!(v.buffer.size >= v.offsets[set] + l.size[set] * u64::from(VIEW_SLOTS), "set {set}: {}", v.buffer.size);
            // SAFETY: inside the buffer (checked above).
            let null = unsafe { std::slice::from_raw_parts(v.buffer.ptr.add((v.offsets[set] + l.size[set] * u64::from(NULL_SLOT)) as usize), l.size[set] as usize) };
            assert_eq!(null, &l.null[set][..], "set {set}: the null slot is null");
        }
        println!("empty heaps: views {} MiB at {:#x}, samplers {} bytes at {:#x}", v.buffer.size >> 20, v.address, s.buffer.size, s.address);
    }

    /// Each 64 KiB page of title memory names its window (1-based) and its
    /// byte in it; pages outside the space, and the last, name none.
    #[test]
    fn the_memory_directory_names_window_and_offset() {
        let window = 1u64 << 31;
        let first = 4u64 << 20;
        let end = first + 3 * window;
        let w = directory_words(window, first, end);
        let page = |va: u64| (w[2 * (va >> 16) as usize], w[2 * (va >> 16) as usize + 1]);
        assert_eq!(page(0), (0, 0), "below the space");
        assert_eq!(page(first), (1, 0));
        assert_eq!(page(first + 0x30000), (1, 0x30000));
        assert_eq!(page(first + window), (2, 0));
        assert_eq!(page(first + 2 * window + 0x10000), (3, 0x10000));
        let last = u64::from(xl_shader::emit::MEMORY_PAGES - 1) << 16;
        assert_eq!(page(last), (0, 0), "the last entry stays empty");
    }

    /// Written byte ranges become the slots they touch: partial slots
    /// count, ranges past the heap are cut, touching ones merge.
    #[test]
    fn written_bytes_name_the_slots_they_touch() {
        let s = 0x10_0000;
        assert_eq!(slot_ranges(s, 32, 1000, &[]), []);
        assert_eq!(slot_ranges(s, 32, 1000, &[(s, s + 4096)]), [(0, 128)]);
        assert_eq!(slot_ranges(s, 32, 1000, &[(s + 4096, s + 8192), (s + 8192, s + 12288)]), [(128, 384)]);
        // A slot of 48 bytes across a page boundary is read from either page.
        assert_eq!(slot_ranges(s, 48, 1000, &[(s + 4096, s + 8192)]), [(85, 171)]);
        // Before the heap and past its end.
        assert_eq!(slot_ranges(s, 32, 100, &[(s - 4096, s + 64), (s + 4096, s + 8192)]), [(0, 2)]);
    }

    /// A heap the title writes through its CPU: after the first sync, a
    /// sync reads only the slots on written pages (and its sweep's share),
    /// and still mirrors every change; a slot changed without the kernel
    /// seeing it (as by the GPU) is found by the sweep within SWEEP syncs.
    #[test]
    fn a_sync_reads_only_slots_the_title_wrote() {
        let name = "a_sync_reads_only_slots_the_title_wrote";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        if let Err(why) = crate::dirty::available() {
            return xl_vk::skip_test(name, why);
        }
        let (heap, start) = crate::descriptor::test_view_heap(100_000);
        let m = test_mirror_of(gpu, heap);
        assert!(m.tracked.is_some(), "the heap's memory is tracked");
        assert_eq!({ crate::dirty::poll(); m.sync(gpu) }, (0, 100_000), "the first sync reads it whole");
        // The heap's first and last pages are shared with other memory
        // (it is 64-byte aligned, not page aligned): writes there by
        // anything else read the heap's slots on them, 2 pages at most.
        // Each sync also sweeps a SWEEP-th of the heap.
        let share = 100_000u32.div_ceil(SWEEP);
        let edges = |read: u32| read <= 2 * 128 + share;
        let quiet = { crate::dirty::poll(); m.sync(gpu) };
        assert!(quiet.0 == 0 && edges(quiet.1), "nothing written, at most the edges read: {quiet:?}");
        let slot = |i: u64| start + 32 * i;
        crate::descriptor::create_cbv(std::ptr::null(), &[0x10_0000, 0, 256, 0], slot(5));
        crate::descriptor::create_cbv(std::ptr::null(), &[0x20_0000, 0, 512, 0], slot(70_000));
        let (changed, read) = { crate::dirty::poll(); m.sync(gpu) };
        assert_eq!(changed, 2);
        // Each write touched one page of 128 slots (the heap starts aligned).
        assert!(read <= 4 * 128 + 2 + share, "read {read} slots");
        let quiet = { crate::dirty::poll(); m.sync(gpu) };
        assert!(quiet.0 == 0 && edges(quiet.1), "{quiet:?}");
        // The same record written again changes nothing, and is read.
        crate::descriptor::create_cbv(std::ptr::null(), &[0x10_0000, 0, 256, 0], slot(5));
        let (changed, read) = { crate::dirty::poll(); m.sync(gpu) };
        assert_eq!(changed, 0);
        assert!(read > 0);
        // A change the kernel cannot see: the shadow made stale by hand.
        m.shadow.lock().unwrap()[40_000] = [1, 2, 3];
        let found: u32 = (0..SWEEP).map(|_| { crate::dirty::poll(); m.sync(gpu) }.0).sum();
        assert_eq!(found, 1, "the sweep finds it once in a round");
    }

    /// A heap whose slots are marked (`xl_nt::marks`) reads, after its
    /// first sync, only the marked slots and an audit share: our calls' and
    /// the title's marked writes are found at once, an unmarked one only
    /// when the audit comes to it, and nothing else is read.
    #[test]
    fn a_marked_heap_reads_only_marked_slots_and_its_audit() {
        let name = "a_marked_heap_reads_only_marked_slots_and_its_audit";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        const N: u32 = 100_000;
        let (heap, start) = crate::descriptor::test_view_heap(N);
        assert!(xl_nt::marks::adopt_now(start, N), "no other heap adopted in this process");
        let m = test_mirror_of(gpu, heap);
        assert!(m.marked, "marked");
        assert_eq!(m.sync(gpu), (0, N), "the first sync reads it whole");
        // (Its pages, if watched, are handed out by a poll only: another
        // test's may add to what is read, never to what changed.)
        let quiet = m.sync(gpu);
        assert_eq!(quiet.0, 0, "nothing marked: nothing changed");
        assert!(quiet.1 >= AUDIT, "the audit share at least");
        let slot = |i: u64| start + 32 * i;
        // Our own call marks its slot.
        crate::descriptor::create_cbv(std::ptr::null(), &[0x10_0000, 0, 256, 0], slot(50_000));
        // The title's code: a record copied in and marked (as the hooked
        // stores and copies do).
        // SAFETY: slots of the heap.
        let words = unsafe { (slot(50_000) as *const [u32; 3]).read_unaligned() };
        // SAFETY: as above.
        unsafe { (slot(60_000) as *mut [u32; 3]).write_unaligned(words) };
        xl_nt::marks::mark_range(slot(60_000), 32);
        let (changed, read) = m.sync(gpu);
        assert_eq!(changed, 2, "the two marked slots");
        assert!(read >= 2 + AUDIT, "and the audit");
        // A write no mark tells of: found once the audit reaches it, and only then.
        // SAFETY: as above.
        unsafe { (slot(90_000) as *mut [u32; 3]).write_unaligned(words) };
        let before = UNMARKED.load(std::sync::atomic::Ordering::Relaxed);
        let rounds = N.div_ceil(AUDIT);
        let found: u32 = (0..rounds).map(|_| m.sync(gpu).0).sum();
        assert_eq!(found, 1, "the audit finds it once in a round");
        assert!(UNMARKED.load(std::sync::atomic::Ordering::Relaxed) - before <= 1);
        // With its pages watched, an unmarked write is found at the next
        // sync after a poll, not when the audit comes to it.
        if m.tracked.is_some() {
            let other = unsafe { (slot(50_001) as *const [u32; 3]).read_unaligned() };
            let mut w = words;
            w[2] ^= 0x40;
            assert_ne!(w, other);
            // SAFETY: as above.
            unsafe { (slot(95_000) as *mut [u32; 3]).write_unaligned(w) };
            crate::dirty::poll();
            assert!(m.sync(gpu).0 >= 1, "found by its page at once");
        }
        // Mirrored ahead of the sync ([`presync`]): the marked slots only,
        // and the sync after it finds them done.
        let w = words;
        // SAFETY: as above.
        unsafe { (slot(70_000) as *mut [u32; 3]).write_unaligned(w) };
        xl_nt::marks::mark_range(slot(70_000), 32);
        assert_eq!(m.sync_marked(gpu), 1, "the marked slot");
        assert_eq!(slot_bytes_all(gpu, &m, 70_000), slot_bytes_all(gpu, &m, 50_000), "as the slot the record came from");
        assert_eq!(m.sync_marked(gpu), 0, "once");
        let after = slot_bytes_all(gpu, &m, 70_000);
        assert_eq!(m.sync(gpu).0, 0, "nothing left for the sync");
        assert_eq!(slot_bytes_all(gpu, &m, 70_000), after, "the sync leaves what was mirrored ahead");
        // The same bytes as a sync alone makes of the same record.
        // SAFETY: as above.
        unsafe { (slot(71_000) as *mut [u32; 3]).write_unaligned(w) };
        xl_nt::marks::mark_range(slot(71_000), 32);
        assert_eq!(m.sync(gpu).0, 1);
        assert_eq!(slot_bytes_all(gpu, &m, 71_000), after, "as the sync mirrors it");
        // A table filled whole (`tablefill`): mirrored at the fill, its
        // marks cleared, so the next sync does not visit it again.
        for i in 80_000..80_008 {
            // SAFETY: as above.
            unsafe { (slot(i) as *mut [u32; 3]).write_unaligned(w) };
        }
        xl_nt::marks::mark_range(slot(80_000), 8 * 32);
        assert!(m.capture(gpu, 80_000, 80_008), "mirrored at the fill");
        for i in 80_000..80_008 {
            assert_eq!(slot_bytes_all(gpu, &m, i), after, "slot {i} as the sync mirrors it");
        }
        assert_eq!(m.sync_marked(gpu), 0, "its marks were cleared");
        assert_eq!(m.sync(gpu).0, 0, "nothing left for the sync");
        // With the mirror busy the fill leaves the table to the sync, marked.
        for i in 81_000..81_004 {
            // SAFETY: as above.
            unsafe { (slot(i) as *mut [u32; 3]).write_unaligned(w) };
        }
        xl_nt::marks::mark_range(slot(81_000), 4 * 32);
        {
            let _busy = m.shadow.lock().unwrap();
            assert!(!m.capture(gpu, 81_000, 81_004), "busy: left");
        }
        assert_eq!(m.sync_marked(gpu), 4, "still marked, mirrored by the sync");
        assert_eq!(slot_bytes_all(gpu, &m, 81_003), after);
        xl_nt::marks::let_go(start);
        assert_eq!(m.sync_marked(gpu), 0, "not once the heap is let go of");
    }

    /// A slot's descriptors in every array, and its stride word.
    fn slot_bytes_all(gpu: &Gpu, m: &VkHeap, slot: u32) -> (Vec<Vec<u8>>, (u32, u64)) {
        ((1..HEAP_SETS).filter(|&s| set_type(s as u32).is_some()).map(|s| slot_bytes(gpu, m, s, slot)).collect(), slot_stride(m, slot))
    }

    /// The records of `textures` placed 2D texture views (64x64 RGBA8, each
    /// in 64 KiB of memory of its own), of `constants` constant buffer views
    /// and of `buffers` placed structured buffer views (unordered access),
    /// as the title's slots hold them.
    fn test_records(textures: u32, constants: u32, buffers: u32) -> Vec<[u32; 3]> {
        let (_, scratch) = crate::descriptor::test_view_heap(1);
        let mut out = Vec::new();
        // SAFETY: a fresh anonymous mapping of our own, kept for the run.
        let memory = unsafe {
            libc::mmap(std::ptr::null_mut(), ((textures as usize) + 1) << 16, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
        };
        assert_ne!(memory, libc::MAP_FAILED);
        let base = (memory as u64).next_multiple_of(1 << 16);
        for t in 0..u64::from(textures) {
            let mut r = [0u32; 14];
            // dimension 3 (2D), 64x64, depth 1, mips 1, format 28 (RGBA8).
            r[0] = 3;
            r[4] = 64;
            r[6] = 64;
            r[7] = 1 | 1 << 16;
            r[8] = 28;
            r[9] = 1;
            let mut d = [0u32; 16];
            // Format 28, a 2D texture view of mip 0, one mip.
            d[0] = 28;
            d[1] = 4;
            d[5] = 1;
            let at = base + (t << 16);
            (d[10], d[11]) = (at as u32, (at >> 32) as u32);
            crate::descriptor::create_placed_srv(std::ptr::null(), &r, &d, scratch);
            // SAFETY: the slot just written.
            out.push(unsafe { (scratch as *const [u32; 3]).read_unaligned() });
        }
        for c in 0..constants {
            crate::descriptor::create_cbv(std::ptr::null(), &[0x10_0000 + c * 256, 0, 256, 0], scratch);
            // SAFETY: the slot just written.
            out.push(unsafe { (scratch as *const [u32; 3]).read_unaligned() });
        }
        for b in 0..buffers {
            let mut r = [0u32; 14];
            // A buffer of 4 KiB.
            r[0] = BUFFER_DIMENSION;
            r[4] = 4096;
            let mut d = [0u32; 16];
            // Unordered access to 64 elements of 16 bytes from the first.
            d[1] = BUFFER_DIMENSION;
            d[4] = 64;
            d[5] = 16;
            let at = 0x20_0000 + u64::from(b) * 4096;
            (d[10], d[11]) = (at as u32, (at >> 32) as u32);
            crate::descriptor::create_placed_uav(std::ptr::null(), &r, &d, scratch);
            // SAFETY: the slot just written.
            out.push(unsafe { (scratch as *const [u32; 3]).read_unaligned() });
        }
        out
    }

    /// The descriptor bytes of array `set` that slot `slot` of `m` shows:
    /// at the slot, or at the id the slot's entry in its table of slot
    /// indices names ([`Index`]).
    fn slot_bytes(gpu: &Gpu, m: &VkHeap, set: usize, slot: u32) -> Vec<u8> {
        let n = layouts(gpu).size[set];
        let at = m.offsets[set] + u64::from(resolved(m, slot)) * n;
        // SAFETY: inside the mapping (slot < count).
        unsafe { std::slice::from_raw_parts(m.buffer.ptr.add(at as usize), n as usize) }.to_vec()
    }

    /// The descriptors made of a record, in set order: kept with it, or at
    /// its id ([`Index`]).
    fn finished_bytes(gpu: &Gpu, m: &VkHeap, f: &Finished) -> Vec<u8> {
        if m.index.is_none() {
            return f.bytes.to_vec();
        }
        let l = layouts(gpu);
        let mut out = Vec::new();
        for set in 1..HEAP_SETS {
            if f.sets & 1 << set != 0 {
                let at = m.offsets[set] + u64::from(f.id) * l.size[set];
                // SAFETY: inside the heap's mapping.
                out.extend_from_slice(unsafe { std::slice::from_raw_parts(m.buffer.ptr.add(at as usize), l.size[set] as usize) });
            }
        }
        out
    }

    /// Where slot `slot` of `m` finds its descriptors: its table entry (as
    /// the shaders read it, from the buffer), else the slot itself.
    fn resolved(m: &VkHeap, slot: u32) -> u32 {
        match &m.index {
            // SAFETY: inside the table's mapping (VIEW_SLOTS dwords).
            Some(x) if slot < VIEW_SLOTS => {
                let id = unsafe { (x.buffer.ptr as *const u32).add(slot as usize).read_volatile() };
                if slot < m.count {
                    assert_eq!(id, x.id(slot), "slot {slot}: the table's entry is the one kept");
                }
                id
            }
            _ => slot,
        }
    }

    /// The strides-table word and address at slot `slot` of `m`.
    fn slot_stride(m: &VkHeap, slot: u32) -> (u32, u64) {
        let p = m.strides.as_ref().expect("a view heap").0.ptr as *const u32;
        let a = xl_shader::emit::VIEW_ADDRESSES as usize / 4 + 2 * slot as usize;
        // SAFETY: inside the table's mapping.
        unsafe { (p.add(slot as usize).read(), u64::from(p.add(a).read()) | u64::from(p.add(a + 1).read()) << 32) }
    }

    /// A view heap of `count` slots and its mirror. The title's memory is
    /// on the device first, as when the runtime mirrors heaps (a space
    /// installed by another test between a mirror's making and its memory
    /// windows' puts windows past the null slot, into the next array).
    fn test_mirror(gpu: &Gpu, count: u32) -> (Arc<VkHeap>, u64) {
        crate::vk_memory::install();
        let (heap, start) = crate::descriptor::test_view_heap(count);
        (test_mirror_of(gpu, heap), start)
    }

    /// Tests that hold mirrors at once, at most. A view mirror's buffer is
    /// 288 MiB, and a process's descriptor buffers all lie in 4 GiB (RADV
    /// gives them memory of 32-bit addresses only): past about a dozen
    /// mirrors at once the next one is refused (out of device memory). A
    /// test holds two at most, and the shared ones (`ahead_mirror`, the
    /// empty heaps) stay for the run.
    const MIRROR_TESTS: u32 = 4;

    /// Tests holding mirrors now ([`MIRROR_TESTS`] at most), and their
    /// turns.
    static MIRROR_GATE: (Mutex<u32>, std::sync::Condvar) = (Mutex::new(0), std::sync::Condvar::new());

    /// A test thread's turn to hold mirrors, and the mirrors it made: when
    /// the test ends (its thread exits, passed or failed) those nothing
    /// else holds are let go of, and the turn passes on.
    struct MirrorTurn {
        made: Vec<std::sync::Weak<VkHeap>>,
    }

    impl Drop for MirrorTurn {
        fn drop(&mut self) {
            for m in self.made.drain(..).filter_map(|w| w.upgrade()) {
                // Only the map and `m` hold it: the test's own.
                if Arc::strong_count(&m) == 2 {
                    let_go_mirror(m);
                }
            }
            let (n, turns) = &MIRROR_GATE;
            *n.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
            turns.notify_one();
        }
    }

    thread_local! {
        /// This test thread's [`MirrorTurn`], taken at its first mirror. (Run
        /// one at a time, on one thread, the tests share one turn.)
        static TURN: std::cell::RefCell<Option<MirrorTurn>> = const { std::cell::RefCell::new(None) };
    }

    /// The mirror of test heap `heap`, made in this test's turn
    /// ([`MIRROR_TESTS`]).
    fn test_mirror_of(gpu: &Gpu, heap: This) -> Arc<VkHeap> {
        TURN.with_borrow_mut(|turn| {
            if turn.is_none() {
                let (n, turns) = &MIRROR_GATE;
                let mut n = turns.wait_while(n.lock().unwrap_or_else(|e| e.into_inner()), |n| *n >= MIRROR_TESTS).unwrap_or_else(|e| e.into_inner());
                *n += 1;
                *turn = Some(MirrorTurn { made: Vec::new() });
            }
            let m = mirror(gpu, heap).expect("a mirror");
            turn.as_mut().expect("a turn").made.push(Arc::downgrade(&m));
            m
        })
    }

    /// Lets go of a test's mirror: its buffers are freed (test processes
    /// make only so many).
    fn let_go_mirror(m: Arc<VkHeap>) {
        if let Some(all) = HEAPS.lock().unwrap().as_mut() {
            all.retain(|_, h| !Arc::ptr_eq(h, &m));
        }
        drop(m);
    }

    /// Mirrors every slot that changed: read whole, as the first sync
    /// does (the write tracking may see a write a sync later when tests
    /// poll at once).
    fn sync_all(gpu: &Gpu, m: &VkHeap) -> u32 {
        m.fresh.store(true, std::sync::atomic::Ordering::Relaxed);
        m.sync(gpu).0
    }

    /// Puts `records` at slots `first..` of the heap at `start`.
    fn put_records(start: u64, first: u32, records: &[[u32; 3]]) {
        for (i, r) in records.iter().enumerate() {
            // SAFETY: slots of the heap.
            unsafe { ((start + 32 * (u64::from(first) + i as u64)) as *mut [u32; 3]).write_unaligned(*r) };
        }
    }

    /// A record mirrored at a second slot is copied from what the first
    /// made: every array's bytes, the strides table and the image held are
    /// what making it anew gives; and a slot that showed one kind of view
    /// and then another has null descriptors in the arrays of the first
    /// (they are written only when they change).
    #[test]
    fn a_record_mirrored_again_is_copied_from_what_was_made() {
        let name = "a_record_mirrored_again_is_copied_from_what_was_made";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        // A mirror of its own: on the texture tests' shared one, what they
        // made before stayed in its maps (6 more records made, when one ran
        // first), and a sync of either mirrored the other's slots.
        let records = test_records(3, 3, 3);
        let n = records.len() as u32;
        let (m, start) = test_mirror(gpu, 64);
        put_records(start, 0, &records);
        assert_eq!(sync_all(gpu, &m), n);
        assert_eq!({ let s = m.slots.lock().unwrap(); s.made.now.len() + s.made_constants.now.len() }, n as usize, "each record made once");
        put_records(start, n, &records);
        assert_eq!(sync_all(gpu, &m), n);
        assert_eq!({ let s = m.slots.lock().unwrap(); s.made.now.len() + s.made_constants.now.len() }, n as usize, "copied, not made again");
        for i in 0..n {
            let view = crate::descriptor::view(start + 32 * u64::from(i));
            assert!(view.is_some(), "record {i} names a view");
            let (f, image, keep) = m.make(gpu, view.as_ref());
            assert!(keep);
            let f_bytes = finished_bytes(gpu, &m, &f);
            let mut at = 0;
            for set in 1..HEAP_SETS {
                if set_type(set as u32).is_none() {
                    continue;
                }
                let made = slot_bytes(gpu, &m, set, i);
                assert_eq!(slot_bytes(gpu, &m, set, n + i), made, "record {i}, set {set}");
                if f.sets & 1 << set != 0 {
                    let size = layouts(gpu).size[set] as usize;
                    assert_eq!(made, f_bytes[at..at + size], "record {i}, set {set}: as made anew");
                    at += size;
                } else {
                    assert_eq!(made, layouts(gpu).null[set], "record {i}, set {set}: null");
                }
            }
            assert_eq!(slot_stride(&m, n + i), slot_stride(&m, i));
            assert_eq!(slot_stride(&m, i), f.stride);
            let slots = m.slots.lock().unwrap();
            let (a, b) = (&slots.held[i as usize], &slots.held[(n + i) as usize]);
            assert_eq!(a.is_some(), image.is_some(), "record {i} holds its image");
            assert!(a.as_ref().map(Arc::as_ptr) == b.as_ref().map(Arc::as_ptr), "record {i}: the same image held");
        }
        assert_eq!(m.slots.lock().unwrap().held.iter().flatten().count(), 6, "the textures' slots hold their images");
        // Each slot given a view of another kind (three on), then of the first again.
        let others: Vec<[u32; 3]> = (0..n).map(|i| records[((i + 3) % n) as usize]).collect();
        for r in [&others, &records, &others] {
            put_records(start, 2 * n, r);
            assert_eq!(sync_all(gpu, &m), n);
        }
        for i in 0..n {
            let j = (i + 3) % n;
            for set in 1..HEAP_SETS {
                if set_type(set as u32).is_some() {
                    assert_eq!(slot_bytes(gpu, &m, set, 2 * n + i), slot_bytes(gpu, &m, set, j), "slot of record {i} now {j}, set {set}");
                }
            }
            assert_eq!(slot_stride(&m, 2 * n + i), slot_stride(&m, j));
        }
    }

    /// A record whose image went (let go of when nothing showed it) is
    /// made anew, of the image that stands for its memory now: what was
    /// made of it before is not copied (its view goes with the image), and
    /// does not keep the image from going.
    #[test]
    fn a_record_whose_image_went_is_made_anew() {
        let name = "a_record_whose_image_went_is_made_anew";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let records = test_records(1, 1, 0);
        let (texture, constant) = (records[0], records[1]);
        let (m, start) = test_mirror(gpu, 4);
        let sync = |slot: u32, r: [u32; 3]| {
            put_records(start, slot, &[r]);
            assert_eq!(sync_all(gpu, &m), 1);
        };
        sync(0, texture);
        let first = m.slots.lock().unwrap().held[0].as_ref().map(Arc::downgrade).expect("the slot holds its image");
        let Some(View::Placed(_, r, d)) = crate::descriptor::view(start) else { panic!("a placed view") };
        let address = u64::from(d[10]) | u64::from(d[11]) << 32;
        // Nothing shows it any more; it is let go of.
        sync(0, constant);
        super::super::images::let_go_placed(address);
        assert!(first.upgrade().is_none(), "nothing keeps the image");
        sync(1, texture);
        let now = super::super::images::of_placed(gpu, address, &crate::resource::ResourceDesc::from_words(&r)).expect("the image now");
        let held = m.slots.lock().unwrap().held[1].clone();
        assert!(held.is_some_and(|i| Arc::ptr_eq(&i, &now)), "the slot shows the image that stands for the memory now");
        let (f, _, _) = m.make(gpu, crate::descriptor::view(start + 32).as_ref());
        assert_eq!(slot_bytes(gpu, &m, sets::SRV_IMAGE_HEAP as usize, 1), finished_bytes(gpu, &m, &f), "its view's descriptor");
    }

    /// A slot showing a superseded image not looked up for a while is
    /// given the null descriptor and no longer holds it; the title writing
    /// the same record there again shows the image again.
    #[test]
    fn a_slot_showing_a_superseded_image_lets_go_of_it() {
        let name = "a_slot_showing_a_superseded_image_lets_go_of_it";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        if !slot_letgo_on() {
            return;
        }
        let records = test_records(1, 1, 0);
        let texture = records[0];
        let (m, start) = test_mirror(gpu, 4);
        put_records(start, 0, &[texture]);
        assert_eq!(sync_all(gpu, &m), 1);
        let image = m.slots.lock().unwrap().held[0].clone().expect("the slot holds its image");
        let mine = |now: u64| {
            // (Only this heap's slot: other tests' heaps may be listed.)
            let _ = let_go_stale_slots(now);
            m.slots.lock().unwrap().held[0].is_none()
        };
        assert!(!mine(crate::queue::frames_now()), "not superseded: kept");
        let stale = super::super::images::supersede_for_test(&image);
        assert!(!mine(stale - 1), "superseded, but used lately: kept");
        assert!(mine(stale), "superseded and not used for a while: let go of");
        assert_eq!(m.slots.lock().unwrap().sets[0], 0, "null in every array");
        assert!(slot_bytes(gpu, &m, sets::SRV_IMAGE_HEAP as usize, 0).iter().zip(&layouts(gpu).null[sets::SRV_IMAGE_HEAP as usize]).all(|(a, b)| a == b), "the null descriptor");
        // The title writes the same record there again: shown again.
        put_records(start, 0, &[texture]);
        assert_eq!(sync_all(gpu, &m), 1, "the same record, mirrored again");
        assert!(m.slots.lock().unwrap().held[0].is_some(), "shown again");
    }

    /// A slot let go of keeps its record in the shadow: the audit and the
    /// sweep (slots nothing told of) leave it null, and the title writing
    /// it again (told) shows it again. With `XEL_VK_SLOT_STALE=0` the
    /// shadow is spoiled, as before, and the audit mirrors it again.
    #[test]
    fn a_slot_let_go_of_stays_null_until_the_title_writes_it() {
        let name = "a_slot_let_go_of_stays_null_until_the_title_writes_it";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        if !slot_letgo_on() || !super::super::images::slot_stale_on() {
            return;
        }
        let records = test_records(1, 0, 0);
        let (m, start) = test_mirror(gpu, 4);
        put_records(start, 0, &records);
        assert_eq!(sync_all(gpu, &m), 1);
        let image = m.slots.lock().unwrap().held[0].clone().expect("the slot holds its image");
        let stale = super::super::images::supersede_for_test(&image);
        drop(image);
        let g = let_go_stale_slots(stale);
        assert!(g.replaced.0 >= 1, "let go of: {g:?}");
        assert!(m.slots.lock().unwrap().held[0].is_none());
        assert_eq!(m.shadow.lock().unwrap()[0], records[0], "the shadow keeps the record");
        let audit = |told: bool| {
            let mut shadow = m.shadow.lock().unwrap();
            let mut slots = m.slots.lock().unwrap();
            slots.begin();
            m.sync_ranges(gpu, &mut shadow, &mut slots, vec![(0, 4)], told).0
        };
        assert_eq!(audit(false), 0, "the audit finds nothing changed");
        assert!(m.slots.lock().unwrap().held[0].is_none(), "still null");
        assert_eq!(audit(true), 1, "written again by the title: mirrored");
        assert!(m.slots.lock().unwrap().held[0].is_some(), "shown again");
        assert_eq!(audit(true), 0, "once");
    }

    /// A slot whose record names a resource the title released no longer
    /// holds its image after a pass; a live resource's slot keeps it.
    #[test]
    fn a_slot_of_a_released_resource_lets_go_of_its_image() {
        let name = "a_slot_of_a_released_resource_lets_go_of_its_image";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        if !slot_letgo_on() || !super::super::images::slot_stale_on() {
            return;
        }
        let memory = vec![0u8; 2 << 20];
        let at = (memory.as_ptr() as u64).next_multiple_of(1 << 16);
        let (released, kept) = (crate::resource::test_texture(at), crate::resource::test_texture(at + (512 << 10)));
        let (m, start) = test_mirror(gpu, 4);
        crate::descriptor::create_srv(std::ptr::null(), released, std::ptr::null(), start);
        crate::descriptor::create_srv(std::ptr::null(), kept, std::ptr::null(), start + 32);
        assert_eq!(sync_all(gpu, &m), 2);
        let held = |i: usize| m.slots.lock().unwrap().held[i].is_some();
        assert!(held(0) && held(1), "both slots hold their images");
        let _ = let_go_stale_slots(crate::queue::frames_now());
        assert!(held(0) && held(1), "both alive: kept");
        crate::descriptor::forget(released as usize);
        // (Another test's pass at once may be the one that lets go of it.)
        let _ = let_go_stale_slots(crate::queue::frames_now());
        assert!(!held(0), "released: let go of");
        assert!(held(1), "alive: kept");
        assert_eq!(m.slots.lock().unwrap().sets[0], 0, "null in every array");
        crate::resource::test_release(released);
        crate::resource::test_release(kept);
        // Kept for the run: the images over it may be looked at later.
        std::mem::forget(memory);
    }

    /// An image counts the slots that show it, as they change (both ways
    /// of putting a batch's writes).
    #[test]
    fn images_count_the_slots_showing_them() {
        let name = "images_count_the_slots_showing_them";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        for puts in [false, true] {
            let records = test_records(1, 1, 0);
            let (m, start) = test_mirror(gpu, 4);
            m.slots.lock().unwrap().forced_puts = Some(puts);
            put_records(start, 0, &[records[0], records[0], records[0]]);
            assert_eq!(sync_all(gpu, &m), 3);
            let image = m.slots.lock().unwrap().held[0].clone().expect("held");
            let count = || super::super::images::slots_showing(&image);
            assert_eq!(count(), 3, "three slots (puts later: {puts})");
            put_records(start, 1, &[records[1]]);
            assert_eq!(sync_all(gpu, &m), 1);
            assert_eq!(count(), 2, "one shows constants now");
            put_records(start, 1, &[records[0]]);
            assert_eq!(sync_all(gpu, &m), 1);
            assert_eq!(count(), 3, "and the texture again");
        }
    }

    /// Constant buffer views' records are told from the others by their
    /// words ([`split_made`]).
    #[test]
    fn constant_records_are_told_by_their_words() {
        let records = test_records(2, 3, 2);
        let kinds: Vec<bool> = records.iter().map(|&r| constant_record(r)).collect();
        assert_eq!(kinds, [false, false, true, true, true, false, false]);
        assert!(!constant_record([0; 3]), "no record");
    }

    /// Bits of the let-go set.
    #[test]
    fn let_go_bits() {
        let mut b = vec![0u64; 2];
        assert!(!bit(&b, 70));
        set_bit(&mut b, 70, true);
        set_bit(&mut b, 3, true);
        assert!(bit(&b, 70) && bit(&b, 3) && !bit(&b, 69));
        set_bit(&mut b, 70, false);
        assert!(!bit(&b, 70) && bit(&b, 3));
        // Past the end: nothing, no panic.
        set_bit(&mut b, 1000, true);
        assert!(!bit(&b, 1000));
    }

    /// Every slot's bytes in every array, stride word and held image of
    /// slots `0..n` of `m`.
    fn all_slots(gpu: &Gpu, m: &VkHeap, n: u32) -> Vec<((Vec<Vec<u8>>, (u32, u64)), Option<usize>)> {
        (0..n).map(|i| (slot_bytes_all(gpu, m, i), m.slots.lock().unwrap().held[i as usize].as_ref().map(|a| Arc::as_ptr(a) as usize))).collect()
    }

    /// A heap mirrored through a table of slot indices ([`slot_index_on`])
    /// resolves every slot to the descriptors, stride and image the heap
    /// mirrored in place gives it, through rounds of syncs of the same
    /// writes (textures, buffers, constants of new addresses, null and
    /// stale records), an image gone, slots let go of, multithreaded syncs
    /// and sweeps of the ids (ids taken again hold the null descriptor in
    /// the arrays of their last record's kinds that are not the new one's);
    /// and no id a slot or a record made before names is free.
    #[test]
    fn a_heap_by_slot_index_resolves_every_slot_as_the_heap_by_descriptors() {
        let name = "a_heap_by_slot_index_resolves_every_slot_as_the_heap_by_descriptors";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let mut records = test_records(6, 8, 6);
        records.push([0; 3]);
        records.push([crate::descriptor::VIEW_TAG, 0xfff_fff0, 7]);
        let n = 4096u32;
        let mirrors: Vec<(Arc<VkHeap>, u64)> = [false, true]
            .into_iter()
            .map(|index| {
                INDEX_HERE.set(Some(index));
                test_mirror(gpu, n)
            })
            .collect();
        INDEX_HERE.set(None);
        assert!(mirrors[0].0.index.is_none() && mirrors[1].0.index.is_some());
        let (_, scratch) = crate::descriptor::test_view_heap(1);
        let mut x = 0x0bad_5eedu64;
        let mut rand = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for round in 0..24u32 {
            if round == 9 {
                // An image goes: its records are made anew.
                let Some(View::Placed(_, _, d)) = crate::descriptor::view_of(records[0]) else { panic!("a placed view") };
                for (m, _) in &mirrors {
                    let mut s = m.slots.lock().unwrap();
                    let Slots { held, sets, .. } = &mut *s;
                    for i in 0..n as usize {
                        if held[i].is_some() {
                            m.null_slot(i as u32, &mut sets[i]);
                            swap_held(&mut held[i], None);
                        }
                    }
                }
                super::super::images::let_go_placed(u64::from(d[10]) | u64::from(d[11]) << 32);
            }
            let these: Vec<[u32; 3]> = (0..n)
                .map(|i| {
                    // Most slots as they were (a sync rewrites some).
                    if round > 0 && rand() % 3 != 0 {
                        // SAFETY: slot `i` of the first heap.
                        return unsafe { ((mirrors[0].1 + 32 * u64::from(i)) as *const [u32; 3]).read_unaligned() };
                    }
                    if rand() % 3 == 0 {
                        crate::descriptor::create_cbv(std::ptr::null(), &[0x70_0000 + ((rand() % 0x1_0000) as u32) * 256, 0, 256, 0], scratch);
                        // SAFETY: the slot just written.
                        unsafe { (scratch as *const [u32; 3]).read_unaligned() }
                    } else {
                        records[(rand() % records.len() as u64) as usize]
                    }
                })
                .collect();
            let let_go: Vec<u32> = (0..32).map(|_| (rand() % u64::from(n)) as u32).collect();
            if round == 14 {
                // The free ids run out: the next sync's writes sweep first.
                let ix = mirrors[1].0.index.as_ref().unwrap();
                ix.free.lock().unwrap().clear();
            }
            for (m, start) in &mirrors {
                {
                    let mut s = m.slots.lock().unwrap();
                    (s.forced, s.forced_puts, s.forced_threads) = (Some(Fast::On), Some(true), Some((1 + (round % 3) as usize * 2, 0)));
                    let Slots { held, sets, .. } = &mut *s;
                    for &i in &let_go {
                        m.null_slot(i, &mut sets[i as usize]);
                        swap_held(&mut held[i as usize], None);
                    }
                }
                m.shadow.lock().unwrap().iter_mut().enumerate().filter(|(i, _)| let_go.contains(&(*i as u32))).for_each(|(_, w)| *w = [u32::MAX; 3]);
                put_records(*start, 0, &these);
                sync_all(gpu, m);
            }
            let (a, b) = (&mirrors[0].0, &mirrors[1].0);
            if round == 14 {
                assert!(b.index.as_ref().unwrap().free_now() > 1 << 20, "swept when the ids ran short");
            }
            if round % 4 == 3 {
                b.sweep_ids(&b.slots.lock().unwrap());
            }
            for (i, (x, y)) in all_slots(gpu, a, n).iter().zip(&all_slots(gpu, b, n)).enumerate() {
                assert_eq!(y, x, "round {round}: slot {i}'s descriptors, stride and image held");
            }
            // The ids: named by a slot or a record made before, or free.
            let ix = b.index.as_ref().unwrap();
            let s = b.slots.lock().unwrap();
            let mut named: std::collections::HashSet<u32> = (0..n).map(|i| ix.id(i)).filter(|&id| id != NULL_SLOT).collect();
            for m in [&s.made, &s.made_constants] {
                named.extend(m.now.values().chain(m.before.values()).map(|f| f.id).filter(|&id| id != NULL_SLOT));
            }
            let free = ix.free.lock().unwrap();
            assert!(named.iter().all(|id| *id < b.memory_base), "round {round}: ids below the host slots");
            assert!(free.iter().all(|id| !named.contains(id)), "round {round}: no id named is free");
        }
        let [a, b]: [(Arc<VkHeap>, u64); 2] = mirrors.try_into().ok().unwrap();
        let_go_mirror(a.0);
        let_go_mirror(b.0);
    }

    /// What the table of slot indices costs the shaders, and that they
    /// read through it what they read in place (`--nocapture` prints the
    /// times): a compute program (HLSL, compiled by `dxc` when there is
    /// one) picks 32 textures a thread from the view heap, the picks the
    /// same in a wave or each lane's own, read in place from a heap
    /// mirrored in place, and through the table (as the translator emits
    /// it, `xl_shader::emit::set_slot_index`) from a heap mirrored by
    /// index; each texture is filled with its own number.
    #[test]
    fn slot_index_shader_cost() {
        let name = "slot_index_shader_cost";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        const SLOTS: u32 = 2048;
        const OUT: u32 = 3000;
        const GROUPS: u32 = 4096;
        let dir = std::env::temp_dir().join(format!("slot-index-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let hlsl = dir.join("picks.hlsl");
        std::fs::write(
            &hlsl,
            r#"
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 g : SV_GroupID) {
    RWByteAddressBuffer o = ResourceDescriptorHeap[OUT];
    float acc = 0;
    [loop] for (uint k = 0; k < 32; k++) {
#if NONUNIFORM
        uint slot = (id.x * 7 + k * 13) % SLOTS;
#else
        uint slot = (g.x * 7 + k * 13) % SLOTS;
#endif
#if INDEX
        ByteAddressBuffer table = ResourceDescriptorHeap[TABLE];
        slot = table.Load(min(slot, NULL_SLOT) * 4);
#endif
#if NONUNIFORM
        Texture2D<float4> t = ResourceDescriptorHeap[NonUniformResourceIndex(slot)];
#else
        Texture2D<float4> t = ResourceDescriptorHeap[slot];
#endif
        acc += t.Load(int3(id.x & 63, k, 0)).x;
    }
    o.Store(id.x * 4, asuint(acc));
}
"#,
        )
        .unwrap();
        let compile = |index: bool, nonuniform: bool| -> Option<xl_spirv::Spirv> {
            let out = dir.join(format!("picks-{}-{}.dxil", u8::from(index), u8::from(nonuniform)));
            let ok = std::process::Command::new("dxc")
                .args(["-T", "cs_6_6", "-E", "main", "-O3"])
                .arg(format!("-DINDEX={}", u8::from(index)))
                .arg(format!("-DNONUNIFORM={}", u8::from(nonuniform)))
                .arg(format!("-DSLOTS={SLOTS}"))
                .arg(format!("-DOUT={OUT}"))
                .arg(format!("-DTABLE={INDEX_SLOT}"))
                .arg(format!("-DNULL_SLOT={NULL_SLOT}"))
                .arg("-Fo")
                .arg(&out)
                .arg(&hlsl)
                .status()
                .ok()?
                .success();
            if !ok {
                return None;
            }
            let dxil = std::fs::read(&out).ok()?;
            Some(xl_spirv::translate(&dxil, &xl_spirv::Options::default(), &xl_spirv::HeapMapper::default()).expect("dxil-spirv"))
        };
        if compile(false, false).is_none() {
            return xl_vk::skip_test(name, "no dxc");
        }
        // The textures, each filled with its number (in every byte: the
        // texel read is that whatever the layout).
        let textures = test_records(256, 0, 0);
        for (t, r) in textures.iter().enumerate() {
            let Some(View::Placed(_, _, d)) = crate::descriptor::view_of(*r) else { panic!("a placed view") };
            let at = u64::from(d[10]) | u64::from(d[11]) << 32;
            // SAFETY: the texture's 64 KiB of the test's mapping.
            unsafe { std::ptr::write_bytes(at as *mut u8, (t % 250) as u8 + 1, 1 << 16) };
        }
        let records: Vec<[u32; 3]> = (0..SLOTS).map(|i| textures[(i as usize * 37) % textures.len()]).collect();
        let l = layouts(gpu);
        let out = gpu.host_buffer(u64::from(GROUPS) * 64 * 4, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS).unwrap();
        // SAFETY: our buffer.
        let out_address = unsafe { gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(out.buffer)) };
        let samplers = empty(gpu, true);
        let mut results: Vec<(bool, bool, Vec<u32>, f64)> = Vec::new();
        for index in [false, true] {
            INDEX_HERE.set(Some(index));
            let (m, start) = test_mirror(gpu, SLOTS);
            INDEX_HERE.set(None);
            put_records(start, 0, &records);
            sync_all(gpu, &m);
            // The textures' uploads, recorded ahead of the next submission.
            super::super::record::flush_ahead(gpu).unwrap();
            let mut b = vec![0u8; l.size[sets::SSBO_HEAP as usize] as usize];
            get(gpu, vk::DescriptorType::STORAGE_BUFFER, Data::Buffer(out_address, out.size, vk::Format::UNDEFINED), &mut b);
            m.put(sets::SSBO_HEAP, OUT, &b);
            for nonuniform in [false, true] {
                let spirv = compile(index, nonuniform).expect("dxc");
                // SAFETY: plain object creation, use and destruction on our
                // device; the heap and buffers outlive the work.
                let (ns, words) = unsafe {
                    let layout = gpu.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&l.sets), None).unwrap();
                    let module = gpu.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spirv.words), None).unwrap();
                    let entry = std::ffi::CString::new(spirv.entry_point.clone()).unwrap();
                    let st = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(&entry);
                    let info = vk::ComputePipelineCreateInfo::default().stage(st).layout(layout).flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT);
                    let pipe = gpu.device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None).map_err(|(_, e)| e).unwrap()[0];
                    let queries = gpu.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None).unwrap();
                    let mut times = Vec::new();
                    for _ in 0..7 {
                        std::ptr::write_bytes(out.ptr, 0, out.size as usize);
                        gpu.run_once(|cb| {
                            let infos = [
                                vk::DescriptorBufferBindingInfoEXT::default().address(m.address).usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS),
                                vk::DescriptorBufferBindingInfoEXT::default().address(samplers.address).usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS),
                            ];
                            let buffers: Vec<u32> = (0..HEAP_SETS).map(|s| u32::from(s == 0)).collect();
                            let offsets: Vec<u64> = (0..HEAP_SETS).map(|s| if s == 0 { samplers.offsets[0] } else { m.offsets[s] }).collect();
                            gpu.device.cmd_reset_query_pool(cb, queries, 0, 2);
                            gpu.descriptors.cmd_bind_descriptor_buffers(cb, &infos);
                            gpu.descriptors.cmd_set_descriptor_buffer_offsets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &buffers, &offsets);
                            gpu.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                            gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, queries, 0);
                            gpu.device.cmd_dispatch(cb, GROUPS, 1, 1);
                            gpu.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, queries, 1);
                        })
                        .unwrap();
                        let mut t = [0u64; 2];
                        gpu.device.get_query_pool_results(queries, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap();
                        times.push((t[1] - t[0]) as f64 * f64::from(gpu.properties.limits.timestamp_period));
                    }
                    times.sort_by(f64::total_cmp);
                    let words = std::slice::from_raw_parts(out.ptr as *const u32, (GROUPS * 64) as usize).to_vec();
                    gpu.device.destroy_query_pool(queries, None);
                    gpu.device.destroy_pipeline(pipe, None);
                    gpu.device.destroy_shader_module(module, None);
                    gpu.device.destroy_pipeline_layout(layout, None);
                    (times[times.len() / 2], words)
                };
                results.push((index, nonuniform, words, ns));
            }
            let_go_mirror(m);
        }
        let _ = std::fs::remove_dir_all(&dir);
        for nonuniform in [false, true] {
            let [(_, _, a, before), (_, _, b, after)] = [false, true].map(|index| results.iter().find(|r| r.0 == index && r.1 == nonuniform).unwrap().clone());
            // Every texel 1 to 250 over 255, 32 of them.
            assert!(a.iter().all(|&w| f32::from_bits(w) >= 32.0 / 255.0 - 1e-3), "every pick read its texture (lanes the same in a wave: {})", !nonuniform);
            assert_eq!(a, b, "the same texels through the table (lanes the same in a wave: {})", !nonuniform);
            eprintln!(
                "slot_index_shader_cost: {} picks, {} threads x 32: in place {:.1} us, through the table {:.1} us ({:+.1}%)",
                if nonuniform { "each lane's own" } else { "wave-uniform" },
                GROUPS * 64,
                before / 1e3,
                after / 1e3,
                (after / before - 1.0) * 100.0
            );
        }
        // SAFETY: no work uses it any more.
        unsafe {
            gpu.device.destroy_buffer(out.buffer, None);
            gpu.device.free_memory(out.memory, None);
        }
    }

    /// Slot writes of records made before, the same ones many times in a
    /// sync (as the title copies a material's table per draw), leave the
    /// heap as the writes that look each image up again do ([`Fast`]):
    /// every array's bytes, the strides table and the images held, through
    /// rounds of syncs that change the records each slot shows, null
    /// records among them; and so do their puts kept to the end of a batch
    /// ([`puts_later`]). [`Fast::Check`] finds no other image.
    #[test]
    fn records_shown_again_in_a_sync_leave_the_heap_as_looked_up_anew() {
        let name = "records_shown_again_in_a_sync_leave_the_heap_as_looked_up_anew";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let mut records = test_records(4, 3, 2);
        records.push([0; 3]);
        let n = 64u32;
        // The first as before: looked up each time, put at once; the
        // second each other way in turn (a mirror is a heap's whole
        // buffer: a test process makes only so many).
        let ways = [(Fast::On, true), (Fast::Check, true), (Fast::Off, true), (Fast::On, false)];
        let mirrors: Vec<(Arc<VkHeap>, u64)> = (0..2)
            .map(|_| {
                let (m, start) = test_mirror(gpu, n);
                let mut s = m.slots.lock().unwrap();
                (s.forced, s.forced_puts) = (Some(Fast::Off), Some(false));
                drop(s);
                (m, start)
            })
            .collect();
        let wrong = FAST_WRONG.load(std::sync::atomic::Ordering::Relaxed);
        for round in 0..2 * ways.len() as u32 {
            let (f, later) = ways[round as usize % ways.len()];
            {
                let mut s = mirrors[1].0.slots.lock().unwrap();
                (s.forced, s.forced_puts) = (Some(f), Some(later));
            }
            let these: Vec<[u32; 3]> = (0..n).map(|i| records[((i * (round + 3) + round) as usize) % records.len()]).collect();
            for (m, start) in &mirrors {
                put_records(*start, 0, &these);
                sync_all(gpu, m);
            }
            assert_eq!(all_slots(gpu, &mirrors[1].0, n), all_slots(gpu, &mirrors[0].0, n), "round {round}, {f:?}, puts kept {later}: as looked up anew");
        }
        assert_eq!(FAST_WRONG.load(std::sync::atomic::Ordering::Relaxed), wrong, "no other image found");
        // A record checked in one sync is looked up again in the next.
        let (m, _) = &mirrors[1];
        let s = m.slots.lock().unwrap();
        assert!(s.made.now.values().all(|f| f.checked <= s.sync), "checked in this sync or before");
    }

    /// The lean slot writes ([`slot_lean`]) leave the heap as the writes
    /// before them: every array's bytes, the strides table, the images
    /// held and the arrays each slot is not null in, through rounds of
    /// syncs of records made before, records of no view (null words, other
    /// words, a stale table entry), constants of new addresses (enough to
    /// turn [`Made`]'s generations, the newer starting in the spare map),
    /// and an image gone; with the fast copies on and off, puts kept and
    /// put at once.
    #[test]
    fn lean_slot_writes_leave_the_heap_as_before() {
        let name = "lean_slot_writes_leave_the_heap_as_before";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let mut records = test_records(6, 8, 6);
        records.push([0; 3]);
        records.push([0, 5, 9]);
        records.push([crate::descriptor::VIEW_TAG, 0xfff_fff0, 7]);
        let n = 4096u32;
        let mirrors: Vec<(Arc<VkHeap>, u64)> = (0..2).map(|_| test_mirror(gpu, n)).collect();
        let (_, scratch) = crate::descriptor::test_view_heap(1);
        let ways = [(Fast::On, true), (Fast::Off, false), (Fast::Check, true), (Fast::On, false)];
        let mut x = 0x2545_f491u64;
        let mut rand = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let turns = |m: &VkHeap| {
            let s = m.slots.lock().unwrap();
            s.made_constants.turns
        };
        let rounds = 72u32;
        for round in 0..rounds {
            if round == 20 {
                // An image goes: its records are made anew.
                let Some(View::Placed(_, _, d)) = crate::descriptor::view_of(records[0]) else { panic!("a placed view") };
                for (m, _) in &mirrors {
                    let mut s = m.slots.lock().unwrap();
                    let Slots { held, sets, .. } = &mut *s;
                    for i in 0..n as usize {
                        if held[i].is_some() {
                            m.null_slot(i as u32, &mut sets[i]);
                            swap_held(&mut held[i], None);
                        }
                    }
                }
                super::super::images::let_go_placed(u64::from(d[10]) | u64::from(d[11]) << 32);
            }
            let (fast, later) = ways[round as usize % ways.len()];
            let these: Vec<[u32; 3]> = (0..n)
                .map(|_| {
                    if rand() % 2 == 0 {
                        // A constant of a new address.
                        crate::descriptor::create_cbv(std::ptr::null(), &[0x60_0000 + ((rand() % 0x10_0000) as u32) * 256, 0, 256, 0], scratch);
                        // SAFETY: the slot just written.
                        unsafe { (scratch as *const [u32; 3]).read_unaligned() }
                    } else {
                        records[(rand() % records.len() as u64) as usize]
                    }
                })
                .collect();
            for (k, (m, start)) in mirrors.iter().enumerate() {
                {
                    let mut s = m.slots.lock().unwrap();
                    (s.forced, s.forced_puts, s.forced_lean, s.forced_threads) = (Some(fast), Some(later), Some(k == 1), Some((1, 0)));
                }
                put_records(*start, 0, &these);
                sync_all(gpu, m);
            }
            let state = |m: &VkHeap| {
                let s = m.slots.lock().unwrap();
                (s.sets.clone(), s.gone.clone())
            };
            assert_eq!(state(&mirrors[1].0), state(&mirrors[0].0), "round {round}: the arrays not null, the slots let go of");
            for (i, (a, b)) in all_slots(gpu, &mirrors[1].0, n).iter().zip(&all_slots(gpu, &mirrors[0].0, n)).enumerate() {
                assert_eq!(a, b, "round {round}, {fast:?}, puts kept {later}: slot {i}'s bytes, stride and image held");
            }
        }
        // (Twice: the second turn's newer generation is the spare map.)
        assert!(turns(&mirrors[1].0) >= 2, "the constants' generations turned");
        assert_eq!(turns(&mirrors[1].0), turns(&mirrors[0].0), "as often both ways");
    }

    /// A texture record checked in a sync is looked up again in the next:
    /// once its image went (let go of when nothing showed it), the next
    /// sync's writes of it show the image that stands for the memory now,
    /// with the fast copies on.
    #[test]
    fn a_record_checked_in_one_sync_is_looked_up_in_the_next() {
        let name = "a_record_checked_in_one_sync_is_looked_up_in_the_next";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let records = test_records(1, 1, 0);
        let (texture, constant) = (records[0], records[1]);
        let (m, start) = test_mirror(gpu, 8);
        m.slots.lock().unwrap().forced = Some(Fast::On);
        put_records(start, 0, &[texture; 4]);
        assert_eq!(sync_all(gpu, &m), 4);
        let first = m.slots.lock().unwrap().held[0].as_ref().map(Arc::downgrade).expect("the slot holds its image");
        assert!((0..4).all(|i| m.slots.lock().unwrap().held[i].as_ref().is_some_and(|h| std::ptr::eq(Arc::as_ptr(h), first.as_ptr()))), "one image in all four");
        let Some(View::Placed(_, r, d)) = crate::descriptor::view(start) else { panic!("a placed view") };
        let address = u64::from(d[10]) | u64::from(d[11]) << 32;
        put_records(start, 0, &[constant; 4]);
        assert_eq!(sync_all(gpu, &m), 4);
        super::super::images::let_go_placed(address);
        assert!(first.upgrade().is_none(), "nothing keeps the image");
        put_records(start, 4, &[texture; 4]);
        assert_eq!(sync_all(gpu, &m), 4);
        let now = super::super::images::of_placed(gpu, address, &crate::resource::ResourceDesc::from_words(&r)).expect("the image now");
        for i in 4..8 {
            let held = m.slots.lock().unwrap().held[i].clone();
            assert!(held.is_some_and(|h| Arc::ptr_eq(&h, &now)), "slot {i} shows the image that stands for the memory now");
        }
    }

    /// Nanoseconds per slot write of a heap whose every slot the title
    /// rewrites each round with records from `records` (as it copies
    /// descriptors it made before into its tables), after a first round
    /// that made what they name.
    /// Each of `ways` in turn, on the same mirror (each is a heap's whole
    /// buffer: a test process makes only so many).
    /// `same`: of each 10 slots, how many are written again with the record
    /// they hold (the marks tell of them, the sync reads them and finds
    /// them unchanged); the cost is per slot read then.
    fn slot_write_ns(gpu: &Gpu, (m, start): &(Arc<VkHeap>, u64), records: &[[u32; 3]], slots: u32, rounds: u32, ways: &[(Fast, bool)], same: u32) -> Vec<f64> {
        let (m, start) = (m, *start);
        let put = |round: u32| {
            for i in 0..slots {
                let round = if i % 10 < same { 0 } else { round };
                let r = records[((i as usize) * 7 + round as usize) % records.len()];
                // SAFETY: slot `i` of the heap.
                unsafe { ((start + 32 * u64::from(i)) as *mut [u32; 3]).write_unaligned(r) };
            }
        };
        put(0);
        sync_all(gpu, &m);
        let mut round = 0;
        ways.iter()
            .map(|&(fast, lean)| {
                {
                    let mut s = m.slots.lock().unwrap();
                    (s.forced, s.forced_lean) = (Some(fast), Some(lean));
                }
                let mut nanos = 0u128;
                for _ in 0..rounds {
                    round += 1;
                    put(round);
                    // The slot writes alone, as the parts line's "slot writes"
                    // (the sync's poll of the write tracking scans every texture
                    // watched by then: a cost per sync, not per slot).
                    let mut shadow = m.shadow.lock().unwrap();
                    let mut s = m.slots.lock().unwrap();
                    s.begin();
                    let t = std::time::Instant::now();
                    let changed = m.sync_ranges(gpu, &mut shadow, &mut s, vec![(0, slots)], true).0;
                    if same == 0 {
                        assert_eq!(changed, slots, "every slot changed");
                    }
                    nanos += t.elapsed().as_nanos();
                }
                nanos as f64 / (f64::from(slots) * f64::from(rounds))
            })
            .collect()
    }

    #[test]
    fn ranges_are_merged_and_chunked_at_whole_groups() {
        assert_eq!(merged(vec![(10, 20), (0, 5), (15, 30), (30, 40), (50, 60), (90, 200)], 100), vec![(0, 5), (10, 40), (50, 60), (90, 100)]);
        assert_eq!(merged(vec![(5, 5), (200, 300)], 100), vec![]);
        let mut x = 7u64;
        let mut rand = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for round in 0..200 {
            let ranges: Vec<(u32, u32)> = (0..(rand() % 64))
                .map(|_| {
                    let a = (rand() % 100_000) as u32;
                    (a, a + 1 + (rand() % if round % 2 == 0 { 70 } else { 9000 }) as u32)
                })
                .collect();
            let ranges = merged(ranges, 100_000);
            for threads in [2, 3, 4, 8] {
                let chunks = chunked(&ranges, threads);
                let flat: Vec<u32> = chunks.iter().flatten().flat_map(|&(a, b)| a..b).collect();
                let want: Vec<u32> = ranges.iter().flat_map(|&(a, b)| a..b).collect();
                assert_eq!(flat, want, "every slot once, in order");
                for w in chunks.windows(2) {
                    let (end, start) = (w[0].last().unwrap().1 - 1, w[1][0].0);
                    assert!(end / 64 < start / 64, "chunks share no 64-slot group: {end} {start}");
                }
                assert!(chunks.iter().all(|c| !c.is_empty()));
            }
        }
    }

    /// A sync shared among threads ([`VkHeap::sync_shared`]) leaves the
    /// heap as the serial one does: every array's bytes, the strides
    /// table, the images held, the shadow and the slots let go of, through
    /// rounds of syncs of unsorted, overlapping ranges (told and not) over
    /// textures, constants made anew each round, buffer views, null and
    /// stale records, slots let go of, and an image that went. Each round
    /// runs both ways from the same state on one mirror (a test process
    /// makes only so many), the shared one first every other round (so it
    /// makes what the round makes anew).
    #[test]
    fn a_shared_sync_leaves_the_heap_as_the_serial_one() {
        let name = "a_shared_sync_leaves_the_heap_as_the_serial_one";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        // Both ways of mirroring: descriptors at the slots, and ids in a
        // table of slot indices.
        for index in [true, false] {
            INDEX_HERE.set(Some(index));
            let mut records = test_records(6, 8, 6);
            records.push([0; 3]);
            // A record no view answers to (a stale table entry).
            records.push([crate::descriptor::VIEW_TAG, 0xfff_fff0, 7]);
            let n = 4096u32;
            let (m, start) = test_mirror(gpu, n);
            {
                let mut s = m.slots.lock().unwrap();
                (s.forced, s.forced_puts) = (Some(Fast::On), Some(true));
            }
            let mut x = 0x9e37_79b9u64;
            let mut rand = move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            };
            let state = |m: &VkHeap| {
                let shadow = m.shadow.lock().unwrap().clone();
                let (gone, sets) = {
                    let s = m.slots.lock().unwrap();
                    (s.gone.clone(), s.sets.clone())
                };
                (all_slots(gpu, m, n), shadow, (gone, sets))
            };
            let l = layouts(gpu);
            let (_, scratch) = crate::descriptor::test_view_heap(1);
            let mut shared_ran = 0;
            for round in 0..14u32 {
                if round == 7 {
                    // An image goes: its records are made anew.
                    let Some(View::Placed(_, _, d)) = crate::descriptor::view_of(records[0]) else { panic!("a placed view") };
                    let mut s = m.slots.lock().unwrap();
                    let Slots { held, sets, .. } = &mut *s;
                    for i in 0..n as usize {
                        if held[i].is_some() {
                            m.null_slot(i as u32, &mut sets[i]);
                            swap_held(&mut held[i], None);
                        }
                    }
                    drop(s);
                    super::super::images::let_go_placed(u64::from(d[10]) | u64::from(d[11]) << 32);
                }
                // Constants of new addresses this round (made anew, in the chunks).
                let mut these = records.clone();
                for c in 0..16 {
                    crate::descriptor::create_cbv(std::ptr::null(), &[0x40_0000 + (round * 64 + c) * 256, 0, 256, 0], scratch);
                    // SAFETY: the slot just written.
                    these.push(unsafe { (scratch as *const [u32; 3]).read_unaligned() });
                }
                let these = &these;
                let writes: Vec<(u32, [u32; 3])> = (0..1500)
                    .flat_map(|_| {
                        let a = (rand() % u64::from(n)) as u32;
                        let len = 1 + (rand() % 24) as u32;
                        let r = these[(rand() % these.len() as u64) as usize];
                        let mixed = rand() % 3 == 0;
                        let pick = rand();
                        (a..(a + len).min(n)).map(move |i| (i, if mixed { these[((pick + u64::from(i)) % these.len() as u64) as usize] } else { r })).collect::<Vec<_>>()
                    })
                    .collect();
                let mut ranges: Vec<(u32, u32)> = (0..300)
                    .map(|_| {
                        let a = (rand() % u64::from(n)) as u32;
                        (a, (a + 1 + (rand() % 64) as u32).min(n))
                    })
                    .collect();
                ranges.push((n - 10, n));
                let audit = (rand() % u64::from(n)) as u32;
                let let_go: Vec<u32> = (0..64).map(|_| (rand() % u64::from(n)) as u32).collect();
                for &(i, r) in &writes {
                    // SAFETY: slot `i` of the heap.
                    unsafe { ((start + 32 * u64::from(i)) as *mut [u32; 3]).write_unaligned(r) };
                }
                // The state both ways start from.
                let bytes: Vec<_> = (0..n).map(|i| slot_bytes_all(gpu, &m, i)).collect();
                let shadow0 = m.shadow.lock().unwrap().clone();
                let ids0: Vec<u32> = (0..n).map(|i| m.index.as_ref().map_or(NULL_SLOT, |x| x.id(i))).collect();
                let (held0, sets0, gone0) = {
                    let s = m.slots.lock().unwrap();
                    (s.held.clone(), s.sets.clone(), s.gone.clone())
                };
                let ways: [usize; 2] = if round % 2 == 0 { [1, 4] } else { [4, 1] };
                let mut after = Vec::new();
                for (k, &threads) in ways.iter().enumerate() {
                    if k == 1 {
                        for (i, (b, stride)) in bytes.iter().enumerate() {
                            if let Some(x) = &m.index {
                                // The ids named before (none let go of since:
                                // no sweep in a heap this small).
                                x.put(i as u32, ids0[i]);
                            } else {
                                let sets = (1..HEAP_SETS).filter(|&s| set_type(s as u32).is_some());
                                for (set, b) in sets.zip(b) {
                                    m.put_in(l, set as u32, i as u32, b);
                                }
                            }
                            m.put_stride_word(i as u32, *stride);
                        }
                        m.shadow.lock().unwrap().clone_from(&shadow0);
                        let mut s = m.slots.lock().unwrap();
                        (s.held, s.sets, s.gone) = (held0.clone(), sets0.clone(), gone0.clone());
                    }
                    let mut shadow = m.shadow.lock().unwrap();
                    let mut s = m.slots.lock().unwrap();
                    s.forced_threads = Some((threads, 0));
                    // Slots let go of, as `let_go_stale_slots` leaves them.
                    for &i in &let_go {
                        let Slots { held, sets, gone, .. } = &mut *s;
                        m.null_slot(i, &mut sets[i as usize]);
                        swap_held(&mut held[i as usize], None);
                        set_bit(gone, i, true);
                    }
                    s.begin();
                    if round == 0 {
                        m.sync_ranges(gpu, &mut shadow, &mut s, vec![(0, n)], true);
                    } else {
                        m.sync_ranges(gpu, &mut shadow, &mut s, ranges.clone(), true);
                        m.sync_ranges(gpu, &mut shadow, &mut s, vec![(audit, (audit + 1024).min(n))], false);
                        // And the same ranges again, in the same sync.
                        m.sync_ranges(gpu, &mut shadow, &mut s, ranges.iter().rev().copied().collect(), true);
                    }
                    drop((shadow, s));
                    if threads > 1 {
                        shared_ran += 1;
                    }
                    after.push(state(&m));
                }
                let (a, b) = (&after[0], &after[1]);
                assert_eq!(a.1, b.1, "round {round}: the shadows");
                assert_eq!(a.2, b.2, "round {round}: the slots let go of, the arrays each slot is not null in");
                for (i, (x, y)) in a.0.iter().zip(&b.0).enumerate() {
                    assert_eq!(x, y, "round {round}: slot {i}'s bytes, stride and image held");
                }
            }
            assert_eq!(shared_ran, 14);
            let_go_mirror(m);
        }
        INDEX_HERE.set(None);
    }

    /// The cost of the slot writes of a frame of the world as the title's
    /// play runs showed it (`--nocapture` prints it): a heap of 1.2M
    /// slots, 32 syncs a frame, each of some 5,000 marked slots in runs of
    /// 8-64 (copies of records made before, a fifth of them constants of
    /// new addresses) and an audit of 8,192; on 1, 2, 3, 4, 6 and 8
    /// threads.
    #[test]
    #[ignore = "a benchmark: cargo test --release -- --ignored slot_sync_cost --nocapture"]
    fn slot_sync_cost() {
        let name = "slot_sync_cost";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let count = 1_245_184u32;
        let (syncs, frames) = (32usize, 6usize);
        let pool = test_records(512, 2048, 128);
        let (m, start) = test_mirror(gpu, count);
        let (_, scratch) = crate::descriptor::test_view_heap(1);
        let mut x = 0x1234_5678u64;
        let mut rand = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        // Every slot something made first (the heap read whole).
        for i in 0..count {
            let r = pool[(rand() % pool.len() as u64) as usize];
            // SAFETY: slot `i` of the heap.
            unsafe { ((start + 32 * u64::from(i)) as *mut [u32; 3]).write_unaligned(r) };
        }
        {
            let mut s = m.slots.lock().unwrap();
            (s.forced, s.forced_puts, s.forced_threads) = (Some(Fast::On), Some(true), Some((1, 0)));
        }
        sync_all(gpu, &m);
        let mut cbv = 0u32;
        let mut frame = |rand: &mut dyn FnMut() -> u64, nulls: u64| -> Vec<(Vec<(u32, [u32; 3])>, Vec<(u32, u32)>)> {
            (0..syncs)
                .map(|_| {
                    let mut writes = Vec::new();
                    let mut ranges = Vec::new();
                    // Tables of a material: hot records (a few textures and
                    // buffers used everywhere), the rest of the pool, and new
                    // constants.
                    while writes.len() < 5200 {
                        let a = (rand() % u64::from(count - 64)) as u32;
                        let len = 8 + (rand() % 57) as u32;
                        ranges.push((a, a + len));
                        for i in a..a + len {
                            let roll = rand() % 100;
                            let r = if roll < 20 {
                                cbv += 1;
                                crate::descriptor::create_cbv(std::ptr::null(), &[0x80_0000 + cbv * 256, 0, 256, 0], scratch);
                                // SAFETY: the slot just written.
                                unsafe { (scratch as *const [u32; 3]).read_unaligned() }
                            } else if roll < 20 + nulls {
                                // No view's (the world's slot writes of
                                // 2026-12-10: a third).
                                [0; 3]
                            } else if roll < 70 {
                                pool[(rand() % 64) as usize]
                            } else {
                                pool[(rand() % pool.len() as u64) as usize]
                            };
                            writes.push((i, r));
                        }
                    }
                    (writes, ranges)
                })
                .collect()
        };
        let ways = [(1usize, false, 0u64), (1, true, 0), (1, false, 33), (1, true, 33), (2, true, 0), (3, true, 0), (4, true, 0), (6, true, 0), (8, true, 0)];
        for (threads, lean, nulls) in ways {
            {
                let mut s = m.slots.lock().unwrap();
                (s.forced_threads, s.forced_lean) = (Some((threads, SHARE_MIN)), Some(lean));
            }
            // A frame to warm up, then the frames timed.
            let (mut nanos, mut changed, mut read) = (0u128, 0u64, 0u64);
            let mut audit = 0u32;
            for f in 0..=frames {
                let work = frame(&mut rand, nulls);
                for (writes, ranges) in work {
                    for &(i, r) in &writes {
                        // SAFETY: slot `i` of the heap.
                        unsafe { ((start + 32 * u64::from(i)) as *mut [u32; 3]).write_unaligned(r) };
                    }
                    let mut shadow = m.shadow.lock().unwrap();
                    let mut s = m.slots.lock().unwrap();
                    s.begin();
                    let t = std::time::Instant::now();
                    let (c, r) = m.sync_ranges(gpu, &mut shadow, &mut s, ranges, true);
                    let (c2, r2) = m.sync_ranges(gpu, &mut shadow, &mut s, vec![(audit, (audit + AUDIT).min(count))], false);
                    let d = t.elapsed().as_nanos();
                    audit = (audit + AUDIT) % count;
                    if f > 0 {
                        nanos += d;
                        changed += u64::from(c + c2);
                        read += u64::from(r + r2);
                    }
                }
            }
            let ms = nanos as f64 / 1e6 / frames as f64;
            eprintln!(
                "slot_sync_cost: {threads} threads, XEL_VK_SLOT_LEAN {}, {nulls}% no view: {ms:.2} ms a frame, {:.0} ns per slot write ({} written, {} read a frame)",
                u8::from(lean),
                nanos as f64 / changed.max(1) as f64,
                changed / frames as u64,
                read / frames as u64
            );
        }
    }

    /// Tables captured whole by the threads that fill them ([`VkHeap::fill`],
    /// 4 at once) leave their slots as the sync leaves the same records in
    /// slots of its own: descriptors and stride resolved through the table
    /// of slot indices, image held, shadow and arrays shown; through rounds
    /// of textures, buffers, constants of new addresses, null and stale
    /// records, an image gone, slots let go of and sweeps of the ids (no id
    /// a slot, a record made before or a fill's entry names is free). The
    /// sync then finds nothing changed in them; a fill with the gate shut
    /// (a sync under way) leaves its table to the sync.
    #[test]
    fn tables_captured_at_their_fills_are_as_the_sync_mirrors_them() {
        let name = "tables_captured_at_their_fills_are_as_the_sync_mirrors_them";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        INDEX_HERE.set(Some(true));
        let mut records = test_records(6, 8, 6);
        records.push([0; 3]);
        // A record no view answers to (a stale table entry).
        records.push([crate::descriptor::VIEW_TAG, 0xfff_fff0, 7]);
        // Filled tables in the first half, the sync's copies in the second.
        let n = 4096u32;
        let half = n / 2;
        let (m, start) = test_mirror(gpu, n);
        {
            let mut s = m.slots.lock().unwrap();
            (s.forced, s.forced_puts, s.forced_threads) = (Some(Fast::On), Some(true), Some((1, 0)));
        }
        assert_eq!(sync_all(gpu, &m), 0);
        let mut x = 0x2545_f491u64;
        let mut rand = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let (_, scratch) = crate::descriptor::test_view_heap(1);
        let state = |m: &VkHeap, i: u32| {
            let s = m.slots.lock().unwrap();
            let shadow = m.shadow.lock().unwrap()[i as usize];
            (slot_bytes_all(gpu, m, i), s.held[i as usize].as_ref().map(|a| Arc::as_ptr(a) as usize), s.sets[i as usize], shadow, bit(&s.gone, i))
        };
        for round in 0..12u32 {
            if round == 6 {
                // An image goes: its records are made anew.
                let Some(View::Placed(_, _, d)) = crate::descriptor::view_of(records[0]) else { panic!("a placed view") };
                let _shut = m.gate.shut();
                let mut s = m.slots.lock().unwrap();
                let Slots { held, sets, .. } = &mut *s;
                for i in 0..n as usize {
                    if held[i].is_some() {
                        m.null_slot(i as u32, &mut sets[i]);
                        swap_held(&mut held[i], None);
                    }
                }
                drop(s);
                super::super::images::let_go_placed(u64::from(d[10]) | u64::from(d[11]) << 32);
            }
            let mut these = records.clone();
            for c in 0..16 {
                crate::descriptor::create_cbv(std::ptr::null(), &[0x60_0000 + (round * 64 + c) * 256, 0, 256, 0], scratch);
                // SAFETY: the slot just written.
                these.push(unsafe { (scratch as *const [u32; 3]).read_unaligned() });
            }
            // Tables apart (as the title's allocator hands them out), each
            // given to one of 4 threads.
            let mut tables: Vec<(u32, Vec<[u32; 3]>)> = Vec::new();
            let mut a = (rand() % 64) as u32;
            while a + 64 < half {
                let len = 1 + (rand() % 40) as u32;
                let rs = (0..len).map(|_| these[(rand() % these.len() as u64) as usize]).collect();
                tables.push((a, rs));
                a += len + (rand() % 48) as u32;
            }
            // Slots let go of, the same in both halves.
            let let_go: Vec<u32> = (0..16).map(|_| (rand() % u64::from(half)) as u32).collect();
            {
                let _shut = m.gate.shut();
                let mut shadow = m.shadow.lock().unwrap();
                let mut s = m.slots.lock().unwrap();
                let Slots { held, sets, gone, .. } = &mut *s;
                for &i in &let_go {
                    for i in [i, i + half] {
                        m.null_slot(i, &mut sets[i as usize]);
                        swap_held(&mut held[i as usize], None);
                        if round % 2 == 0 {
                            set_bit(gone, i, true);
                        } else {
                            shadow[i as usize] = [u32::MAX; 3];
                        }
                    }
                }
            }
            for (a, rs) in &tables {
                put_records(start, *a + half, rs);
            }
            {
                let mut shadow = m.shadow.lock().unwrap();
                let mut s = m.slots.lock().unwrap();
                s.begin();
                m.sync_ranges(gpu, &mut shadow, &mut s, tables.iter().map(|(a, rs)| (a + half, a + half + rs.len() as u32)).collect(), true);
            }
            // Meanwhile a sync reads shares of the first half (as an audit
            // does, its pages claimed): fills there are left to it, then
            // mirrored by the next sync.
            let left = Mutex::new(Vec::new());
            let filling = std::sync::atomic::AtomicUsize::new(4);
            std::thread::scope(|sc| {
                for me in 0..4 {
                    let (m, tables, left, filling) = (&m, &tables, &left, &filling);
                    sc.spawn(move || {
                        for (a, rs) in tables.iter().skip(me).step_by(4) {
                            put_records(start, *a, rs);
                            match m.fill(gpu, *a, *a + rs.len() as u32) {
                                Some(f) => assert_eq!(f.read, rs.len() as u32),
                                None => left.lock().unwrap().push((*a, *a + rs.len() as u32)),
                            }
                        }
                        filling.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    });
                }
                let mut at = 0;
                while filling.load(std::sync::atomic::Ordering::Relaxed) > 0 {
                    let range = [(at, (at + 256).min(half))];
                    at = (at + 256) % half;
                    let mut claimed = Vec::new();
                    m.claim(&range, &mut claimed);
                    let mut shadow = m.shadow.lock().unwrap();
                    let mut s = m.slots.lock().unwrap();
                    s.begin();
                    m.sync_ranges(gpu, &mut shadow, &mut s, range.to_vec(), false);
                    drop((shadow, s));
                    m.unclaim(&claimed);
                }
            });
            {
                let mut shadow = m.shadow.lock().unwrap();
                let mut s = m.slots.lock().unwrap();
                s.begin();
                m.sync_ranges(gpu, &mut shadow, &mut s, std::mem::take(&mut *left.lock().unwrap()), true);
            }
            if round % 4 == 3 {
                let _shut = m.gate.shut();
                m.sweep_ids(&m.slots.lock().unwrap());
            }
            for (a, rs) in &tables {
                for i in *a..*a + rs.len() as u32 {
                    assert_eq!(state(&m, i), state(&m, i + half), "round {round}: slot {i} as the sync left slot {}", i + half);
                }
            }
            // Nothing left for the sync in the filled tables.
            {
                let mut shadow = m.shadow.lock().unwrap();
                let mut s = m.slots.lock().unwrap();
                s.begin();
                let (changed, _) = m.sync_ranges(gpu, &mut shadow, &mut s, tables.iter().map(|(a, rs)| (*a, a + rs.len() as u32)).collect(), false);
                assert_eq!(changed, 0, "round {round}: the sync finds the filled tables done");
            }
            // The ids: named by a slot, a record made before or a fill's
            // entry, or free.
            let ix = m.index.as_ref().unwrap();
            let mut named: std::collections::HashSet<u32> = (0..n).map(|i| ix.id(i)).filter(|&id| id != NULL_SLOT).collect();
            {
                let s = m.slots.lock().unwrap();
                for made in [&s.made, &s.made_constants] {
                    named.extend(made.now.values().chain(made.before.values()).map(|f| f.id).filter(|&id| id != NULL_SLOT));
                }
            }
            m.fills.each_id(|id| {
                if id != NULL_SLOT {
                    named.insert(id);
                }
            });
            let free = ix.free.lock().unwrap();
            assert!(free.iter().all(|id| !named.contains(id)), "round {round}: no id named is free");
        }
        assert!(m.fills.len() > 0, "the fills kept what they made");
        // A sync under way: the fill leaves its table, marked, to the sync.
        put_records(start, 10, &records[..4]);
        {
            let _shut = m.gate.shut();
            assert!(m.fill(gpu, 10, 14).is_none(), "the gate shut: left to the sync");
        }
        assert!(m.fill(gpu, 10, 14).is_some(), "open again");
        INDEX_HERE.set(None);
        let_go_mirror(m);
    }

    /// The calling thread's CPU time (a loaded machine's waits not in it).
    fn cpu_now() -> std::time::Duration {
        let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: a valid timespec to fill.
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
        std::time::Duration::new(t.tv_sec as u64, t.tv_nsec as u32)
    }

    /// Tables mirrored at their fill (`tablefill`) against by the sync
    /// before each submission (`--nocapture` prints it): the frames of
    /// [`slot_sync_cost`] (32 submissions of 5,200 slot writes in tables of
    /// 8 to 64, anywhere in the heap or one after another), lean, on 1
    /// thread; the tables filled on 1, 4 or 8 threads at once while the last
    /// submission syncs, each mirrored as it is filled (`locked`: unless the
    /// mirror is busy; `captured`: unless a sync reads its pages), else by
    /// the next submission's sync. CPU times (the machine may be busy).
    #[test]
    #[ignore = "a benchmark: cargo test --release -- --ignored table_fill_cost --nocapture"]
    fn table_fill_cost() {
        let name = "table_fill_cost";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let count = 1_245_184u32;
        let (syncs, frames) = (32usize, 6usize);
        let pool = test_records(512, 2048, 128);
        let (m, start) = test_mirror(gpu, count);
        let (_, scratch) = crate::descriptor::test_view_heap(1);
        let mut x = 0x1234_5678u64;
        let mut rand = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let put = |i: u32, r: [u32; 3]| {
            // SAFETY: slot `i` of the heap.
            unsafe { ((start + 32 * u64::from(i)) as *mut [u32; 3]).write_unaligned(r) };
        };
        for i in 0..count {
            put(i, pool[(rand() % pool.len() as u64) as usize]);
        }
        {
            let mut s = m.slots.lock().unwrap();
            (s.forced, s.forced_puts, s.forced_threads, s.forced_lean) = (Some(Fast::On), Some(true), Some((1, 0)), Some(true));
        }
        sync_all(gpu, &m);
        let mut cbv = 0u32;
        // A submission's tables, each its writes.
        let mut tables = |rand: &mut dyn FnMut() -> u64| -> Vec<(u32, Vec<[u32; 3]>)> {
            let (mut out, mut n) = (Vec::new(), 0);
            while n < 5200 {
                let a = (rand() % u64::from(count - 64)) as u32;
                let len = 8 + (rand() % 57) as usize;
                let rs = (0..len)
                    .map(|_| {
                        let roll = rand() % 100;
                        if roll < 20 {
                            cbv += 1;
                            crate::descriptor::create_cbv(std::ptr::null(), &[0x80_0000 + cbv * 256, 0, 256, 0], scratch);
                            // SAFETY: the slot just written.
                            unsafe { (scratch as *const [u32; 3]).read_unaligned() }
                        } else if roll < 70 {
                            pool[(rand() % 64) as usize]
                        } else {
                            pool[(rand() % pool.len() as u64) as usize]
                        }
                    })
                    .collect::<Vec<_>>();
                n += len;
                out.push((a, rs));
            }
            out
        };
        // `locked`: the first way (`capture`, the mirror's locks tried);
        // `captured`: tables captured whole by the fill threads at once
        // (`fill`). A submission's sync runs as the next submission's
        // tables are filled (shutting the gate of `fill` as a sync does).
        // Tables anywhere in the heap, or one after another in a ring (as
        // the title's allocator of transient tables hands them out).
        let mut ring = 0u32;
        let ways = [("locked", 0usize), ("locked", 1), ("locked", 4), ("locked", 8), ("captured", 1), ("captured", 4), ("captured", 8)];
        // (`XEL_TEST_FILL_WAYS=captured`: those alone, to profile.)
        let only = std::env::var("XEL_TEST_FILL_WAYS").ok();
        let ways: Vec<_> = ways.into_iter().filter(|(w, _)| only.as_deref().is_none_or(|o| o == *w)).collect();
        for (placed, (way, fillers)) in ["anywhere", "ring"].into_iter().flat_map(|p| ways.clone().into_iter().map(move |w| (p, w))) {
            // Every frame's submissions made first; the fill threads live
            // through them all (as the title's: their id blocks and caches
            // kept).
            let mut work: Vec<Vec<(u32, Vec<[u32; 3]>)>> = (0..(frames + 1) * syncs).map(|_| tables(&mut rand)).collect();
            if placed == "ring" {
                for (a, rs) in work.iter_mut().flatten() {
                    if ring + rs.len() as u32 > count {
                        ring = 0;
                    }
                    *a = ring;
                    ring += rs.len() as u32;
                }
            }
            let threads = fillers.max(1);
            let gate = std::sync::Barrier::new(threads + 1);
            let missed: Vec<std::sync::Mutex<Vec<(u32, u32)>>> = work.iter().map(|_| std::sync::Mutex::new(Vec::new())).collect();
            let busy: Vec<std::sync::atomic::AtomicU64> = work.iter().map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
            let (mut submit, mut fill, mut left, mut all) = (0u128, 0u64, 0u64, 0u64);
            std::thread::scope(|sc| {
                for me in 0..threads {
                    let (m, work, gate, missed, busy) = (&m, &work, &gate, &missed, &busy);
                    sc.spawn(move || {
                        for (j, sub) in work.iter().enumerate() {
                            let chunk = sub.len().div_ceil(threads);
                            let mut mine = Vec::new();
                            let mut t = std::time::Duration::ZERO;
                            for (a, rs) in sub.chunks(chunk).nth(me).unwrap_or_default() {
                                for (k, &r) in rs.iter().enumerate() {
                                    put(a + k as u32, r);
                                }
                                let end = a + rs.len() as u32;
                                let at = cpu_now();
                                let done = match (fillers, way) {
                                    (0, _) => false,
                                    (_, "locked") => m.capture(gpu, *a, end),
                                    _ => m.fill(gpu, *a, end).is_some(),
                                };
                                if !done {
                                    mine.push((*a, end));
                                }
                                t += cpu_now() - at;
                            }
                            busy[j].fetch_add(t.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                            missed[j].lock().unwrap().extend(mine);
                            gate.wait();
                        }
                    });
                }
                for (j, sub) in work.iter().enumerate() {
                    gate.wait();
                    let mut ranges = std::mem::take(&mut *missed[j].lock().unwrap());
                    ranges.sort_unstable();
                    let (n, k) = (sub.len() as u64, ranges.len() as u64);
                    let t = cpu_now();
                    {
                        // As a sync: its pages claimed.
                        let mut claimed = Vec::new();
                        m.claim(&ranges, &mut claimed);
                        let mut shadow = m.shadow.lock().unwrap();
                        let mut s = m.slots.lock().unwrap();
                        s.begin();
                        m.sync_ranges(gpu, &mut shadow, &mut s, ranges, true);
                        m.unclaim(&claimed);
                    }
                    let d = (cpu_now() - t).as_nanos();
                    if j >= syncs {
                        submit += d;
                        left += k;
                        all += n;
                    }
                }
            });
            fill = busy[syncs..].iter().map(|b| b.load(std::sync::atomic::Ordering::Relaxed)).sum();
            let per = |n: u128| n as f64 / 1e6 / frames as f64;
            let why = fill::LEFT.each_ref().map(|l| l.swap(0, std::sync::atomic::Ordering::Relaxed));
            eprintln!("table_fill_cost: (left: gate shut {}, page claimed {}; sweeps so far {})", why[0], why[1], m.index.as_ref().map_or(0, |x| x.sweeps.load(std::sync::atomic::Ordering::Relaxed) >> 32));
            eprintln!(
                "table_fill_cost: {way}, tables {placed}, filled on {fillers} threads: submitting thread {:.2} ms CPU a frame, fill threads {:.2} ms CPU (sum), {:.1}% of tables left to the sync",
                per(submit),
                per(u128::from(fill)),
                100.0 * left as f64 / all.max(1) as f64
            );
        }
    }

    /// What a slot write costs (`--nocapture` prints it): slots rewritten
    /// with records already mirrored elsewhere, textures, constant buffer
    /// views and the two mixed.
    #[test]
    fn slot_write_cost() {
        let name = "slot_write_cost";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let (slots, rounds) = (65_536, 8);
        let textures = test_records(256, 0, 0);
        let constants = test_records(0, 1024, 0);
        let mixed = test_records(256, 1024, 0);
        // A third of the records no view's (the world's share, runs of
        // 2026-12-10).
        let mut nulls = mixed.clone();
        // (Each other words: no slot is written its own record again.)
        nulls.extend((0..mixed.len() as u32 / 2).map(|k| [0, k + 1, 0]));
        // One mirror for all (a test process makes only so many).
        let mirror = test_mirror(gpu, slots);
        for (what, records, same) in [("textures", &textures, 0), ("constants", &constants, 0), ("mixed", &mixed, 0), ("mixed, a third no view", &nulls, 0), ("mixed, 9 in 10 written the same", &mixed, 9)] {
            let ways = [(Fast::Off, false), (Fast::On, false), (Fast::On, true)];
            for ((fast, lean), ns) in ways.iter().zip(slot_write_ns(gpu, &mirror, records, slots, rounds, &ways, same)) {
                eprintln!(
                    "slot_write_cost: {what}, {fast:?}, XEL_VK_SLOT_LEAN {}: {ns:.0} ns per slot {} ({slots} slots x {rounds} rounds, XEL_VK_SLOT_PUTS {})",
                    u8::from(*lean),
                    if same > 0 { "read" } else { "write" },
                    u8::from(puts_later())
                );
            }
        }
    }

    /// The tests of textures prepared ahead, and every test on
    /// [`ahead_mirror`], one at a time (the mode is global, the mirror
    /// shared: hold it before taking the mirror).
    use super::super::texahead::TEST_LOCK as AHEAD;

    /// Slots of [`ahead_mirror`]'s heap.
    const AHEAD_SLOTS: u32 = 64;

    /// The heap the tests of textures prepared ahead share (a mirror's
    /// buffer is hundreds of MB: one each left too little for others').
    fn ahead_mirror(gpu: &Gpu) -> (Arc<VkHeap>, u64) {
        static M: std::sync::OnceLock<(Arc<VkHeap>, u64)> = std::sync::OnceLock::new();
        M.get_or_init(|| test_mirror(gpu, AHEAD_SLOTS)).clone()
    }

    /// Placed textures of `kinds` (width, height, slices, mips, dxgi), each
    /// in memory of its own (64 KiB aligned) filled with noise from `seed`:
    /// their records, and each one's (address, description, bytes).
    fn placed_textures(kinds: &[(u32, u32, u32, u32, u32)], seed: u64) -> (Vec<[u32; 3]>, Vec<(u64, crate::resource::ResourceDesc, usize)>) {
        let (_, scratch) = crate::descriptor::test_view_heap(1);
        let words = |&(w, h, s, m, f): &(u32, u32, u32, u32, u32)| {
            let mut r = [0u32; 14];
            (r[0], r[4], r[6], r[7], r[8], r[9]) = (3, w, h, s | m << 16, f, 1);
            r
        };
        let sizes: Vec<usize> = kinds
            .iter()
            .map(|k| {
                let t = crate::resource::texture_layout(&crate::resource::ResourceDesc::from_words(&words(k))).expect("a console layout");
                (t.planes[0].offset + t.planes[0].layout.size) as usize
            })
            .collect();
        let total: usize = sizes.iter().map(|s| s.next_multiple_of(1 << 16)).sum();
        // SAFETY: a fresh anonymous mapping of our own, kept for the run.
        let memory = unsafe { libc::mmap(std::ptr::null_mut(), total + (1 << 16), libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        assert_ne!(memory, libc::MAP_FAILED);
        let mut at = (memory as u64).next_multiple_of(1 << 16);
        let (mut records, mut out) = (Vec::new(), Vec::new());
        for (k, (kind, &size)) in kinds.iter().zip(&sizes).enumerate() {
            let bytes = super::super::images::tests::noise(size, seed.wrapping_mul(1000) + k as u64);
            // SAFETY: inside the mapping.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, size) };
            let r = words(kind);
            let &(_, _, s, m, f) = kind;
            let mut d = [0u32; 16];
            d[0] = f;
            if s > 1 {
                (d[1], d[5], d[7]) = (5, m, s);
            } else {
                (d[1], d[5]) = (4, m);
            }
            (d[10], d[11]) = (at as u32, (at >> 32) as u32);
            crate::descriptor::create_placed_srv(std::ptr::null(), &r, &d, scratch);
            // SAFETY: the slot just written.
            records.push(unsafe { (scratch as *const [u32; 3]).read_unaligned() });
            out.push((at, crate::resource::ResourceDesc::from_words(&r), size));
            at += size.next_multiple_of(1 << 16) as u64;
        }
        (records, out)
    }

    /// What the image of each of `textures` holds, read back, and its shape.
    fn images_of(gpu: &Gpu, textures: &[(u64, crate::resource::ResourceDesc, usize)]) -> Vec<(Vec<u8>, (vk::Format, vk::Extent3D, u32, u32, vk::ImageType), Arc<super::super::images::Image>)> {
        super::super::record::flush_ahead(gpu).expect("submitted");
        textures
            .iter()
            .map(|(at, desc, _)| {
                let i = super::super::images::of_placed(gpu, *at, desc).expect("an image");
                let layout = crate::resource::texture_layout(desc).expect("a layout").planes[0].layout.clone();
                (super::super::images::tests::texels_of(gpu, &i, &layout), (i.format, i.extent, i.mips, i.layers, i.kind), i)
            })
            .collect()
    }

    /// The kinds of the tests: block-compressed with mips (the streamed
    /// kind), a full BC1 chain, an RGBA8 array with mips, single-mip
    /// textures.
    const KINDS: [(u32, u32, u32, u32, u32); 6] = [(2048, 256, 1, 7, 98), (512, 512, 1, 10, 71), (64, 64, 3, 4, 28), (1024, 1024, 1, 1, 61), (256, 256, 1, 7, 98), (128, 64, 1, 1, 28)];

    /// Textures prepared ahead of a sync (`texahead`) are taken by it: the
    /// same images, of the same texels, as the lane makes of the same
    /// records and memory on its own; the slots hold them, and they are in
    /// the maps as ones the lane made.
    #[test]
    fn textures_prepared_ahead_are_those_the_lane_makes() {
        let name = "textures_prepared_ahead_are_those_the_lane_makes";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let _one = hold_ahead();
        let n = KINDS.len() as u32;
        let (m, start) = ahead_mirror(gpu);
        let run = |ahead: bool| {
            // The same bytes (seed) at other addresses each run.
            let (records, textures) = placed_textures(&KINDS, 41);
            super::super::texahead::set_for_test(ahead);
            let taken = super::super::texahead::COUNTS[2].load(std::sync::atomic::Ordering::Relaxed);
            put_records(start, 0, &records);
            if ahead {
                super::super::texahead::look_at(gpu, start, AHEAD_SLOTS, |visit| visit(0, n));
                super::super::texahead::settle();
            }
            assert_eq!(sync_all(gpu, &m), n);
            let taken = super::super::texahead::COUNTS[2].load(std::sync::atomic::Ordering::Relaxed) - taken;
            super::super::texahead::set_for_test(true);
            let got = images_of(gpu, &textures);
            for (k, (_, _, i)) in got.iter().enumerate() {
                let held = m.slots.lock().unwrap().held[k].clone();
                assert!(held.is_some_and(|h| Arc::ptr_eq(&h, i)), "slot {k} holds the image that stands for its memory");
            }
            (got, taken)
        };
        let (lane, taken) = run(false);
        assert_eq!(taken, 0, "nothing prepared with XEL_VK_TEX_AHEAD=0");
        let on_transfer = super::super::transfer::COUNTS[0].load(std::sync::atomic::Ordering::Relaxed);
        let (ahead, taken) = run(true);
        assert_eq!(taken, u64::from(n), "each taken from what was prepared");
        // With a transfer queue (`XEL_VK_TRANSFER_QUEUE=1`) the whole first
        // uploads went there, and the texels are the same.
        let on_transfer = super::super::transfer::COUNTS[0].load(std::sync::atomic::Ordering::Relaxed) - on_transfer;
        if gpu.transfer.is_some() {
            eprintln!("{name}: {on_transfer} uploads on the transfer queue");
            assert!(on_transfer > 0, "uploads went on the transfer queue");
        }
        for (k, (a, b)) in lane.iter().zip(&ahead).enumerate() {
            assert!(a.0.iter().any(|&x| x != 0), "kind {k}: something was loaded");
            assert!(a.0 == b.0, "kind {k}: the same texels prepared ahead");
            assert_eq!(a.1, b.1, "kind {k}: the same shape");
            assert_eq!(a.2.where_from().1, b.2.where_from().1);
        }
    }

    /// The test above in a process of its own with the transfer queue
    /// (`XEL_VK_TRANSFER_QUEUE=1`, RADV asked for it): the same texels
    /// when the uploads go through it. Passes (said) where the device has
    /// no transfer-only family.
    #[test]
    fn textures_prepared_ahead_on_the_transfer_queue_are_those_the_lane_makes() {
        let name = "textures_prepared_ahead_on_the_transfer_queue_are_those_the_lane_makes";
        if xl_vk::gpu().is_err() {
            return xl_vk::skip_test(name, "no device");
        }
        // The child process loads the machine while it runs: the upload
        // timings (`images::tests::upload_cost`) wait for it.
        let _quiet = super::super::images::tests::UPLOAD_MODE.lock().unwrap_or_else(|e| e.into_inner());
        let out = std::process::Command::new(std::env::current_exe().expect("the test binary"))
            .args(["--exact", "vk::heaps::tests::textures_prepared_ahead_are_those_the_lane_makes", "--test-threads=1", "--nocapture"])
            .env("XEL_VK_TRANSFER_QUEUE", "1")
            .output()
            .expect("the test binary runs");
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success(), "{text}");
        assert!(text.contains("1 passed"), "{text}");
        if !text.contains("texture uploads on queue family") {
            return xl_vk::skip_test(name, "no transfer-only queue family");
        }
        assert!(text.contains("uploads on the transfer queue"), "{text}");
    }

    /// A texture written by the title after it was prepared (whole; a byte
    /// its fingerprint samples; a byte only the kernel sees, after a poll)
    /// is loaded by the lane as written, as one it made itself.
    #[test]
    fn a_texture_written_again_after_it_was_prepared_is_loaded_as_written() {
        let name = "a_texture_written_again_after_it_was_prepared_is_loaded_as_written";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let _one = hold_ahead();
        let n = KINDS.len() as u32;
        let (m, start) = ahead_mirror(gpu);
        // What the title writes, after the textures were prepared.
        let write = |textures: &[(u64, crate::resource::ResourceDesc, usize)]| {
            let (at, _, size) = textures[0];
            let again = super::super::images::tests::noise(size, 0x5eed);
            // SAFETY: the texture's memory, ours.
            unsafe {
                std::ptr::copy_nonoverlapping(again.as_ptr(), at as *mut u8, size);
                *((textures[1].0) as *mut u8) ^= 0x5a;
                // Past a sample (of 64 bytes at every 64th of it).
                let (at, _, size) = textures[4];
                let off = (size as u64 / 64 & !63) + 100;
                *((at + off) as *mut u8) ^= 0x5a;
            }
        };
        let stale = super::super::texahead::COUNTS[3].load(std::sync::atomic::Ordering::Relaxed);
        let (records, prepared) = placed_textures(&KINDS, 43);
        super::super::texahead::set_for_test(true);
        put_records(start, 0, &records);
        super::super::texahead::look_at(gpu, start, AHEAD_SLOTS, |visit| visit(0, n));
        super::super::texahead::settle();
        write(&prepared);
        crate::dirty::poll();
        assert_eq!(sync_all(gpu, &m), n);
        let ahead = images_of(gpu, &prepared);
        if crate::dirty::available().is_ok() {
            assert_eq!(super::super::texahead::COUNTS[3].load(std::sync::atomic::Ordering::Relaxed) - stale, 3, "the three written again: their bytes not used");
        }
        // The lane alone, of memory as the title left it.
        let (records, lane) = placed_textures(&KINDS, 43);
        write(&lane);
        super::super::texahead::set_for_test(false);
        put_records(start, n, &records);
        assert_eq!(sync_all(gpu, &m), n);
        super::super::texahead::set_for_test(true);
        let lane = images_of(gpu, &lane);
        for (k, (a, b)) in lane.iter().zip(&ahead).enumerate() {
            assert!(a.0 == b.0, "kind {k}: the texels as written");
        }
    }

    /// What is prepared and not taken within a few frames goes, and was
    /// never in the maps (nothing evicts it meanwhile, nothing else finds
    /// it); what the budget or the cap leaves no room for is not prepared.
    #[test]
    fn textures_prepared_and_not_taken_go() {
        let name = "textures_prepared_and_not_taken_go";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let _one = hold_ahead();
        super::super::texahead::set_for_test(true);
        let (_, textures) = placed_textures(&KINDS[..2], 47);
        for (at, desc, _) in &textures {
            super::super::texahead::offer(gpu, *at, desc);
        }
        super::super::texahead::settle();
        // (Its own two: other tests make images and offer textures by
        // their slot writes meanwhile, and the expiry drops theirs too.)
        let keys: Vec<_> = textures.iter().map(|(at, desc, _)| (*at, super::super::images::shape_for_test(desc))).collect();
        assert!(!keys.iter().any(super::super::images::in_maps_for_test), "prepared images are in no map");
        assert!(keys.iter().all(super::super::texahead::holds), "both prepared and held");
        let dropped = super::super::texahead::COUNTS[4].load(std::sync::atomic::Ordering::Relaxed);
        super::super::texahead::expire(crate::queue::frames_now() + 100);
        assert!(super::super::texahead::COUNTS[4].load(std::sync::atomic::Ordering::Relaxed) - dropped >= 2, "both dropped (counted)");
        assert!(!keys.iter().any(super::super::texahead::holds), "both dropped");
        for (at, desc, _) in &textures {
            let key = (*at, super::super::images::shape_for_test(desc));
            assert!(super::super::texahead::take(&key).is_none(), "gone");
        }
    }

    /// What a frame of streaming costs the lane (`--nocapture` prints it),
    /// as the heavy stretches of the intro (play11/12, 2026-12-10): ~250
    /// new placed textures (~150 MB of BC7 with mips) among 4,096 other slot
    /// writes, synced as the lane does; the textures made by the lane
    /// (`XEL_VK_TEX_AHEAD=0`), prepared ahead, and offered just before the
    /// sync (no lead).
    #[test]
    #[ignore = "a benchmark: cargo test --release -- --ignored texture_streaming_frame_cost --nocapture"]
    fn texture_streaming_frame_cost() {
        let name = "texture_streaming_frame_cost";
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test(name, e),
        };
        let _one = hold_ahead();
        let mut kinds = Vec::new();
        kinds.extend(std::iter::repeat_n((2048u32, 2048u32, 1u32, 12u32, 98u32), 10));
        kinds.extend(std::iter::repeat_n((1024, 512, 1, 11, 98), 120));
        kinds.extend(std::iter::repeat_n((256, 256, 1, 9, 98), 120));
        let count = 16_384u32;
        let (m, start) = test_mirror(gpu, count);
        let pool = test_records(256, 512, 0);
        // Every slot something made first.
        let first: Vec<[u32; 3]> = (0..count).map(|i| pool[i as usize % pool.len()]).collect();
        put_records(start, 0, &first);
        sync_all(gpu, &m);
        let frames = 4;
        let mut shift = 1usize;
        let mut results = Vec::new();
        for (mode, label) in [(3, "no new textures (the floor)"), (0, "made by the lane (XEL_VK_TEX_AHEAD=0)"), (1, "prepared ahead"), (2, "offered just before the sync")] {
            let (mut lane, mut lead, mut mb, mut run) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for f in 0..=frames {
                let (records, textures) = placed_textures(&kinds, 1000 + shift as u64);
                let bytes: usize = textures.iter().map(|t| t.2).sum();
                shift += 1;
                let others: Vec<[u32; 3]> = (0..4096).map(|i| pool[(i + shift * 7) % pool.len()]).collect();
                put_records(start, 1024, &others);
                if mode != 3 {
                    put_records(start, 8192, &records);
                }
                super::super::texahead::set_for_test(mode == 1 || mode == 2);
                let t = std::time::Instant::now();
                if mode == 1 || mode == 2 {
                    super::super::texahead::look_at(gpu, start, count, |visit| visit(8192, records.len() as u32));
                }
                if mode == 1 {
                    super::super::texahead::settle();
                }
                let prepared = t.elapsed().as_secs_f64() * 1e3;
                let t = std::time::Instant::now();
                sync_all(gpu, &m);
                super::super::ahead::wait_fills();
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let t = std::time::Instant::now();
                super::super::record::flush_ahead(gpu).expect("submitted");
                super::super::record::wait_for(gpu, super::super::record::submitted());
                let gpu_ms = t.elapsed().as_secs_f64() * 1e3;
                super::super::texahead::set_for_test(true);
                if f == 0 {
                    let _ = super::super::timing::parts_for_test(1);
                }
                if f > 0 {
                    lane += ms;
                    lead += prepared;
                    mb += bytes as f64 / 1e6;
                    run += gpu_ms;
                }
            }
            let f = frames as f64;
            eprintln!("{name}: {label}: lane {:.1} ms a frame ({} textures, {:.0} MB; ahead of it {:.1} ms; the uploads submitted and run {:.1} ms; transfer queue {})", lane / f, kinds.len(), mb / f, lead / f, run / f, if gpu.transfer.is_some() { "on" } else { "off" });
            eprintln!("{name}:   parts: {}", super::super::timing::parts_for_test(frames as u64));
            results.push(lane / f);
        }
        assert!(results[2] < results[1], "prepared ahead, the lane does less");
    }
}


/// Whether descriptor heaps lie in the card's own memory (`XEL_VK_HEAPS`:
/// `card` or `system`): shaders load a descriptor from them at every use
/// of a view, which from the PC's memory comes over the bus. We only
/// write them.
pub(crate) fn on_card() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // `XEL_VK_HEAPS=card`, or the low-memory mode with a large BAR
    // (`crate::lowmem`): the buffers (about 330 MiB) out of system RAM.
    *ON.get_or_init(|| crate::lowmem::current().heaps_on_card.unwrap_or_else(|| std::env::var("XEL_VK_HEAPS").is_ok_and(|v| v == "card")))
}
