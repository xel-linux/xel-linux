//! Textures the GPU writes and the title's CPU reads back through a read
//! Map (`XEL_VK_COPYBACK`, on by default; `=0`: as before, only the kinds
//! of `XEL_VK_TEXBACK`).
//!
//! The design follows LarpCity's `larp-gpu/src/copyback.rs` (GPL-3.0,
//! larpcity/larp), whose analysis of this title build (1.0.2.1) is what
//! this rests on; the lock reading ([`lock_mode`]) is ported from its
//! `lock_mode`.
//!
//! What the title reads back:
//! - **buffers** (readback rings, `gbuf_readback_create`; readback-heap
//!   buffers; buffers written by copies or unordered views): here every
//!   buffer is title memory imported into the space, so the GPU's writes
//!   are in title memory once the work has run; nothing to do (with
//!   `XEL_VK_CARD=1`, pages shaders may write are never card copies, and
//!   the replay's copies into copied pages go to the PC's page too).
//! - **textures** read through `tex_lock` with mode 1 (read): the
//!   exposure value targets, the trail map's two byte grids, the 1k block
//!   (LarpCity's list). A texture is a Vulkan image here, apart from its
//!   title memory: the title read what it last held there, stale or zeros
//!   (the intro's exposure: the zoom-out shot dissolved to white or black).
//! - the water's targets, read by address: `XEL_VK_TEXBACK`'s kinds, as
//!   before.
//!
//! A read lock of a texture puts its title memory in the set here
//! ([`mapped`]); from then on each GPU write of it is copied back at the
//! present and tiled into title memory once the GPU has run it, as the
//! water's are (`images::write_back`, `due`). As on the console, and as in
//! LarpCity, no read waits: the title reads a Mapped target a frame or more
//! after recording its write, with no fence (the exposure targets
//! alternate between two targets), and the landing happens as soon as the
//! GPU has run the frame. Only textures the title read-locks are copied,
//! and only after a GPU write.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use crate::object::This;

/// `XEL_VK_COPYBACK=0`: textures the title read-locks are not copied back.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_ON.with(|c| c.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_COPYBACK").map_or(true, |v| v.trim() != "0"))
}

#[cfg(test)]
thread_local! {
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// (width, height, format) of a texture.
pub(crate) type Kind = (u32, u32, u32);

/// A texture the title reads back.
struct Wanted {
    kind: Kind,
    /// The resource object of its first read lock (for the log).
    resource: usize,
    /// Landings seen, and whether one held anything but zeros.
    landed: u64,
    nonzero: bool,
}

/// By title address.
static WANTED: Mutex<Option<HashMap<u64, Wanted>>> = Mutex::new(None);
/// Entries of [`WANTED`]: none, no lookups.
static COUNT: AtomicUsize = AtomicUsize::new(0);

/// The `tex_lock` mode of the lock `out` points at, if it is a lock of
/// texture `resource`. Ported from LarpCity (`copyback::lock_mode`):
/// `tex_lock` 0x145121690 maps a texture with Map (sub 0, out = the lock
/// itself), so `out` is a `rage_tex_lock` whose +0x30 is the title's
/// texture, whose +0x20 is this resource, and whose +0x3C is the mode the
/// caller set (1 read, 2 write, 3 read-write, 4 discard, 5 no-overwrite).
/// Anything else has no mode (`None`). Reads that fail give `None`.
pub(crate) fn lock_mode(resource: usize, out: usize) -> Option<u8> {
    let mut lock = [0u8; 64];
    if out == 0 || !crate::host::read_into(out as *const u8, &mut lock) {
        return None;
    }
    let object = usize::from_le_bytes(lock[0x30..0x38].try_into().ok()?);
    if object == 0 {
        return None;
    }
    let mut d3d = [0u8; 8];
    if !crate::host::read_into(object.wrapping_add(0x20) as *const u8, &mut d3d) || usize::from_le_bytes(d3d) != resource {
        return None;
    }
    Some(lock[0x3C])
}

/// A Map of texture `this` (`crate::resource` `map`) whose out pointer is
/// `out`: a read lock puts the texture in the set.
pub(crate) fn mapped(this: This, out: *mut *mut u8) {
    const READ: u8 = 1;
    if !on() {
        return;
    }
    let Some((data, desc)) = crate::resource::texture_memory(this) else { return };
    if lock_mode(this as usize, out as usize) != Some(READ) {
        return;
    }
    let (w, h, _, _) = desc.size();
    register(data as u64, (w as u32, h, desc.format()), this as usize);
}

/// Texture `kind` at title address `va` is read back (`resource`: its
/// object, for the log). False when it already was, or copy-back is off.
pub(crate) fn register(va: u64, kind: Kind, resource: usize) -> bool {
    if !on() || va == 0 {
        return false;
    }
    let mut all = WANTED.lock().unwrap_or_else(|e| e.into_inner());
    let all = all.get_or_insert_with(HashMap::new);
    if all.get(&va).is_some_and(|w| w.kind == kind) {
        return false;
    }
    let (w, h, f) = kind;
    tracing::info!(
        resource = format_args!("{resource:#x}"),
        va = format_args!("{va:#x}"),
        "copyback: the title read-locks texture {w}x{h}f{f}: the GPU's writes are copied back to its title memory from now on"
    );
    all.insert(va, Wanted { kind, resource, landed: 0, nonzero: false });
    COUNT.store(all.len(), Relaxed);
    true
}

/// Whether any texture is read back.
pub(crate) fn any() -> bool {
    on() && COUNT.load(Relaxed) > 0
}

/// Whether the texture `kind` at `va` is read back.
pub(crate) fn wanted(va: u64, kind: Kind) -> bool {
    if !any() {
        return false;
    }
    WANTED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|m| m.get(&va).is_some_and(|w| w.kind == kind))
}

/// The first mip's texels `linear` of the texture at `va` landed in its
/// title memory: said once per texture at its first landing, and once
/// more at the first that holds anything but zeros, with its first values
/// (the exposure targets are a few texels).
pub(crate) fn landed(va: u64, linear: &[u8]) {
    if !any() {
        return;
    }
    let mut all = WANTED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(w) = all.as_mut().and_then(|m| m.get_mut(&va)) else { return };
    w.landed += 1;
    let nonzero = linear.iter().any(|&b| b != 0);
    let first = w.landed == 1;
    let first_nonzero = nonzero && !w.nonzero;
    w.nonzero |= nonzero;
    // `XEL_VK_COPYBACK_LOG=1`: every landing (to follow the exposure
    // values through a scene).
    static EVERY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| std::env::var("XEL_VK_COPYBACK_LOG").is_ok_and(|v| v.trim() == "1"));
    if !first && !first_nonzero && !every {
        return;
    }
    let (x, y, f) = w.kind;
    tracing::info!(
        resource = format_args!("{:#x}", w.resource),
        va = format_args!("{va:#x}"),
        landing = w.landed,
        "copyback: texture {x}x{y}f{f} refreshed from the GPU{}: {}",
        if nonzero { "" } else { " (all zeros)" },
        values(f, linear)
    );
}

/// The first texels of `linear` in format `format`, as numbers where it
/// is a float format, else as bytes.
fn values(format: u32, linear: &[u8]) -> String {
    const MOST: usize = 16;
    match format {
        // R32G32B32A32, R32G32B32, R32G32, R32 FLOAT.
        2 | 6 | 16 | 41 => linear
            .chunks_exact(4)
            .take(MOST)
            .map(|c| format!("{}", f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect::<Vec<_>>()
            .join(" "),
        // R16G16B16A16, R16G16, R16 FLOAT.
        10 | 34 | 54 => linear
            .chunks_exact(2)
            .take(MOST)
            .map(|c| format!("{}", half(u16::from_le_bytes([c[0], c[1]]))))
            .collect::<Vec<_>>()
            .join(" "),
        _ => linear.iter().take(MOST).map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(" "),
    }
}

fn half(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((h >> 10) & 0x1f);
    let m = f32::from(h & 0x3ff);
    sign * match e {
        0 => m * 2f32.powi(-24),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// Turns copy-back on or off for this thread's calls (tests).
#[cfg(test)]
pub(crate) fn set_on_here(v: Option<bool>) {
    TEST_ON.with(|c| c.set(v));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A title texture object and a lock over it, as `tex_lock` lays them
    /// out: lock+0x30 the texture, texture+0x20 the resource, lock+0x3C
    /// the mode.
    fn lock_of(resource: usize, mode: u8) -> (Box<[u8; 64]>, Box<[u8; 64]>) {
        let mut texture = Box::new([0u8; 64]);
        texture[0x20..0x28].copy_from_slice(&resource.to_le_bytes());
        let mut lock = Box::new([0u8; 64]);
        lock[0x30..0x38].copy_from_slice(&(texture.as_ptr() as usize).to_le_bytes());
        lock[0x3C] = mode;
        (lock, texture)
    }

    #[test]
    fn a_lock_of_the_texture_gives_its_mode() {
        let resource = 0x1234_5678usize;
        for mode in [1u8, 2, 3, 4, 5] {
            let (lock, _texture) = lock_of(resource, mode);
            assert_eq!(lock_mode(resource, lock.as_ptr() as usize), Some(mode));
        }
        let (lock, _texture) = lock_of(resource, 1);
        assert_eq!(lock_mode(resource + 8, lock.as_ptr() as usize), None, "a lock of another texture");
        assert_eq!(lock_mode(resource, 0), None, "no out pointer");
        assert_eq!(lock_mode(resource, 0x10), None, "out not readable");
        let mut broken = [0u8; 64];
        broken[0x30..0x38].copy_from_slice(&0x18usize.to_le_bytes());
        assert_eq!(lock_mode(resource, broken.as_ptr() as usize), None, "its texture not readable");
        let plain = [0u8; 64];
        assert_eq!(lock_mode(resource, plain.as_ptr() as usize), None, "a plain pointer slot");
    }

    #[test]
    fn a_texture_is_wanted_once_registered_by_address_and_shape() {
        set_on_here(Some(true));
        let va = 0x7_7700_0000u64;
        let kind = (1, 1, 10);
        assert!(!wanted(va, kind));
        assert!(register(va, kind, 0x55));
        assert!(!register(va, kind, 0x55), "once");
        assert!(any());
        assert!(wanted(va, kind));
        assert!(!wanted(va, (2, 1, 10)), "another texture at the same memory");
        assert!(!wanted(va + 0x1000, kind), "another address");
        // Landings are counted (said once; the second time not).
        landed(va, &[0; 8]);
        landed(va, &[0, 0x3c, 0, 0x3c, 0, 0x3c, 0, 0x3c]);
        landed(va, &[0, 0x3c, 0, 0x3c, 0, 0x3c, 0, 0x3c]);
        let all = WANTED.lock().unwrap();
        let w = all.as_ref().unwrap().get(&va).unwrap();
        assert_eq!(w.landed, 3);
        assert!(w.nonzero);
        drop(all);
        set_on_here(None);
    }

    #[test]
    fn off_nothing_is_wanted() {
        set_on_here(Some(true));
        let va = 0x7_7710_0000u64;
        assert!(register(va, (4, 4, 41), 1));
        set_on_here(Some(false));
        assert!(!wanted(va, (4, 4, 41)), "=0: as before");
        assert!(!register(va + 0x1000, (4, 4, 41), 1));
        assert!(!any());
        set_on_here(None);
    }

    #[test]
    fn values_are_read_in_their_format() {
        assert_eq!(values(41, &1.5f32.to_le_bytes()), "1.5");
        assert_eq!(values(10, &[0x00, 0x3c, 0x00, 0xc0]), "1 -2");
        assert_eq!(values(28, &[1, 0xff]), "01 ff");
        assert_eq!(half(0x7c00), f32::INFINITY);
        assert_eq!(half(0x0001), 2f32.powi(-24));
    }
}
