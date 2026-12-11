//! The console model and the output size the title runs at, chosen once
//! before it loads ([`start`]) and said in the log.
//!
//! **Console** (`XEL_CONSOLE=series-x|series-s`, Series X unless told,
//! [`crate::console`]): the title's memory, the GPU's tiling pipes and the
//! device type it reads (`ConsoleMode`) follow it.
//!
//! **Output size** (`XEL_RESOLUTION=4k|1440p|1080p|936p|720p|native`, or
//! one of the title's own modes as `<w>x<h>`; the older `XEL_OUTPUT`
//! still read when it is not set). Without either: 1440p on Series X (as
//! before), 1080p on Series S (its own). The title draws its world at
//! about two thirds of the output size and scales it up, so the output
//! size sets the render size, its targets' memory and the frame's cost;
//! our presenter scales the result to the window whatever its size.
//!
//! Two ways reach the title, both checked byte for byte first:
//! - `xl_nt::title_patch` (VIctoria's): the size handed to the title's
//!   screen size setter, and its UI pool's left-over check skipped (an
//!   `int3` when more than 2 MB of the pool is unused).
//! - Here, after LarpCity `apps/larp/src/hooks.rs` and
//!   `crates/larp-hle/src/settings.rs` (larpcity/larp, GPL-3.0-or-later):
//!   a detour of the title's settings apply (`frame_settings_mgr_apply`,
//!   +0x1D70C40) puts the size into every settings block it makes current
//!   (+0x654/+0x658), and below 4K also the title's "legacy" interface
//!   layout (+0x638 = 1, laid out at 3840x2160, +0x63C/+0x640) that Series
//!   S itself uses: the HUD and menus are drawn at 4K and scaled to the
//!   output, so they keep their size on screen. The title's UI pool (two
//!   4K surfaces and two of the output's size, 64 KiB tiles) is resized to
//!   match: `mov ecx, 0x4000000` at +0x247AD4A (Series X) or `mov eax,
//!   0x5200000` at +0x247AD45 (Series S); without that the title stops at
//!   its pool check (+0x247AF2D). Only with `XEL_UI_SCALED=1` (off by
//!   default: it left the title on a black screen at start); otherwise both
//!   are left alone and the interface is laid out for the output itself.
//!
//! **Series S upscaler** (`XEL_SERIES_S_TAA=1`, off by default): on Series
//! S the title picks AMD's FidelityFX upscaler (mode 7, when its caps have
//! 0x40) where Series X uses its own temporal upscaler (6). LarpCity, which
//! cannot run FidelityFX's native shaders, turns that pick back to 6
//! (`upscaler_mode_picked`, apps/larp/src/hooks.rs); we translate them, so
//! the console's pick stays unless this asks: then the pick
//! (`frame_upscaler_pick_mode`, +0x7E93F0) answers 6 for 7, as on Series X.
//!
//! Series S is held to 1080p and below: its render-target pools (the
//! write-combined heap and the alias pool, sized by the device type) are
//! sized for 1080p, and a larger output overflows them (+0x2473E88).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use crate::console::{self, Console};

/// The title's display modes (its own list); any other size becomes one of
/// these in its device configuration.
pub const MODES: [(u32, u32); 5] = [(1280, 720), (1664, 936), (1920, 1080), (2560, 1440), (3840, 2160)];

/// The legacy interface layout's size: what Series S lays it out at.
const LEGACY_UI: (u32, u32) = (3840, 2160);

/// `XEL_RESOLUTION`'s (or `XEL_OUTPUT`'s) value: `Some(None)` for
/// `native` (the title's own), `Some(Some(size))` for one of [`MODES`].
pub fn parse(spec: &str) -> Option<Option<(u32, u32)>> {
    let t = spec.trim().to_ascii_lowercase();
    let size = match t.as_str() {
        "native" => return Some(None),
        "4k" | "2160p" | "uhd" => (3840, 2160),
        "1440p" | "qhd" => (2560, 1440),
        "1080p" | "fhd" => (1920, 1080),
        "936p" => (1664, 936),
        "720p" | "hd" => (1280, 720),
        _ => {
            let (w, h) = t.split_once('x')?;
            (w.trim().parse().ok()?, h.trim().parse().ok()?)
        }
    };
    MODES.contains(&size).then_some(Some(size))
}

/// The output chosen for a run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chosen {
    /// `None`: the title's own size (its saved setting).
    pub output: Option<(u32, u32)>,
    /// Where it came from, for the log.
    pub from: String,
    /// What to warn about (a value not understood, or too large for the
    /// console).
    pub warning: Option<String>,
}

/// The output size for `console` from the environment (`env` reads a
/// variable): `XEL_RESOLUTION`, else `XEL_OUTPUT`, else 1440p on Series X
/// and 1080p on Series S. A value not understood is warned about and the
/// default used; on Series S a size above 1080p becomes 1080p.
pub fn choose(console: Console, env: &dyn Fn(&str) -> Option<String>) -> Chosen {
    let default = match console {
        Console::SeriesX => (2560, 1440),
        Console::SeriesS => console.native_output(),
    };
    let asked = ["XEL_RESOLUTION", "XEL_OUTPUT"].into_iter().find_map(|name| Some((name, env(name).filter(|v| !v.trim().is_empty())?)));
    let (mut output, mut from, mut warning) = match asked {
        None => (Some(default), "default".to_owned(), None),
        Some((name, v)) => match parse(&v) {
            Some(size) => (size, format!("{name}={}", v.trim()), None),
            None => (
                Some(default),
                "default".to_owned(),
                Some(format!("{name}={v}: expected 4k, 1440p, 1080p, 936p, 720p, native or one of the title's modes (1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160)")),
            ),
        },
    };
    if console == Console::SeriesS
        && let Some((w, h)) = output
        && h > 1080
    {
        warning = Some(format!(
            "{w}x{h} is above what Series S has render-target memory for (its pools are sized for 1080p); 1920x1080 is used"
        ));
        output = Some(console.native_output());
        from = format!("{from}, held to Series S's 1080p");
    }
    Chosen { output, from, warning }
}

/// Bytes of the title's UI pool for the legacy layout at `output`: two
/// surfaces of [`LEGACY_UI`] and two of the output, RGBA8 in 64 KiB tiles
/// of 128x128 pixels, rounded up to the pool's 2 MiB pages (its check
/// wants less than 2 MiB left over). After LarpCity `ui_pool_bytes_for`.
pub fn ui_pool_bytes(output: (u32, u32)) -> u32 {
    let surface = |(w, h): (u32, u32)| u64::from(w.div_ceil(128)) * u64::from(h.div_ceil(128)) * 65_536;
    let total = 2 * surface(LEGACY_UI) + 2 * surface(output);
    total.next_multiple_of(2 << 20) as u32
}

/// `frame_settings_mgr_apply(manager, block, flag)` (build 1.0.2.1): eight
/// pushes (`push r15 ... push rbx`), displaced by the detour.
const APPLY: usize = 0x1d7_0c40;
const APPLY_ENTRY: [u8; 12] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53];

/// Offsets in a settings block (0x6F8 bytes): the legacy interface flag (a
/// byte), its size (two u32) and the output size (two u32).
const LEGACY_FLAG: usize = 0x638;
const LEGACY_SIZE: usize = 0x63c;
const OUTPUT_SIZE: usize = 0x654;

/// The UI pool's size, per console: `mov ecx, imm32` (Series X) and
/// `mov eax, imm32` (Series S), picked by `cmovne` on the device type.
const UI_POOL_X: (usize, [u8; 5]) = (0x247_ad4a, [0xb9, 0x00, 0x00, 0x00, 0x04]);
const UI_POOL_S: (usize, [u8; 5]) = (0x247_ad45, [0xb8, 0x00, 0x00, 0x20, 0x05]);

/// The output size the hook writes (`w << 32 | h`; 0: none).
static OUTPUT: AtomicU64 = AtomicU64::new(0);
/// Whether the hook also writes the legacy layout (the pool was resized).
static LEGACY: AtomicBool = AtomicBool::new(false);
/// Whether the UI pool is to be resized and the layout set ([`install`]).
static UI_WANTED: AtomicBool = AtomicBool::new(false);
static SERIES_S: AtomicBool = AtomicBool::new(false);
static APPLY_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static PLACED: AtomicBool = AtomicBool::new(false);

/// Puts `output` into the settings block at `block`, and the legacy
/// interface layout when `legacy`; without it the layout flag is cleared
/// (a block the title saved after a run below 4K may hold it, and at 4K on
/// Series X its pool has no room for the layout: two 4K surfaces more).
///
/// # Safety
/// `block` is a writable settings block (0x6F8 bytes).
unsafe fn fill_block(block: *mut u8, output: (u32, u32), legacy: bool) {
    // SAFETY: inside the block (by the caller).
    unsafe {
        block.add(OUTPUT_SIZE).cast::<u32>().write_unaligned(output.0);
        block.add(OUTPUT_SIZE + 4).cast::<u32>().write_unaligned(output.1);
        block.add(LEGACY_FLAG).write(u8::from(legacy));
        if legacy {
            block.add(LEGACY_SIZE).cast::<u32>().write_unaligned(LEGACY_UI.0);
            block.add(LEGACY_SIZE + 4).cast::<u32>().write_unaligned(LEGACY_UI.1);
        }
    }
}

/// In place of `frame_settings_mgr_apply(manager, block, flag)`: our size
/// into the block it is about to make current, then the function itself.
extern "win64" fn settings_applied(manager: usize, block: usize, flag: u32) -> u64 {
    let packed = OUTPUT.load(Ordering::Relaxed);
    if packed != 0 && block != 0 {
        let size = ((packed >> 32) as u32, packed as u32);
        // SAFETY: the title's settings block, which it reads whole on this
        // thread once we return into the function.
        unsafe { fill_block(block as *mut u8, size, LEGACY.load(Ordering::Relaxed)) };
    }
    // SAFETY: the function as it was (stored by the detour before it could
    // be reached), with its own arguments.
    let original: extern "win64" fn(usize, usize, u32) -> u64 = unsafe { std::mem::transmute(APPLY_ORIGINAL.load(Ordering::Acquire)) };
    original(manager, block, flag)
}

/// Resizes the UI pool for the legacy layout at the chosen output, in the
/// image at `base` (the group's entries were found as expected, so it is
/// the build). Without it, the layout is left alone too.
fn resize_ui_pool(base: usize) {
    let packed = OUTPUT.load(Ordering::Relaxed);
    let output = ((packed >> 32) as u32, packed as u32);
    if packed == 0 || !UI_WANTED.load(Ordering::Relaxed) || output == LEGACY_UI {
        return;
    }
    let series_s = SERIES_S.load(Ordering::Relaxed);
    let ((rva, stock), console) = if series_s { (UI_POOL_S, Console::SeriesS) } else { (UI_POOL_X, Console::SeriesX) };
    let pool = ui_pool_bytes(output);
    let mut new = stock;
    new[1..].copy_from_slice(&pool.to_le_bytes());
    let done = if new == stock {
        Ok(()) // Series S at 1080p: its own size.
    } else {
        // SAFETY: the title's image, loaded, before any of its code runs;
        // `patch` compares the bytes first.
        unsafe { xl_nt::detour::patch(base + rva, &stock, &new) }
    };
    match done {
        Ok(()) => {
            LEGACY.store(true, Ordering::Relaxed);
            eprintln!(
                "xel-linux: resolution: UI pool for {}x{} with the 4K interface layout: {} MiB ({} at +{rva:#x})",
                output.0,
                output.1,
                pool >> 20,
                console.name()
            );
        }
        Err(e) => eprintln!("xel-linux: resolution: UI pool at +{rva:#x} not resized ({e}); the interface is laid out for the output"),
    }
}

/// The hook group for `output` on `console` (`ui_scaled`: the legacy
/// layout and the pool resized with it). Placed by
/// `xl_nt::title_patch::apply`.
fn group(console: Console, output: (u32, u32), ui_scaled: bool) -> xl_nt::detour::HookGroup {
    OUTPUT.store(u64::from(output.0) << 32 | u64::from(output.1), Ordering::Relaxed);
    SERIES_S.store(console == Console::SeriesS, Ordering::Relaxed);
    UI_WANTED.store(ui_scaled, Ordering::Relaxed);
    LEGACY.store(false, Ordering::Relaxed);
    xl_nt::detour::HookGroup {
        what: "output size",
        hooks: vec![xl_nt::detour::TitleHook {
            name: "frame_settings_mgr_apply",
            rva: APPLY,
            entry: &APPLY_ENTRY,
            rip_relative: &[],
            kind: xl_nt::detour::Kind::Detour,
            hook: settings_applied as *const () as usize,
            original: &APPLY_ORIGINAL,
        }],
        before: Some(resize_ui_pool),
        placed: &PLACED,
    }
}

/// `frame_upscaler_pick_mode() -> u32` (build 1.0.2.1): `sub rsp, 28h ;
/// cmp byte [rip+disp32], 0` (the caps' guard), displaced by the detour.
const PICK: usize = 0x7e_93f0;
const PICK_ENTRY: [u8; 11] = [0x48, 0x83, 0xec, 0x28, 0x80, 0x3d, 0x6d, 0xf0, 0x3a, 0x07, 0x00];
static PICK_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static PICK_PLACED: AtomicBool = AtomicBool::new(false);

/// The title's upscaler modes: its own temporal one, AMD FidelityFX.
const TITLE_TAA: u32 = 6;
const FIDELITYFX: u32 = 7;

/// What the pick answers for the title's `picked`.
const fn taa_for_fidelityfx(picked: u32) -> u32 {
    if picked == FIDELITYFX { TITLE_TAA } else { picked }
}

/// In place of `frame_upscaler_pick_mode()`: the function, then its own
/// temporal upscaler where it picked FidelityFX.
extern "win64" fn upscaler_picked() -> u32 {
    // SAFETY: the function as it was (stored by the detour first); it
    // takes nothing and returns the mode in eax.
    let original: extern "win64" fn() -> u32 = unsafe { std::mem::transmute(PICK_ORIGINAL.load(Ordering::Acquire)) };
    let picked = original();
    let answered = taa_for_fidelityfx(picked);
    if answered != picked {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| eprintln!("xel-linux: Series S: the title picked FidelityFX (7); its own temporal upscaler (6) used (XEL_SERIES_S_TAA=1)"));
    }
    answered
}

fn upscaler_group() -> xl_nt::detour::HookGroup {
    xl_nt::detour::HookGroup {
        what: "Series S upscaler: the title's own",
        hooks: vec![xl_nt::detour::TitleHook {
            name: "frame_upscaler_pick_mode",
            rva: PICK,
            entry: &PICK_ENTRY,
            rip_relative: &[6],
            kind: xl_nt::detour::Kind::Detour,
            hook: upscaler_picked as *const () as usize,
            original: &PICK_ORIGINAL,
        }],
        before: None,
        placed: &PICK_PLACED,
    }
}

/// `XEL_SERIES_S_TAA=1` on Series S: [`upscaler_group`].
fn series_s_taa(console: Console, env: &dyn Fn(&str) -> Option<String>) -> bool {
    console == Console::SeriesS && env("XEL_SERIES_S_TAA").is_some_and(|v| v.trim() == "1")
}

/// `XEL_UI_SCALED=1`: the legacy 4K interface layout and the UI pool
/// resized for it. Off unless asked: with it on, two runs in two stayed on
/// a black screen from the start, drawing half as much from the second
/// frame on (2026-12-11); off, the interface is laid out for the output.
fn ui_scaled(env: &dyn Fn(&str) -> Option<String>) -> bool {
    env("XEL_UI_SCALED").is_some_and(|v| v.trim() == "1")
}

/// The log lines for a run on `console` at `chosen` (one for each).
fn describe(console: Console, chosen: &Chosen, ui_scaled: bool) -> [String; 2] {
    let (gpu_optimal, standard) = console.title_memory();
    let mib = |b: usize| b >> 20;
    let console_line = format!(
        "console: {} (XEL_CONSOLE={}): title memory {} MiB ({} GPU-optimal + {} standard), {} tiling pipes, render size from a {} output by default",
        console.name(),
        match console {
            Console::SeriesX => "series-x",
            Console::SeriesS => "series-s",
        },
        mib(gpu_optimal + standard),
        mib(gpu_optimal),
        mib(standard),
        match console {
            Console::SeriesX => "Series X",
            Console::SeriesS => "Series S",
        },
        match console {
            Console::SeriesX => "2560x1440",
            Console::SeriesS => "1920x1080",
        },
    );
    let output_line = match chosen.output {
        None => format!("resolution: the title's own output size ({}): no patch", chosen.from),
        Some((w, h)) => format!(
            "resolution: {w}x{h} output ({}), drawn at about {}x{} and scaled up; interface {}",
            chosen.from,
            w * 2 / 3,
            h * 2 / 3,
            if (w, h) == LEGACY_UI {
                "at its own 4K layout"
            } else if ui_scaled {
                "laid out at 4K and scaled to the output (XEL_UI_SCALED=1)"
            } else {
                "laid out for the output (XEL_UI_SCALED=1: at 4K and scaled)"
            }
        ),
    };
    [console_line, output_line]
}

/// Chooses the console and the output size from the environment, sets
/// them for the title, and says them: call once before the title loads
/// (before the GPU's memory is planned, which reads the console).
pub fn start() {
    let env = |name: &str| std::env::var(name).ok();
    let (console, warning) = console::chosen(&env);
    if let Some(w) = warning {
        eprintln!("xel-linux: {w}");
    }
    console::set(console);
    let chosen = choose(console, &env);
    if let Some(w) = &chosen.warning {
        eprintln!("xel-linux: {w}");
    }
    let scaled = ui_scaled(&env);
    xl_nt::title_patch::set_output(chosen.output);
    if let Some(size) = chosen.output {
        xl_nt::detour::register(group(console, size, scaled));
    }
    if series_s_taa(console, &env) {
        xl_nt::detour::register(upscaler_group());
        eprintln!("xel-linux: Series S: the title's own temporal upscaler in place of FidelityFX (XEL_SERIES_S_TAA=1)");
    }
    for line in describe(console, &chosen, scaled) {
        eprintln!("xel-linux: {line}");
        tracing::info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let pairs: Vec<(String, String)> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        move |name: &str| pairs.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone())
    }

    #[test]
    fn xel_resolution_names_the_titles_modes() {
        assert_eq!(parse("4k"), Some(Some((3840, 2160))));
        assert_eq!(parse("2160p"), Some(Some((3840, 2160))));
        assert_eq!(parse("1440p"), Some(Some((2560, 1440))));
        assert_eq!(parse(" 1080P "), Some(Some((1920, 1080))));
        assert_eq!(parse("936p"), Some(Some((1664, 936))));
        assert_eq!(parse("720p"), Some(Some((1280, 720))));
        assert_eq!(parse("2560x1440"), Some(Some((2560, 1440))));
        assert_eq!(parse("native"), Some(None));
        assert_eq!(parse("854x480"), None, "not one of the title's modes");
        assert_eq!(parse("480p"), None);
        assert_eq!(parse("big"), None);
    }

    #[test]
    fn the_default_is_1440p_on_series_x_and_1080p_on_series_s() {
        let none = env(&[]);
        assert_eq!(choose(Console::SeriesX, &none).output, Some((2560, 1440)));
        assert_eq!(choose(Console::SeriesS, &none).output, Some((1920, 1080)));
        assert_eq!(choose(Console::SeriesX, &none).from, "default");
    }

    #[test]
    fn xel_resolution_wins_over_xel_output() {
        let both = env(&[("XEL_RESOLUTION", "720p"), ("XEL_OUTPUT", "1920x1080")]);
        let c = choose(Console::SeriesX, &both);
        assert_eq!(c.output, Some((1280, 720)));
        assert_eq!(c.from, "XEL_RESOLUTION=720p");
        let old = env(&[("XEL_OUTPUT", "1920x1080")]);
        assert_eq!(choose(Console::SeriesX, &old).output, Some((1920, 1080)));
        let native = env(&[("XEL_RESOLUTION", "native")]);
        assert_eq!(choose(Console::SeriesX, &native).output, None);
        let four_k = env(&[("XEL_RESOLUTION", "4k")]);
        assert_eq!(choose(Console::SeriesX, &four_k).output, Some((3840, 2160)));
    }

    #[test]
    fn a_value_not_understood_is_warned_about_and_the_default_used() {
        let bad = env(&[("XEL_RESOLUTION", "854x480")]);
        let c = choose(Console::SeriesX, &bad);
        assert_eq!(c.output, Some((2560, 1440)));
        assert!(c.warning.unwrap().contains("854x480"));
    }

    #[test]
    fn series_s_is_held_to_1080p() {
        for big in ["4k", "1440p"] {
            let c = choose(Console::SeriesS, &env(&[("XEL_RESOLUTION", big)]));
            assert_eq!(c.output, Some((1920, 1080)), "{big}");
            assert!(c.warning.is_some());
        }
        for small in [("936p", (1664, 936)), ("720p", (1280, 720))] {
            let c = choose(Console::SeriesS, &env(&[("XEL_RESOLUTION", small.0)]));
            assert_eq!(c.output, Some(small.1));
            assert!(c.warning.is_none());
        }
    }

    /// The pool sizes LarpCity found (their `ui_pool_matches_known_console_and_1440p_sizes`):
    /// 1080p is Series S's own (82 MiB, the immediate at +0x247AD45).
    #[test]
    fn the_ui_pool_fits_two_4k_surfaces_and_two_of_the_output() {
        assert_eq!(ui_pool_bytes((1920, 1080)), 0x0520_0000);
        assert_eq!(u32::from_le_bytes(UI_POOL_S.1[1..].try_into().unwrap()), 0x0520_0000);
        assert_eq!(ui_pool_bytes((2560, 1440)), 0x05e0_0000);
        assert_eq!(ui_pool_bytes((3840, 2160)), 0x0800_0000);
        assert_eq!(ui_pool_bytes((1664, 936)), 0x04e0_0000);
        assert_eq!(ui_pool_bytes((1280, 720)), 0x0480_0000);
        // Series X's own, 64 MiB: two 4K surfaces and no legacy pair.
        assert_eq!(u32::from_le_bytes(UI_POOL_X.1[1..].try_into().unwrap()), 64 << 20);
    }

    #[test]
    fn the_settings_block_gets_the_size_and_below_4k_the_4k_layout() {
        let mut block = vec![0u8; 0x6f8];
        block[0x638] = 1; // as a block saved after a run with the layout
        // SAFETY: a block of the size.
        unsafe { fill_block(block.as_mut_ptr(), (2560, 1440), false) };
        let u32_at = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        assert_eq!((u32_at(&block, 0x654), u32_at(&block, 0x658)), (2560, 1440));
        assert_eq!(block[0x638], 0, "no layout unless the pool was resized: a saved one cleared");
        // SAFETY: as above.
        unsafe { fill_block(block.as_mut_ptr(), (1280, 720), true) };
        assert_eq!((u32_at(&block, 0x654), u32_at(&block, 0x658)), (1280, 720));
        assert_eq!(block[0x638], 1);
        assert_eq!((u32_at(&block, 0x63c), u32_at(&block, 0x640)), (3840, 2160));
        assert!(block[..0x638].iter().all(|&b| b == 0) && block[0x65c..].iter().all(|&b| b == 0), "nothing else written");
    }

    #[test]
    fn the_log_says_the_console_and_the_resolution() {
        let c = choose(Console::SeriesS, &env(&[("XEL_RESOLUTION", "720p")]));
        let [console_line, output_line] = describe(Console::SeriesS, &c, true);
        assert!(console_line.contains("Xbox Series S") && console_line.contains("XEL_CONSOLE=series-s") && console_line.contains("7776 MiB"), "{console_line}");
        assert!(output_line.contains("1280x720") && output_line.contains("XEL_RESOLUTION=720p") && output_line.contains("853x480"), "{output_line}");
        let x = choose(Console::SeriesX, &env(&[]));
        let [console_line, output_line] = describe(Console::SeriesX, &x, true);
        assert!(console_line.contains("Xbox Series X") && console_line.contains("13824 MiB"), "{console_line}");
        assert!(output_line.contains("2560x1440 output (default)"), "{output_line}");
        assert!(!ui_scaled(&env(&[])) && ui_scaled(&env(&[("XEL_UI_SCALED", "1")])) && !ui_scaled(&env(&[("XEL_UI_SCALED", "0")])));
    }

    #[test]
    fn series_s_taa_turns_fidelityfx_into_the_titles_own_upscaler() {
        assert_eq!(taa_for_fidelityfx(7), 6);
        assert_eq!(taa_for_fidelityfx(6), 6);
        assert_eq!(taa_for_fidelityfx(0), 0);
        let on = env(&[("XEL_SERIES_S_TAA", "1")]);
        assert!(series_s_taa(Console::SeriesS, &on));
        assert!(!series_s_taa(Console::SeriesX, &on), "Series S only");
        assert!(!series_s_taa(Console::SeriesS, &env(&[])), "off by default");
    }

    /// The pick detoured in a copy of its code (the title's bytes up to its
    /// `ret`, its calls and globals replaced by ours): FidelityFX comes
    /// back as 6, and the displaced RIP-relative compare still reads the
    /// guard byte where it was.
    #[test]
    fn the_detoured_pick_answers_6_for_7() {
        // (With room near it for the detour's block.)
        let base = xl_nt::detour::test_image(0x2000);
        // The entry, its guard at +0x1800 (disp32 from the end of the
        // 7-byte cmp at +4), then: mov eax, [rip -> +0x1804] ; add rsp, 28h ; ret.
        let mut code = PICK_ENTRY.to_vec();
        code[6..10].copy_from_slice(&((0x1800 - 11) as i32).to_le_bytes());
        code.extend([0x75, 0x00]); // jne +0 (reads the flags the compare set)
        code.extend([0x8b, 0x05]);
        code.extend(((0x1804 - (code.len() + 4)) as i32).to_le_bytes());
        code.extend([0x48, 0x83, 0xc4, 0x28, 0xc3]);
        let entry: &'static [u8] = Box::leak(code[..11].to_vec().into_boxed_slice());
        // SAFETY: our mapping.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), base as *mut u8, code.len());
            ((base + 0x1804) as *mut u32).write(FIDELITYFX);
        }
        let g = upscaler_group();
        let g = xl_nt::detour::HookGroup { hooks: vec![xl_nt::detour::TitleHook { rva: 0, entry, ..g.hooks.into_iter().next().unwrap() }], ..g };
        // SAFETY: our fake image.
        assert_eq!(unsafe { xl_nt::detour::place_group(base, 0x2000, &g) }, xl_nt::detour::Placed::All);
        // SAFETY: the detoured copy.
        let f: extern "win64" fn() -> u32 = unsafe { std::mem::transmute(base) };
        assert_eq!(f(), TITLE_TAA);
        // SAFETY: our mapping's second page (data, not the patched code page).
        unsafe { ((base + 0x1804) as *mut u32).write_volatile(3) };
        assert_eq!(f(), 3);
    }

    /// A fake image with the apply's entry and both pool immediates where
    /// the build has them: the group goes in, the pool of the console is
    /// resized, and a call of the apply fills the block and runs the
    /// function as it was. (Holds the module's statics alone: one test.)
    #[test]
    fn the_group_resizes_the_pool_and_the_apply_fills_the_block() {
        const SIZE: usize = 0x248_0000;
        // A new private mapping (pages made on first touch), with room near
        // it for the detour's block.
        let base = xl_nt::detour::test_image(SIZE);
        // The apply: its eight pushes, then the eight pops, `mov rax, rdx ; ret`.
        let mut apply = APPLY_ENTRY.to_vec();
        apply.extend([0x5b, 0x5d, 0x5f, 0x5e, 0x41, 0x5c, 0x41, 0x5d, 0x41, 0x5e, 0x41, 0x5f, 0x48, 0x89, 0xd0, 0xc3]);
        // SAFETY: our mapping.
        unsafe {
            std::ptr::copy_nonoverlapping(apply.as_ptr(), (base + APPLY) as *mut u8, apply.len());
            std::ptr::copy_nonoverlapping(UI_POOL_S.1.as_ptr(), (base + UI_POOL_S.0) as *mut u8, 5);
            std::ptr::copy_nonoverlapping(UI_POOL_X.1.as_ptr(), (base + UI_POOL_X.0) as *mut u8, 5);
        }
        let g = group(Console::SeriesX, (1664, 936), true);
        // SAFETY: our fake image, nothing of it running.
        assert_eq!(unsafe { xl_nt::detour::place_group(base, SIZE, &g) }, xl_nt::detour::Placed::All);
        // SAFETY: our mapping.
        let at = |rva: usize| unsafe { std::slice::from_raw_parts((base + rva) as *const u8, 5).to_vec() };
        assert_eq!(at(UI_POOL_X.0), [0xb9, 0x00, 0x00, 0xe0, 0x04], "78 MiB for 936p");
        assert_eq!(at(UI_POOL_S.0), UI_POOL_S.1, "the other console's left alone");
        let mut block = vec![0u8; 0x6f8];
        // SAFETY: the detoured fake apply, with our block.
        let f: extern "win64" fn(usize, usize, u32) -> u64 = unsafe { std::mem::transmute(base + APPLY) };
        assert_eq!(f(0, block.as_mut_ptr() as usize, 0), block.as_ptr() as u64, "the function as it was ran");
        assert_eq!(u32::from_le_bytes(block[0x654..0x658].try_into().unwrap()), 1664);
        assert_eq!(u32::from_le_bytes(block[0x658..0x65c].try_into().unwrap()), 936);
        assert_eq!(block[0x638], 1);
        // A pool that is not the build's: left alone, and no layout either.
        // SAFETY: our mapping (its code pages made read-execute by the patch).
        unsafe { xl_nt::detour::patch(base + UI_POOL_X.0, &[0xb9, 0x00, 0x00, 0xe0, 0x04], &[0xb9, 0x00, 0x00, 0xe0, 0x07]).unwrap() };
        OUTPUT.store(u64::from(1280u32) << 32 | 720, Ordering::Relaxed);
        LEGACY.store(false, Ordering::Relaxed);
        resize_ui_pool(base);
        assert!(!LEGACY.load(Ordering::Relaxed));
        let mut block = vec![0u8; 0x6f8];
        f(0, block.as_mut_ptr() as usize, 0);
        assert_eq!(u32::from_le_bytes(block[0x654..0x658].try_into().unwrap()), 1280);
        assert_eq!(block[0x638], 0);
    }
}
