//! What translations with `XEL_F16_ROUND=native` (opt-in) rely on, on the
//! card: its conversion of an f32 to a 16-bit float (`OpFConvert`) rounds to nearest, ties to
//! even, as the console's 16-bit float operations do, and its fused multiply-add of three
//! 16-bit floats (`Fma`) rounds once. On RADV only (other drivers may round otherwise; the
//! translation is made for it).

use ash::vk;

/// The f32 `bits` as an f16, to nearest, ties to even (IEEE 754).
fn nearest_even(bits: u32) -> u16 {
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = (bits >> 23 & 0xFF) as i32;
    let man = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if man != 0 { 0x200 | (man >> 13) as u16 } else { 0 };
    }
    let (m, e) = if exp == 0 { (man, -149) } else { (man | 0x80_0000, exp - 150) };
    if m == 0 {
        return sign;
    }
    let msb = 31 - m.leading_zeros() as i32 + e;
    let step = (msb - 10).max(-24);
    let shift = step - e;
    let q: u64 = if shift <= 0 {
        u64::from(m) << (-shift)
    } else if shift >= 40 {
        0
    } else {
        let s = shift as u32;
        let q = u64::from(m) >> s;
        let rest = u64::from(m) & ((1u64 << s) - 1);
        let half = 1u64 << (s - 1);
        if rest > half || (rest == half && q & 1 == 1) { q + 1 } else { q }
    };
    if step == -24 {
        return sign | q as u16;
    }
    let (q, step) = if q >= 1 << 11 { (q >> 1, step + 1) } else { (q, step) };
    let be = step + 25;
    if be >= 31 {
        return sign | 0x7C00;
    }
    sign | (be as u16) << 10 | (q as u16 & 0x3FF)
}

fn f32_of(h: u16) -> f32 {
    let (e, m) = (i32::from(h >> 10 & 0x1F), f64::from(h & 0x3FF));
    let v = if e == 0 { m * 2f64.powi(-24) } else { (1024.0 + m) * 2f64.powi(e - 25) };
    (if h & 0x8000 != 0 { -v } else { v }) as f32
}

/// The exact value of half `h` in units of 2^-48.
fn fixed(h: u16) -> i128 {
    let (e, m) = (i32::from(h >> 10 & 0x1F), i128::from(h & 0x3FF));
    let mag = if e == 0 { m << 24 } else { (m | 0x400) << (e + 23) };
    if h & 0x8000 != 0 { -mag } else { mag }
}

/// The exact value `x` (units of 2^-48) as a half, to nearest, ties to even.
fn round(x: i128) -> u16 {
    let sign = if x < 0 { 0x8000 } else { 0 };
    let mag = x.unsigned_abs();
    if mag == 0 {
        return sign;
    }
    let msb = 127 - mag.leading_zeros() as i32 - 48;
    let step = (msb - 10).max(-24);
    let s = (step + 48) as u32;
    let mut q = mag >> s;
    let rest = mag & ((1u128 << s) - 1);
    if rest > 1u128 << (s - 1) || (rest == 1u128 << (s - 1) && q & 1 == 1) {
        q += 1;
    }
    if step == -24 {
        return sign | q as u16;
    }
    let (q, step) = if q >= 1 << 11 { (q >> 1, step + 1) } else { (q, step) };
    if step + 25 >= 31 {
        return sign | 0x7C00;
    }
    sign | ((step + 25) as u16) << 10 | (q as u16 & 0x3FF)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
}

/// Runs `spv` (push constants: source and destination addresses, the count) over `n` threads
/// with `src` as the source; the first `n` dwords of the destination. None without a RADV
/// device.
fn run(test: &str, spv: &[u8], src_words: &[u32], n: usize) -> Option<Vec<u32>> {
    let gpu = match xl_vk::gpu() {
        Ok(g) => g,
        Err(e) => {
            xl_vk::skip_test(test, e);
            return None;
        }
    };
    if !gpu.is_radv() {
        xl_vk::skip_test(test, "not RADV");
        return None;
    }
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let src = gpu.host_buffer(4 * src_words.len() as u64, usage).expect("buffer");
    let dst = gpu.host_buffer(4 * n as u64, usage).expect("buffer");
    let d = &gpu.device;
    // SAFETY: our own objects on our device; the buffers are as large as the dispatch reads
    // and writes, and the command buffer is waited for before they are read.
    unsafe {
        std::ptr::copy_nonoverlapping(src_words.as_ptr().cast::<u8>(), src.ptr, 4 * src_words.len());
        let addr = |b: vk::Buffer| d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b));
        let code: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).expect("module");
        let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(20)];
        let layout = d
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None)
            .expect("layout");
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let pipe = d
            .create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None)
            .expect("pipeline")[0];
        let mut push = Vec::new();
        push.extend(addr(src.buffer).to_le_bytes());
        push.extend(addr(dst.buffer).to_le_bytes());
        push.extend((n as u32).to_le_bytes());
        gpu.run_once(|cb| {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(cb, (n as u32).div_ceil(64), 1, 1);
        })
        .expect("run");
        let got = std::slice::from_raw_parts(dst.ptr.cast::<u32>(), n).to_vec();
        d.destroy_pipeline(pipe, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_shader_module(module, None);
        src.destroy(gpu);
        dst.destroy(gpu);
        eprintln!("{test}: ran on {}", gpu.driver_text());
        Some(got)
    }
}

#[test]
fn the_cards_16_bit_conversion_rounds_to_nearest_even() {
    let mut values: Vec<u32> = Vec::new();
    for h in 0..0x7BFFu16 {
        let (lo, hi) = (f32_of(h), f32_of(h + 1));
        let mid = ((lo + hi) / 2.0).to_bits();
        for v in [lo.to_bits(), mid, mid - 1, mid + 1] {
            values.push(v);
            values.push(v | 0x8000_0000);
        }
    }
    values.extend([65519.99f32, 65520.0, 1e9, 1e-9, 0.0, -0.0].map(f32::to_bits));
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    for _ in 0..65536 {
        let v = r.next();
        if f32::from_bits(v).is_finite() {
            values.push(v);
        }
    }
    let n = values.len();
    let Some(got) = run("f16 conversion", include_bytes!("f16_convert.spv"), &values, n) else { return };
    let wrong: Vec<String> = values
        .iter()
        .zip(&got)
        .filter(|(v, g)| **g != u32::from(nearest_even(**v)))
        .map(|(v, g)| format!("{:e} ({v:#x}): {g:#x}, not {:#x}", f32::from_bits(*v), nearest_even(*v)))
        .collect();
    assert!(wrong.is_empty(), "{} of {n} wrong, first: {:?}", wrong.len(), &wrong[..wrong.len().min(8)]);
}

/// Among them fused sums that, rounded to f32 first and then to 16 bits, would come out
/// one place off.
#[test]
fn the_cards_16_bit_fused_multiply_add_rounds_once() {
    let mut r = Rng(0x2545_F491_4F6C_DD1D);
    let half = |r: &mut Rng| loop {
        let h = r.next() as u16;
        if h >> 10 & 0x1F != 0x1F {
            return h;
        }
    };
    let mut cases: Vec<[u16; 3]> = Vec::new();
    let mut hard = 0;
    while hard < 2000 {
        let (a, b) = (r.next() as u16 & 0x3FFF | 0x3000, r.next() as u16 & 0x3FFF | 0x3000);
        let c = (r.next() as u16 & 0x7FFF | 0x5000).min(0x7000) | (r.next() as u16 & 0x8000);
        let exact = round((fixed(a) >> 24) * (fixed(b) >> 24) + fixed(c));
        let twice = nearest_even((f32_of(a) * f32_of(b) + f32_of(c)).to_bits());
        if exact != twice {
            cases.push([a, b, c]);
            hard += 1;
        }
    }
    for _ in 0..100_000 {
        let (a, b, c) = (half(&mut r), half(&mut r), half(&mut r));
        let exact = (fixed(a) >> 24) * (fixed(b) >> 24) + fixed(c);
        if exact.unsigned_abs() < 65520u128 << 48 {
            cases.push([a, b, c]);
        }
    }
    let words: Vec<u32> = cases.iter().flatten().map(|&h| u32::from(h)).collect();
    let n = cases.len();
    let Some(got) = run("f16 fma", include_bytes!("f16_fma.spv"), &words, n) else { return };
    let mut wrong = Vec::new();
    for ([a, b, c], g) in cases.iter().zip(&got) {
        let want = round((fixed(*a) >> 24) * (fixed(*b) >> 24) + fixed(*c));
        // (zero's sign aside: an exact zero sum is +0 to nearest)
        if *g != u32::from(want) && !(want & 0x7FFF == 0 && *g & 0x7FFF == 0) {
            wrong.push(format!("{a:#x} * {b:#x} + {c:#x}: {g:#x}, not {want:#x}"));
        }
    }
    assert!(wrong.is_empty(), "{} of {n} wrong, first: {:?}", wrong.len(), &wrong[..wrong.len().min(8)]);
}
