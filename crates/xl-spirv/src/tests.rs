//! Translations of small console programs that `xl-shader` lowers to DXIL,
//! checked with `spirv-val` when it is installed.

use super::*;
use xl_shader::native::{ComputeIo, StageIo};
use xl_shader::{HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};

const S_ENDPGM: u32 = 0xBF81_0000;

/// A compute program with 4 root constants in s0..s3 and a table holding a
/// raw UAV's descriptor (loaded to s[8:11]), then `body` (as `xl-shader`'s
/// own wave tests build them).
fn native(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Each thread stores its index to dword 0 of the UAV.
const STORE_V0: [u32; 2] = [
    0x38 << 26 | 0x1C << 18,
    0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
];

/// The program through `xl-shader`'s stages to a DXIL container.
fn lower(native: &NativeProgram) -> xl_shader::emit::HostShader {
    let p = xl_shader::spill::build(native).expect("spill::build");
    let st = xl_shader::structure::structure(&p).expect("structure");
    let res = xl_shader::resource::track(&p, &native.layout, native.stage, Some(&st))
        .expect("resource::track");
    let io = xl_shader::io::raise(&p, native).expect("io::raise");
    let container = xl_shader::dxbc::build(&[]);
    let c = xl_shader::Container::parse(&container).expect("empty container");
    xl_shader::emit::emit_with_retries(&c, native, &p, &st, &io, &res).expect("emit")
}

/// [`mapper`] for other test modules.
pub(crate) fn mapper_of(shader: &xl_shader::emit::HostShader) -> (HeapMapper, Options) {
    mapper(shader)
}

/// The mapping a translated shader's bindings ask for (`xl_shader::emit`'s
/// module docs), as the corpus walk builds it.
fn mapper(shader: &xl_shader::emit::HostShader) -> (HeapMapper, Options) {
    use xl_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
    let mut roots = Vec::new();
    roots.extend(shader.root_cbvs.iter().map(|&i| (ResourceClass::Cbv, ROOT_CBV_SPACE, u32::from(i))));
    roots.extend(shader.root_srvs.iter().map(|&i| (ResourceClass::Srv, ROOT_CBV_SPACE, u32::from(i))));
    roots.extend(shader.root_uavs.iter().map(|&i| (ResourceClass::Uav, ROOT_CBV_SPACE, u32::from(i))));
    let opts = Options {
        root_constant_words: shader.user_data_dwords(),
        root_descriptors: roots.len() as u32,
        ..Options::default()
    };
    let m = HeapMapper {
        root_descriptors: roots,
        push_constants: vec![(USER_DATA_SPACE, 0, 0)],
        static_sampler_space: Some(SAMPLER_SPACE),
        static_sampler_base: 0,
        fallback: false,
    };
    (m, opts)
}

/// `spirv-val` on `s`, or a `SKIPPED` note when it is not installed.
fn check_valid(test: &str, s: &Spirv, opts: &Options) {
    match validate(&s.words, opts).expect("running spirv-val") {
        Some(Ok(())) => {}
        Some(Err(text)) => panic!("{test}: spirv-val refused the module:\n{text}"),
        None => println!("SKIPPED {test}: spirv-val not installed (validation only)"),
    }
}

#[test]
fn version_is_the_vendored_api() {
    assert_eq!(version(), (2, 79, 0));
}

#[test]
fn wave32_compute_store_translates_and_validates() {
    let shader = lower(&native(&STORE_V0, false, 32));
    let (m, opts) = mapper(&shader);
    let s = translate(&shader.dxil, &opts, &m).expect("translate");
    assert_eq!(s.words[0], 0x0723_0203, "SPIR-V magic");
    assert_eq!(s.stage, Stage::Compute);
    assert_eq!(s.workgroup, [32, 1, 1]);
    check_valid("wave32_compute_store_translates_and_validates", &s, &opts);
}

#[test]
fn wave64_compute_store_translates_and_validates() {
    let shader = lower(&native(&STORE_V0, true, 64));
    let (m, opts) = mapper(&shader);
    let s = translate(&shader.dxil, &opts, &m).expect("translate");
    assert_eq!(s.stage, Stage::Compute);
    assert_eq!(s.workgroup, [64, 1, 1]);
    check_valid("wave64_compute_store_translates_and_validates", &s, &opts);
}

#[test]
fn heap_uav_goes_to_the_storage_buffer_heap() {
    // The program's UAV is a raw buffer in `ResourceDescriptorHeap[]`: the
    // module declares the storage-buffer heap set and nothing at the
    // fallback sets.
    let shader = lower(&native(&STORE_V0, false, 32));
    let (m, opts) = mapper(&shader);
    let s = translate(&shader.dxil, &opts, &m).expect("translate");
    let sets = decorations(&s.words, 34); // DescriptorSet
    assert!(sets.contains(&sets::SSBO_HEAP), "sets {sets:?}");
    assert!(sets.iter().all(|&x| x < sets::FALLBACK_BASE), "sets {sets:?}");
}

/// The literal of every `OpDecorate <id> <decoration> <literal>`.
fn decorations(words: &[u32], decoration: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let (len, op) = ((words[i] >> 16) as usize, words[i] & 0xFFFF);
        if len == 0 {
            break;
        }
        if op == 71 && len >= 4 && words[i + 2] == decoration {
            out.push(words[i + 3]);
        }
        i += len;
    }
    out
}

struct Refuse;

impl ResourceMapper for Refuse {
    fn srv(&self, _: &D3dBinding) -> Option<VkBinding> {
        None
    }
    fn sampler(&self, _: &D3dBinding) -> Option<VkBinding> {
        None
    }
    fn uav(&self, _: &D3dBinding, _: bool) -> Option<UavMapping> {
        None
    }
    fn cbv(&self, _: &D3dBinding) -> Option<CbvMapping> {
        None
    }
}

#[test]
fn a_refused_binding_fails_the_translation() {
    let shader = lower(&native(&STORE_V0, false, 32));
    let (_, opts) = mapper(&shader);
    let err = translate(&shader.dxil, &opts, &Refuse).expect_err("no binding mapped");
    assert!(err.starts_with("convert"), "{err}");
}

#[test]
fn not_dxil_is_refused() {
    let err = dxil_to_spirv(b"definitely not a container", &Options::default())
        .expect_err("garbage translated");
    assert!(err.starts_with("parse"), "{err}");
}

#[test]
fn heap_mapper_places_each_kind() {
    let heap = |kind| D3dBinding {
        stage: Stage::Pixel,
        kind,
        resource_index: 0,
        space: u32::MAX,
        register: u32::MAX,
        range_size: u32::MAX,
        alignment: 0,
    };
    let reg = |space, register| D3dBinding {
        space,
        register,
        range_size: 1,
        ..heap(kind::RAW_BUFFER)
    };
    let m = HeapMapper {
        root_descriptors: vec![(ResourceClass::Cbv, 1, 3), (ResourceClass::Srv, 1, 3)],
        push_constants: vec![(0, 0, 0)],
        static_sampler_space: Some(0),
        static_sampler_base: 0,
        fallback: false,
    };
    assert_eq!(m.srv(&heap(kind::TEXTURE_2D)).unwrap().set, sets::SRV_IMAGE_HEAP);
    let raw = m.srv(&heap(kind::RAW_BUFFER)).unwrap();
    assert_eq!((raw.set, raw.descriptor_type, raw.use_heap), (sets::SSBO_HEAP, DescriptorType::Ssbo, true));
    assert_eq!(m.srv(&heap(kind::TYPED_BUFFER)).unwrap().set, sets::SRV_TEXEL_HEAP);
    let uav = m.uav(&heap(kind::TEXTURE_2D), true).unwrap();
    assert_eq!(uav.buffer.set, sets::UAV_IMAGE_HEAP);
    assert_eq!(uav.counter.unwrap().set, sets::UAV_COUNTER_HEAP);
    assert_eq!(m.sampler(&heap(kind::SAMPLER)).unwrap().set, sets::SAMPLER_HEAP);
    // Root descriptors: their index in the list, as addresses.
    let srv = m.srv(&reg(1, 3)).unwrap();
    assert_eq!((srv.descriptor_type, srv.root_constant_index), (DescriptorType::BufferDeviceAddress, 1));
    assert_eq!(
        m.cbv(&reg(1, 3)),
        Some(CbvMapping::Binding(VkBinding {
            root_constant_index: 0,
            descriptor_type: DescriptorType::BufferDeviceAddress,
            ..VkBinding::default()
        }))
    );
    assert_eq!(m.cbv(&reg(0, 0)), Some(CbvMapping::PushConstant { offset_words: 0 }));
    let s = m.sampler(&reg(0, 5)).unwrap();
    assert_eq!((s.set, s.binding), (sets::STATIC_SAMPLERS, 5));
    // Anything else is refused without the fallback, placed with it.
    assert_eq!(m.srv(&reg(7, 2)), None);
    let f = HeapMapper { fallback: true, ..m };
    let srv = f.srv(&reg(7, 2)).unwrap();
    assert_eq!((srv.set, srv.binding), (sets::FALLBACK_BASE, 2));
}

/// Whether `words` has an instruction with opcode `op` whose word `at` is `value`.
fn has_op(words: &[u32], op: u32, at: usize, value: u32) -> bool {
    let mut i = 5;
    while i < words.len() {
        let (len, o) = ((words[i] >> 16) as usize, words[i] & 0xFFFF);
        if len == 0 {
            break;
        }
        if o == op && words.get(i + at) == Some(&value) {
            return true;
        }
        i += len;
    }
    false
}

/// 16-bit float results rounded by the host's own conversion (`XEL_F16_ROUND=native`, opt-in): an `OpFConvert` to a 16-bit float and a 16-bit `Fma`, not `PackHalf2x16` (which RADV
/// makes a conversion toward zero), and a module `spirv-val` takes.
#[test]
fn native_16_bit_rounding_is_a_16_bit_conversion() {
    if !std::env::var("XEL_F16_ROUND").is_ok_and(|v| v.trim() == "native") {
        println!("SKIPPED: XEL_F16_ROUND=native not set");
        return;
    }
    let body = [
        0x7E00_02FF,
        0x3C03_3C03, // v_mov_b32 v0, 0x3c033c03
        0x7E02_02FF,
        0x4000_4000, // v_mov_b32 v1, 0x40004000
        0x7E04_0280, // v_mov_b32 v2, 0
        0x32 << 25 | 2 << 17 | 1 << 9 | 0x100, // v_add_f16 v2, v0, v1
        0xCC0E_4003,
        0x1800_0000 | 0x102 << 18 | 0x101 << 9 | 0x100, // v_pk_fma_f16 v3, v0, v1, v2
        0x7E00_0303, // v_mov_b32 v0, v3
        STORE_V0[0],
        STORE_V0[1],
    ];
    let shader = lower(&native(&body, false, 32));
    let (m, opts) = mapper(&shader);
    let s = translate(&shader.dxil, &opts, &m).expect("translate");
    // OpCapability Float16 (9), OpTypeFloat 16 (22), OpFConvert (115) to it.
    assert!(has_op(&s.words, 17, 1, 9), "no Float16 capability");
    assert!(has_op(&s.words, 22, 2, 16), "no 16-bit float type");
    let mut half_ids = Vec::new();
    let mut i = 5;
    let mut converts = 0;
    let mut packs = 0;
    let mut fmas = 0;
    while i < s.words.len() {
        let w = &s.words[i..];
        let (len, op) = ((w[0] >> 16) as usize, w[0] & 0xFFFF);
        if len == 0 {
            break;
        }
        match op {
            22 if w[2] == 16 => half_ids.push(w[1]),
            115 if half_ids.contains(&w[1]) => converts += 1,
            12 if w[4] == 58 => packs += 1, // GLSL.std.450 PackHalf2x16
            12 if w[4] == 50 && half_ids.contains(&w[1]) => fmas += 1, // Fma on halves
            _ => {}
        }
        i += len;
    }
    assert!(converts >= 1, "no OpFConvert to a 16-bit float");
    assert_eq!(packs, 0, "PackHalf2x16 rounds toward zero on RADV");
    assert_eq!(fmas, 2, "v_pk_fma_f16: a 16-bit Fma per half");
    check_valid("native_16_bit_rounding_is_a_16_bit_conversion", &s, &opts);
}
