//! Deterministic, pure safe Rust implementations of spaCy-compatible MurmurHash routines.
//!
//! All block reads use explicit little-endian byte decoding so outputs match
//! Explosion's reference `murmurhash` C++ implementation bit-for-bit across
//! architectures without `unsafe` code.

// DD:DQ-10 — Implement MurmurHash2 64A and MurmurHash3 (32/128) in pure safe Rust.
// DD:F-1 — Preserve bit-exact hash compatibility with Python spaCy string IDs.

/// Fixed 64-bit seed used by spaCy's `hash_string` (`spacy/strings.pyx`).
pub const SPACY_STRING_HASH_SEED: u64 = 1;

// MurmurHash3 x86 32-bit constants.
const M3_32_C1: u32 = 0xcc9e_2d51;
const M3_32_C2: u32 = 0x1b87_3593;
const M3_32_R1: u32 = 15;
const M3_32_R2: u32 = 13;
const M3_32_M: u32 = 5;
const M3_32_N: u32 = 0xe654_6b64;
const M3_32_FMIX1: u32 = 0x85eb_ca6b;
const M3_32_FMIX2: u32 = 0xc2b2_ae35;

// MurmurHash2 64A constants.
const M2_64A_M: u64 = 0xc6a4_a793_5bd1_e995;
const M2_64A_R: u32 = 47;

// MurmurHash3 x64 128-bit constants.
const M3_128_C1: u64 = 0x87c3_7b91_1142_53d5;
const M3_128_C2: u64 = 0x4cf5_ad43_2745_937f;
const M3_128_R1: u32 = 31;
const M3_128_R2: u32 = 27;
const M3_128_R3: u32 = 33;
const M3_128_R4: u32 = 31;
const M3_128_M: u64 = 5;
const M3_128_N1: u64 = 0x52dc_e729;
const M3_128_N2: u64 = 0x3849_5ab5;
const M3_64_FMIX1: u64 = 0xff51_afd7_ed55_8ccd;
const M3_64_FMIX2: u64 = 0xc4ce_b9fe_1a85_ec53;

#[inline]
fn fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(M3_32_FMIX1);
    h ^= h >> 13;
    h = h.wrapping_mul(M3_32_FMIX2);
    h ^= h >> 16;
    h
}

#[inline]
fn fmix64(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(M3_64_FMIX1);
    k ^= k >> 33;
    k = k.wrapping_mul(M3_64_FMIX2);
    k ^= k >> 33;
    k
}

/// Compute MurmurHash3 x86 32-bit digest matching Explosion's `murmurhash::hash32`.
#[must_use]
pub fn hash32(data: &[u8], seed: u32) -> u32 {
    let mut h1 = seed;
    let chunks = data.chunks_exact(4);
    let tail = chunks.remainder();

    for chunk in chunks {
        let mut k1 = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        k1 = k1.wrapping_mul(M3_32_C1);
        k1 = k1.rotate_left(M3_32_R1);
        k1 = k1.wrapping_mul(M3_32_C2);

        h1 ^= k1;
        h1 = h1.rotate_left(M3_32_R2);
        h1 = h1.wrapping_mul(M3_32_M).wrapping_add(M3_32_N);
    }

    let mut k1 = 0u32;
    if tail.len() >= 3 {
        k1 ^= u32::from(tail[2]) << 16;
    }
    if tail.len() >= 2 {
        k1 ^= u32::from(tail[1]) << 8;
    }
    if !tail.is_empty() {
        k1 ^= u32::from(tail[0]);
        k1 = k1.wrapping_mul(M3_32_C1);
        k1 = k1.rotate_left(M3_32_R1);
        k1 = k1.wrapping_mul(M3_32_C2);
        h1 ^= k1;
    }

    h1 ^= data.len() as u32;
    fmix32(h1)
}

/// Compute MurmurHash2 64A digest matching Explosion's `murmurhash::hash64`.
#[must_use]
pub fn hash64(data: &[u8], seed: u64) -> u64 {
    let mut h = seed ^ (data.len() as u64).wrapping_mul(M2_64A_M);
    let chunks = data.chunks_exact(8);
    let tail = chunks.remainder();

    for chunk in chunks {
        let mut k = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        k = k.wrapping_mul(M2_64A_M);
        k ^= k >> M2_64A_R;
        k = k.wrapping_mul(M2_64A_M);

        h ^= k;
        h = h.wrapping_mul(M2_64A_M);
    }

    if !tail.is_empty() {
        if tail.len() >= 7 {
            h ^= u64::from(tail[6]) << 48;
        }
        if tail.len() >= 6 {
            h ^= u64::from(tail[5]) << 40;
        }
        if tail.len() >= 5 {
            h ^= u64::from(tail[4]) << 32;
        }
        if tail.len() >= 4 {
            h ^= u64::from(tail[3]) << 24;
        }
        if tail.len() >= 3 {
            h ^= u64::from(tail[2]) << 16;
        }
        if tail.len() >= 2 {
            h ^= u64::from(tail[1]) << 8;
        }
        h ^= u64::from(tail[0]);
        h = h.wrapping_mul(M2_64A_M);
    }

    h ^= h >> M2_64A_R;
    h = h.wrapping_mul(M2_64A_M);
    h ^= h >> M2_64A_R;
    h
}

/// Compute MurmurHash3 x64 128-bit digest matching Explosion's `MurmurHash3_x64_128`.
///
/// Returns `(h1, h2)` corresponding to `out[0]` and `out[1]` in the reference C++ implementation.
#[must_use]
pub fn hash128(data: &[u8], seed: u32) -> (u64, u64) {
    let mut h1 = u64::from(seed);
    let mut h2 = u64::from(seed);
    let chunks = data.chunks_exact(16);
    let tail = chunks.remainder();

    for chunk in chunks {
        let mut k1 = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let mut k2 = u64::from_le_bytes([
            chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14], chunk[15],
        ]);

        k1 = k1.wrapping_mul(M3_128_C1);
        k1 = k1.rotate_left(M3_128_R1);
        k1 = k1.wrapping_mul(M3_128_C2);
        h1 ^= k1;

        h1 = h1.rotate_left(M3_128_R2);
        h1 = h1.wrapping_add(h2);
        h1 = h1.wrapping_mul(M3_128_M).wrapping_add(M3_128_N1);

        k2 = k2.wrapping_mul(M3_128_C2);
        k2 = k2.rotate_left(M3_128_R3);
        k2 = k2.wrapping_mul(M3_128_C1);
        h2 ^= k2;

        h2 = h2.rotate_left(M3_128_R4);
        h2 = h2.wrapping_add(h1);
        h2 = h2.wrapping_mul(M3_128_M).wrapping_add(M3_128_N2);
    }

    let mut k1 = 0u64;
    let mut k2 = 0u64;
    let rem = tail.len();

    if rem >= 15 {
        k2 ^= u64::from(tail[14]) << 48;
    }
    if rem >= 14 {
        k2 ^= u64::from(tail[13]) << 40;
    }
    if rem >= 13 {
        k2 ^= u64::from(tail[12]) << 32;
    }
    if rem >= 12 {
        k2 ^= u64::from(tail[11]) << 24;
    }
    if rem >= 11 {
        k2 ^= u64::from(tail[10]) << 16;
    }
    if rem >= 10 {
        k2 ^= u64::from(tail[9]) << 8;
    }
    if rem >= 9 {
        k2 ^= u64::from(tail[8]);
        k2 = k2.wrapping_mul(M3_128_C2);
        k2 = k2.rotate_left(M3_128_R3);
        k2 = k2.wrapping_mul(M3_128_C1);
        h2 ^= k2;
    }

    if rem >= 8 {
        k1 ^= u64::from(tail[7]) << 56;
    }
    if rem >= 7 {
        k1 ^= u64::from(tail[6]) << 48;
    }
    if rem >= 6 {
        k1 ^= u64::from(tail[5]) << 40;
    }
    if rem >= 5 {
        k1 ^= u64::from(tail[4]) << 32;
    }
    if rem >= 4 {
        k1 ^= u64::from(tail[3]) << 24;
    }
    if rem >= 3 {
        k1 ^= u64::from(tail[2]) << 16;
    }
    if rem >= 2 {
        k1 ^= u64::from(tail[1]) << 8;
    }
    if rem >= 1 {
        k1 ^= u64::from(tail[0]);
        k1 = k1.wrapping_mul(M3_128_C1);
        k1 = k1.rotate_left(M3_128_R1);
        k1 = k1.wrapping_mul(M3_128_C2);
        h1 ^= k1;
    }

    let len = data.len() as u64;
    h1 ^= len;
    h2 ^= len;

    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);

    h1 = fmix64(h1);
    h2 = fmix64(h2);

    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);

    (h1, h2)
}

/// Compute the 64-bit spaCy string hash (`MurmurHash64A` over UTF-8 bytes with seed `1`).
#[must_use]
pub fn hash_string(text: &str) -> u64 {
    hash64(text.as_bytes(), SPACY_STRING_HASH_SEED)
}

#[cfg(test)]
mod tests {
    use super::*;

    // DD:DQ-11 — Verify bit-exact match against golden vectors generated from reference C++ murmurhash.

    #[test]
    fn hash32_matches_reference_golden_vectors() {
        let cases: &[(&str, u32, u32)] = &[
            ("", 0, 0x0000_0000),
            ("", 1, 0x514e_28b7),
            ("", 42, 0x087f_cd5c),
            ("", 0x9747_b28c, 0xebb6_c228),
            ("a", 0, 0x3c25_69b2),
            ("a", 1, 0x588a_dce8),
            ("ab", 1, 0xb807_9b46),
            ("abc", 1, 0xaa75_e9ff),
            ("abcd", 1, 0x9bf5_4592),
            ("abcde", 1, 0xffac_b11b),
            ("abcdef", 1, 0xdcec_560f),
            ("abcdefg", 1, 0xfea9_7f80),
            ("abcdefgh", 0, 0x49dd_ccc4),
            ("abcdefgh", 1, 0x3509_8aba),
            ("abcdefghi", 1, 0x72de_b1d0),
            ("abcdefghij", 1, 0x2890_dc18),
            ("abcdefghijk", 1, 0xd398_3870),
            ("abcdefghijkl", 1, 0x559c_983a),
            ("abcdefghijklm", 1, 0xdf5b_ce8f),
            ("abcdefghijklmn", 1, 0x97fd_b5a8),
            ("abcdefghijklmno", 1, 0x73ae_54af),
            ("abcdefghijklmnop", 0, 0xe762_91ed),
            ("abcdefghijklmnop", 1, 0x985a_f2bc),
            ("abcdefghijklmnopq", 1, 0x859b_0217),
            ("hello", 0, 0x248b_fa47),
            ("hello", 1, 0xbb4a_bcad),
            ("hello", 42, 0xe2db_d2e1),
            ("hello", 0x9747_b28c, 0x5d7f_56e8),
            ("the", 0, 0xbc7b_9f62),
            ("the", 1, 0xd8bd_8705),
            ("Apple", 1, 0xf88e_d58d),
            (
                "The quick brown fox jumps over the lazy dog",
                0,
                0x2e4f_f723,
            ),
            (
                "The quick brown fox jumps over the lazy dog",
                1,
                0x78e6_9e27,
            ),
            ("안녕하세요", 0, 0x718c_e1fa),
            ("안녕하세요", 1, 0x2c11_162c),
            ("안녕하세요", 42, 0xf939_1821),
            ("안녕하세요", 0x9747_b28c, 0x4484_ee14),
            ("日本語", 0, 0xa5a4_7297),
            ("日本語", 1, 0x9a9a_b650),
            ("🦀Rust🚀", 0, 0xe157_02fb),
            ("🦀Rust🚀", 1, 0xbffb_2443),
            ("🦀Rust🚀", 0x9747_b28c, 0xc603_6a7a),
        ];

        for &(input, seed, expected) in cases {
            assert_eq!(
                hash32(input.as_bytes(), seed),
                expected,
                "hash32 mismatch for input={input:?}, seed=0x{seed:08x}"
            );
        }
    }

    #[test]
    fn hash64_matches_reference_golden_vectors() {
        let cases: &[(&str, u64, u64)] = &[
            ("", 0, 0x0000_0000_0000_0000),
            ("", 1, 0xc6a4_a793_5bd0_64dc),
            ("", 42, 0x9703_7e2d_1071_7c74),
            ("", 0x9747_b28c_1234_5678, 0xbbe9_de95_d2de_4110),
            ("a", 0, 0x0717_17d2_d36b_6b11),
            ("a", 1, 0xa52b_e5b3_f667_4b2a),
            ("ab", 1, 0x5bad_9672_b7ab_f6ed),
            ("abc", 1, 0xb4b7_2636_e148_0c51),
            ("abcd", 1, 0x8cce_142c_16e6_1e82),
            ("abcde", 1, 0x0030_bd74_e518_340f),
            ("abcdef", 1, 0xd8e9_747a_16fa_61cc),
            ("abcdefg", 1, 0xfc94_15b9_d2ef_3b6c),
            ("abcdefgh", 0, 0xafdb_0257_ff41_aa98),
            ("abcdefgh", 1, 0xf65a_feae_c866_4640),
            ("abcdefghi", 1, 0xc0b4_8f4b_ba30_db08),
            ("abcdefghij", 1, 0xec55_4a5e_18da_8e78),
            ("abcdefghijk", 1, 0x4ca5_518b_972a_3cce),
            ("abcdefghijkl", 1, 0xadd5_6f93_e8d3_7ecd),
            ("abcdefghijklm", 1, 0xbb68_a8ce_2d3c_8b71),
            ("abcdefghijklmn", 1, 0x3958_05cf_dfec_b269),
            ("abcdefghijklmno", 1, 0xcbaf_c27a_82c0_d950),
            ("abcdefghijklmnop", 0, 0xd41a_0859_73d2_13ba),
            ("abcdefghijklmnop", 1, 0xa980_6d4f_afa3_9707),
            ("abcdefghijklmnopq", 1, 0x213f_d65b_cc8f_e626),
            ("hello", 0, 0x1e68_d17c_457b_f117),
            ("hello", 1, 0x530a_1bd8_a612_eb4e),
            ("hello", 42, 0xd417_125c_cb97_1887),
            ("hello", 0x9747_b28c_1234_5678, 0x93e2_297a_b332_5cbf),
            ("the", 0, 0xa43b_27ac_1ae5_a22b),
            ("the", 1, 0x670e_66a6_3573_9a92),
            ("Apple", 1, 0x5912_c6d3_8351_f7d7),
            (
                "The quick brown fox jumps over the lazy dog",
                0,
                0x5589_ca33_042a_861b,
            ),
            (
                "The quick brown fox jumps over the lazy dog",
                1,
                0xd8d4_e6ba_f227_5040,
            ),
            ("안녕하세요", 0, 0xe506_f701_5e97_42cb),
            ("안녕하세요", 1, 0x24e9_933d_87ef_1604),
            ("안녕하세요", 42, 0x553c_787a_a55d_5a3f),
            ("안녕하세요", 0x9747_b28c_1234_5678, 0x4245_987c_1514_3328),
            ("日本語", 0, 0x87a5_29fd_b80c_51a3),
            ("日本語", 1, 0x1bbb_64a5_b609_2e04),
            ("🦀Rust🚀", 0, 0x4dc7_27aa_5e76_6b2e),
            ("🦀Rust🚀", 1, 0x8cc8_a376_7bd1_b02f),
            ("🦀Rust🚀", 0x9747_b28c_1234_5678, 0xab45_a126_2943_09f7),
        ];

        for &(input, seed, expected) in cases {
            assert_eq!(
                hash64(input.as_bytes(), seed),
                expected,
                "hash64 mismatch for input={input:?}, seed=0x{seed:016x}"
            );
        }
    }

    #[test]
    fn hash128_matches_reference_golden_vectors() {
        let cases: &[(&str, u32, (u64, u64))] = &[
            ("", 0, (0x0000_0000_0000_0000, 0x0000_0000_0000_0000)),
            ("", 1, (0x4610_abe5_6eff_5cb5, 0x5162_2daa_78f8_3583)),
            ("", 42, (0xf02a_a77d_fa1b_8523, 0xd101_6610_da11_cbb9)),
            (
                "",
                0x9747_b28c,
                (0x392b_208a_1daa_bbb3, 0x93b0_608f_e302_957a),
            ),
            ("a", 0, (0x8555_5565_f659_7889, 0xe6b5_3a48_510e_895a)),
            ("a", 1, (0x47ea_e107_3748_cf70, 0x6be0_518a_d2ed_3728)),
            ("ab", 1, (0x9370_e984_68f5_948c, 0xe62a_5636_3f63_c769)),
            ("abc", 1, (0x9c88_be4e_9a8a_61f0, 0xca12_c88b_f31b_256c)),
            ("abcd", 1, (0x53b0_edab_77ff_ba4b, 0x91c0_87f9_2e3a_b577)),
            ("abcde", 1, (0x2d3c_56e0_b71b_9dbb, 0x3830_b9ed_98f0_a43b)),
            ("abcdef", 1, (0x9770_8cea_2772_9dc5, 0x1f94_1bc6_dfaa_d4c9)),
            ("abcdefg", 1, (0x2ca0_af1d_71f7_7263, 0xe93d_e312_d6f9_b46a)),
            (
                "abcdefgh",
                0,
                (0xcc8a_0ab0_37ef_8c02, 0x4889_0d60_eb69_40a1),
            ),
            (
                "abcdefgh",
                1,
                (0x16c0_8ff0_c10b_b14e, 0x65df_722c_5b7b_072d),
            ),
            (
                "abcdefghi",
                1,
                (0xdcce_a85d_31b9_0dd1, 0xdfd5_30e6_4ca1_1d09),
            ),
            (
                "abcdefghij",
                1,
                (0x34f2_3d9c_9039_0cba, 0x9eaf_4afa_be78_1b0b),
            ),
            (
                "abcdefghijk",
                1,
                (0x2eba_fb5f_de01_abb8, 0xc7c6_8730_426d_04dd),
            ),
            (
                "abcdefghijkl",
                1,
                (0x77a8_bb0a_f7e7_b7da, 0x525f_7878_f8da_3310),
            ),
            (
                "abcdefghijklm",
                1,
                (0x573d_6cf7_0d77_e386, 0x13d5_9efc_262d_c50d),
            ),
            (
                "abcdefghijklmn",
                1,
                (0xc144_f371_d956_8289, 0xf716_840c_71d5_1212),
            ),
            (
                "abcdefghijklmno",
                1,
                (0x6561_317d_aaa1_00aa, 0x4f5b_d7fe_b4b5_dfe5),
            ),
            (
                "abcdefghijklmnop",
                0,
                (0xc4ca_3ca3_224c_b723, 0x4333_d695_b331_eb1a),
            ),
            (
                "abcdefghijklmnop",
                1,
                (0x5e10_a4a0_eb1c_64ef, 0x0207_d437_e44c_438d),
            ),
            (
                "abcdefghijklmnopq",
                1,
                (0x6646_6444_4483_a7c5, 0xd843_2e08_b5c6_c5a0),
            ),
            ("hello", 0, (0xcbd8_a7b3_41bd_9b02, 0x5b1e_906a_48ae_1d19)),
            ("hello", 1, (0xa78d_dff5_adae_8d10, 0x1289_00ef_2090_0135)),
            ("hello", 42, (0xc4b8_b3c9_60af_6f08, 0x2334_b875_b0ef_bc7a)),
            (
                "hello",
                0x9747_b28c,
                (0x8c23_d685_6f07_1a2e, 0x2a90_5546_b3c1_cb83),
            ),
            ("the", 1, (0xbaa3_6b86_5cd5_b506, 0xb5fa_1b5e_438e_d14e)),
            ("Apple", 1, (0x6ed1_6189_e427_aaa8, 0xb765_fe70_853a_24f5)),
            (
                "The quick brown fox jumps over the lazy dog",
                1,
                (0xe533_566d_bbd1_e13e, 0x625a_21a4_c967_fa20),
            ),
            (
                "안녕하세요",
                0,
                (0x146c_720b_f913_abad, 0xe650_57df_befa_53bf),
            ),
            (
                "안녕하세요",
                1,
                (0x51d6_9240_0b1f_512c, 0x6124_9847_e311_9ebd),
            ),
            (
                "안녕하세요",
                0x9747_b28c,
                (0xa1c5_9c66_4895_1b97, 0x4dfc_46f2_123b_15af),
            ),
            ("日本語", 1, (0x17b5_486c_0a47_d60d, 0x8df5_fbc8_1474_db00)),
            (
                "🦀Rust🚀",
                0,
                (0xbade_c87e_cbd8_ec21, 0xcd41_c2cf_30b4_b978),
            ),
            (
                "🦀Rust🚀",
                1,
                (0xa5e4_15d4_5576_ffb3, 0xa34c_5d7a_43f0_e09c),
            ),
        ];

        for &(input, seed, expected) in cases {
            assert_eq!(
                hash128(input.as_bytes(), seed),
                expected,
                "hash128 mismatch for input={input:?}, seed=0x{seed:08x}"
            );
        }
    }

    #[test]
    fn hash_string_uses_spacy_seed() {
        assert_eq!(SPACY_STRING_HASH_SEED, 1);
        assert_eq!(hash_string("hello"), 0x530a_1bd8_a612_eb4e);
        assert_eq!(hash_string("the"), 0x670e_66a6_3573_9a92);
        assert_eq!(hash_string("Apple"), 0x5912_c6d3_8351_f7d7);
        assert_eq!(hash_string("안녕하세요"), 0x24e9_933d_87ef_1604);
        assert_eq!(hash_string("🦀Rust🚀"), 0x8cc8_a376_7bd1_b02f);
        assert_eq!(hash_string(""), 0xc6a4_a793_5bd0_64dc);
    }
}
