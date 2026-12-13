// C++ form written by tools/shader-rules.py from larp-shader's emit/by_hash/*.rs; do not edit.

// by_hash/defrag_scan.rs
// The entries of `by_hash::DEFRAG_SCAN`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
inline constexpr u32 kDefragScan[] = {
        // v24 = capacity, v25 = tag size, v4 = unit shift (read at 0xbc-0xc4)
        0xBF8C'C07F, // 0cc s_waitcnt 0xc07f
        0x7D84'0080, // 0d0 v_cmp_eq_u32 vcc, 0, v0
        0xBE82'246A, // 0d4 s_and_saveexec_b64 s2, vcc
        0xBF88'002B, // 0d8 s_cbranch_execz FEND
        0x7E16'0280, // 0dc v_mov_b32 v11, 0
        0xD8D8'0014, // 0e0 ds_read_b32 v5, [v11 + 20]
        0x0500'000B,
        0xD8D8'0010, // 0e8 ds_read_b32 v10, [v11 + 16]
        0x0A00'000B,
        0xD8D8'0004, // 0f0 ds_read_b32 v8, [v11 + 4]
        0x0800'000B,
        0xBF8C'C07F, // 0f8 s_waitcnt 0xc07f
        0x7D84'0AC1, // 0fc v_cmp_eq_u32 vcc, -1, v5
        0xBF87'0021, // 100 s_cbranch_vccnz FEND
        0x7E12'0280, // 104 FOUTER: v_mov_b32 v9, 0
        0xE030'1000, // 108 FINNER: buffer_load_dword v6, [s8.. + v5]
        0x8002'0605,
        0xBF8C'3F70, // 110 s_waitcnt 0x3f70
        0x3618'0CFF, // 114 v_and_b32 v12, lit(0xffffff), v6
        0x00FF'FFFF,
        0x3418'1904, // 11c v_lshlrev_b32 v12, v4, v12
        0xD76D'0007, // 120 v_add3_u32 v7, v5, v25, v12
        0x0432'3305,
        0x3618'0CFF, // 128 v_and_b32 v12, lit(0xfffffe), v6
        0x00FF'FFFE,
        0x7D02'0CC1, // 130 v_cmp_lt_i32 vcc, -1, v6
        0xBF86'000A, // 134 s_cbranch_vccz FNEXT
        0x7D82'1881, // 138 v_cmp_lt_u32 vcc, 1, v12
        0xBF86'0008, // 13c s_cbranch_vccz FNEXT
        0x7D82'3108, // 140 v_cmp_lt_u32 vcc, v8, v24
        0xBF86'0005, // 144 s_cbranch_vccz FFULL
        0x3418'1082, // 148 v_lshlrev_b32 v12, 2, v8
        0x4A18'18FF, // 14c v_add_nc_u32 v12, lit(0x2024), v12
        0x0000'2024,
        0xD83C'1000, // 154 ds_write2st64_b32 [v12 + 0*256], v6, [v12 + 16*256], v7
        0x0007'060C,
        0x4A10'1081, // 15c FFULL: v_add_nc_u32 v8, 1, v8
        0x4A0A'3307, // 160 FNEXT: v_add_nc_u32 v5, v7, v25
        0x7D88'1505, // 164 v_cmp_gt_u32 vcc, v5, v10
        0xBF87'0005, // 168 s_cbranch_vccnz FDONE
        0x4A12'1281, // 16c v_add_nc_u32 v9, 1, v9
        0x7D88'12C0, // 170 v_cmp_gt_u32 vcc, 64, v9
        0xBF87'FFE4, // 174 s_cbranch_vccnz FINNER
        0x7D82'3108, // 178 v_cmp_lt_u32 vcc, v8, v24
        0xBF87'FFE1, // 17c s_cbranch_vccnz FOUTER
        0xD834'0004, // 180 FDONE: ds_write_b32 [v11 + 4], v8
        0x0000'080B,
        0xBEFE'0402, // 188 FEND: s_mov_b64 exec, s2
        0x7D84'00C0, // 18c v_cmp_eq_u32 vcc, 64, v0
        0xBE82'246A, // 190 s_and_saveexec_b64 s2, vcc
        0xBF88'0026, // 194 s_cbranch_execz BEND
        0x7E16'0280, // 198 v_mov_b32 v11, 0
        0xD8D8'0010, // 19c ds_read_b32 v5, [v11 + 16]
        0x0500'000B,
        0xD8D8'0014, // 1a4 ds_read_b32 v10, [v11 + 20]
        0x0A00'000B,
        0xD8D8'0000, // 1ac ds_read_b32 v8, [v11 + 0]
        0x0800'000B,
        0xBF8C'C07F, // 1b4 s_waitcnt 0xc07f
        0x7D84'0AC1, // 1b8 v_cmp_eq_u32 vcc, -1, v5
        0xBF87'001C, // 1bc s_cbranch_vccnz BEND
        0x7E12'0280, // 1c0 BOUTER: v_mov_b32 v9, 0
        0xE030'1000, // 1c4 BINNER: buffer_load_dword v6, [s8.. + v5]
        0x8002'0605,
        0xBF8C'3F70, // 1cc s_waitcnt 0x3f70
        0x3618'0CFF, // 1d0 v_and_b32 v12, lit(0xffffff), v6
        0x00FF'FFFF,
        0x3418'1904, // 1d8 v_lshlrev_b32 v12, v4, v12
        0x4C0E'3305, // 1dc v_sub_nc_u32 v7, v5, v25
        0x4C0E'1907, // 1e0 v_sub_nc_u32 v7, v7, v12
        0x7D08'0C80, // 1e4 v_cmp_gt_i32 vcc, 0, v6
        0xBF86'0007, // 1e8 s_cbranch_vccz BNEXT
        0x7D82'3108, // 1ec v_cmp_lt_u32 vcc, v8, v24
        0xBF86'0004, // 1f0 s_cbranch_vccz BFULL
        0x3418'1082, // 1f4 v_lshlrev_b32 v12, 2, v8
        0x4A18'18A4, // 1f8 v_add_nc_u32 v12, 36, v12
        0xD83C'1000, // 1fc ds_write2st64_b32 [v12 + 0*256], v6, [v12 + 16*256], v7
        0x0007'060C,
        0x4A10'1081, // 204 BFULL: v_add_nc_u32 v8, 1, v8
        0x4C0A'3307, // 208 BNEXT: v_sub_nc_u32 v5, v7, v25
        0x7D02'1505, // 20c v_cmp_lt_i32 vcc, v5, v10
        0xBF87'0005, // 210 s_cbranch_vccnz BDONE
        0x4A12'1281, // 214 v_add_nc_u32 v9, 1, v9
        0x7D88'12C0, // 218 v_cmp_gt_u32 vcc, 64, v9
        0xBF87'FFE9, // 21c s_cbranch_vccnz BINNER
        0x7D82'3108, // 220 v_cmp_lt_u32 vcc, v8, v24
        0xBF87'FFE6, // 224 s_cbranch_vccnz BOUTER
        0xD834'0000, // 228 BDONE: ds_write_b32 [v11 + 0], v8
        0x0000'080B,
        0xBEFE'0402, // 230 BEND: s_mov_b64 exec, s2
        0xBF82'00E9, // 234 s_branch AFTER
};

// by_hash/code.rs
// The entries of `by_hash::CODE`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
// PS_PedTexturedCutOutTint_Zero's entry into its ordered section with no earlier wave to
// wait for: the stretch of the entries of its ten builds below, from the first read of
// s18 (+0x00) to the last read of the exiting wave's id (+0x88). The words are those of
// the title's code but the nine marked.
inline constexpr u32 kPopsNothingToWaitFor[] = {
    0xBE81'0380, // +0x00 s_mov_b32 s1, 0 (s_bfe_u32 s1, s18, 28, 2 in the title's code: the packer)
    0xBF80'0000, // +0x04 s_nop 0 (the literal of the s_bfe_u32)
    0x7E18'0F0C, // +0x08 v_cvt_u32_f32 v12, v12
    0x7E1C'0F0E, // +0x0c v_cvt_u32_f32 v14, v14
    0xBE82'0381, // +0x10 s_mov_b32 s2, 1 (s_bfe_u32 s2, s18, 0, 10: the wave's own id)
    0xBF80'0000, // +0x14 s_nop 0
    0x7E16'0F0B, // +0x18 v_cvt_u32_f32 v11, v11
    0x8F01'8101, // +0x1c s_lshl_b32 s1, s1, 1
    0x3418'1886, // +0x20 v_lshlrev_b32 v12, 6, v12
    0x341C'1C8B, // +0x24 v_lshlrev_b32 v14, 11, v14
    0xBE85'0380, // +0x28 s_mov_b32 s5, 0 (s_bfe_u32 s5, s18, 16, 10: the newest overlapped wave's id)
    0xBF80'0000, // +0x2c s_nop 0
    0xBE84'0702, // +0x30 s_not_b32 s4, s2
    0xBE80'0380, // +0x34 s_mov_b32 s0, 0 (s_lshr_b32 s0, s18, 31: whether an earlier wave overlaps)
    0x8801'8101, // +0x38 s_or_b32 s1, s1, 1
    0x8105'0405, // +0x3c s_add_i32 s5, s5, s4
    0xD772'000B, // +0x40 v_or3_b32 v11, v12, v11, v14
    0x043A'170C, // +0x44
    0x7E08'0F04, // +0x48 v_cvt_u32_f32 v4, v4
    0xBF06'8000, // +0x4c s_cmp_eq_u32 s0, 0
    0xB981'1019, // +0x50 s_setreg_b32 hwreg(HW_REG_POPS_PACKER, 0, 3), s1
    0x8580'807E, // +0x54 s_cselect_b64 s[0:1], exec, 0
    0x8102'0481, // +0x58 s_add_i32 s2, 1, s4 (src_pops_exiting_wave_id for the 1)
    0x3418'1690, // +0x5c v_lshlrev_b32 v12, 16, v11
    0x3616'08FF, // +0x60 v_and_b32 v11, lit(0x0000ffff), v4
    0x0000'FFFF, // +0x64
    0xBF08'0502, // +0x68 s_cmp_gt_u32 s2, s5
    0x8582'807E, // +0x6c s_cselect_b64 s[2:3], exec, 0
    0xD76F'0004, // +0x70 v_lshl_or_b32 v4, v11, 4, 15
    0x023D'090B, // +0x74
    0x8880'0200, // +0x78 s_or_b64 s[0:1], s[0:1], s[2:3]
    0x87EA'007E, // +0x7c s_and_b64 vcc, exec, s[0:1]
    0xBF87'0004, // +0x80 s_cbranch_vccnz to +0x94 (past the wait)
    0xBF8E'FFFF, // +0x84 s_sleep 0xffff
    0x8100'0481, // +0x88 s_add_i32 s0, 1, s4 (src_pops_exiting_wave_id for the 1)
};
inline constexpr u32 kCodeWords0[] = {
    0x7E0A'0281, // 1c4 v_mov_b32 v5, 1
    0x7E0C'0281, // 1c8 v_mov_b32 v6, 1
};
inline constexpr u32 kCodeWords1[] = {
        0xD761'0038, // 2df8 v_writelane_b32 v56, s59 (the lane in the next word)
        0x0001'0A3B, // 2dfc the lane of v_writelane_b32 v56, s59 at 0x2df8: 5 (3 in the title's code)
        0xF408'1504, // 2e00 s_load_dwordx4 s[84:87], s[8:9], 0x000060
        0xFA00'0060, // 2e04
        0x812E'FF68, // 2e08 s_add_i32 s46, s104, lit(0x00000850)
        0x0000'0850, // 2e0c
        0xBE80'045E, // 2e10 s_mov_b64 s[0:1], s[94:95]
        0xBF8C'C07F, // 2e14 s_waitcnt lgkmcnt(0)
        0xF430'052A, // 2e18 s_buffer_load_dwordx16 s[20:35], s[84:87], s31
        0x3E00'0000, // 2e1c
        0xF430'0C2A, // 2e20 s_buffer_load_dwordx16 s[48:63], s[84:87], s92
        0xB800'0000, // 2e24
        0xBF8C'C07F, // 2e28 s_waitcnt lgkmcnt(0)
        0x7E10'0218, // 2e2c v_mov_b32 v8, s24
        0x0210'1014, // 2e30 v_cndmask_b32 v8, s20, v8, vcc
        0xD501'0008, // 2e34 v_cndmask_b32 v8, v8, s28, s[2:3]
        0x0008'3908, // 2e38
        0xD501'0008, // 2e3c v_cndmask_b32 v8, v8, s32, s[4:5]
        0x0010'4108, // 2e40
        0xD501'0008, // 2e44 v_cndmask_b32 v8, v8, s48, s[6:7]
        0x0018'6108, // 2e48
        0xF430'092A, // 2e4c s_buffer_load_dwordx16 s[36:51], s[84:87], s46
        0x5C00'0000, // 2e50
        0xD501'0008, // 2e54 v_cndmask_b32 v8, v8, s52, s[18:19]
        0x0048'6908, // 2e58
        0xD501'0008, // 2e5c v_cndmask_b32 v8, v8, s56, s[12:13]
        0x0030'7108, // 2e60
        0xD501'0008, // 2e64 v_cndmask_b32 v8, v8, s60, s[16:17]
        0x0040'7908, // 2e68
        0xF430'0D2A, // 2e6c s_buffer_load_dwordx16 s[52:67], s[84:87], s88
        0xB000'0000, // 2e70
        0xBF8C'C07F, // 2e74 s_waitcnt lgkmcnt(0)
        0xBEC2'047E, // 2e78 s_mov_b64 s[66:67], exec
        0x3412'1084, // 2e7c v_lshlrev_b32 v9, 4, v8
        0x7E10'0238, // 2e80 v_mov_b32 v8, s56
        0x0210'1034, // 2e84 v_cndmask_b32 v8, s52, v8, vcc
        0xD501'0008, // 2e88 v_cndmask_b32 v8, v8, s60, s[2:3]
        0x0008'7908, // 2e8c
        0xD501'0008, // 2e90 v_cndmask_b32 v8, v8, s64, s[4:5]
        0x0010'8108, // 2e94
        0xBEC0'047E, // 2e98 s_mov_b64 s[64:65], exec
        0xD501'0008, // 2e9c v_cndmask_b32 v8, v8, s36, s[6:7]
        0x0018'4908, // 2ea0
        0xD501'0008, // 2ea4 v_cndmask_b32 v8, v8, s40, s[18:19]
        0x0048'5108, // 2ea8
        0xD501'0008, // 2eac v_cndmask_b32 v8, v8, s44, s[12:13]
        0x0030'5908, // 2eb0
        0xD501'0008, // 2eb4 v_cndmask_b32 v8, v8, s48, s[16:17]
        0x0040'6108, // 2eb8
        0x341C'1085, // 2ebc v_lshlrev_b32 v14, 5, v8
        0x7E28'0509, // 2ec0 v_readfirstlane_b32 s20, v9
        0x7DA4'1214, // 2ec4 v_cmpx_eq_u32 exec, s20, v9
        0xBEC4'047E, // 2ec8 s_mov_b64 s[68:69], exec
        0xBEC6'047E, // 2ecc s_mov_b64 s[70:71], exec
        0x7E30'050E, // 2ed0 v_readfirstlane_b32 s24, v14
        0x7DA4'1C18, // 2ed4 v_cmpx_eq_u32 exec, s24, v14
        0xF408'0F07, // 2ed8 s_load_dwordx4 s[60:63], s[14:15], s20
        0x2800'0000, // 2edc
        0xF40C'0D31, // 2ee0 s_load_dwordx8 s[52:59], s[98:99], s24
        0x3000'0000, // 2ee4
        0xBF8C'C07F, // 2ee8 s_waitcnt lgkmcnt(0)
        0xBF80'0000, // 2eec s_nop 0x0000
        0xBF80'0000, // 2ef0 s_nop 0x0000
        0xF080'010A, // 2ef4 image_sample v8, [v28,v29], s[52:59], s[60:63] dim:SQ_RSRC_IMG_2D
        0x01ED'081C, // 2ef8
        0x0000'001D, // 2efc
        0xBEC6'3A46, // 2f00 s_andn2_wrexec_b64 s[70:71], s[70:71]
        0xBF89'FFF2, // 2f04 s_cbranch_execnz label_2ED0
        0xBEFE'0444, // 2f08 s_mov_b64 exec, s[68:69]
        0xBEC2'3A42, // 2f0c s_andn2_wrexec_b64 s[66:67], s[66:67]
        0xBF89'FFEB, // 2f10 s_cbranch_execnz label_2EC0
        0xBEFE'0440, // 2f14 s_mov_b64 exec, s[64:65]
        0xF430'112A, // 2f18 s_buffer_load_dwordx16 s[68:83], s[84:87], s88
        0xB000'0000, // 2f1c
        0x7E12'0219, // 2f20 v_mov_b32 v9, s25
        0xF430'0D2A, // 2f24 s_buffer_load_dwordx16 s[52:67], s[84:87], s92
        0xB800'0000, // 2f28
        0xBE98'047E, // 2f2c s_mov_b64 s[24:25], exec
        0x0212'1215, // 2f30 v_cndmask_b32 v9, s21, v9, vcc
        0xBE94'047E, // 2f34 s_mov_b64 s[20:21], exec
        0xD501'0009, // 2f38 v_cndmask_b32 v9, v9, s29, s[2:3]
        0x0008'3B09, // 2f3c
        0xD501'0009, // 2f40 v_cndmask_b32 v9, v9, s33, s[4:5]
        0x0010'4309, // 2f44
        0xBF8C'C07F, // 2f48 s_waitcnt lgkmcnt(0)
        0x7E1C'0249, // 2f4c v_mov_b32 v14, s73
        0xD501'0009, // 2f50 v_cndmask_b32 v9, v9, s53, s[6:7]
        0x0018'6B09, // 2f54
        0x021C'1C45, // 2f58 v_cndmask_b32 v14, s69, v14, vcc
        0xD501'0009, // 2f5c v_cndmask_b32 v9, v9, s57, s[18:19]
        0x0048'7309, // 2f60
        0xD501'000E, // 2f64 v_cndmask_b32 v14, v14, s77, s[2:3]
        0x0008'9B0E, // 2f68
        0xD501'0009, // 2f6c v_cndmask_b32 v9, v9, s61, s[12:13]
        0x0030'7B09, // 2f70
        0xD501'000E, // 2f74 v_cndmask_b32 v14, v14, s81, s[4:5]
        0x0010'A30E, // 2f78
        0xD501'0009, // 2f7c v_cndmask_b32 v9, v9, s65, s[16:17]
        0x0040'8309, // 2f80
        0xD501'000E, // 2f84 v_cndmask_b32 v14, v14, s37, s[6:7]
        0x0018'4B0E, // 2f88
        0xD501'000E, // 2f8c v_cndmask_b32 v14, v14, s41, s[18:19]
        0x0048'530E, // 2f90
        0xD501'000E, // 2f94 v_cndmask_b32 v14, v14, s45, s[12:13]
        0x0030'5B0E, // 2f98
        0xD501'000F, // 2f9c v_cndmask_b32 v15, v14, s49, s[16:17]
        0x0040'630E, // 2fa0
        0x341C'1284, // 2fa4 v_lshlrev_b32 v14, 4, v9
        0x341E'1E85, // 2fa8 v_lshlrev_b32 v15, 5, v15
        0xBF80'0000, // 2fac s_nop 0x0000
        0x7E38'050E, // 2fb0 v_readfirstlane_b32 s28, v14
        0x7DA4'1C1C, // 2fb4 v_cmpx_eq_u32 exec, s28, v14
        0xF408'0F07, // 2fb8 s_load_dwordx4 s[60:63], s[14:15], s28
        0x3800'0000, // 2fbc
        0xBE9C'047E, // 2fc0 s_mov_b64 s[28:29], exec
        0xBEA0'047E, // 2fc4 s_mov_b64 s[32:33], exec
        0x7E48'050F, // 2fc8 v_readfirstlane_b32 s36, v15
        0x7DA4'1E24, // 2fcc v_cmpx_eq_u32 exec, s36, v15
        0xF40C'0D31, // 2fd0 s_load_dwordx8 s[52:59], s[98:99], s36
        0x4800'0000, // 2fd4
        0xBF8C'C07F, // 2fd8 s_waitcnt lgkmcnt(0)
        0xBF80'0000, // 2fdc s_nop 0x0000
        0xBF80'0000, // 2fe0 s_nop 0x0000
        0xBF80'0000, // 2fe4 s_nop 0x0000
        0xF080'010A, // 2fe8 image_sample v9, [v26,v27], s[52:59], s[60:63] dim:SQ_RSRC_IMG_2D
        0x01ED'091A, // 2fec
        0x0000'001B, // 2ff0
        0xBEA0'3A20, // 2ff4 s_andn2_wrexec_b64 s[32:33], s[32:33]
        0xBF89'FFF3, // 2ff8 s_cbranch_execnz label_2FC8
        0xBF80'0000, // 2ffc s_nop 0x0000
        0xBEFE'041C, // 3000 s_mov_b64 exec, s[28:29]
        0xBE98'3A18, // 3004 s_andn2_wrexec_b64 s[24:25], s[24:25]
        0xBF89'FFE9, // 3008 s_cbranch_execnz label_2FB0
        0xBEFE'0414, // 300c s_mov_b64 exec, s[20:21]
        0xF430'112A, // 3010 s_buffer_load_dwordx16 s[68:83], s[84:87], s88
        0xB000'0000, // 3014
        0x7E1C'021A, // 3018 v_mov_b32 v14, s26
        0xF430'0D2A, // 301c s_buffer_load_dwordx16 s[52:67], s[84:87], s92
        0xB800'0000, // 3020
        0xBE94'047E, // 3024 s_mov_b64 s[20:21], exec
        0xBE98'047E, // 3028 s_mov_b64 s[24:25], exec
        0x021C'1C16, // 302c v_cndmask_b32 v14, s22, v14, vcc
        0xD501'000E, // 3030 v_cndmask_b32 v14, v14, s30, s[2:3]
        0x0008'3D0E, // 3034
        0xD501'000E, // 3038 v_cndmask_b32 v14, v14, s34, s[4:5]
        0x0010'450E, // 303c
        0xBF8C'C07F, // 3040 s_waitcnt lgkmcnt(0)
        0x7E1E'024A, // 3044 v_mov_b32 v15, s74
        0xD501'000E, // 3048 v_cndmask_b32 v14, v14, s54, s[6:7]
        0x0018'6D0E, // 304c
        0x021E'1E46, // 3050 v_cndmask_b32 v15, s70, v15, vcc
        0xD501'000E, // 3054 v_cndmask_b32 v14, v14, s58, s[18:19]
        0x0048'750E, // 3058
        0xD501'000F, // 305c v_cndmask_b32 v15, v15, s78, s[2:3]
        0x0008'9D0F, // 3060
        0xD501'000E, // 3064 v_cndmask_b32 v14, v14, s62, s[12:13]
        0x0030'7D0E, // 3068
        0xD501'000F, // 306c v_cndmask_b32 v15, v15, s82, s[4:5]
        0x0010'A50F, // 3070
        0xD501'000E, // 3074 v_cndmask_b32 v14, v14, s66, s[16:17]
        0x0040'850E, // 3078
        0xD501'000F, // 307c v_cndmask_b32 v15, v15, s38, s[6:7]
        0x0018'4D0F, // 3080
        0xD501'000F, // 3084 v_cndmask_b32 v15, v15, s42, s[18:19]
        0x0048'550F, // 3088
        0xD501'000F, // 308c v_cndmask_b32 v15, v15, s46, s[12:13]
        0x0030'5D0F, // 3090
        0xD501'0010, // 3094 v_cndmask_b32 v16, v15, s50, s[16:17]
        0x0040'650F, // 3098
        0x341E'1C84, // 309c v_lshlrev_b32 v15, 4, v14
        0x3420'2085, // 30a0 v_lshlrev_b32 v16, 5, v16
        0xBF80'0000, // 30a4 s_nop 0x0000
        0x7E2C'050F, // 30a8 v_readfirstlane_b32 s22, v15
        0x7DA4'1E16, // 30ac v_cmpx_eq_u32 exec, s22, v15
        0xF408'1707, // 30b0 s_load_dwordx4 s[92:95], s[14:15], s22
        0x2C00'0000, // 30b4
        0xBE9C'047E, // 30b8 s_mov_b64 s[28:29], exec
        0xBEA0'047E, // 30bc s_mov_b64 s[32:33], exec
        0x7E2C'0510, // 30c0 v_readfirstlane_b32 s22, v16
        0x7DA4'2016, // 30c4 v_cmpx_eq_u32 exec, s22, v16
        0xF40C'1531, // 30c8 s_load_dwordx8 s[84:91], s[98:99], s22
        0x2C00'0000, // 30cc
        0xBF8C'C07F, // 30d0 s_waitcnt lgkmcnt(0)
        0xBF80'0000, // 30d4 s_nop 0x0000
        0xBF80'0000, // 30d8 s_nop 0x0000
        0xBF80'0000, // 30dc s_nop 0x0000
        0xF080'0108, // 30e0 image_sample v14, v[12:13], s[84:91], s[92:95] dim:SQ_RSRC_IMG_2D
        0x02F5'0E0C, // 30e4
        0xBEA0'3A20, // 30e8 s_andn2_wrexec_b64 s[32:33], s[32:33]
        0xBF89'FFF4, // 30ec s_cbranch_execnz label_30C0
        0xBEFE'041C, // 30f0 s_mov_b64 exec, s[28:29]
        0xBE98'3A18, // 30f4 s_andn2_wrexec_b64 s[24:25], s[24:25]
        0xBF89'FFEB, // 30f8 s_cbranch_execnz label_30A8
        0xBEFE'0414, // 30fc s_mov_b64 exec, s[20:21]
        0x7E18'021B, // 3100 v_mov_b32 v12, s27
        0x7E1A'024B, // 3104 v_mov_b32 v13, s75
        0xBEDE'0400, // 3108 s_mov_b64 s[94:95], s[0:1]
        0x0218'1817, // 310c v_cndmask_b32 v12, s23, v12, vcc
        0x021A'1A47, // 3110 v_cndmask_b32 v13, s71, v13, vcc
        0xD501'000C, // 3114 v_cndmask_b32 v12, v12, s31, s[2:3]
        0x0008'3F0C, // 3118
        0xD501'000D, // 311c v_cndmask_b32 v13, v13, s79, s[2:3]
        0x0008'9F0D, // 3120
        0xBE82'047E, // 3124 s_mov_b64 s[2:3], exec
        0xD501'000C, // 3128 v_cndmask_b32 v12, v12, s35, s[4:5]
        0x0010'470C, // 312c
        0xD501'000D, // 3130 v_cndmask_b32 v13, v13, s83, s[4:5]
        0x0010'A70D, // 3134
        0xD501'000C, // 3138 v_cndmask_b32 v12, v12, s55, s[6:7]
        0x0018'6F0C, // 313c
        0xD501'000D, // 3140 v_cndmask_b32 v13, v13, s39, s[6:7]
        0x0018'4F0D, // 3144
        0xD501'000C, // 3148 v_cndmask_b32 v12, v12, s59, s[18:19]
        0x0048'770C, // 314c
        0xD501'000D, // 3150 v_cndmask_b32 v13, v13, s43, s[18:19]
        0x0048'570D, // 3154
        0xD501'000C, // 3158 v_cndmask_b32 v12, v12, s63, s[12:13]
        0x0030'7F0C, // 315c
        0xD501'000D, // 3160 v_cndmask_b32 v13, v13, s47, s[12:13]
        0x0030'5F0D, // 3164
        0xBE8C'047E, // 3168 s_mov_b64 s[12:13], exec
        0xD501'000C, // 316c v_cndmask_b32 v12, v12, s67, s[16:17]
        0x0040'870C, // 3170
        0xD501'000F, // 3174 v_cndmask_b32 v15, v13, s51, s[16:17]
        0x0040'670D, // 3178
        0x341A'1884, // 317c v_lshlrev_b32 v13, 4, v12
        0x341E'1E85, // 3180 v_lshlrev_b32 v15, 5, v15
        0xD760'003B, // 3184 v_readlane_b32 s59, v56, 5 (3 in the title's code)
        0x0001'0B38, // 3188
};
inline constexpr u32 kCodeWords2[] = {
    0xBF80'0000, // 224 s_nop 0 (v_cmpx_eq_u32 exec, 0, v19 in the title's code)
};
inline constexpr u32 kCodeWords3[] = {
    0xBF80'0000, // 238 s_nop 0 (v_cmpx_eq_u32 exec, 0, v19 in the title's code)
};
inline constexpr u32 kCodeWords4[] = {
    0xBED8'0300, // 3030 s_mov_b32 s88, s0 (v_mov_b32 v105, s0 in the title's code)
    0xBF82'0002, // 3034 s_branch 2 (to 0x3040, as in the title's code)
    0xBED8'0306, // 3038 s_mov_b32 s88, s6 (v_mov_b32 v105, s6)
    // 303c s_nop 0; 3040 s_nop 0 (v_readfirstlane_b32 s88, v105)
};
inline constexpr u32 kCodeWords5[] = {
    0xBF80'0000, // 1c0 s_nop 0 (v_cmpx_eq_u32 exec, 0, v20 in the title's code)
};
inline constexpr u32 kCodeWords6[] = {
    0xBF80'0000, // 58b8 s_nop 0 (v_cmpx_eq_u32 exec, 0, v20 in the title's code)
};
inline constexpr u32 kCodeWords7[] = {
    0xBF80'0000, // 1c0 s_nop 0 (v_cmpx_eq_u32 exec, 0, v19 in the title's code)
};
inline constexpr u32 kCodeWords8[] = {
    0xBF80'0000, // 5728 s_nop 0 (v_cmpx_eq_u32 exec, 0, v19 in the title's code)
};
inline constexpr u32 kCodeWords9[] = {
    0x7E0A'540F, // 1a4 v_rcp_f32 v5, s15 (the title's at 0x1a8)
    0x7E02'0D01, // 1a8 v_cvt_f32_u32 v1, v1 (0x1ac)
    0x7E04'0D02, // 1ac v_cvt_f32_u32 v2, v2 (0x1b0)
    0x2C06'0682, // 1b0 v_lshrrev_b32 v3, 2, v3 (0x1b4): the block
    0x1608'0686, // 1b4 v_mul_u32_u24 v4, 6, v3 (0x1b8 and 0x1bc: 6 * block)
    0x4C06'0900, // 1b8 v_sub_nc_u32 v3, v0, v4 (0x1c8: the place in the block)
    0x7E08'540E, // 1bc v_rcp_f32 v4, s14 (0x1c4)
    0x4A06'0681, // 1c0 v_add_nc_u32 v3, 1, v3
    0x2C06'0681, // 1c4 v_lshrrev_b32 v3, 1, v3
    0x3606'0682, // 1c8 v_and_b32 v3, 2, v3
    0x4A00'0700, // 1cc v_add_nc_u32 v0, v0, v3 (0x1d8, without vcc and v7)
    0x0E08'08FF, // 1d0 v_mul_legacy_f32 v4, lit(0x43800000), v4 (0x1d0)
    0x4380'0000, // 1d4
    // 1d8 s_nop 0
};
// The entries of the fog tile-list bounds check in by_hash::CODE (Rust ebdec909 + 1205bba8).
// The active lanes hold an unpacked tile coordinate in v0 (x), v5 (y).
inline constexpr u32 kFogTileBoundsGuard[] = {
    0x7DA8'000C, // v_cmpx_gt_u32 s12, v0 (x < width)
    0x7DA8'0A0D, // v_cmpx_gt_u32 s13, v5 (y < height)
    0xBF88'0016, // s_cbranch_execz 0x7b4 (exit before the atomic and store)
};
inline constexpr u32 kCodeWords10[] = {
    0xBF88'002A,              // s_cbranch_execz 0x7b4 (same exit, after the last barrier)
    0xF424'0318, 0xFA00'0B90, // s_buffer_load_dwordx2 s[12:13], s[48:51], 0xb90
    0xBF8C'C07F,              // s_waitcnt lgkmcnt(0)
};
inline constexpr u32 kCodeWords11[] = {
    0xD501'0002, 0x0011'0081, // v_cndmask_b32 v2, 1, 0, s4 (fold the list-select XOR)
    0xD76F'0000, 0x0415'2100, // v_lshl_or_b32 v0, v0, 16, v5 (pack x:y)
    0x7E02'0280,              // v_mov_b32 v1, 0 (unused output channel)
};
inline constexpr u32 kCodeWords12[] = {
    0x9304'0D0C, // s_mul_i32 s4, s12, s13 (the list stride)
};
inline constexpr Code kCode[] = {
    // CS_DefragHeap_ComputeRelocations: thread groups of 128, two console waves, LDS.
    //
    // What the program does, between its `s_barrier`s (LDS offsets in bytes):
    //   0x000-0x0b0  thread 0 zeroes LDS[0], [4], [8] and copies six constants to [12]..[32].
    //   0x0b4-0x5e4  the scan. Threads 0..63 (`v_cmpx_gt_u32 64, v0` at 0xcc: console wave 0)
    //                walk the heap's blocks up from the first (LDS[20]) and list the free ones
    //                of two units or more: tag word to LDS[0x2024 + 4n], footer offset to
    //                LDS[0x3024 + 4n], count in LDS[4]. Threads 64..127 (the other lanes, 0x34c:
    //                wave 1) walk down from the last block's footer (LDS[16]) and list the used
    //                ones: tag word to LDS[0x24 + 4n], header offset to LDS[0x1024 + 4n], count
    //                in LDS[0].
    //   0x5e8-0x618  thread 0 clamps both counts to the lists' capacity (LDS[12]).
    //   0x61c-0x8f4  every thread t takes the used blocks t, t + 128, ... and looks for room in
    //                the free blocks in list order, claiming it with `ds_cmpst_rtn_b32` on the
    //                free block's word (retried until it holds or the room is gone); a block
    //                that found room takes a slot of the output with `ds_add_rtn_u32` on LDS[8].
    //   0x8f8-0xa68  per thread: the lists' tags written back to the heap.
    //   0xa6c-       thread 0 writes (LDS[8], 1, 1), the number of moves, to a buffer of its
    //                own (by its shape the arguments of a later dispatch).
    //
    // What the two console waves of a group share through LDS. In the scan: nothing but the
    // constants thread 0 wrote before the first barrier. Wave 0 reads and writes LDS[4] and the
    // lists at 0x2024 and 0x3024 only; wave 1 LDS[0] and the lists at 0x24 and 0x1024 only.
    // After the barrier at 0x5e4 they share everything, and the code is written for that: the
    // counts and the lists are only read (0x624-0x6cc, 0x8cc, 0x900-0xa28) except the free
    // blocks' words, which change by compare-and-store alone (0x7a4), and LDS[8], by atomic
    // add alone (0x898). No lane relies on what another lane of its wave did an instruction
    // earlier, so from 0x5e4 on the program is right a lane at a time, as every multi-wave
    // program with LDS is translated; the order in which threads win a free block or an output
    // slot is as open on the console (its two waves race) as on the host.
    //
    // The scan is the part that needs a wave of 64, and no exchange between host waves can
    // give it one: the two console waves run different loops for different numbers of rounds,
    // so a group barrier inside either would wait for threads that never come. But the scan is
    // a serial walk that the console only spreads over a wave. Each round takes the next 64
    // blocks: lane i walks i blocks on from the round's first (0x15c-0x1d0, the loop that ends
    // for a lane when `s21 >= v0`) and holds block i, or -1 once the walk passes the heap's
    // end (0x154, 0x1c8); the lanes whose block qualifies (0x214-0x234) take the list slots
    // LDS[4] + `v_mbcnt` (0x24c-0x26c) and store while the slot is below the capacity
    // (0x274-0x288); lane 63 adds `s_bcnt1_i32_b64` of them to LDS[4] (0x2b4-0x2c4) and, if
    // it held a block, the list is not full and the heap not at its end, steps to block 64
    // (0x2d8-0x31c), which `v_readlane_b32 ..., 63` hands the next round as its first
    // (0x32c-0x348). So block n of the walk is lane n % 64 of round n / 64, its list slot is
    // the number of qualifying blocks before it, and the walk goes on, round by round, to the
    // heap's end or to the first round's end at which the count has reached the capacity
    // (blocks that qualify past the capacity are counted and not stored; the clamp at 0x5e8
    // takes the count back). Wave 1's scan (0x34c-0x5d8) is the same downwards with `v0 - 64`
    // for the lane, a signed compare against the first block (0x3f4, 0x468, 0x578) and "used"
    // (0x4b8) for the test.
    //
    // The replacement is that walk, done once by one lane for each console wave (thread 0
    // for wave 0, thread 64 for wave 1; all other threads skip it): the same blocks' tags
    // loaded (each once, where the console's lanes load it up to 64 times over) and no
    // other dword of the heap, the same words to the same LDS dwords, the same final counts.
    // It keeps the console's rounds (an inner loop of 64, an outer one), so no loop runs
    // more often than the console's, which matters where the translation cuts loops short
    // (`lower::LOOP_LIMIT`). It has no cross-lane instruction, and it is itself valid console
    // code with the same result. Registers: it writes v5..v12 and s2, s3, which the code after
    // 0x5dc sets before reading (the console's scan leaves v2, v5..v11, v14, v15 and
    // s2..s7, s14, s18..s25 behind as scratch too); it reads v0, v4, v24, v25 and the heap's
    // descriptor (s8..s11) and touches no other register.
    //
    // Checked outside the translator by interpreting both codes, the console's in waves of 64
    // and the replacement a lane at a time, on well-formed and on arbitrary heaps: LDS after
    // the scan and the heap dwords read are identical, and so are the program's final outputs
    // wherever the order of the atomics is fixed.
    // The program 02384a60fda6f2d0 (the first 16 hex digits of its container's BLAKE3).
    Code{
        .len = 2880,
        .fnv = 0xbb0a'7864'd480'5479,
        .from = 0xcc,
        .to = 0x5dc,
        .every_host = false,
        .words = kDefragScan,
    },
    // The same program in another build, 22338086ea4c5364: 2880 bytes too, and outside
    // 0xcc..0x5dc its instruction words are those of 02384a60fda6f2d0 but for the payloads of the
    // two `v_nop`s at 0x0 and 0xc. Inside, the compiler ordered independent instructions
    // otherwise: the moves at 0x130/0x138, 0x208/0x20c and 0x3d4/0x3d8 swapped, the operands of
    // `s_and_b64` at 0x230 commuted. So what the replacement reads (v0, v4, v24, v25, s8..s11,
    // set before 0xcc) and what the code after 0x5dc reads of it are the same.
    Code{
        .len = 2880,
        .fnv = 0xd18d'1f34'9527'02ae,
        .from = 0xcc,
        .to = 0x5dc,
        .every_host = false,
        .words = kDefragScan,
    },
    // CalcChunkOffsets (the tessellation's compute pass): the mesh dispatch record it writes.
    //
    // A mesh dispatch of the console has one dimension. Its indirect signature is a single
    // mesh argument of 12 bytes (the title's descriptor at 0x1424794E8), its direct call is
    // always (x, 1, 1) (`gctx_dispatch_mesh` 0x14555E640), and the console's mesh programs
    // read the group's x alone: a record means x groups whatever its second and third
    // dwords hold. On the host the same 12 bytes are the three counts of `DispatchMesh`, and
    // the dispatch runs x * y * z groups. The host reads the record itself, so the rule
    // "x groups" can be kept only where a record is written. Every writer of mesh records
    // stores (x, 1, 1) (the batch cull's InitArgs; the frame heap's defaults, the title's
    // constant at 0x14615D5E0) but this program: at 0x24c it stores v[4:7] = (the groups of
    // the three chunk sizes summed at 0x224, 0, 0, 0), the record
    // `pass_meshlet_tess_draw_groups_q` 0x14325B330 executes, which on the host is a dispatch
    // of x * 0 * 0 groups: every tessellated draw empty.
    //
    // The replacement stores (x, 1, 1, 0): the two moves of 0 into v5 and v6 at 0x1c4 and
    // 0x1c8 become moves of 1. Nothing reads v5 or v6 between them and the store at 0x24c
    // (the stores at 0x230-0x240 take v[14:17], v[0:3] and v[10:13]), and v7, the record's
    // fourth dword, stays 0. On the console the code is as valid and draws the same.
    // The program 792af18f4ca4c474 (the first 16 hex digits of its container's BLAKE3).
    Code{
        .len = 768,
        .fnv = 0x89a2'528d'b866'59d0,
        .from = 0x1c4,
        .to = 0x1cc,
        .every_host = true,
        .words = kCodeWords0,
    },
    // PS_PedTexturedCutOutTint_Zero, ten builds: the console's lowering of rasterizer-ordered
    // views (primitive-ordered pixel shading). Their stage word SPI_SHADER_PGM_RSRC2_PS (stage
    // data +0x128) has LOAD_COLLISION_WAVEID (bit 25) set, the only ten of the title's pixel
    // programs with it, so the hardware loads the collision wave id into s18, the register
    // after the user registers. The stretch (`POPS_NOTHING_TO_WAIT_FOR`, at 0x2d3c in the
    // builds of 12,544 bytes of code and at 0x2f94 in those of 13,120; the same words in all
    // ten) decodes it: bits 28-29 the packer, written to HW_REG_POPS_PACKER (+0x50); bits 0-9
    // the wave's own id; bits 16-25 the newest earlier wave that covers a pixel of this one;
    // bit 31 whether there is one. With bit 31 clear, s[0:1] = EXEC (+0x54) and the branch at
    // +0x80 skips the wait; else, unless the newest overlapped wave has already gone, the wave
    // sleeps at +0x84 and reads src_pops_exiting_wave_id (operand 239) until it has. Behind
    // the stretch the program reads and writes three UAVs at the pixel (the images of the
    // table at 0x1de0, 0x1e00, 0x1e60: loads with glc dlc, stores with glc) and sends
    // MSG_ORDERED_PS_DONE.
    //
    // The host has neither value, and the translator refuses both. The replacement decodes
    // the collision wave id 1 (wave 1, packer 0, nothing overlapping: bit 31 clear) and reads
    // 1 for the exiting wave. For a wave that has nothing to wait for, that is the title's own
    // path: s[0:1] = EXEC, the branch skips the wait. What differs is only in values nothing
    // reads behind the stretch: s1, s2, s4, s5, SCC and the packer's field (s[0:1], s[4:5] and
    // VCC are written right after it, s[2:3] before any read on either way on, the fall-through
    // and the branch to the end of the section). The exiting id is 1 and not 0 so that the
    // loop, if it were entered, would leave after one round (1 + !1 = 0xffffffff is above
    // s5 = 0 + !1); with 0 it would never leave.
    //
    // Every wave so runs the section at once, with no wait of its own: the ordering the
    // console's wait gives comes from the three UAVs declared rasterizer ordered
    // (`by_hash::ORDERED_VIEWS`), under which the host orders the accesses of overlapping
    // fragments at one pixel in primitive order.
    // The program 8c5ae9ea0f2158eb (the first 16 hex digits of its container's BLAKE3).
    Code{
        .len = 12544,
        .fnv = 0xc0b5'fee4'8189'eac6,
        .from = 0x2d3c,
        .to = 0x2dc8,
        .every_host = true,
        .words = kPopsNothingToWaitFor,
    },
    // The same, a76619e2dcb45652.
    Code{
        .len = 12544,
        .fnv = 0x0d3d'a701'c314'2bfc,
        .from = 0x2d3c,
        .to = 0x2dc8,
        .every_host = true,
        .words = kPopsNothingToWaitFor,
    },
    // The same, aafcf40b30b9df18.
    Code{
        .len = 12544,
        .fnv = 0x9dae'2159'b3ba'f2da,
        .from = 0x2d3c,
        .to = 0x2dc8,
        .every_host = true,
        .words = kPopsNothingToWaitFor,
    },
    // The same, c1dacd75698a5db8.
    Code{
        .len = 12544,
        .fnv = 0x360c'f888'fda3'ba53,
        .from = 0x2d3c,
        .to = 0x2dc8,
        .every_host = true,
        .words = kPopsNothingToWaitFor,
    },
    // The same, c94ff21793ffd81e.
    Code{
        .len = 12544,
        .fnv = 0xb9e3'5213'7512'6957,
        .from = 0x2d3c,
        .to = 0x2dc8,
        .every_host = true,
        .words = kPopsNothingToWaitFor,
    },
    // The same, f0296ce9fbe481cb.
    Code{
        .len = 12544,
        .fnv = 0x6e52'c079'642e'05b6,
        .from = 0x2d3c,
        .to = 0x2dc8,
        .every_host = true,
        .words = kPopsNothingToWaitFor,
    },
    // The same, 09cee52e3ebbdf51.
    Code{
        .len = 13120,
        .fnv = 0xafe8'a8de'c021'bf16,
        .from = 0x2f94,
        .to = 0x3020,
        .every_host = true,
        .words = kPopsNothingToWaitFor,
    },
    // The same, 1b1bee1ab00a82b5.
    Code{
        .len = 13120,
        .fnv = 0x666d'e27d'4f9d'bbb1,
        .from = 0x2f94,
        .to = 0x3020,
        .every_host = true,
        .words = kPopsNothingToWaitFor,
    },
    // The same, 5ac9e7769a54e90c.
    Code{
        .len = 13120,
        .fnv = 0x05f9'7ee1'33cf'94b3,
        .from = 0x2f94,
        .to = 0x3020,
        .every_host = true,
        .words = kPopsNothingToWaitFor,
    },
    // The same, bb3f113d13bd2788.
    Code{
        .len = 13120,
        .fnv = 0x3865'f318'9dcb'baa7,
        .from = 0x2f94,
        .to = 0x3020,
        .every_host = true,
        .words = kPopsNothingToWaitFor,
    },
    // PS_VoxelizeVisiblity: v56 is a park for scalars, lanes 0-4 (`v_writelane_b32` /
    // `v_readlane_b32`, and no other instruction names v56). The lane mask s[34:35] is parked
    // in lanes 3 and 4 at 0xa18/0xa38 and taken back at 0xe44/0xe4c; later, in the block
    // 0x2dac-0x31f0, which only the fall-through enters and leaves (no branch from outside
    // lands in 0x2dfc-0x3188 and none inside leaves it), s59 alone is parked in lane 3
    // (0x2df8) and taken back (0x3184). Where the two ways meet behind that block (0x3378),
    // the translator holds lane 3 as a mask on one edge and an opaque scalar on the other, and
    // refuses the program at 0x1020 ("an opaque lane mask"), though nothing reads lane 3 after
    // 0x3184 (the only later read of v56 is lane 0, at 0x3c6c, and no branch goes back to
    // 0xe44).
    //
    // The replacement parks s59 in lane 5, which no instruction of the program writes or
    // reads: the lane operand of the `v_writelane_b32` at 0x2df8 (its second word, 0x2dfc) and
    // of the `v_readlane_b32` at 0x3184 (0x3188). The write dominates the read and nothing
    // between writes lane 5, so s59 comes back the same, and lane 3 keeps the mask's low word,
    // which nothing reads either. On the console the code is as valid and does the same. The
    // stretch is every word from 0x2df8 to 0x3188 (whole instructions, from the
    // `v_writelane_b32` to the `v_readlane_b32`), the title's but those two.
    // The program 405bfb31f54125ae (the first 16 hex digits of its container's BLAKE3).
    Code{
        .len = 17024,
        .fnv = 0xa936'ffd2'ae90'59be,
        .from = 0x2df8,
        .to = 0x318c,
        .every_host = true,
        .words = kCodeWords1,
    },
    // CS_TV_Tiled (transmission volumetrics for water): thread groups of 8x8, one console
    // wave; v0, v1 the thread's x and y in the tile. The lanes taken out of EXEC on the way in
    // (outside the image at 0x94; the dry pixels at 0x128, by the test of the two gathers at
    // 0x118 with s6, which store nothing; and at 0x1f0 the lanes whose four texels picked at
    // 0x130-0x148 are all zero, which have stored their defaults at 0x1d4-0x1e4) are never put
    // back but for the wave sums of 0x570-0x6f0, which touch no LDS; each of those
    // `s_cbranch_execz` goes to the `s_endpgm` at 0x3834. So
    // from 0x1f0 (`s_andn2_b64 exec`) EXEC holds the tile's water lanes, or a part of them, at
    // every LDS access below. The tile's shared words: at 0x21c-0x238 thread 0 alone
    // (`v_or_b32 v19, v1, v0`, `v_cmpx_eq_u32 exec, 0, v19` at 0x224, EXEC put back from
    // s[10:11] at 0x238) writes LDS[0] = 0 and LDS[4] = -1 (`ds_write2_b32` at 0x230): the
    // identities of the `ds_max_u32` into LDS[0] at 0x440 and the `ds_min_u32` into LDS[4] at
    // 0x408, whose values are the f16 of a depth over the lane's y and x bytes (0x39c,
    // 0x3ec-0x3fc, 0x434-0x43c). The `ds_read2_b32` at 0x4c4 reads both words back, and
    // 0x4fc-0x530 pick the max lane and the min lane by those coordinate bytes. Nothing else
    // in the program touches LDS.
    //
    // When thread 0 of a tile is a dry pixel and other lanes are water, nothing writes the two
    // words: the min, the max and the two lanes picked from them come from whatever the memory
    // held, which on the host is undefined (a group's shared memory starts with no value). The
    // replacement is the `v_cmpx` at 0x224, so that every water lane writes the same two
    // constants to the same two dwords: the title's initial values in every tile that goes on
    // to use them, since EXEC at 0x408, 0x440 and 0x4c4 is a part of EXEC at 0x230. Nothing
    // between 0x224 and 0x238 reads EXEC but the store, v19 and v20 are written again at 0x24c
    // and 0x254 before any read, and the `v_cmpx` writes no other register. Where thread 0 is
    // water the words get the values they got before. On the console the code is as valid and
    // gives the same words.
    // The program 5dc3b25986622949 (the first 16 hex digits of its container's BLAKE3).
    Code{
        .len = 14528,
        .fnv = 0xdd96'a4a9'16a1'62b7,
        .from = 0x224,
        .to = 0x228,
        .every_host = true,
        .words = kCodeWords2,
    },
    // TV_Tiled_LocalLights 6f225b641c5b0708: the same tile and the same words as
    // CS_TV_Tiled 5dc3b25986622949 above. EXEC holds the water lanes from 0x200
    // (`s_andn2_b64 exec`; the lanes taken out on the way in are put back only for the wave
    // sums of 0x580-0x700, which touch no LDS, and their `s_cbranch_execz` go to the
    // `s_endpgm` at 0x5794); thread 0 alone (`v_cmpx_eq_u32 exec, 0, v19` at 0x238, EXEC put
    // back at 0x24c) writes LDS[0] = 0 and LDS[4] = -1 (0x244); `ds_min_u32` at 0x41c,
    // `ds_max_u32` at 0x454, `ds_read2_b32` at 0x4e4, the lanes picked by the coordinate bytes
    // from 0x520. The replacement is the `v_cmpx` at 0x238, for the same reason; v19 and v20
    // are written again at 0x260 and 0x268.
    Code{
        .len = 22592,
        .fnv = 0x8ea4'3934'218a'8a8f,
        .from = 0x238,
        .to = 0x23c,
        .every_host = true,
        .words = kCodeWords3,
    },
    // TV_Tiled_LocalLights 6f225b641c5b0708 again (a second stretch of the same code): the loop
    // over the light bits of one word, 0x3038-0x48bc, inside the loop over the words
    // 0x2f50-0x48c4 ([`WHOLE`]). On entry s0 is the word's bits in range (0x301c: the
    // exchanged first-lane read at 0x3018 ANDed with the wave OR at 0x2fe4), and the compiler
    // carries the bits still to visit through a VGPR: `v_mov_b32 v105, s0` (0x3030) or
    // `v_mov_b32 v105, s6` (0x3038, s6 = s89 ^ s88 from 0x48b4) and back with
    // `v_readfirstlane_b32 s88, v105` (0x3040). The loop ends when one bit is left
    // (`s_cmp_eq_u32 s88, s89`, 0x48b8; s89 = 1 << ff1(s88), 0x3048-0x3050), after at most 32
    // rounds. EXEC at 0x3030 and 0x3038 is the lanes of the region at 0x2ea4 (none taken out
    // until 0x3058; 0x48b0 puts back EXEC of 0x3044), never empty there, so the console's s88
    // is s0, then s6: scalars of the wave. On a host of 32-lane waves the read at 0x3040 stands
    // where not every lane runs and is the host wave's own first lane; a host wave with no lane
    // of the region (the other one has them, or the region's lanes skip at 0x3028 when s0 is 0
    // while the others go round) reads a thread whose v105 the v_movs never wrote. Its s88
    // then never changes, and unless that stale number has one bit set the loop goes to the
    // iteration limit and the wave leaves the program before its stores at 0x5774-0x578c.
    // The replacement moves the scalar itself: s_mov_b32 s88, s0 and s88, s6 in place of the
    // two v_movs, and no read at 0x3040. v105 is written again at 0x3054 under the same EXEC
    // before any other read (0x3058; 0x4880 on), so no lane's v105 changes for anything that
    // reads it. On the console the code gives the same s88.
    Code{
        .len = 22592,
        .fnv = 0x8ea4'3934'218a'8a8f,
        .from = 0x3030,
        .to = 0x3044,
        .every_host = false,
        .words = kCodeWords4,
    },
    // CS_TransmissionVolumetrics 6871d6e4b3ac9a10, the transmission volumetrics for water
    // run over the whole half-size image (8x8 groups, one console wave, group ids x and y
    // from s7 and s8), where CS_TV_Tiled 5dc3b25986622949 runs over a tile list: the title
    // dispatches it directly at ceil(W/8) x ceil(H/8) of the half-size image (140x79 at a
    // render size of 2227x1252). Each lane gathers two depths at 0xc0
    // and 0xc8: table +0x160 (the water depth) and +0x100 (a 1x1 fallback texture in the
    // runs looked at). At 0x100 the lanes whose first gather is all zero branch to 0x108; of them those
    // whose second is all zero too store their defaults at 0x178-0x180 and leave, the rest
    // run the first copy of the body (0x194 to 0x587c); the other lanes, those with water,
    // run the second copy (from 0x5880, EXEC from `s_andn2_b64 exec, s[80:81]`). The two
    // copies are the same code. Each begins as CS_TV_Tiled's tile does: thread 0 alone
    // (`v_or_b32 v20, v1, v0`, `v_cmpx_eq_u32 exec, 0, v20`, EXEC put back from s[14:15]
    // after the store) writes LDS[0] = 0 and LDS[4] = -1 (`ds_write2_b32`, 0x1cc and
    // 0x58c4), the identities of the `ds_min_u32` into LDS[4] (0x3c0, 0x5ac0) and the
    // `ds_max_u32` into LDS[0] (0x414, 0x5b18), and the `ds_read2_b32` (0x4b4, 0x5ba8)
    // reads both back to pick the group's min and max lanes. Nothing else touches LDS.
    //
    // A group whose thread 0 is a dry pixel and whose other lanes are water runs the second
    // copy with nothing having written the two words: the min, the max and the lanes picked
    // come from undefined memory, and the group's texels of the transmission data are
    // wrong (CS_Transmission cad2edef5ecea3ba then finds no weight at its taps and writes
    // black 16x16 blocks of render pixels along the waterline). The replacement is each
    // `v_cmpx`, as for CS_TV_Tiled: every lane of the copy writes the same two constants
    // to the same two dwords before its `ds_min`/`ds_max`, since EXEC at those is a part of
    // EXEC at the store. The first copy has no lanes where the second gather reads a zero
    // texture, so no group runs both copies and inherits words from the other; where thread
    // 0 runs the copy the words are those it wrote before. v19 and v20 are written again
    // before any read (0x1d8 and 0x1e0; 0x5934 and 0x5a88), the `v_cmpx` writes no other
    // register, and nothing between it and the EXEC restore reads EXEC but the store.
    Code{
        .len = 44800,
        .fnv = 0x19f9'5310'bb6c'3a94,
        .from = 0x1c0,
        .to = 0x1c4,
        .every_host = true,
        .words = kCodeWords5,
    },
    // CS_TransmissionVolumetrics 6871d6e4b3ac9a10 again: the second copy's thread 0 store.
    Code{
        .len = 44800,
        .fnv = 0x19f9'5310'bb6c'3a94,
        .from = 0x58b8,
        .to = 0x58bc,
        .every_host = true,
        .words = kCodeWords6,
    },
    // CS_TransmissionVolumetrics_VolumePortalsOnly a10179ab7eda0dc3: the same program with
    // the same two copies and the same words (first copy `v_cmpx_eq_u32 exec, 0, v19` at
    // 0x1c0 before the `ds_write2_b32` at 0x1cc, v19 and v20 written again at 0x1e0 and
    // 0x1e8; second copy from 0x5714, the `v_cmpx` at 0x5728 before the store at 0x5734, v19
    // and v20 written again at 0x5748 and 0x57b8). The replacement is each `v_cmpx`, for the
    // same reason.
    Code{
        .len = 44032,
        .fnv = 0x3167'8bb5'96b1'579e,
        .from = 0x1c0,
        .to = 0x1c4,
        .every_host = true,
        .words = kCodeWords7,
    },
    Code{
        .len = 44032,
        .fnv = 0x3167'8bb5'96b1'579e,
        .from = 0x5728,
        .to = 0x572c,
        .every_host = true,
        .words = kCodeWords8,
    },
    // VS_WaterResolveTiled_Variant 24abbd85477b8da6, the vertex program of the four water surface
    // draws (PS_ResolveDeferred_0..3): six vertices for each 128x128 block of the screen, the
    // block the vertex number / 6, two triangles that cover it. The corner comes from bits 1
    // and 0 of the vertex number, after `v_cndmask_b32 v0, v0, v7, vcc` at 0x1d8 adds 2 to it
    // (v7 = v0 + 2 at 0x1a4) for the vertices whose place in the block, v3 = v0 - 6 * block at
    // 0x1c8, is above 2 (`v_cmp_lt_u32 vcc, 2, v3` at 0x1cc): places 0..5 take the corners of
    // vertex numbers 0, 1, 2, 5, 6, 7 of the block's start, and the two triangles cover the
    // block. The translation rebuilds vcc at 0x1cc from the mask tests whose results vcc held
    // before (a chain of i1 selects over the block masks' bits and the user data flags, which
    // reduces to the compare wherever a lane reaches it), and the host runs it as if the compare
    // were false: in PIX's vertex outputs of a capture (frame at 2304x1296, the first of the four
    // draws, 1188 vertices) places 3..5 take the corners of numbers 3, 4, 5, the second triangle
    // of each block crosses the first, and half-blocks along a diagonal are never covered: the
    // water's stencil and colour have diamond and rectangle holes there.
    //
    // The replacement computes the same number without vcc: v3 = ((place + 1) >> 1) & 2 (2 for
    // places 3, 4, 5, 0 for 0, 1, 2) added to v0, with 6 * block as one `v_mul_u32_u24` (the
    // block is below 2^24) in place of the shift and `v_lshl_add_u32`, so that the stretch keeps
    // its length. The other instructions are the title's, in its order but the block product
    // before the second `v_rcp_f32` that reuses v4. vcc and v7 are read nowhere after 0x1d8, and
    // v3 and v4 are written again before any other read (0x1dc and 0x1d0).
    Code{
        .len = 704,
        .fnv = 0x38bf'6bf8'a176'2414,
        .from = 0x1a4,
        .to = 0x1dc,
        .every_host = true,
        .words = kCodeWords9,
    },
    // The reconstruction pass emits a 2x2 block of fog
    // reconstruction tiles per group. The final group can extend one tile
    // past the visible grid on either axis. Padding must never take a slot
    // from either compacted list. Use the same dimensions as the list stride.
    // A 16384x16384 D3D12 fog image has at most 2048x2048 8x8 tiles,
    // so even two lists of width*height entries fit signed 32-bit indices.
    // Keep the last instruction at its original offset: the code is followed
    // by a PC-relative lookup table read during the preceding texture work.
    // Adapted from LarpCity v1.3.1, #2998. Neo limits these four rules to AMD.
    Code{
        .len = 2240,
        .fnv = 0x344d'95a2'00f6'26b7,
        .from = 0x708,
        .to = 0x718,
        .every_host = true,
        .amd_only = true,
        .words = kCodeWords10,
    },
    Code{
        .len = 2240,
        .fnv = 0x344d'95a2'00f6'26b7,
        .from = 0x750,
        .to = 0x75c,
        .every_host = true,
        .amd_only = true,
        .words = kFogTileBoundsGuard,
    },
    Code{
        .len = 2240,
        .fnv = 0x344d'95a2'00f6'26b7,
        .from = 0x76c,
        .to = 0x780,
        .every_host = true,
        .amd_only = true,
        .words = kCodeWords11,
    },
    Code{
        .len = 2240,
        .fnv = 0x344d'95a2'00f6'26b7,
        .from = 0x798,
        .to = 0x79c,
        .every_host = true,
        .amd_only = true,
        .words = kCodeWords12,
    },
};

// by_hash/rules.rs
// The entries of `by_hash::TABLE`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
inline constexpr Row kTable[] = {
    // CS_AlphTransmissionPrefilterMip: a mip chain reduced within the wave. Each lane's quad
    // result goes up through `ds_swizzle` with xor 4, 8 and 16 (0x6d4-0x748, 0x884-0x8a8) under
    // EXEC = the lanes inside the image (0xe8). One of the registers swizzled, v0 at 0x748,
    // holds the thread index in a lane outside the image (no instruction after 0xe8 writes
    // there), which is not 0: a block at the image's edge would take that number for its
    // neighbour's maximum where the console takes 0. (The other swizzled registers are first
    // written after 0xe8 and read 0 in such a lane either way.)
    {
        0xcdbe'f7a4'c5a6'bfb2,
        "2da4beb386509b77 CS_AlphTransmissionPrefilterMip",
        Rules{
            .swizzle_exec = true,
            .unread = {},
        },
    },
    // CS_RaytracingResolve_ae7b7f3c_Wrapped and CS_RaytracingResolve_b1139868_Wrapped: the layers
    // of a surface's material, each as the console compiler laid out
    //     valid = false;
    //     if (index >= 0) { record = layer[index]; valid = (record.a | record.b) != 0; }
    //     if (valid) { ... }
    // with `valid` in a VGPR (offsets of 0ae69044bfd15035; each entry lists its own). The block that
    // holds the layer's index (`v_readfirstlane_b32 s60, v47` 0x42a4) sets the flag to 0
    // (`v_mov_b32 v47, 0` 0x42a8) and leaves past the record's loads when the index is negative
    // (`s_cmp_lt_i32 s60, 0`, `s_cbranch_scc1` 0x42b0), into the join that tests the flag
    // (`v_cmp_eq_u32 vcc, -1, v47`, `s_andn2_b32 vcc, exec, vcc`, `s_cbranch_vccnz` 0x4318-0x4324;
    // in the first layer of the other programs `s_xor_b32 .., vcc, -1`, `s_or_b32` with the test of
    // the record's first dword, `s_and_b32 vcc, exec, ..`). Every lane that comes over that edge
    // holds 0 in the flag, so the branch takes it past the layer's code (0x5754). The registers the
    // record's loads would have written (`s_buffer_load_dwordx4 s[0:3]` 0x42d4, `.._dword s7`,
    // `.._dwordx8 s[12:19]`) hold on that edge what another path left: dwords of the buffer
    // descriptor of the layers' index table (`s_load_dwordx4 s[0:3], s[4:5], 0x960` 0x4280), a lane
    // mask (s7: `s_xor_b32` 0x37bc; s6 or s9 in the second layer of 4e69dc8770bf27fc,
    // a73284b60aa303ed, 52ab310c43b9f99c: the masks of the first layer's own test). The layer's
    // code reads them (`s_cmp_eq_u32 s1, 0` 0x5354 is reached only from the flag's -1), and from
    // the branch's target no path reads them before it writes them (walked over every path of the
    // code, with the next layer's flag 0 again where its index is negative). The lowering's own
    // walk (`Lower::live_edges`) takes the join's value for read in the layer's code, behind the
    // flag's test, which it cannot decide on that edge; before it, the value on such an edge became
    // 0, read by no lane either. Each entry names the edges where a value without a host form comes
    // in, with the branch's target.
    {
        0x1009'd116'6a92'7375,
        "0ae69044bfd15035 CS_RaytracingResolve_ae7b7f3c_Wrapped",
        Rules{
            .swizzle_exec = false,
            .unread = {
                // to 0x5754
                Unread{
                    .join = 0x4318,
                    .from = 0x4314,
                    .regs = {ir::Reg::s(1), ir::Reg::s(7)},
                },
            },
        },
    },
    // (the same layer code 8 bytes on)
    {
        0x49d4'2693'dffe'5a15,
        "be85f65a58656cec CS_RaytracingResolve_ae7b7f3c_Wrapped",
        Rules{
            .swizzle_exec = false,
            .unread = {
                // to 0x575c
                Unread{
                    .join = 0x4320,
                    .from = 0x431c,
                    .regs = {ir::Reg::s(1), ir::Reg::s(7)},
                },
            },
        },
    },
    // (the same layers at other offsets: the first test with the record's first dword, the
    // second as above)
    {
        0xc025'2be5'3697'3bb0,
        "4e69dc8770bf27fc CS_RaytracingResolve_ae7b7f3c_Wrapped",
        Rules{
            .swizzle_exec = false,
            .unread = {
                // to 0x4ad4
                Unread{
                    .join = 0x4020,
                    .from = 0x3fb0,
                    .regs = {ir::Reg::s(1)},
                },
                // to 0x4bf0
                Unread{
                    .join = 0x4b98,
                    .from = 0x4b18,
                    .regs = {ir::Reg::s(1), ir::Reg::s(6)},
                },
            },
        },
    },
    {
        0x3e83'7834'7ebf'd6ef,
        "a73284b60aa303ed CS_RaytracingResolve_ae7b7f3c_Wrapped",
        Rules{
            .swizzle_exec = false,
            .unread = {
                // to 0x4c4c
                Unread{
                    .join = 0x4198,
                    .from = 0x4128,
                    .regs = {ir::Reg::s(1)},
                },
                // to 0x4d68
                Unread{
                    .join = 0x4d10,
                    .from = 0x4c90,
                    .regs = {ir::Reg::s(1), ir::Reg::s(6)},
                },
            },
        },
    },
    {
        0x2888'ef21'2561'3a27,
        "f018c205b5199d39 CS_RaytracingResolve_ae7b7f3c_Wrapped",
        Rules{
            .swizzle_exec = false,
            .unread = {
                // to 0x4c1c
                Unread{
                    .join = 0x4168,
                    .from = 0x40f8,
                    .regs = {ir::Reg::s(1)},
                },
                // to 0x4d30
                Unread{
                    .join = 0x4cd8,
                    .from = 0x4c60,
                    .regs = {ir::Reg::s(1)},
                },
            },
        },
    },
    {
        0xf2e4'd715'aed9'aaa5,
        "203f78efece5bbdf CS_RaytracingResolve_b1139868_Wrapped",
        Rules{
            .swizzle_exec = false,
            .unread = {
                // to 0x4694
                Unread{
                    .join = 0x3be0,
                    .from = 0x3b70,
                    .regs = {ir::Reg::s(1)},
                },
                // to 0x47b0
                Unread{
                    .join = 0x4758,
                    .from = 0x4754,
                    .regs = {ir::Reg::s(1)},
                },
            },
        },
    },
    {
        0x3c89'2f75'2a0e'c7b1,
        "52ab310c43b9f99c CS_RaytracingResolve_b1139868_Wrapped",
        Rules{
            .swizzle_exec = false,
            .unread = {
                // to 0x47d4
                Unread{
                    .join = 0x3d20,
                    .from = 0x3cb0,
                    .regs = {ir::Reg::s(1)},
                },
                // to 0x48e8
                Unread{
                    .join = 0x4890,
                    .from = 0x4818,
                    .regs = {ir::Reg::s(1), ir::Reg::s(9)},
                },
            },
        },
    },
    {
        0xa9b1'6f07'd49b'0865,
        "a1266cc7391ae0d6 CS_RaytracingResolve_b1139868_Wrapped",
        Rules{
            .swizzle_exec = false,
            .unread = {
                // to 0x47e4
                Unread{
                    .join = 0x3d30,
                    .from = 0x3cc0,
                    .regs = {ir::Reg::s(1)},
                },
                // to 0x4900
                Unread{
                    .join = 0x48a8,
                    .from = 0x48a4,
                    .regs = {ir::Reg::s(1)},
                },
            },
        },
    },
    // (the layer test without the index: `s_andn2_b32 vcc, exec, s47` 0x271c skips the record's
    // loads with the flag v21 at 0; s12 holds a dword of a texture descriptor loaded at 0x25ec or
    // 0x2470 there, or a mask, and the layer reads it at 0x2870)
    {
        0x21f4'14fc'a24d'aada,
        "3d10c5ac254b9a3d CS_RaytracingResolve_b1139868_Wrapped",
        Rules{
            .swizzle_exec = false,
            .unread = {
                // to 0x2d14
                Unread{
                    .join = 0x2780,
                    .from = 0x277c,
                    .regs = {ir::Reg::s(12)},
                },
            },
        },
    },
    // CS_PrescalarizeLightLoop: per pixel a bit mask per depth bin, an array of 12 dwords in
    // v3..v14, filled in the loop 0x2c8-0x484 over the bins v28 = v21 .. v19, both clamped to 0 ..
    // 11 (`v_med3_u32 .., 0, 11` 0x234, 0x23c), through `v_movrels_b32 v31, v3` (0x434) and
    // `v_movreld_b32 v3, v29` (0x464) with M0 = v28 (a waterfall over the lanes' values,
    // 0x420-0x43c, 0x450-0x46c). The block before the loops (0xe4) clears the array with a copy of
    // 16 registers, `v_mov_b32` v3..v18 from s0..s15 (0x1ac-0x1f8), of which s0..s11 are 0:
    // v15..v18 take s12..s15, the first four dwords of the UAV descriptor loaded at 0xa0 (address
    // and format). The translation names every VGPR from v3 up as the moves' operands, M0 being a
    // number it does not bound, so those dwords reach the moves' reads through the outer loop's
    // join (0x280). The console's M0 is at most 11: the moves read and write v3..v14 only, and
    // v15..v18 are next written at 0x4b4-0x4cc, before anything reads them. (The value at that edge
    // was 0 before the lowering looked at edges, and no lane read it.)
    {
        0x7dbc'0571'bb32'c1b7,
        "11eeb27c2d15980d CS_PrescalarizeLightLoop_68be7063_Wrapped",
        Rules{
            .swizzle_exec = false,
            .unread = {Unread{
                .join = 0x280,
                .from = 0xe4,
                .regs = {ir::Reg::v(15), ir::Reg::v(16), ir::Reg::v(17), ir::Reg::v(18)},
            }},
        },
    },
};

// by_hash/whole.rs
// The entries of `by_hash::WHOLE`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
inline constexpr Whole kWhole[] = {
    // CS_ShadowRenderTiledMiscCB (8 x 16 threads: one 16 x 16-pixel tile of checkerboarded
    // local-light shadows per group, two console waves). Its stripped form (deep
    // `without_skips`, the two host waves exchanging) translates but stands on an RTX 5070 Ti
    // (driver 621.24) as 16 x 16-pixel blocks in every local-light shadow (issue #391: the
    // "staircase" tiles); leaving the program out of the run (LARP_LEAVE_OUT) removes them,
    // and the plain, PPPC and CBPPPC variants left out change nothing in the same scene.
    // As the console runs it, with each thread carrying two console lanes, the wave-wide
    // values (the first lane's tile word at 0x70-0xfc, `s_bcnt1` of VCC at 0x2adc and 0x4cf8
    // deciding the extra depth samples, the flag-word epilogue at 0x54b4-0x555c) are the
    // whole console wave's with no exchange.
    {0x804b342cb4b9d1e9, Rule::LanePairs},
    // Ten more tiled shadow variants of MiscCB's kind (`CS_ShadowRenderTiledMisc*` and
    // `CS_ShadowRenderTiledCascadesAlpha*`): two or four console waves to a group, no LDS, no
    // `s_barrier`, and like MiscCB no code that moves values between lanes (no DPP rows, no
    // `v_permlanex16_b32`, `v_readlane_b32` or `v_writelane_b32`). Their wave-wide values are
    // MiscCB's kinds: the first lane's tile word, and `s_bcnt1_i32_b64` counts of the wave's
    // lanes: "some lane's sample is below 0" before the extra depth samples (`65de` 0x2aac /
    // 0x4cc0, `31d7` 0x40b4 / 0x788c, `ab54` 0x4ec4, `b4b0` 0x4214 / 0x7fc8 / 0xb840 /
    // 0xf5e0, `d7db` 0x4f84), "every lane's weights are 1.0" in the see-through ones (`31d7`
    // 0x16bc / 0x4e94, `ab54` 0x17d0, `d7db` 0x1860), and "some lane has it set" before the
    // first lane sets bit 14 of the tile's word (`ab54` 0x9c08, `d7db` 0x13308). Without the
    // rule three of them (`b4b0`, `abd7`, `d7db`) come out as approximate local waves, each
    // half-wave counting its own 32 lanes, and the other seven in MiscCB's stripped form.
    // For the three of see-through casters without PPPC (`ab54`, `31d7`, `1d44`) that form
    // stands on an RTX 4070 SUPER (Proton) as 16 x 16-pixel stair steps where their tiles
    // meet the others' (an arm against a deck, the edge of a head), gone in lane pairs
    // (#2549). All ten stay in `STRIPPED_GONE`, as MiscCB does: should lane pairs ever refuse
    // one, its stripped form keeps its marks.
    {0x65de113e23fa4fdd, Rule::LanePairs}, // CS_ShadowRenderTiledMisc
    {0x466ec41d3f9d24c0, Rule::LanePairs}, // CS_ShadowRenderTiledMiscPPPC
    {0x56f3bf2d9388e5a7, Rule::LanePairs}, // CS_ShadowRenderTiledMiscCBPPPC
    {0x31d703207b51549a, Rule::LanePairs}, // CS_ShadowRenderTiledMiscAlpha
    {0x240cb516c1af0bc3, Rule::LanePairs}, // CS_ShadowRenderTiledMiscHair
    {0x1d44a723bdebbf27, Rule::LanePairs}, // CS_ShadowRenderTiledMiscHairAlpha
    {0xb4b0427232707598, Rule::LanePairs}, // CS_ShadowRenderTiledMiscHairPPPC
    {0xabd7a22106898c66, Rule::LanePairs}, // CS_ShadowRenderTiledMiscHairAlphaPPPC
    {0xab5455fc6abb804f, Rule::LanePairs}, // CS_ShadowRenderTiledCascadesAlpha
    {0xd7db57731ada919b, Rule::LanePairs}, // CS_ShadowRenderTiledCascadesAlphaPPPC

    // CS_GenerateShadowMasks_HairOnly (8 x 8 threads: one 8 x 8-pixel tile per console wave).
    // The wave is the tile, and its 64 lanes are also 64 workers on a list:
    // - 0x7128-0x7364: six reductions over all 64 lanes (`s_or_saveexec_b64 s16, -1`, DPP
    //   rows of `v_min_f32` / `v_max_f32`, `v_permlanex16_b32`, `v_readlane_b32` of lanes 32
    //   and 0): the minimum and maximum of the tile's positions, its bounding box.
    // - 0x7368-0x75e0: lane n tests list entries n, n + 64, ... against that box (`v_mbcnt`
    //   of -1 is the lane's number, `v_cmpx_gt_u32 s26, v27`, `v_add_nc_u32 v27, 64, v27`),
    //   a loop the wave leaves together (`s_cbranch_scc1` at 0x75e0 on a mask operation).
    // - 0x1ba4, 0x1bd0, 0x27e4 ... 0x762c: `s_bcnt1_i32_b64` of masks as "some pixel of
    //   the tile" / "every pixel of the tile" choosing the path of the whole tile.
    // - 0x7720-0x7ad8: the tile's results go out through first-lane atomics
    //   (`buffer_atomic_add` at 0x782c, 0x7908, 0x7a70, `buffer_atomic_umax` at 0x78a0) with
    //   counts over the tile's lanes, and through LDS (0x79f0, 0x7ad8).
    // Each host wave on its own gives the upper four rows of the tile their own box, tested
    // by lanes 32-63 against entries 32-63 only, and two paths through one tile.
    {0x0a5ecfee6b79e13b, Rule::WaveWide},
    // CS_GenerateShadowMasks and CS_GenerateShadowMasks_Raytraced: the wave-wide values of
    // CS_GenerateShadowMasks_HairOnly (0a5ecfee6b79e13b) at other offsets (the list loop's step
    // of 64 at 0x7598 / 0x7530, the first-lane atomics from 0x77fc / 0x776c, ends at 0x7c20 /
    // 0x7b90).
    {0xbc76'c37f'9fa3'672b, Rule::WaveWide},
    {0x12b0'005a'30bc'18a9, Rule::WaveWide},
    // The tiled shadow programs (`CS_ShadowRenderTiled*_9945271c`). A thread group is one
    // tile of the tile list (8 x 16 or 16 x 16 threads: two or four console waves); the code
    // steers the filtering of a wave's block of pixels by what its 64 lanes hold together,
    // HLSL's wave operations expanded by the console compiler (addresses of the first of
    // each kind, in f133e35efed2a48a unless named; each program repeats them per cascade):
    // - "every lane's three weights are 1.0": `v_cmp_eq_f32` x 3, `s_and_b64`,
    //   `s_xor_b64 .., exec`, `s_bcnt1_i32_b64` and `s_cselect_b32 .., 0, 1` (0x19c8-0x1a34),
    //   a scalar that later opens a path for the whole wave (`s_cbranch_vccz` at 0x1eb4); in
    //   fa0bd10a35bfef3c the count is branched on at once (0x1764-0x179c);
    // - "every lane holds the first lane's value": `v_readfirstlane_b32`, `v_cmp_eq_f32`,
    //   `s_xor_b64 .., exec`, `s_bcnt1_i32_b64`, `s_cbranch_scc0` (0x38b8-0x38cc; 0x2554 in
    //   20b78ee12ecdb57d): unless they do, all the wave's lanes take the wide filter, whose
    //   result replaces the narrow one's also in the lanes that agreed (0x38d0-0x3ff8);
    // - "some lane's sample is below 0": `v_cmp_gt_f32`, `s_bcnt1_i32_b64 .., vcc`,
    //   `s_cbranch_scc0` (0x5c58-0x5c64; 0x40b8 in ce79e9eba7ae0348, 0x42ac in
    //   fa0bd10a35bfef3c) around code that every lane left in EXEC then runs;
    // - the wave's least and greatest depth ratio: `v_min_f32` / `v_max_f32` rows,
    //   `v_permlanex16_b32`, `v_readlane_b32` at lanes 32 and 0 (0x15a74-0x15b1c; 0x11118 in
    //   20b78ee12ecdb57d), compared to pick one path for the wave;
    // - "some lane has it set": `s_bcnt1_i32_b64 .., vcc` and `s_cbranch_scc0` before the
    //   wave's first lane sets bit 14 of the tile's word (0x2949c-0x2957c; 0xf7a8 in
    //   ce79e9eba7ae0348).
    // A half-wave deciding these for its 32 lanes gives the two halves of a block different
    // filters. Not every lane reaches them (pixels off the target are masked at 0x164, lanes
    // outside a cascade inside its code), and the console waves of a group branch on them
    // each for itself, so the halves cannot meet at a group barrier either.
    {0xf133e35efed2a48a, Rule::LanePairs}, // CS_ShadowRenderTiledCascadesAlphaCBPPPC
    {0x20b78ee12ecdb57d, Rule::LanePairs}, // CS_ShadowRenderTiledCascadesCBPPPC
    {0xce79e9eba7ae0348, Rule::LanePairs}, // CS_ShadowRenderTiledCascadesPPPC
    {0xfa0bd10a35bfef3c, Rule::LanePairs}, // CS_ShadowRenderTiledMiscAlphaPPPC
    // The same family without the PPPC paths: CascadesAlphaCB (922e1d0ee1e19a85) and CascadesCB
    // (be6ce5d849d51127). Like the four above: 8 x 16 threads (two console waves), each lane
    // two pixels of the tile ([v1,v0] and [v20,v0] in 922e), no LDS, no `s_barrier`, the
    // waves' only shared store the first lane's tile word. Their wave-wide values are the same
    // kinds, at the first cascade's copy (922e; be6c):
    // - "every lane's three weights are 1.0": `v_cmp_eq_f32 .., 1.0` x 3 to
    //   `s_cselect_b32 s18, 0, 1` (0x1864-0x18c8), made a mask at 0x18e8 and branched on at
    //   0x1d58 (`s_cbranch_vccz`); be6c, like 20b78ee12ecdb57d, has none;
    // - "every lane holds the first lane's value": 0x3620-0x3634, the wide filter after it
    //   0x3638-0x3d60 (only the shadow factor; the colour comes after, 0x3ddc-0x3dec);
    //   0x2420-0x2434 and 0x2438-0x2b48;
    // - "some lane's sample is below 0": 0x59a0-0x59ac; 0x47f0-0x47fc;
    // - the wave's least and greatest depth ratio: 0xace8-0xad98 (`v_readlane_b32` at lanes 32
    //   and 0, 0xad28-0xad90); 0x8980-0x8a30. It decides whether the second pixel's filter
    //   (0xae9c-0x14ac8) runs;
    // - "some lane has it set" before the first lane sets bit 14 of the tile's word:
    //   0x14ae0-0x14b14, the store at 0x14bc0; 0x11540-0x11574, 0x11620.
    // Their other first-lane reads are of the tile's record (0x58-0x120 in both), of the
    // tile's flag loaded at the tile's scalar coordinates (0xae20-0xae84; 0x8ab8-0x8b1c) and
    // of values made of scalars (0x268, 0x670, 0x3d84; be6c 0x64c, 0x1380, 0x13a4, 0x1de0).
    {0x922e1d0ee1e19a85, Rule::LanePairs}, // CS_ShadowRenderTiledCascadesAlphaCB
    {0xbe6ce5d849d51127, Rule::LanePairs}, // CS_ShadowRenderTiledCascadesCB
    // CS_ProjDecalResolve_Vectorized (64 x 1 x 1: an 8 x 8 pixel tile). 0x398: s80 is the
    // number of lanes inside the target (`s_bcnt1_i32_b64` of EXEC after the bounds test).
    // Each round of the decal loop (0x1c30) takes the lowest decal of every lane's own mask
    // and asks whether the whole tile is on one decal: 0x1c3c-0x1c54 read the first lane's
    // decal number (`s_ff1_i32_b64`, `v_readlane_b32`), 0x1c5c-0x1c68 count the lanes that
    // hold the same, and 0x1c6c-0x1c78 make "all the same" (count == s80) and "not" into the
    // masks s[66:67] and s[70:71]. Every sample of the decal's textures goes by them
    // (`s_andn2_b64 vcc, exec, s[70:71]`, `s_cbranch_vccnz`): `image_sample` with the tile's
    // derivatives when the tile is on one decal, `image_sample_l` at the level
    // `v_cndmask_b32 .., 0, -1.0, s[66:67]` gives when it is not. Half a tile on one decal
    // is no tile on one decal.
    {0xc4183d3cbee28e8e, Rule::ConsoleBranches},
    // CS_ProjDecalResolve_Scalarized (64 x 1 x 1). The whole tile goes by its first lane's
    // records: 0x1a38-0x1a98 read v8, v11 and v9 (a loaded word and two bit fields of the
    // pixel's own) at the first lane inside the target (`s_ff1_i32_b64` of EXEC,
    // `v_readlane_b32`), and the scalar loads that serve every lane are indexed with them
    // (table offsets 0x5c0 s63 and 0x5c s9); 0x3a0 counts the lanes inside the target
    // (s62) and each round of the decal loop (0x1c98) compares it with the count of lanes
    // still there (0x1ca8-0x1ccc) for the same two masks as the vectorized program. The
    // upper half-wave's first lane is lane 32, another pixel with other data.
    {0xe4a9f58e3acfcf7b, Rule::ConsoleBranches},
    // CS_GatherDensityAreaForReadBack (4 x 4 x 4). Each step of the march (0x5e8-0x13e4, left
    // when no lane is still marching: SCC of `s_andn2_b64 s[78:79]`) ORs the two words of
    // light bits the lanes loaded for their own cells over the wave (0xe20, 0x10d4: DPP ORs,
    // `v_permlanex16`, `v_readlane` 32 and 0) and walks the bits of the OR (0xe90, 0x1140):
    // every lane in EXEC adds every light of the walk to its sums (v17-v19), whether its own
    // word has that bit or not. A half-wave's OR leaves out the lights only the other half
    // has.
    {0x136986812880cead, Rule::ConsoleBranches},
    // CS_GenerateShaderBinOffsets (64 x 1 x 1). Thread t holds bin 64 g + t and its two
    // counts. 0x88, 0x100: their exclusive prefix sums over the 64 lanes (DPP row sums,
    // `v_permlanex16`, `v_readlane` 31 into lanes 32-63). 0x190-0x3cc: lane 63 alone
    // (`v_cmpx_eq_u32 exec, 63` of the lane number) adds the wave's totals, its prefix plus
    // its count, to two counters (`buffer_atomic_add`, 0x224 and 0x33c); 0x3d4 and 0x3f4 give
    // what the counters held to every lane (`v_readlane_b32 .., 63`), and a bin's offset is
    // that plus its prefix. A lower half-wave has no lane 63, and an upper one's prefixes and
    // totals leave out the lower half's counts.
    {0x8dd8d739047fe557, Rule::ConsoleBranches},
    // CS_GatherDiffusion (4 x 4 x 4, one voxel a lane). As the density program: 0xc5c ORs the
    // lanes' word masks over the wave and 0xcf8, once per word (0xce8-0xfb0), their light
    // bits; the walk at 0xd70 adds each light of the OR to the sums (v14, v18) of every lane
    // in EXEC.
    {0xce2378e5e8711aad, Rule::ConsoleBranches},
    // ptfx_CS_lightAtlas_Sprite (64 x 1 x 1). Wave-wide values: the minimum and maximum of the
    // lanes' z-bin bounds (0x36a0, 0x36f8: `WaveActiveMin` / `Max` expanded, into s62 and s10)
    // give the words of the light mask to walk (0x3754-0x3764) and, per word, the bits inside
    // the bounds (0x3938-0x3964); the OR of the lanes' mask words (0x38dc) ANDed with those
    // bits is walked bit by bit (0x3978-0x6124), each lane working at its own bits
    // (0x3990-0x3998). The minimum, maximum and OR are used as data, so each must be the
    // console wave's: both host waves give theirs where every thread stands (the skips at
    // 0x1cc, 0x24c, 0x33c, 0x13b4, 0x352c, 0x377c and the branches at 0x3970 and 0x612c taken
    // by the console wave). The skip at 0x377c is kept: the word loop 0x3898-0x612c is left
    // only by `v_cmp_eq_u32 vcc, s65, v66; s_cbranch_vccz 0x3898` (0x6128), which needs a lane
    // in EXEC. The other first-lane reads are of values made of scalars (light records read
    // with `s_buffer_load`, squared, normalised and converted in VGPRs: 0x35b8, 0x3824-0x3854,
    // 0x38a0, 0x3960, 0x3980, 0x3ab0-0x3b00, 0x401c, 0x414c, 0x4168).
    {0x2561'af95'77c4'7289, Rule::WaveWideMade},
    // CS_DeferredFallbacksAlpha_SkyProbe (8 x 8 x 1). Wave-wide values: the OR over the wave of
    // the lanes' probe-mask words (0x1ff0 and 0x2d38: `WaveActiveBitOr` expanded, over the word
    // loop s59 = 0, 1), whose set bits the wave walks (0x2068-0x2324, 0x2db0-0x3054) with every
    // lane in EXEC blending each probe whether or not its own word has the bit. A lane's
    // result depends on the words of all 64 lanes of its tile: the two host waves OR their
    // halves' words where every thread stands. The other first-lane reads in the loops are of
    // values made of scalars (0x205c, 0x2078, 0x2114, 0x2154, 0x226c and the second copy's).
    {0xb795'3a05'b189'dfc1, Rule::WaveWideMade},
    // CS_DeferredFallback_Fallback (8 x 8 x 1: one console wave, one 8 x 8-pixel tile). As
    // CS_DeferredFallbacksAlpha_SkyProbe: twice (word loop s67 = 0, 1, `s_cmp_eq_u32 s67, 2` at
    // 0x313c; again at 0x3b30-0x3e5c, `s_cmp_eq_u32 s38, 2` at 0x3e5c) each lane loads its
    // probe-cell word (`image_load` of a 3D mask, 0x2df8 / 0x3b30), the wave ORs them
    // (0x2e08-0x2e50 / 0x3b40-0x3b88: `s_or_saveexec_b64 .., -1`, DPP `v_or_b32` rows,
    // `v_permlanex16_b32`, `v_readlane_b32` of lanes 32 and 0) and walks the OR's bits
    // (`s_ff1_i32_b32` 0x2e9c / 0x3bcc, `s_xor_b32` with the bit, until one is left: 0x3128 /
    // 0x3e48) with every lane in EXEC blending each probe: no lane tests its own bit. A
    // half-wave's OR blends the upper four rows of a tile with other probes than the lower four.
    // The walks stand behind per-lane skips (0x2d64, 0x2d90; 0x3a9c, 0x3ac8). The other
    // first-lane reads in the loops are of values made of scalars (0x2e74, 0x2f2c, 0x2f64). Its
    // only end is at 0x59a0.
    {0x40bc'5fd0'52ac'fdf4, Rule::WaveWideMade},
    // CS_DeferredFallback_BVH and _Voxels: the same code at other offsets (BVH: ORs at 0x2e40 and
    // 0x3b78, walks to 0x3160 / 0x3e80, word loops to 0x3174 / 0x3e94, end 0x59d8; Voxels: ORs at
    // 0x2e48 and 0x3b80, walks to 0x3168 / 0x3e88, word loops to 0x317c / 0x3e9c, end 0x59e0).
    {0xf8f7'1293'0c60'6707, Rule::WaveWideMade},
    {0x294e'7cdd'91eb'd1f1, Rule::WaveWideMade},
    // CS_Gather (8 x 8 x 1). The OR over the wave of the lanes' word masks (3D `image_load` 0x2530,
    // OR 0x253c-0x2584) gives the words to visit (`s_ff1_i32_b32` 0x25ac to 31 - `s_flbit` 0x25a8;
    // the word loop 0x25d0-0x2af8, `s_add_i32 s43, s43, 1`, at most 32 rounds); per word the OR of
    // the lanes' cell words (0x25e0, 0x25ec-0x2634) is walked bit by bit (0x2658-0x2aec, until one
    // bit is left: at most 32 rounds) with every lane in EXEC weighing each probe. The wave's
    // minimum and maximum bin (0x4e70, 0x4ec4) bound a word loop over own bits (0x4f90-). Its only
    // end is at 0x7380, after the last exchange (0x5068).
    {0xb271'1644'ca55'66cc, Rule::WaveWide},
    // CS_Gather_Reference: the same walks (word ORs at 0x23b4, cell ORs at 0x2464, bit walk to
    // 0x2960, word loop to 0x2970); its only end is at 0x75c8.
    {0x0903'8027'4598'5664, Rule::WaveWide},
    // CS_ResolveVBuffer_Voxels (8 x 8 x 1). Two probe walks as CS_DeferredFallback_*: 3D cell words
    // (0x41a0 / 0x4f18) ORed over the wave (0x41ac / 0x4f24), walked bit by bit (0x423c-0x44c8 /
    // 0x4fbc-0x5238) with every lane in EXEC weighing each probe, in word loops of two rounds
    // (`s_cmp_eq_u32 s51, 2` 0x44dc, `s41, 2` 0x524c). The light loop before them (OR 0x174c, eight
    // rounds to 0x30ac) tests each lane's own bit (0x17dc-0x17e0). Its only end is at 0x655c.
    {0xa893'b565'f109'94b2, Rule::WaveWide},
    // CS_ClusterLightsWorldSpace (4 x 4 x 4). The wave is used as 64 workers: lane n tests
    // light base + n against the bounds of the group's 4 x 4 x 4 block, built from the first
    // lane's position (0x181c-0x1824, 0x237c-0x2384); the lanes' answers are read as one
    // 64-bit number (0x1a34, 0x2594: s26 the lower 32 lanes', s27 the upper 32 lanes'), and
    // every lane then tests each light that number names against its own cluster. A host wave
    // on its own would see only the 32 lights its own lanes tested: both halves give their 32
    // bits where every thread stands, and the first lane's position comes from the half that
    // holds it. The block's extents (0x100, 0x258, 0x3a8, 0x18a8, 0x2408) and each light's
    // record (0x1af8-0x1f70, 0x2658-0x2ad0) are made of scalars.
    {0xd3e5'b737'ea7c'c150, Rule::WaveWideMade},
    // CS_ClusterLightsWorldSpaceIntensityBased: the code of CS_ClusterLightsWorldSpace
    // (d3e5b737ea7cc150), instruction for instruction at the same offsets.
    {0x55d2'bce9'1ec9'abcc, Rule::WaveWideMade},
    // CS_IrradianceCache_Shade (64 x 1 x 1: one console wave per group, one lane per texel of
    // a probe's 8 x 8 map). Offsets are this program's.
    // - Volume loops (wave OR at 0xa668, 0xb410, 0xded8, 0xec08, 0x11b80, 0x12880; each inside
    //   a loop over two z layers, `s_cmp_eq_u32 s60, 2` at 0xa994): the OR over the wave of the
    //   lanes' cell masks (`image_load` per lane at 0xa658; `s_or_saveexec_b64 s12, -1`, DPP
    //   `v_or_b32` rows, `v_permlanex16_b32`, `v_readlane_b32 ... 32` and `... 0`, 0xa668-0xa6b4),
    //   whose bits the wave then walks (`v_readfirstlane_b32 s44, v70` 0xa6f0, `s_ff1_i32_b32`
    //   0xa6f4, `s_xor_b32 s12, s20, s44` 0xa8d0, until one bit is left, 0xa980-0xa98c) with
    //   EVERY lane in EXEC weighing every volume found: there is no test of the lane's own bit,
    //   so a lane's result depends on the other lanes' cells. The OR is taken where only the
    //   lanes inside the volume grid run: `s_cbranch_execz` at 0x868, 0xa4c, 0xa5b0, 0xa5dc
    //   (and the branches at 0xc1c, 0x1bbc, 0x9c00, 0x9db0 between them).
    // - Light loops (wave OR at 0x71f8, 0xc398, 0xfb64; eight rounds, `s_cmp_eq_u32 s83, 8` at
    //   0x92e4): each lane works only at its own bits (`v_and_b32 v66, s77, v65`,
    //   `v_cmpx_ne_u32` 0x728c-0x7290), but they stand inside the regions above.
    // On the console the wave stands at each OR as long as one lane is in it, so the OR has the
    // whole wave's bits. Here the 35 branches around these places (0x868 ... 0x12804) are
    // taken by the whole console wave: both host waves vote, walk the region together (lanes
    // outside EXEC under their guard, as on the console), and exchange the OR and the loop's
    // first-lane reads. Among them the `s_cbranch_vccnz` at 0x9f4, around no OR: its region
    // holds the first-lane read (`v_readfirstlane_b32 s18, v18`, 0xa24) of the scalar the
    // branch at 0x5ff4 goes by (parked in v113 lane 11, back at 0x5fe4), whose region holds
    // the branch at 0x713c. Every loop with an exchange in it is bounded by
    // its code, whatever the data: 2 or 8 rounds outside, and inside, a walk over the bits of a
    // 32-bit OR that stops when one bit is left (33 rounds at most, even for a zero). No lane
    // ends before the last exchange (the program's only ends are at 0x14df0 and 0x14e60, after
    // the last meeting at 0x14de8).
    {0xa53a'7977'fe76'2268, Rule::WaveWide},
    // CS_IrradianceCache_ShadeSecondary: the same code at other offsets (volume ORs at 0x8c20,
    // 0x99b0, 0xc478, 0xd1a8, 0xffd8, 0x10cd8; light ORs at 0x5a34, 0xa94c, 0xe0f0; loops
    // bounded as in Shade: `s_cmp_eq_u32 ..., 2` and `..., 8`, bit walks of 32-bit ORs), 34
    // branches taken by the wave (0x834 ... 0x10c5c): Shade's, but for the `s_cbranch_vccnz`
    // at 0x9f4. Its only end is at 0x13164.
    {0xbe14'e72d'8636'2031, Rule::WaveWide},
    // CS_Tiling_Generate_Opaque (64 x 1 x 1: one 8 x 8 half-resolution tile per console wave).
    // Wave-wide values:
    // - The class loop (0x1e0-0x4cc) over up to four gather4 samples (0x1c4): a lane whose
    //   class & 12 is 4 writes LDS[0] (0x488) and every other lane still in the loop reads it
    //   (0x49c), so the tile stops at the first round in which any of its lanes found that
    //   class. The wave leaves when no lane is still in the loop (0x4b8-0x4bc: SCC of
    //   `s_andn2_b64 s[4:5], s[4:5], exec`) or after four rounds (0x4c4-0x4cc). LDS[0] needs
    //   both host waves at the barriers around 0x488 and 0x49c in every round, and a host wave
    //   leaving on its own lanes alone (none of its 32 left in the loop) would stand at the
    //   barriers after the loop while the other is still at those, and the two would come to
    //   the exchanges after it (0x4f8 on, the tile's appends) having passed different numbers.
    // - The branches around the loop and LDS[1] (set at 0x198, read at 0x4dc): "some lane of
    //   the tile in bounds" (0x98) and "some lane gathered a value that is not 0 and has bit 2
    //   clear" (0xe4-0x184). A half-wave with none would skip the barriers the other half
    //   stands at.
    // The tile's appends (0x530-0x680 at table+0x80, 0x73c-0x7fc at table+0x140 by LDS[0],
    // read at 0x758) are made by lane 0 alone (EXEC at 0x4f4: VCC of 0x28, lane 0, with LDS[1]
    // set), with counts of 1, 2, 4, 8, 1 and 4, their returns given to the wave by
    // `v_readfirstlane_b32`. ConsoleBranches and not WaveWide: only with its rules is the
    // loop's last block (0x470-0x4bc) taken as reached by the lanes still in the loop after the
    // first round, so that the exit at 0x4bc becomes one the wave takes. The only loop is
    // bounded by its code, whatever the data: four rounds (s8 from 0 at 0x194, `s_cmp_gt_i32
    // s8, 3` at 0x4c8). The program's only end is at 0x960, after the last exchange.
    {0x2cc4'c197'ee29'e291, Rule::ConsoleBranches},
    // TV_Tiled_LocalLights (8 x 8 x 1: one console wave, one 8 x 8-pixel tile). Wave-wide
    // values: the tile's sums over all 64 lanes (0x580-0x700 and 0x4c80-0x4d14: DPP rows of
    // `v_add_f32`, `v_permlanex16_b32`, `v_readlane_b32` of lanes 32 and 0). The skip at
    // 0x4d24 is kept: EXEC there is s[74:75] (0x520-0x558), the lane whose x and y are the bytes
    // of the tile's max word LDS[0], so at most one lane. A wave without it skips 0x4d28-0x4e2c
    // as the console's does; otherwise that lane alone runs it, and the `v_readfirstlane_b32` at
    // 0x4d94 / 0x4d98 reads it. In the forms that leave skips out, a wave with no lane walked
    // the loop 0x4dd8-0x4e2c, whose exit test at 0x4e04 lies behind the `s_cbranch_execz` at
    // 0x4de4, to the iteration limit and left the program before its stores at 0x5774-0x578c.
    // A wave with no lane at the skip at 0x2ea4 would go round the light loop 0x2f50-0x48c4 the
    // same way: its only exit, `s_cbranch_vccz` at 0x48c4, needs a lane in EXEC.
    {0x6f22'5b64'1c5b'0708, Rule::WaveWide},
    // TV_GenerateTiles (8 x 8 x 1: one lane per water tile). Its wave-wide values are the two
    // reservations of its tile lists alone: 0x6a8-0x700 (tiles with no local light, the count at
    // byte 0 of the record buffer) and 0x70c-0x76c (the others, the count at byte 32): the first
    // lane of the list's lanes adds their number (`s_bcnt1_i32_b64`, `buffer_atomic_add`), every
    // lane takes that base (`v_readfirstlane_b32`) plus its own place among them (`v_mbcnt`), and
    // stores its tile there (0x794). The first-lane read at 0x1a0 is of a value made of scalars.
    // Its first form, with the lane masks and the base exchanged between the two host waves
    // behind the per-lane cluster loop 0x288-0x694, lost tiles on native Windows D3D12:
    // the transmission target was black in blocks of 8 x 4 tiles on
    // this program's group grid, one host wave's tiles of one list, differing from frame to
    // frame. Under vkd3d-proton the same form lost none.
    {0x1aa2'47ed'3653'b616, Rule::LocalWaves},
};

// by_hash/idle_lds_reads.rs
// The entries of `by_hash::IDLE_LDS_READS`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
inline constexpr u64 kIdleLdsReads[] = {
    // - CS_ScanMip0-3: the lanes with an odd x or y at the reads of the 2 x 2 reduction
    //   (0x3d4-0x43c in ScanMip0, 0x338-0x398 in ScanMip1-3; the addresses are made under the
    //   same mask: v19 at 0x424 of ScanMip0 still holds a gathered texel in the other lanes),
    //   three of four lanes at the second reduction (0x510-0x550 / 0x464-0x4ac), and every
    //   lane but thread 0 at 0x5dc / 0x534.
    // - CS_TemporalResolve2_Opaque_FrameStatistics: the lanes without work (s6 at 0x520) at the
    //   reads of the 8 x 8 cache (0x67c-0xb5c), and every lane but thread 0 at 0x1fc0.
    // - CS_GenerateShadowMasks_HairOnly: the read at 0x7ad8, which the wave-wide branches keep
    //   under EXEC as a guard; CS_GenerateShadowMasks / _Raytraced: the same read at 0x7aa8 /
    //   0x7a18.
    // - CS_Tiling_Generate_Opaque: in the class loop the read of LDS[0] at 0x49c by the lanes
    //   that are not in it (their address register holds a gathered value's bits), and every
    //   lane but thread 0 at the read at 0x758 behind it.
    0x3c196d81eca7ff15, // CS_ScanMip0
    0xacf14a70f37fb012, // CS_ScanMip1
    0xf79824724d8e2daf, // CS_ScanMip2
    0xf0aa2b1e79275592, // CS_ScanMip3
    0x71883e40620a567a, // CS_TemporalResolve2_Opaque_FrameStatistics
    0x0a5ecfee6b79e13b, // CS_GenerateShadowMasks_HairOnly
    0xbc76c37f9fa3672b, // CS_GenerateShadowMasks
    0x12b0005a30bc18a9, // CS_GenerateShadowMasks_Raytraced
    0x2cc4c197ee29e291, // CS_Tiling_Generate_Opaque
    // - CS_DensityShadowMapMips: three reductions through LDS, each under an EXEC that a
    //   `v_cmpx_eq_u32` on the lane's coordinate bits narrows in front of an `s_cbranch_execz`
    //   the translation leaves out (0xf4 / 0xf8 with the reads 0x11c-0x188, 0x1e4 / 0x1e8 with
    //   0x22c-0x254, 0x2cc / 0x2d0 with 0x318-0x348); the address registers are made under the
    //   same mask, and a lane outside it holds a float's bits there: an NVIDIA card with its
    //   shader error reporting on stops the program at such a read ("Out-Of-Range Address").
    0x5b2ce592c3a5dd09, // CS_DensityShadowMapMips
    // - CS_TV_Tiled and TV_Tiled_LocalLights: the read of the tile's max and min words (LDS[0]
    //   and LDS[1], 0x4c4 / 0x4e4) by the lanes that `v_cmpx_eq_u32 exec, 0, v14` and the
    //   `s_andn2_b64` after it (0x454-0x470 / 0x468-0x490) take out of EXEC: v22, the address
    //   register, is set to 0 under that EXEC (0x4ac / 0x4d4), and a lane outside it still holds
    //   a gathered texel's bits there (`image_gather4_lz v[20:23]`, 0xe8 / 0xf8).
    0x5dc3b25986622949, // CS_TV_Tiled
    0x6f225b641c5b0708, // TV_Tiled_LocalLights
    // The other programs that read LDS in a form with skips or early-outs left out and have no
    // replacement shader: the same holds for each (every `ds_read` behind a branch left out is
    // reached by the lanes the console kept from it), the places not listed one by one.
    0x03e3e26783a5799b, // CS_RayBudgeting_Cull_RayBinning
    0x119ee96f602f1668, // CS_MergeQuads
    0x55679a0547649d0b, // CS_Tree_BatchCull
    0x647443e8b7b68415, // CS_GeneratePowerOfTwoMips
    0x7168dd781ca7efb9, // CS_RayPrePass_Opaque_SSR
    0x78c04f8d197a2904, // CS_AmbientMapSkyClassified32
    0x7c4002c5baa28f33, // CS_GenerateNonPowerOfTwoAlongYMips
    0x89d08e561897d4e5, // CS_Tree_BatchCull_ImposterOnly
    0xd2b169b82f67ec5b, // CS_RayPrePass_Alpha
    0xdd411d22d78b3625, // CS_GenerateRayBins
    0xdf3cf10a274e26ca, // CS_Emit_Static_Cylinder
    0xe24dff38794241ab, // CS_AmbientMapSkyClassified16
    0xeae3498e6553afa8, // CS_CalcRasterClassificationListCounts
    0xe798cc38df9dabc0, // CS_LightMapPropagate
    0xf8f50ab85e7b10bb, // CS_DrawBatch
};

// by_hash/alike.rs
// The entries of `by_hash::ALIKE`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
inline constexpr u64 kAlike[] = {
    // CS_IrradianceCache_IntegrateIrradianceSH (64 x 1 x 1, one lane per sample of the probe's
    // 8 x 8 map). Every `v_readfirstlane_b32` reads the probe's own data, the same in every
    // lane: reciprocals of scalars (0xf4-0xfc), records loaded at an index made of scalars
    // (`v_mov_b32 v18, s0` + `buffer_load_format_x` 0x524-0x534; 0x7d8-0x7e8), the probe's
    // position (0x290-0x298), the direction to each neighbour (0x998-0xac0), and the address
    // made of the de-ringing loop's counter v45 (0x2b88, 0x2b8c, 0x2cb0). The branches around
    // them test masks made of scalars (`s_cselect_b64 s, exec, 0` of an `s_cmp`, 0x544, 0x714-
    // 0x7b8; `v_cmp_le_f32 s2, s39, 0` 0x2858) or the exchanged minimum (0x2aec, 0x2c84) and the
    // loop counter (`v_cmp_lt_i32 vcc, 5, v37` 0x2c8c: the de-ringing loop runs six rounds at
    // most, two group barriers each).
    0x0a5d'4f90'47b3'dce4,
    // CS_IrradianceCache_Shade and _ShadeSecondary ([`WHOLE`]): reciprocals and records of the
    // probe read through `v_readfirstlane_b32` in the first block (Shade 0x128-0x32c), and the
    // scalar branches inside the wave-wide regions (the walks over the ORs' bits) which the
    // wave takes together and around which the halves meet.
    0xa53a'7977'fe76'2268,
    0xbe14'e72d'8636'2031,
};

// by_hash/half_wave_lds.rs
// The entries of `by_hash::HALF_WAVE_LDS`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
inline constexpr u64 kHalfWaveLds[] = {
    // CS_IrradianceCache_IntegrateIrradianceSH: the 64 lanes' SH terms are summed through LDS
    // without a barrier. Every lane writes its terms at 0x1114-0x1144 to four arrays indexed by the
    // lane (byte offsets 8n, 0x200 + 16n, 0x600 + 16n, 0xa00 + 16n: v47, v55, v9, v11). Then five
    // rounds, each one block entered by the lanes below K (`v_cmpx_gt_u32 vcc, K, v0` and
    // `s_cbranch_execz`: K = 32, 16, 8, 4, 2 with the branches at 0x1158, 0x157c, 0x19b8, 0x1df4,
    // 0x2230), and lane 0 last (`v_cmp_eq_u32 s0, 0, v0` 0x2664, reads only, 0x26f8-0x2760): lane n
    // reads its own slots and lane n + K's (`v_add_nc_u32 v12, 16, v0` 0x1580 and the addresses
    // made of it) and writes its own. Every lane of a round is below 32: one host wave. A round
    // needs no order between its lanes (lane n writes only slot n, which no other lane of the round
    // reads: they read slots m and m + K >= K), and the halves meet between rounds, so each round
    // reads what the round before wrote.
    0x0a5d'4f90'47b3'dce4,
};

// by_hash/batched_lane_reads.rs
// The entries of `by_hash::BATCHED_LANE_READS`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
inline constexpr u64 kBatchedLaneReads[] = {
    // CS_IrradianceCache_IntegrateIrradianceSH: 27 x `v_readlane_b32 s, v, 0` at 0x2878-0x2a3c,
    // lane 0's sums of the SH terms for every lane: 2 barriers instead of 54.
    0x0a5d'4f90'47b3'dce4,
};

// by_hash/counted_views.rs
// The entries of `by_hash::COUNTED_VIEWS`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
inline constexpr u64 kCountedViews[] = {
    // ShallowWaterSim CS_MinTimestepReduce: before anything it loads the view at table +0 (its
    // used-resource entry: SRV, stride 16, 4 dwords) into s[0:3] (0x28), compares dword 2 with 0
    // (0x34) and ends the program when they are equal (0x38); no other instruction reads that
    // view. The rest takes the minimum of four texels a thread of the image at table +0x20 over
    // the 16 x 16 group through LDS and stores it to one texel of the image at table +0x40.
    0xceb5'eb68'cd99'cb07,
};

// by_hash/chosen_samplers.rs
// The entries of `by_hash::CHOSEN_SAMPLERS`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
inline constexpr u64 kChosenSamplers[] = {
    // What the console code does (PS_TexturedDeferred 006267451f43e7de): `s_buffer_load_dword s0`
    // of a constant (0x214), `s_cmp_lg_u32 s0, 1.0` (0x238), `s_cbranch_scc1` (0x23c); with the
    // constant 1.0 the arm at 0x240 sets s0 = 0x92 (clamp to the last texel on x, y and z), else the
    // one at 0x248 sets s0 = 0 (wrap); after the join (0x250) `s_mov_b32` sets s1..s3 = 0x00c00000,
    // 0x18500000, 0, and the `image_sample` at 0x26c reads s[0:3] as its sampler. A scalar branch:
    // the whole wave samples with one of the two. The places in each entry: the branch, then the
    // sample that reads the joined sampler, where the arms hold nothing else (the compare with 1.0
    // comes earlier at some: 4336a35992d1fa4b 0x324 for 0x3dc, 17cb5f1075a00ef9 0x4b4 for 0x73c,
    // e2f95452ecaeb5e6 0x25c for 0x350). The programs choose more samplers so with each arm loading
    // the texture's descriptor too (006267451f43e7de 0x69c -> 0x6dc, 0x14c4 -> 0x1504): 101 places
    // in the 40.
    0x925d917ce78662eb, // MST_DS_CascadeShadows_PNTriTexture (0x1800 -> 0x182c)
    0xefce39ec51c443c0, // MST_DS_TerrainTransform (0x15b4 -> 0x15e8)
    0xf4fd42dc10ebd74d, // MST_DS_TerrainTransform (0x15b4 -> 0x15e8)
    0x028198219db43888, // PS_MirrorReflectionTexturedDeferred (0x2e8 -> 0x318)
    0x386771306a526f9e, // PS_MirrorReflectionTexturedDeferred (0x23c -> 0x26c)
    0x433fb2aeec8a63f2, // PS_MirrorReflectionTexturedDeferred (0x270 -> 0x29c)
    0x4909ccd69ef29ded, // PS_MirrorReflectionTexturedDeferred (0x344 -> 0x374)
    0x6c3a24ab3406c760, // PS_MirrorReflectionTexturedDeferred (0x26c -> 0x2a8)
    0x95d14fac2a5b5840, // PS_MirrorReflectionTexturedDeferred (0x23c -> 0x26c)
    0xcbfeba8fce1dd1ae, // PS_MirrorReflectionTexturedDeferred (0x23c -> 0x268)
    0x023e53b08ce01357, // PS_PuddleDetect (0x1dc -> 0x210)
    0x5a94c88f2ee40bc8, // PS_PuddleDetect (0x208 -> 0x244)
    0x86c214405bf22736, // PS_PuddleDetect (0x1f0 -> 0x218, 0xe40 -> 0xe70)
    0xa7dc32bf2185e215, // PS_PuddleDetect (0x214 -> 0x248, 0xe24 -> 0xe58)
    0xbc78a82ba2382a71, // PS_PuddleDetect (0x1f0 -> 0x218, 0xe40 -> 0xe70)
    0xd54ba0ff001dabdd, // PS_PuddleDetect (0x210 -> 0x24c)
    0x006267451f43e7de, // PS_TexturedDeferred (0x23c -> 0x26c)
    0x103ee468bb36e9f7, // PS_TexturedDeferred (0x2e8 -> 0x318)
    0x45fa76191e66c3ce, // PS_TexturedDeferred (0x23c -> 0x26c)
    0x481ab63a1473061d, // PS_TexturedDeferred (0x344 -> 0x374)
    0x54fac5d3e86f9aa3, // PS_TexturedDeferred (0x26c -> 0x2a8)
    0x70b1e733c912c8e9, // PS_TexturedDeferred (0x344 -> 0x374)
    0x7da1402abc1d4af4, // PS_TexturedDeferred (0x23c -> 0x268)
    0x91321f9948435001, // PS_TexturedDeferred (0x270 -> 0x29c)
    0xce86cdeea9f1b2c7, // PS_TexturedDeferred (0x23c -> 0x26c)
    0xf70d4e2a8eb354a6, // PS_TexturedDeferred (0x2e8 -> 0x318)
    0x17cb5f1075a00ef9, // PS_TexturedLit_8 (0x378 -> 0x3a0, 0x73c -> 0x768, 0xe34 -> 0xe68)
    0x5ff5fd0611b044d1, // PS_TexturedLit_8 (0x224 -> 0x250)
    0x70cb520ef8275799, // PS_TexturedLit_8 (0x254 -> 0x290)
    0x71f318decc1233b0, // PS_TexturedLit_8 (0x224 -> 0x258)
    0xbb23eaac564f1d86, // PS_TexturedLit_8 (0x23c -> 0x26c)
    0xc8bf259e98736faf, // PS_TexturedLit_8 (0x360 -> 0x39c, 0xe44 -> 0xe78)
    0xd7f87775f42fab9f, // PS_TexturedLit_8 (0x250 -> 0x27c)
    0x36fcfa1f850bdcf1, // PS_TexturedLit_ReflectionMap (0x1b0 -> 0x1d8, 0x264 -> 0x290)
    0x4336a35992d1fa4b, // PS_TexturedLit_ReflectionMap (0x2b4 -> 0x2e0, 0x3dc -> 0x40c)
    0x58899977d59e95c9, // PS_TexturedLit_ReflectionMap (0x24c -> 0x278, 0x358 -> 0x384)
    0x676c77fe81c73ce6, // PS_TexturedLit_ReflectionMap (0x1d8 -> 0x200, 0x2d8 -> 0x304)
    0x8f0871129b4f3061, // PS_TexturedLit_ReflectionMap (0x1d8 -> 0x200, 0x2d8 -> 0x304)
    0xcbf2f85a3c0e5043, // PS_TexturedLit_ReflectionMap (0x1d8 -> 0x200, 0x2d8 -> 0x304)
    0xe2f95452ecaeb5e6, // PS_TexturedLit_ReflectionMap (0x1e8 -> 0x210, 0x350 -> 0x37c)
};

// by_hash/own_barriers.rs
// The entries of `by_hash::OWN_BARRIERS`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
inline constexpr OwnBarriers kOwnBarriers[] = {
    // CS_CollectTriangles_Meshlets (1024 x 1 x 1: sixteen console waves; 32 KiB of LDS
    // allocated). Per group: dword 0 the highest visible triangle index, 1 the compaction
    // counter, 2 the visible count, 3 the base of the group's indices, 4.. one bit per triangle.
    // - 0x50-0x64: thread 0 sets dwords 0-3; 0x7c-0xcc: every thread zeroes the bit words, 0x1ff7
    //   of them (the clamp at 0x36e8 is the same capacity in triangles, 0x1ff7 x 32): dwords
    //   4..8186, so the program's arrays end at dword 8187. Barrier at 0xd8.
    // - 0x108-0x36c0: each thread culls triangles; a kept one sets its bit with `ds_or_b32` and
    //   counts into dword 2 with `ds_add_u32` (0x2740, 0x2d60, 0x36a0 and their pairs), and the
    //   highest index goes in with `ds_max_i32` (0x36c0): atomics only, nothing read. Barrier at
    //   0x36cc. The bit's word is bounded by the triangle count from a constant buffer alone:
    //   that no index reaches 0x1ff7 x 32 is the program's own premise (it clears no word past
    //   dword 8186, and reserves no more index slots than that at 0x36e8).
    // - 0x36d0-0x393c: thread 0 alone (the mask of thread index 0 made at 0x34) reads dword 2
    //   and writes it clamped, then writes dword 2 = 0 or dword 3 = the base around its
    //   reservation of the group's index range in a buffer (`buffer_atomic_cmpswap` loop).
    //   Barrier at 0x3948.
    // - 0x394c-0x3c04: every thread reads dwords 0 and 3, then walks indices 1024 apart: reads
    //   its bit word (0x39c4) and dword 0 (0x3bec), and the wave appends the kept triangles
    //   (0x39b4-0x3a40: first lane by `s_ff1_i32_b64` of EXEC and the lane number from
    //   `v_mbcnt`, its `ds_add_rtn_u32` at 0x3a14 adds the wave's count from `s_bcnt1_i32_b64`
    //   to dword 1, every lane takes the returned base, read with `v_readfirstlane_b32` at
    //   0x3a28, plus its count of kept lanes below it from `v_mbcnt`). Reads, and atomics on
    //   dword 1 alone.
    // - 0x3c1c-0x3cb0: thread 0 reads dwords 2 and 3 for the draw's arguments.
    // A half-wave appends its own lanes: each kept triangle still gets a slot of its own in the
    // group's range, in another order among the group's waves (which race for dword 1 on the
    // console as well).
    {0x6b82'bc7d'2201'6cb5, 8187},
    // CS_CollectTriangles (1024 x 1 x 1; 32 KiB of LDS allocated): the program above in another
    // build, with the same LDS layout, the same phases and the same count of every LDS, barrier
    // and lane instruction; only the culling and the tail differ.
    // - 0x50-0x64: thread 0 sets dwords 0-3; 0x7c-0xcc: every thread zeroes the bit words 4..8186
    //   (`v_cmpx_gt_u32 0x1ff7, v0`, the loop while the index is at most 0x1ff6), so the arrays
    //   end at dword 8187. Barrier at 0xd8.
    // - 0x108-0x3140: `ds_or_b32` of the bit and `ds_add_u32` on dword 2 (0x21c0/0x21c8,
    //   0x27e0/0x27e8, 0x3120/0x3128), `ds_max_i32` on dword 0 (0x3140): atomics only, nothing
    //   read. Barrier at 0x314c.
    // - 0x3150-0x33bc: thread 0 alone (the mask of thread index 0 made at 0x34): reads dword 2,
    //   writes it clamped to 0x3fee0 (0x1ff7 x 32, 0x3168), reserves the group's range with the
    //   `buffer_atomic_cmpswap` loop (0x324c), writes dword 2 or 3 (0x33a4/0x33b4). Barrier at
    //   0x33c8.
    // - 0x33cc-0x3574: every thread reads dwords 0 and 3 and walks indices 1024 apart: its bit
    //   word (0x343c), dword 0 (0x355c), and the wave's append (`s_ff1_i32_b64` 0x342c,
    //   `v_mbcnt` 0x3450-0x346c, `s_bcnt1_i32_b64` 0x3480, `ds_add_rtn_u32` on dword 1 0x348c,
    //   `v_readfirstlane_b32` 0x34a0; each kept lane's slot is that base plus its `v_mbcnt`
    //   count, 0x34c0). Reads, and atomics on dword 1 alone.
    // - 0x357c-0x35ac: thread 0 reads dwords 2 and 3 for the draw's arguments.
    {0x6832'a9da'15c2'e584, 8187},
    // CS_BuildProjDecalTrailVertexBufferFromNodes (512 x 1 x 1: eight console waves; 5248 dwords
    // of LDS allocated). Dwords 0..1023 sort keys, 1024 the base of the group's output, 1025 the
    // output count, 1026 the record count, 1027.., 2051.., 3075.., 4099.. four payload arrays of
    // 1024 (byte offsets 0x100c and 0x300c, each with its pair 16 x 64 x 4 bytes on).
    // - 0x34-0xa8: every thread writes -1 to keys t and t + 512; 0xac-0xdc: thread 0 zeroes
    //   dwords 1024-1026. Barrier at 0xe4.
    // - 0xe8-0x2b0: every thread looks at records t and t + 512 and the wave appends the kept
    //   ones: the first lane (`s_ff1_i32_b64` of EXEC 0x128, `v_cmpx_eq_i32` with its `v_mbcnt`
    //   0x1a8) adds the wave's `s_bcnt1_i32_b64` count to dword 1026 with `ds_add_rtn_u32`
    //   (0x1bc); each kept lane's slot is the returned base (`v_readfirstlane_b32` 0x1d0) plus
    //   its `v_mbcnt` count of kept lanes below it (0x178-0x180, 0x1d8), and it writes its own
    //   key (0x1f8) and payloads (0x200, 0x208) there. At most 1024 records, so slots stay below
    //   1024 and the payloads below dword 5123. Then the whole wave sums the lanes' sizes
    //   (0x234-0x280: `s_or_saveexec_b64 -1`, DPP, `v_permlanex16_b32`, `v_readlane_b32` lanes 32
    //   and 0) and the first lane adds the sum to dword 1025 with `ds_add_u32` (0x2a8). Atomics
    //   on 1025 and 1026, and each slot written by its one lane. Barrier at 0x2b8.
    // - 0x2bc-0x5c8: thread 0 reads dword 1025 and writes the output's base to 1024 (0x2d8,
    //   0x300); every thread reads 1026 (0x368); a bitonic sort of the keys and payloads in loops
    //   on scalars (the count read from 1026, rounded up to a power of two: at most 1024), with
    //   barriers at 0x4bc and 0x5c8 after every step: in a step each lane below half the count
    //   swaps one pair, (base + off, base + k - 1 - off) at 0x3d0-0x404 and (j, j + h) at
    //   0x4e8-0x514 (h = s23 / 4, 0x4ec and 0x508), pairs no other lane of the step touches.
    //   Barrier at 0x5ec.
    // - 0x5f0-: reads only (0x5f8-0x6d0); nothing after 0x6e0 touches LDS.
    // A host wave reserves its own count on 1026 and adds its own sum to 1025: each kept record
    // still gets a slot of its own, and the group's total is the same.
    {0x1d43'4307'd981'352a, 5123},
    // CS_BuildProjDecalTrailProjectionBoxInstances (512 x 1 x 1; 5248 dwords of LDS allocated):
    // the program above, its code through 0x700 the same up to registers and LDS offsets. Dword
    // 1024 the output count, 1025 the record count, payloads at 1026.., 2050.., 3074.., 4098..
    // (byte offsets 0x1008 and 0x3008), 5122 the output's base.
    // - 0x34-0xb0: keys t and t + 512 to -1; 0xb4-0xdc: thread 0 zeroes dwords 1024-1025.
    //   Barrier at 0xe4.
    // - 0xe8-0x2a0: the wave append of the kept records on dword 1025 (`ds_add_rtn_u32` 0x1ac,
    //   base by `v_readfirstlane_b32` 0x1c0, slot 0x1c8; key 0x1e4, payloads 0x1ec, 0x1f4), the
    //   whole wave's sum (0x224-0x270) added by the first lane to dword 1024 (`ds_add_u32`
    //   0x298). Barrier at 0x2a8.
    // - 0x2ac-0x560: thread 0 reads 1024 and writes dword 5122 (0x2c8, 0x2f4); every thread
    //   reads 1025 (0x304); the same sort, barriers at 0x454 and 0x560. Barrier at 0x584.
    // - 0x588-: reads only (0x590-0x628).
    {0x3b02'415f'67c6'b0d8, 5123},
};

// by_hash/ordered_views.rs
// The entries of `by_hash::ORDERED_VIEWS`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
inline constexpr u64 kOrderedViews[] = {
    // PS_PedTexturedCutOutTint_Zero, ten builds: the console's rasterizer-ordered views
    // (primitive-ordered pixel shading; the entries of `by_hash::CODE` for the same ten say
    // how the program enters its ordered section, and that their replacement leaves it
    // unordered). The section loads three image descriptors from the table, at 0x1e60,
    // 0x1e00 and 0x1de0 (into s[12:19], s[28:35], s[20:27]; 0x2de0-0x2df8 in the builds of
    // 12,544 bytes of code, 0x3038-0x3050 in those of 13,120), reads each at the pixel
    // (image_load glc dlc), and on two ways stores to them (three image_stores, or two)
    // before MSG_ORDERED_PS_DONE. No other instruction loads those three table offsets, and
    // these loads and stores are the program's only accesses that write or read glc: every
    // other image the program reads is translated as a read-only view. So the program's UAVs
    // are those three views, and each is declared rasterizer ordered: the host then orders
    // overlapping fragments' accesses to them in primitive order, as the console's wait does.
    0x8c5a'e9ea'0f21'58eb,
    0xa766'19e2'dcb4'5652,
    0xaafc'f40b'30b9'df18,
    0xc1da'cd75'698a'5db8,
    0xc94f'f217'93ff'd81e,
    0xf029'6ce9'fbe4'81cb,
    0x09ce'e52e'3ebb'df51,
    0x1b1b'ee1a'b00a'82b5,
    0x5ac9'e776'9a54'e90c,
    0xbb3f'113d'13bd'2788,
};

// by_hash/exchanged_adds.rs
// The entries of `by_hash::EXCHANGED_ADDS`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
inline constexpr u64 kExchangedAdds[] = {
    // CS_BeginUpdate, the first step of the particle update. Its last block, which every
    // thread below the count in its constants runs, reads a count per thread, negates it at
    // 0x6a8 (v_sub_nc_u32 v1, 0, v1) and adds it at 0x6ac to LDS dword 0 (ds_add_rtn_u32 v1,
    // v3, v1; v3 is 0), which thread 0 wrote at 0x650 with what there is to give: each thread
    // takes its count off what is left and stores min(what was left, its count), not below
    // 0. It is the program's only LDS atomic.
    //
    // The translation with that add as an `atomicrmw add` passes Microsoft's validator, and
    // NVIDIA's D3D12 driver on native Windows refuses its compute pipeline (0x8007000E). In
    // the translation's own code, changed one place at a time and given to the driver: refused
    // with the operand a negation in any spelling (0 - x, x * -1, ~x + 1) and as an atomic
    // subtract of x; made with x, x + 5, 7 - x or a constant as the operand, and with the
    // compare-exchange loop. No other program of the 2,729 compute programs that translate
    // gives an LDS atomic add a negated operand.
    0x7f61'193d'2c0e'5f22,
};

// by_hash/rounded_point_samples.rs
// Programs whose point samples through an immediate sampler that rounds (truncation bit clear)
// move their coordinates up by 1/512 of a texel so the host reads the texel the console rounds to
// at non-power-of-two texel edges (#4426).
inline constexpr u64 kRoundedPointSamples[] = {
    // cascadeshadows_processing:CS_MinMaxGenerateMipMaps, the sun shadow's min/max pyramid.
    0x52a8'6f2c'41d1'882b,
};

// by_hash/stripped_gone.rs
// The entries of `by_hash::STRIPPED_GONE`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
inline constexpr u64 kStrippedGone[] = {
    // What in the console code asks for it is the same in each: an `s_cbranch_execz` that the
    // console takes when no lane of the wave is left, in front of scalar code. The console then
    // runs none of it; the stripped form, which needs every lane at the group barriers of its
    // exchanges, walked it with the wave's scalars as they were: scalar loads at offsets taken from
    // registers or from loaded records the console never reads (CS_Tree_BatchCull: 0x58 loads the
    // group's record offset into s88 before the test at 0x78-0x7c, and behind it 0x84.. loads at
    // s88 + 52 and + 40 and 0x124-0x128 picks a descriptor by a loaded index), and loops on those
    // values to the translation's limit of 4,096 iterations a loop
    // (CS_ProjDecalReduceClassification_Vectorized: the loop 0x14d8-0x1680, left only by the tests
    // at 0x1624 / 0x1644 behind its body). The offsets are the first branch each program has left
    // out. CS_TV_Tiled (not its first): the skip at 0x2da8, taken when no lane of the march is
    // the tile's max lane, in front of the `v_readfirstlane_b32` at 0x2e1c / 0x2e20 and the loop
    // 0x2e60-0x2eb4, whose exit test at 0x2e8c lies behind the `s_cbranch_execz` at 0x2e6c; a
    // wave with no lane that walked it could go round to the limit and leave the program before
    // its stores at 0x3814-0x382c.
    0xe75ab410050ae3e0, // CSVegetationPtFxOBBGpuSpawn (without skips; 4 branches left out)
    0x5c6224a6bc3a4066, // CS_AlphaTransmissionDepthTileGenerationMip1 (without early-outs; 3 branches left out)
    0x9bdd33d77fb8ca0f, // CS_AlphaTransmissionDepthTileGenerationMip25 (without early-outs; 3 branches left out)
    0xe24dff38794241ab, // CS_AmbientMapSkyClassified16 (without skips; 5 branches left out)
    0x78c04f8d197a2904, // CS_AmbientMapSkyClassified32 (without skips; 6 branches left out)
    0xeae3498e6553afa8, // CS_CalcRasterClassificationListCounts (without skips; 8 branches left out)
    0x058b0f6379a8e312, // CS_ComputeFeedbackList (without early-outs; 2 branches left out)
    0x5b2ce592c3a5dd09, // CS_DensityShadowMapMips (without skips; 3 branches left out)
    0xa1f6cdf8874960a9, // CS_DistanceWindowEmissivesCulling (without early-outs; 3 branches left out)
    0xf8f50ab85e7b10bb, // CS_DrawBatch (without skips; 18 branches left out)
    0xdf3cf10a274e26ca, // CS_Emit_Static_Cylinder (without skips; 10 branches left out)
    0x92c12c7a7d607a9a, // CS_GenBlurArgs (without skips; 4 branches left out)
    0x7c4002c5baa28f33, // CS_GenerateNonPowerOfTwoAlongYMips (without skips; 4 branches left out)
    0x647443e8b7b68415, // CS_GeneratePowerOfTwoMips (without skips; 4 branches left out)
    0x9d1d228b02e56a96, // CS_GenerateRayBinOffsets (without skips; 13 branches left out)
    0x2809db6c31de483d, // CS_GenerateRayBinOffsets (without skips; 13 branches left out)
    0xdd411d22d78b3625, // CS_GenerateRayBins (without skips; 4 branches left out)
    0xbfad8c6743ac5977, // CS_HairTileClassify (without early-outs; 3 branches left out)
    0xe07a678d3f79d4cd, // CS_IrradianceCache_RegisterAllocationRequests (without skips; 6 branches left out)
    0xe798cc38df9dabc0, // CS_LightMapPropagate (without skips; 3 branches left out)
    0x119ee96f602f1668, // CS_MergeQuads (without early-outs; 2 branches left out)
    0x14264103296aa43a, // CS_Primary_RegisterAllocationRequests (without skips; 6 branches left out)
    0x0e90505eff274aa4, // CS_ProjDecalClassify (without skips; 3 branches left out)
    0x1f1fbd86759b3da2, // CS_ProjDecalReduceClassification_Scalarized (without skips, scalars followed; 24 branches left out)
    0xb96880482a17f632, // CS_ProjDecalReduceClassification_Vectorized (without early-outs; 2 branches left out)
    0x03e3e26783a5799b, // CS_RayBudgeting_Cull_RayBinning (without early-outs; 3 branches left out)
    0xd2b169b82f67ec5b, // CS_RayPrePass_Alpha (without skips, scalars followed; 20 branches left out)
    0x7168dd781ca7efb9, // CS_RayPrePass_Opaque_SSR (without skips; 54 branches left out)
    0xd7db57731ada919b, // CS_ShadowRenderTiledCascadesAlphaPPPC (without skips, scalars followed; 316 branches left out)
    0xab5455fc6abb804f, // CS_ShadowRenderTiledCascadesAlpha (without skips, scalars followed; 163 branches left out)
    0x191ecaed66eea3b1, // CS_ShadowRenderTiledCascades (without skips, scalars followed; 161 branches left out)
    0x31d703207b51549a, // CS_ShadowRenderTiledMiscAlpha (without skips, scalars followed; 155 branches left out)
    0x56f3bf2d9388e5a7, // CS_ShadowRenderTiledMiscCBPPPC (without skips, scalars followed; 280 branches left out)
    0x804b342cb4b9d1e9, // CS_ShadowRenderTiledMiscCB (without skips, scalars followed; 145 branches left out)
    0xabd7a22106898c66, // CS_ShadowRenderTiledMiscHairAlphaPPPC (without skips, scalars followed; 300 branches left out)
    0x1d44a723bdebbf27, // CS_ShadowRenderTiledMiscHairAlpha (without skips, scalars followed; 155 branches left out)
    0xb4b0427232707598, // CS_ShadowRenderTiledMiscHairPPPC (without skips, scalars followed; 296 branches left out)
    0x240cb516c1af0bc3, // CS_ShadowRenderTiledMiscHair (without skips, scalars followed; 153 branches left out)
    0x466ec41d3f9d24c0, // CS_ShadowRenderTiledMiscPPPC (without skips, scalars followed; 280 branches left out)
    0x65de113e23fa4fdd, // CS_ShadowRenderTiledMisc (without skips, scalars followed; 145 branches left out)
    0x0c028454b58543f0, // CS_ShadowUnifiedClearRaster (without skips; 5 branches left out)
    0xa1bf269d5b19f025, // CS_SortRayTiles (without skips; 6 branches left out)
    0x5dc3b25986622949, // CS_TV_Tiled (wave-wide branches (last resort), without skips, scalars followed; 36 branches left out)
    0x2b17036bf3a1d615, // CS_TileClassificationNeighborhood3x3 (without skips; 5 branches left out)
    0xf8a6133bfedc5759, // CS_TileClassificationNeighborhoodBoundary (without early-outs; 2 branches left out)
    0xb22a16a178976e1b, // CS_TransposeVecMatMulAlignedOperation (without early-outs; 6 branches left out)
    0x89d08e561897d4e5, // CS_Tree_BatchCull_ImposterOnly (local waves (idiom), without early-outs; 2 branches left out)
    0x55679a0547649d0b, // CS_Tree_BatchCull (local waves (idiom), without early-outs; 2 branches left out)
    0x369cbe906ea72764, // CS_Visibility (wave-wide branches (last resort); 5 branches left out)
    0xb8f3f7979d6bbc50, // CS_WriteRasterClassificationResults (without skips; 8 branches left out)
    0xc9da71da40af2e28, // ptfx_CS_PreRenderSprite (without skips; 16 branches left out)
};
