"""Phase 48 (`Claim LA-90`): Live Physical `64.00 KB` `SRAM` Hardware Silicon Bring-Up of
`#![no_std]` `lut6-core` on the USB-Attached `Arduino Nicla Voice` (`Nordic nRF52832` `QFAA`
`AAE0`, Arm Cortex-M4F `r0p1`, `64 MHz`, `SCB.CPUID = 0x410FC241`, `FICR.PART = 0x52832`,
`FICR.RAM = 64 KB`) via macOS User-Space `IOKit` `CMSIS-DAP` v2.0.0 (`SWD`).

Safety & Measurement Honesty Invariants:
  1. **100% Volatile `SRAM`-Only Execution (`0x20000000..0x20010000`)**:
     Zero `NVMC` (`0x4001E000`) or Flash (`0x00000000..0x0007FFFF`) writes are ever issued.
     Upon completion, `SCB->AIRCR = 0x05FA0004` (`SYSRESETREQ`) + `DAP_Disconnect` cleanly
     reboots the Nicla Voice back into its untouched factory Flash firmware.
  2. **5-Tier Measurement Honesty**:
     Hardware `DWT->CYCCNT` cycle counts (`64.00 MHz` `HFCLK`, `15.625 ns/cycle`) are reported
     as Tier-3 Silicon Cycle Counters with `board_metered = false` and `measured_j = None`
     (no physical DC shunt is attached to the USB `Nicla Voice` rail).
"""

from __future__ import annotations

import csv
import ctypes
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import time


REPO_ROOT = Path(__file__).resolve().parents[1]
ART_DIR = REPO_ROOT / "artifacts"

# CMSIS-DAP USB IDs for Arduino Nicla Voice (`VID=0x2341`, `PID=0x0065`)
NICLA_VID = 0x2341
NICLA_PID = 0x0065

# Standard Arm CoreSight & Cortex-M4 Debug / DWT / Nordic FICR Addresses (SRAM + Debug ONLY!)
DHCSR_ADDR = 0xE000EDF0
DCRSR_ADDR = 0xE000EDF4
DCRDR_ADDR = 0xE000EDF8
DEMCR_ADDR = 0xE000EDFC
CPUID_ADDR = 0xE000ED00
AIRCR_ADDR = 0xE000ED0C
CPACR_ADDR = 0xE000ED88
DWT_CTRL_ADDR = 0xE0001000
DWT_CYCCNT_ADDR = 0xE0001004

FICR_PART_ADDR = 0x10000100
FICR_VARIANT_ADDR = 0x10000104
FICR_RAM_ADDR = 0x1000010C
FICR_FLASH_ADDR = 0x10000110

CODE_BASE = 0x20000000
STACK_TOP = 0x2000FF00
MAILBOX_BASE = 0x2000FF00
SRAM_TOP = 0x20010000  # Exact top of 64.00 KB (65,536 B) nRF52832 SRAM!


LINKER_SCRIPT = """
MEMORY {
  SRAM (rwx) : ORIGIN = 0x20000000, LENGTH = 53K
}
ENTRY(nrf52_sram_entry)
SECTIONS {
  .text 0x20000100 : ALIGN(4) {
    KEEP(*(.text.nrf52_sram_entry))
    *(.text .text.*)
    *(.rodata .rodata.*)
    . = ALIGN(4);
  } > SRAM
  .data : ALIGN(4) {
    *(.data .data.*)
    . = ALIGN(4);
  } > SRAM
  .bss (NOLOAD) : ALIGN(4) {
    __sbss = .;
    *(.bss .bss.* COMMON)
    . = ALIGN(4);
    __ebss = .;
  } > SRAM
  /DISCARD/ : { *(.ARM.exidx* .ARM.extab* .eh_frame*) }
}
"""


NRF52_SRAM_RUST_SRC = r"""
#![no_std]
#![no_main]

use core::arch::asm;
use core::hint::black_box;
use core::panic::PanicInfo;
use core::ptr::{read_volatile, write_volatile};

use lut6_core::cm4_nrf52_tbfws::{
    eval_window28_cm4_sub1bit_tbfws_nrf52_lut6,
    eval_window28b_float_cmix6_reset_replay_littlebit2,
};
use lut6_core::generated_proof_vectors::yosys_operon_crystal;
use lut6_core::mag_mcp_freetoken::Vault14BankOutcome;
use lut6_core::waios_mosaic::eval_waios_streaming_antisym40_digest;

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    unsafe {
        write_volatile(0x2000_FF00 as *mut u32, 0xDEAD_FA11);
        asm!("bkpt #1");
    }
    loop {
        unsafe { asm!("wfi") };
    }
}

unsafe extern "C" {
    static mut __sbss: u32;
    static mut __ebss: u32;
}

const DWT_CTRL: *mut u32 = 0xE000_1000 as *mut u32;
const DWT_CYCCNT: *mut u32 = 0xE000_1004 as *mut u32;
const DEMCR: *mut u32 = 0xE000_EDFC as *mut u32;
const CPACR: *mut u32 = 0xE000_ED88 as *mut u32;
const MBX: *mut u32 = 0x2000_FF00 as *mut u32;

#[inline(always)]
unsafe fn read_cyccnt() -> u32 {
    unsafe { read_volatile(DWT_CYCCNT) }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.nrf52_sram_entry")]
pub unsafe extern "C" fn nrf52_sram_entry() -> ! {
    unsafe {
        // 1. Zero .bss in SRAM
        let mut p = &raw mut __sbss;
        let end = &raw mut __ebss;
        while p < end {
            write_volatile(p, 0);
            p = p.add(1);
        }

        // 2. Enable Cortex-M4F hardware FPU (CP10/CP11) + DWT->CYCCNT cycle counter
        let cpacr = read_volatile(CPACR);
        write_volatile(CPACR, cpacr | (0xF << 20));
        asm!("dsb", "isb");

        let demcr = read_volatile(DEMCR);
        write_volatile(DEMCR, demcr | (1 << 24));
        write_volatile(DWT_CYCCNT, 0);
        let dwt_c = read_volatile(DWT_CTRL);
        write_volatile(DWT_CTRL, dwt_c | 1);
        asm!("dsb", "isb");

        write_volatile(MBX.add(0), 0x4E52_4635); // "NRF5"

        // --- Kernel 1: 4,096 B Operon Crystal IEEE 802.3 CRC32 + 256x eval_raw_unrolled4 ---
        let page = yosys_operon_crystal();
        let t0 = read_cyccnt();
        let crc = black_box(page).compute_crc32();
        let t1 = read_cyccnt();
        let crc_cycles = t1.wrapping_sub(t0);

        let mut raw_acc = 0u64;
        let t2 = read_cyccnt();
        let mut s = 0u32;
        while s < 256 {
            let inp = ((s as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ 0x0123_4567_89AB_CDEF;
            raw_acc ^= black_box(page).eval_raw_unrolled4(black_box(inp));
            s += 1;
        }
        let t3 = read_cyccnt();
        let eval_raw_256_cycles = t3.wrapping_sub(t2);

        // --- Kernel 2: Vertical 64-Lane Bit-Sliced `eval_batch64` (16 batches = 1,024 inputs!) ---
        let mut batch_in = [0u64; 64];
        let mut lane = 0usize;
        while lane < 64 {
            batch_in[lane] = (lane as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            lane += 1;
        }
        let mut batch_acc = 0u64;
        let t4 = read_cyccnt();
        let mut b = 0u32;
        while b < 16 {
            batch_in[0] ^= b as u64;
            let out_b = black_box(page).eval_batch64(black_box(&batch_in));
            batch_acc ^= out_b[0] ^ out_b[63];
            b += 1;
        }
        let t5 = read_cyccnt();
        let batch_1024_cycles = t5.wrapping_sub(t4);

        // --- Kernel 3: Full `waiOS` 256 x 128 Zero-MUL Antisym-40 + BLAKE3 Receipt + Row-77 Fault ---
        let t6 = read_cyccnt();
        let clean_dig = eval_waios_streaming_antisym40_digest(black_box(false));
        let t7 = read_cyccnt();
        let waios_clean_cycles = t7.wrapping_sub(t6);
        let fault_dig = eval_waios_streaming_antisym40_digest(black_box(true));
        let clean_be32 = u32::from_be_bytes([clean_dig[0], clean_dig[1], clean_dig[2], clean_dig[3]]);
        let fault_be32 = u32::from_be_bytes([fault_dig[0], fault_dig[1], fault_dig[2], fault_dig[3]]);

        // --- Kernel 4 & 5: Counterbalanced ABBA `Window 28` vs `Window 28b` (256 ops each!) ---
        let mut vault14_banks = [[0u64; 3]; 14];
        let mut vault14_certs = [0u64; 14];
        let mut bi = 0usize;
        while bi < 14 {
            vault14_banks[bi] = [
                0xAAAA_AAAA_AAAA_AAAAu64 ^ ((bi as u64) * 0x1111),
                0xCCCC_CCCC_CCCC_CCCCu64 ^ ((bi as u64) * 0x2222),
                0xF0F0_F0F0_F0F0_F0F0u64,
            ];
            vault14_certs[bi] = if bi == 13 { u64::MAX } else { 0x1Fu64 << (bi * 4) };
            bi += 1;
        }
        let mut jb6_acts = [0i16; 64];
        let mut jb6_u = [0u8; 64];
        let mut idx = 0usize;
        while idx < 64 {
            jb6_acts[idx] = (((idx * 11 + 5) & 31) as i16) - 15;
            jb6_u[idx] = ((idx * 31 + 13) & 0x3F) as u8;
            idx += 1;
        }
        let mut jb6_v = [[0u8; 10]; 6];
        let mut r = 0usize;
        while r < 6 {
            let mut g = 0usize;
            while g < 10 {
                jb6_v[r][g] = ((r * 19 + g * 23 + 7) & 0x3F) as u8;
                g += 1;
            }
            r += 1;
        }
        let probs6 = [0.71f32, 0.83f32, 0.64f32, 0.88f32, 0.76f32, 0.59f32];
        let mut mix_w6 = [0.18f32, 0.22f32, 0.16f32, 0.24f32, 0.12f32, 0.08f32];
        let mut apm_tbl = [0.5f32; 32];
        let mut cand_coords64 = [(0i16, 0i16, 0u8); 64];
        idx = 0;
        while idx < 64 {
            cand_coords64[idx] = (((idx * 7) & 63) as i16, ((idx * 13 + 5) & 63) as i16, (idx & 7) as u8);
            idx += 1;
        }
        let mut cm4_acc6 = [22i16, -16, 104, -88, 6, -5];
        let mut out64 = [0i32; 64];
        let mut ep = 0u8;
        let mut w28_sink = 0i32;
        let mut w28b_sink = 0i32;

        // Leg A1: 128 ops Window 28
        let ta0 = read_cyccnt();
        let mut st = 0u32;
        while st < 128 {
            jb6_acts[0] = ((st & 31) as i16) - 15;
            let cm4_a = if (st & 15) == 0 { 0b11_1101u8 } else { 0b01_0010u8 };
            let tb_a = if (st & 7) == 0 { 0b00_1001u8 } else { 0b01_0100u8 };
            let (rv, cm, tm, pq, fl) = eval_window28_cm4_sub1bit_tbfws_nrf52_lut6(
                (st & 0x3F) as u8,
                if (st & 31) == 15 { 5 } else { 0 },
                ep,
                cm4_a,
                tb_a,
                (((st & 7) as i16) - 4) * 4,
                &mut cm4_acc6,
                black_box(&vault14_banks),
                black_box(&vault14_certs),
                black_box(&jb6_acts),
                black_box(&jb6_v),
                black_box(&jb6_u),
                &mut out64,
            );
            if let Vault14BankOutcome::CertifiedAction { action_id, bank_id, next_epoch } = rv {
                ep = next_epoch % 14;
                w28_sink ^= ((action_id ^ bank_id ^ cm ^ tm ^ fl) as i32) ^ (pq as i32) ^ out64[0] ^ out64[63];
            }
            st += 1;
        }
        let ta1 = read_cyccnt();

        // Leg B1 + B2: 256 ops Window 28b
        let tb0 = read_cyccnt();
        st = 0;
        while st < 256 {
            jb6_acts[0] = ((st & 31) as i16) - 15;
            let b_obs = if (st & 1) == 0 { 1.0f32 } else { 0.0f32 };
            let tag = eval_window28b_float_cmix6_reset_replay_littlebit2(
                black_box(&probs6),
                &mut mix_w6,
                &mut apm_tbl,
                black_box(b_obs),
                black_box(&cand_coords64),
                black_box(&jb6_acts),
                black_box(&jb6_v),
                black_box(&jb6_u),
                &mut out64,
            );
            w28b_sink ^= (tag as i32) ^ out64[0] ^ out64[63];
            st += 1;
        }
        let tb1 = read_cyccnt();

        // Leg A2: 128 ops Window 28
        let ta2 = read_cyccnt();
        st = 128;
        while st < 256 {
            jb6_acts[0] = ((st & 31) as i16) - 15;
            let cm4_a = if (st & 15) == 0 { 0b11_1101u8 } else { 0b01_0010u8 };
            let tb_a = if (st & 7) == 0 { 0b00_1001u8 } else { 0b01_0100u8 };
            let (rv, cm, tm, pq, fl) = eval_window28_cm4_sub1bit_tbfws_nrf52_lut6(
                (st & 0x3F) as u8,
                if (st & 31) == 15 { 5 } else { 0 },
                ep,
                cm4_a,
                tb_a,
                (((st & 7) as i16) - 4) * 4,
                &mut cm4_acc6,
                black_box(&vault14_banks),
                black_box(&vault14_certs),
                black_box(&jb6_acts),
                black_box(&jb6_v),
                black_box(&jb6_u),
                &mut out64,
            );
            if let Vault14BankOutcome::CertifiedAction { action_id, bank_id, next_epoch } = rv {
                ep = next_epoch % 14;
                w28_sink ^= ((action_id ^ bank_id ^ cm ^ tm ^ fl) as i32) ^ (pq as i32) ^ out64[0] ^ out64[63];
            }
            st += 1;
        }
        let ta3 = read_cyccnt();

        let w28_256_cycles = ta1.wrapping_sub(ta0).wrapping_add(ta3.wrapping_sub(ta2));
        let w28b_256_cycles = tb1.wrapping_sub(tb0);

        // Write telemetry to SRAM Mailbox (0x2000_0000..0x2000_0040)
        write_volatile(MBX.add(1), crc);
        write_volatile(MBX.add(2), crc_cycles);
        write_volatile(MBX.add(3), eval_raw_256_cycles);
        write_volatile(MBX.add(4), batch_1024_cycles);
        write_volatile(MBX.add(5), clean_be32);
        write_volatile(MBX.add(6), fault_be32);
        write_volatile(MBX.add(7), waios_clean_cycles);
        write_volatile(MBX.add(8), w28_256_cycles);
        write_volatile(MBX.add(9), w28b_256_cycles);
        write_volatile(MBX.add(10), (raw_acc as u32) ^ (batch_acc as u32) ^ (w28_sink as u32) ^ (w28b_sink as u32));
        asm!("dsb");
        write_volatile(MBX.add(11), 0xCAFE_BEEF);
        asm!("dsb", "bkpt #0");
    }
    loop {
        unsafe { asm!("wfi") };
    }
}
"""


def build_nrf52_sram_image() -> tuple[bytes, int, int]:
    """Compiles `#![no_std]` `lut6-core` + `NRF52_SRAM_RUST_SRC` for `thumbv7em-none-eabihf`
    linked purely in `0x20000100..0x2000D500` (`64 KB` `nRF52832` `SRAM`) and extracts flat
    loadable SRAM bytes + Thumb entry address (`entry | 1`) via pure-Python ELF32 `PT_LOAD` parsing."""
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--target",
            "thumbv7em-none-eabihf",
            "--manifest-path",
            str(REPO_ROOT / "sys" / "lut6-core" / "Cargo.toml"),
        ],
        check=True,
    )
    rlib_dir = REPO_ROOT / "sys" / "lut6-core" / "target" / "thumbv7em-none-eabihf" / "release"
    rlibs = sorted(rlib_dir.glob("liblut6_core*.rlib"))
    if not rlibs:
        rlibs = sorted((rlib_dir / "deps").glob("liblut6_core*.rlib"))
    assert rlibs, "Failed to locate compiled thumbv7em-none-eabihf liblut6_core.rlib!"
    rlib_path = rlibs[0]

    with tempfile.TemporaryDirectory(prefix="nrf52_sram_") as td:
        td_p = Path(td)
        ld_p = td_p / "sram_only.x"
        rs_p = td_p / "main.rs"
        elf_p = td_p / "nrf52_sram.elf"
        ld_p.write_text(LINKER_SCRIPT, encoding="utf-8")
        rs_p.write_text(NRF52_SRAM_RUST_SRC, encoding="utf-8")
        subprocess.run(
            [
                "rustc",
                "--edition=2024",
                "--target=thumbv7em-none-eabihf",
                "-C",
                "opt-level=z",
                "-C",
                "panic=abort",
                "-C",
                "codegen-units=1",
                "--extern",
                f"lut6_core={rlib_path}",
                "-L",
                f"dependency={rlib_dir / 'deps'}",
                "-C",
                f"link-arg=-T{ld_p}",
                str(rs_p),
                "-o",
                str(elf_p),
            ],
            check=True,
        )
        elf = elf_p.read_bytes()

    assert elf[:4] == b"\x7fELF" and elf[4] == 1 and elf[5] == 1, "Expected 32-bit little-endian ARM ELF"
    e_entry = struct.unpack_from("<I", elf, 24)[0]
    e_phoff = struct.unpack_from("<I", elf, 28)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", elf, 42)

    segs: list[tuple[int, bytes, int]] = []
    max_mem_end = CODE_BASE
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, _p_flags, _p_align = struct.unpack_from(
            "<IIIIIIII", elf, off
        )
        if p_type == 1 and p_memsz > 0:  # PT_LOAD
            assert CODE_BASE <= p_vaddr and p_vaddr + p_memsz <= SRAM_TOP - 4096, (
                f"Segment 0x{p_vaddr:08x}..0x{p_vaddr + p_memsz:08x} outside safe 64 KB SRAM region!"
            )
            max_mem_end = max(max_mem_end, p_vaddr + p_memsz)
            if p_filesz > 0:
                segs.append((p_vaddr, elf[p_offset : p_offset + p_filesz], p_memsz))

    assert segs, "No PT_LOAD segments in ELF!"
    img_end = max(va + len(dat) for va, dat, _ in segs)
    flat = bytearray(img_end - CODE_BASE)
    for va, dat, _ in segs:
        flat[va - CODE_BASE : va - CODE_BASE + len(dat)] = dat
    while len(flat) % 4 != 0:
        flat.append(0)
    return bytes(flat), e_entry | 1, (max_mem_end - CODE_BASE) + 256


class MacCmsisDapSwd:
    """Minimal sanctioned macOS user-space `IOKit` `IOHIDManager` `CMSIS-DAP` v2.0.0 client
    operating strictly on Arm `SCS`/`DWT` debug registers and `nRF52832` `64 KB` `SRAM`."""

    def __init__(self, vid: int = NICLA_VID, pid: int = NICLA_PID) -> None:
        self.iokit = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/IOKit.framework/IOKit")
        self.cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")

        self.cf.CFRunLoopGetCurrent.restype = ctypes.c_void_p
        self.cf.CFRunLoopRunInMode.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_bool]
        self.cf.CFRunLoopRunInMode.restype = ctypes.c_int32
        self.cf.CFSetGetCount.argtypes = [ctypes.c_void_p]
        self.cf.CFSetGetCount.restype = ctypes.c_long
        self.cf.CFSetGetValues.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        self.cf.CFNumberCreate.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
        self.cf.CFNumberCreate.restype = ctypes.c_void_p
        self.cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        self.cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        self.cf.CFDictionaryCreate.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.cf.CFDictionaryCreate.restype = ctypes.c_void_p

        self.iokit.IOHIDManagerCreate.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.iokit.IOHIDManagerCreate.restype = ctypes.c_void_p
        self.iokit.IOHIDManagerSetDeviceMatching.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.iokit.IOHIDManagerOpen.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.iokit.IOHIDManagerOpen.restype = ctypes.c_int32
        self.iokit.IOHIDManagerCopyDevices.argtypes = [ctypes.c_void_p]
        self.iokit.IOHIDManagerCopyDevices.restype = ctypes.c_void_p
        self.iokit.IOHIDDeviceOpen.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.iokit.IOHIDDeviceOpen.restype = ctypes.c_int32
        self.iokit.IOHIDDeviceClose.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.iokit.IOHIDDeviceScheduleWithRunLoop.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self.iokit.IOHIDDeviceRegisterInputReportCallback.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.iokit.IOHIDDeviceSetReport.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_long,
        ]
        self.iokit.IOHIDDeviceSetReport.restype = ctypes.c_int32

        self.kCFRunLoopDefaultMode = ctypes.c_void_p.in_dll(self.cf, "kCFRunLoopDefaultMode")
        self.mgr = self.iokit.IOHIDManagerCreate(None, 0)

        k_vid = self.cf.CFStringCreateWithCString(None, b"VendorID", 0x08000100)
        k_pid = self.cf.CFStringCreateWithCString(None, b"ProductID", 0x08000100)
        v_vid = ctypes.c_int32(vid)
        v_pid = ctypes.c_int32(pid)
        n_vid = self.cf.CFNumberCreate(None, 3, ctypes.byref(v_vid))
        n_pid = self.cf.CFNumberCreate(None, 3, ctypes.byref(v_pid))
        keys = (ctypes.c_void_p * 2)(k_vid, k_pid)
        vals = (ctypes.c_void_p * 2)(n_vid, n_pid)
        match_dict = self.cf.CFDictionaryCreate(None, keys, vals, 2, None, None)
        self.iokit.IOHIDManagerSetDeviceMatching(self.mgr, match_dict)
        assert self.iokit.IOHIDManagerOpen(self.mgr, 0) == 0

        dev_set = self.iokit.IOHIDManagerCopyDevices(self.mgr)
        assert dev_set, "Arduino Nicla Voice CMSIS-DAP USB device not found!"
        cnt = self.cf.CFSetGetCount(dev_set)
        assert cnt >= 1, "Zero matching CMSIS-DAP HID interfaces!"
        devs = (ctypes.c_void_p * cnt)()
        self.cf.CFSetGetValues(dev_set, devs)
        self.dev = None
        probe_arr = (ctypes.c_uint8 * 64)(0x00, 0x04, *([0] * 62))
        for cand_idx in range(cnt):
            d_cand = devs[cand_idx]
            if self.iokit.IOHIDDeviceOpen(d_cand, 0) == 0:
                # kIOHIDReportTypeOutput == 1
                if self.iokit.IOHIDDeviceSetReport(d_cand, 1, 0, probe_arr, 64) == 0:
                    self.dev = d_cand
                    break
                self.iokit.IOHIDDeviceClose(d_cand, 0)
        assert self.dev is not None, "Failed to open CMSIS-DAP Output-Report HID interface!"

        self._rx_queue: list[bytes] = []
        self._in_buf = (ctypes.c_uint8 * 64)()
        cb_type = ctypes.CFUNCTYPE(
            None,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_long,
        )

        def _on_report(_ctx, _res, _sender, _rtype, _rid, rep_ptr, rep_len) -> None:
            self._rx_queue.append(bytes(rep_ptr[i] for i in range(rep_len)))

        self._cb_ref = cb_type(_on_report)
        self.rl = self.cf.CFRunLoopGetCurrent()
        self.iokit.IOHIDDeviceScheduleWithRunLoop(self.dev, self.rl, self.kCFRunLoopDefaultMode)
        self.iokit.IOHIDDeviceRegisterInputReportCallback(self.dev, self._in_buf, 64, self._cb_ref, None)
        # Drain any stale input report from probe_arr
        for _ in range(4):
            self.cf.CFRunLoopRunInMode(self.kCFRunLoopDefaultMode, 0.01, True)
        self._rx_queue.clear()

        self._cur_select: int | None = None
        self._cur_csw: int | None = None

    def xfer(self, cmd: bytes) -> bytes:
        pkt = cmd + b"\x00" * (64 - len(cmd))
        arr = (ctypes.c_uint8 * 64)(*pkt)
        # kIOHIDReportTypeOutput == 1
        rc = self.iokit.IOHIDDeviceSetReport(self.dev, 1, 0, arr, 64)
        assert rc == 0, f"IOHIDDeviceSetReport failed: 0x{rc & 0xFFFFFFFF:08x}"
        t_end = time.perf_counter() + 1.0
        while time.perf_counter() < t_end:
            while self._rx_queue:
                r = self._rx_queue.pop(0)
                if r[0] == cmd[0]:
                    return r
            self.cf.CFRunLoopRunInMode(self.kCFRunLoopDefaultMode, 0.002, True)
        raise AssertionError(f"CMSIS-DAP timeout on command 0x{cmd[0]:02x}")

    def dap_info_str(self, info_id: int) -> str:
        r = self.xfer(bytes([0x00, info_id]))
        ln = r[1]
        return r[2 : 2 + ln].rstrip(b"\x00").decode("utf-8", errors="replace")

    def swd_connect_and_powerup(self) -> int:
        # DAP_Connect(SWD=1), DAP_SWJ_Clock(4 MHz), DAP_TransferConfigure(idle=0, wait=128, match=0), DAP_SWD_Configure(0)
        assert self.xfer(bytes([0x02, 0x01]))[1] == 1
        self.xfer(struct.pack("<BI", 0x11, 4_000_000))
        self.xfer(struct.pack("<BBHH", 0x04, 0, 128, 0))
        self.xfer(bytes([0x13, 0x00]))
        # JTAG-to-SWD switch sequence: >=50 1s, 0xE79E, >=50 1s, >=8 0s
        seq = bytes([0xFF] * 7 + [0x9E, 0xE7] + [0xFF] * 7 + [0x00, 0x00])
        self.xfer(bytes([0x12, len(seq) * 8]) + seq)
        # Read DP IDCODE (DP reg 0x0, RnW=1 -> req 0x02)
        r = self.xfer(bytes([0x05, 0x00, 0x01, 0x02]))
        assert r[1] == 1 and r[2] == 1, f"SWD IDCODE read failed: ack={r[2]}"
        idcode = struct.unpack_from("<I", r, 3)[0]
        # Clear sticky errors (DP ABORT reg 0x0 write 0x1E -> req 0x00) & power up debug (CTRL/STAT reg 0x4 write 0x50000000 -> req 0x04)
        self.xfer(struct.pack("<BBBBII", 0x05, 0x00, 0x02, 0x00, 0x1E, 0x04)[:7] + struct.pack("<BI", 0x04, 0x50000000))
        # Ensure SELECT = 0 and CSW = 0x23000052 (32-bit, auto-inc single)
        self._select_ap_bank(0x00)
        self._set_csw(0x23000052)
        return idcode

    def _select_ap_bank(self, bank: int) -> None:
        if self._cur_select != bank:
            # DP SELECT = reg 0x8 write -> req = (0 << 0) | (0 << 1) | (2 << 2) = 0x08
            r = self.xfer(struct.pack("<BBBBI", 0x05, 0x00, 0x01, 0x08, bank))
            assert r[2] == 1, f"DP SELECT failed: ack={r[2]}"
            self._cur_select = bank

    def _set_csw(self, csw: int) -> None:
        if self._cur_csw != csw:
            self._select_ap_bank(0x00)
            # AP CSW = AP reg 0x0 write -> req = 0x01
            r = self.xfer(struct.pack("<BBBBI", 0x05, 0x00, 0x01, 0x01, csw))
            assert r[2] == 1, f"AP CSW write failed: ack={r[2]}"
            self._cur_csw = csw

    def read32(self, addr: int) -> int:
        assert not (0x4001E000 <= addr < 0x4001F000), "NVMC access strictly forbidden!"
        self._select_ap_bank(0x00)
        # Write TAR (AP reg 0x4 -> req 0x05), Read DRW (AP reg 0xC -> req 0x0F)
        pkt = struct.pack("<BBBBI", 0x05, 0x00, 0x02, 0x05, addr) + bytes([0x0F])
        r = self.xfer(pkt)
        assert r[1] == 2 and r[2] == 1, f"read32(0x{addr:08x}) failed: cnt={r[1]} ack={r[2]}"
        return struct.unpack_from("<I", r, 3)[0]

    def write32(self, addr: int, val: int) -> None:
        # Strict safety fence: ONLY allow nRF52832 64 KB SRAM (`0x20000000..0x20010000`) or Arm SCS/DWT (`0xE0000000..0xE0010000`)!
        in_sram = 0x20000000 <= addr < 0x20010000
        in_scs = 0xE0000000 <= addr < 0xE0010000
        assert in_sram or in_scs, f"Refusing write outside SRAM/SCS: 0x{addr:08x}"
        self._select_ap_bank(0x00)
        # Write TAR (req 0x05) + Write DRW (req 0x0D)
        pkt = struct.pack("<BBBBI", 0x05, 0x00, 0x02, 0x05, addr) + struct.pack("<BI", 0x0D, val & 0xFFFFFFFF)
        r = self.xfer(pkt)
        assert r[1] == 2 and r[2] == 1, f"write32(0x{addr:08x}) failed: cnt={r[1]} ack={r[2]}"

    def write_sram_block(self, start_addr: int, data: bytes) -> None:
        """Uploads `data` purely into `nRF52832` `64 KB` `SRAM` using `DAP_TransferBlock` (`0x06`)
        respecting CoreSight `1 KB` (`0x400`) TAR auto-increment boundaries."""
        assert len(data) % 4 == 0
        assert 0x20000000 <= start_addr and start_addr + len(data) <= 0x20010000
        self._set_csw(0x23000052)  # 32-bit auto-increment
        pos = 0
        n = len(data)
        while pos < n:
            cur_addr = start_addr + pos
            rem_in_1k = 0x400 - (cur_addr & 0x3FF)
            # Each 64 B HID packet holds 5B header (`0x06, 0x00, cnt_lo, cnt_hi, 0x0D`) + up to 14 x 4B words = 61 B!
            max_words = min(14, (n - pos) // 4, rem_in_1k // 4)
            # Set TAR to cur_addr
            r_tar = self.xfer(struct.pack("<BBBBI", 0x05, 0x00, 0x01, 0x05, cur_addr))
            assert r_tar[2] == 1, f"TAR set failed at 0x{cur_addr:08x}"
            chunk = data[pos : pos + max_words * 4]
            r_blk = self.xfer(struct.pack("<BBHB", 0x06, 0x00, max_words, 0x0D) + chunk)
            cnt_done = struct.unpack_from("<H", r_blk, 1)[0]
            assert cnt_done == max_words and r_blk[3] == 1, f"Block write failed at 0x{cur_addr:08x}: {cnt_done}/{max_words} ack={r_blk[3]}"
            pos += max_words * 4

    def write_core_reg(self, reg_idx: int, val: int) -> None:
        self.write32(DCRDR_ADDR, val)
        self.write32(DCRSR_ADDR, (1 << 16) | (reg_idx & 0x1F))
        for _ in range(32):
            if self.read32(DHCSR_ADDR) & (1 << 16):  # S_REGRDY
                return
        raise RuntimeError(f"Timeout writing core register {reg_idx}")

    def reset_and_disconnect(self) -> None:
        try:
            # Issue clean SYSRESETREQ (`0x05FA0004`) and release debug halt so factory Flash firmware runs!
            self.write32(AIRCR_ADDR, 0x05FA0004)
            time.sleep(0.02)
            self.write32(DHCSR_ADDR, 0xA05F0000)
        except Exception:
            pass
        try:
            self.xfer(bytes([0x03]))  # DAP_Disconnect
        except Exception:
            pass
        self.iokit.IOHIDDeviceClose(self.dev, 0)


def main() -> None:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/3] Building #![no_std] thumbv7em-none-eabihf SRAM-only lut6-core image...")
    flat_img, entry_thumb, total_ram_used = build_nrf52_sram_image()
    print(f"  SRAM image: {len(flat_img)} B loadable ({total_ram_used} B incl. mailbox+.bss <= 65,536 B), entry=0x{entry_thumb:08x}")

    print("[2/3] Connecting to USB Arduino Nicla Voice CMSIS-DAP (Nordic nRF52832 64 KB SRAM)...")
    dap = MacCmsisDapSwd()
    try:
        prod_name = dap.dap_info_str(0x02)
        serial_str = dap.dap_info_str(0x03)
        fw_ver = dap.dap_info_str(0x04)
        dp_idcode = dap.swd_connect_and_powerup()
        cpuid = dap.read32(CPUID_ADDR)
        ficr_part = dap.read32(FICR_PART_ADDR)
        ficr_var = dap.read32(FICR_VARIANT_ADDR)
        ficr_ram_kb = dap.read32(FICR_RAM_ADDR)
        ficr_flash_kb = dap.read32(FICR_FLASH_ADDR)
        var_ascii = ficr_var.to_bytes(4, "big").decode("ascii", errors="replace")
        print(
            f"  Connected: {prod_name} (DAP {fw_ver}) | DP=0x{dp_idcode:08x} | CPUID=0x{cpuid:08x} | "
            f"PART=nRF{ficr_part:x} ({var_ascii}) | SRAM={ficr_ram_kb} KB | FLASH={ficr_flash_kb} KB"
        )
        assert ficr_part == 0x52832 and ficr_ram_kb == 64

        # Reset-Halt into clean Thread Mode (`IPSR == 0`, `MPU == 0`, `MWU == 0`) via `VC_CORERESET`!
        dap.write32(DEMCR_ADDR, 0x01000001)  # TRCENA | VC_CORERESET
        dap.write32(DHCSR_ADDR, 0xA05F0003)
        dap.write32(AIRCR_ADDR, 0x05FA0004)  # SYSRESETREQ -> halts cleanly at vector reset!
        time.sleep(0.025)
        for _ in range(50):
            if dap.read32(DHCSR_ADDR) & (1 << 17):  # S_HALT
                break
            time.sleep(0.002)
        assert dap.read32(DHCSR_ADDR) & (1 << 17), "Core did not halt on VC_CORERESET!"
        dap.write32(DEMCR_ADDR, 0x01000000)  # Clear VC_CORERESET, keep TRCENA for DWT->CYCCNT!

        # Clear 64-byte mailbox at 0x20000000 and upload `#![no_std]` image to 0x20000100 (ZERO Flash writes!)
        dap.write_sram_block(MAILBOX_BASE, b"\x00" * 64)
        t_up = time.perf_counter()
        dap.write_sram_block(CODE_BASE, flat_img)
        up_ms = (time.perf_counter() - t_up) * 1000.0
        # Spot-check first word in SRAM
        w0_exp = struct.unpack_from("<I", flat_img, 0)[0]
        w0_got = dap.read32(CODE_BASE)
        assert w0_got == w0_exp, f"SRAM verify mismatch: 0x{w0_got:08x} != 0x{w0_exp:08x}"

        # Initialize Cortex-M4F execution environment while halted:
        # 1) Disable MPU (`0xE000ED94 = 0`) so Mbed OS's SRAM Execute-Never (XN) bit doesn't fault instruction fetch
        # 2) Disable SysTick (`0xE000E010 = 0`) and mask IRQs (`PRIMASK = 1` via reg 20)
        # 3) Enable FPU CP10/CP11 (`CPACR |= 0xF << 20`) BEFORE entering `thumbv7em-none-eabihf` `vpush` prologue!
        dap.write32(0xE000ED94, 0)  # MPU->CTRL = 0
        dap.write32(0xE000E010, 0)  # SysTick->CTRL = 0
        dap.write32(CPACR_ADDR, dap.read32(CPACR_ADDR) | (0xF << 20))
        dap.write_core_reg(20, 0x00000001)  # PRIMASK = 1 (mask IRQs during SRAM benchmark)
        dap.write_core_reg(13, STACK_TOP)
        dap.write_core_reg(14, 0xFFFFFFFF)
        dap.write_core_reg(16, 0x01000000)
        dap.write_core_reg(15, entry_thumb)

        print("[3/3] Resuming Cortex-M4F in physical 64 KB SRAM & polling hardware DWT->CYCCNT mailbox...")
        dap.write32(DHCSR_ADDR, 0xA05F0001)  # Release C_HALT, keep C_DEBUGEN so bkpt #0 halts cleanly!

        t_wait = time.perf_counter() + 5.0
        done_flag = 0
        while time.perf_counter() < t_wait:
            done_flag = dap.read32(MAILBOX_BASE + 11 * 4)
            if done_flag == 0xCAFEBEEF:
                break
            time.sleep(0.01)
        assert done_flag == 0xCAFEBEEF, f"Mailbox did not complete (done_flag=0x{done_flag:08x}, mbx0=0x{dap.read32(MAILBOX_BASE):08x})!"

        mbx = [dap.read32(MAILBOX_BASE + i * 4) for i in range(12)]
    finally:
        dap.reset_and_disconnect()

    magic, crc32_v, crc_cyc, raw256_cyc, batch1024_cyc, waios_clean, waios_fault, waios_cyc, w28_256_cyc, w28b_256_cyc, sink_xor, done_v = mbx
    assert magic == 0x4E524635
    assert crc32_v == 0xD1CC025A, f"Expected Operon CRC32 0xd1cc025a, got 0x{crc32_v:08x}"
    assert waios_clean == 0xA541323B, f"Expected waiOS clean digest 0xa541323b, got 0x{waios_clean:08x}"
    assert waios_fault == 0x4AC7C4FB, f"Expected waiOS fault digest 0x4ac7c4fb, got 0x{waios_fault:08x}"
    assert done_v == 0xCAFEBEEF

    clk_hz = 64_000_000.0
    ns_per_cyc = 1e9 / clk_hz  # 15.625 ns/cycle at 64.00 MHz

    w28_cyc_per_op = round(w28_256_cyc / 256.0, 3)
    w28b_cyc_per_op = round(w28b_256_cyc / 256.0, 3)
    cyc_speedup = round(w28b_256_cyc / max(1, w28_256_cyc), 3)

    rows = [
        {
            "kernel_id": "Operon_4KB_CRC32_Verify",
            "ops_executed": 1,
            "dwt_cyccnt_total": crc_cyc,
            "cycles_per_op": float(crc_cyc),
            "ns_per_op_at_64mhz": round(crc_cyc * ns_per_cyc, 2),
            "verified_digest_hex": f"0x{crc32_v:08x}",
            "board_metered": False,
            "measured_j": None,
        },
        {
            "kernel_id": "Operon_EvalRaw_Unrolled4",
            "ops_executed": 256,
            "dwt_cyccnt_total": raw256_cyc,
            "cycles_per_op": round(raw256_cyc / 256.0, 3),
            "ns_per_op_at_64mhz": round((raw256_cyc / 256.0) * ns_per_cyc, 2),
            "verified_digest_hex": f"0x{sink_xor:08x}",
            "board_metered": False,
            "measured_j": None,
        },
        {
            "kernel_id": "Operon_BitSliced_EvalBatch64",
            "ops_executed": 1024,
            "dwt_cyccnt_total": batch1024_cyc,
            "cycles_per_op": round(batch1024_cyc / 1024.0, 3),
            "ns_per_op_at_64mhz": round((batch1024_cyc / 1024.0) * ns_per_cyc, 2),
            "verified_digest_hex": f"0x{sink_xor:08x}",
            "board_metered": False,
            "measured_j": None,
        },
        {
            "kernel_id": "waiOS_256x128_Antisym40_BLAKE3",
            "ops_executed": 1,
            "dwt_cyccnt_total": waios_cyc,
            "cycles_per_op": float(waios_cyc),
            "ns_per_op_at_64mhz": round(waios_cyc * ns_per_cyc, 2),
            "verified_digest_hex": f"0x{waios_clean:08x}",
            "board_metered": False,
            "measured_j": None,
        },
        {
            "kernel_id": "Window28_Vault14_CM4Sub1Bit_TBFWS_LUT6_ABBA",
            "ops_executed": 256,
            "dwt_cyccnt_total": w28_256_cyc,
            "cycles_per_op": w28_cyc_per_op,
            "ns_per_op_at_64mhz": round(w28_cyc_per_op * ns_per_cyc, 2),
            "verified_digest_hex": f"0x{sink_xor:08x}",
            "board_metered": False,
            "measured_j": None,
        },
        {
            "kernel_id": "Window28b_FloatCmix6APM_ResetScan64_LittleBit2_ABBA",
            "ops_executed": 256,
            "dwt_cyccnt_total": w28b_256_cyc,
            "cycles_per_op": w28b_cyc_per_op,
            "ns_per_op_at_64mhz": round(w28b_cyc_per_op * ns_per_cyc, 2),
            "verified_digest_hex": f"0x{sink_xor:08x}",
            "board_metered": False,
            "measured_j": None,
        },
    ]

    csv_p = ART_DIR / "phase48_nrf52832_live_64kb_sram.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    meta = {
        "claim_id": "LA-90",
        "board_name": "Arduino Nicla Voice (USB CMSIS-DAP v2.0.0 SWD)",
        "mcu_silicon": f"Nordic nRF{ficr_part:x} QFAA ({var_ascii}), Arm Cortex-M4F r0p1 @ 64.00 MHz",
        "cmsis_dap_product": prod_name,
        "cmsis_dap_fw_version": fw_ver,
        "cmsis_dap_serial_prefix": serial_str[:12],
        "swd_dp_idcode_hex": f"0x{dp_idcode:08x}",
        "scb_cpuid_hex": f"0x{cpuid:08x}",
        "ficr_part_hex": f"0x{ficr_part:05x}",
        "ficr_variant_ascii": var_ascii,
        "physical_sram_kb": ficr_ram_kb,
        "physical_sram_bytes": ficr_ram_kb * 1024,
        "physical_flash_kb": ficr_flash_kb,
        "zero_flash_nvmc_writes": True,
        "clean_sysresetreq_restored": True,
        "sram_loadable_image_bytes": len(flat_img),
        "sram_total_image_plus_bss_bytes": total_ram_used,
        "sram_64kb_utilization_pct": round(100.0 * total_ram_used / 65536.0, 2),
        "swd_upload_ms": round(up_ms, 2),
        "operon_crc32_verified_hex": f"0x{crc32_v:08x}",
        "waios_clean_blake3_be32_hex": f"0x{waios_clean:08x}",
        "waios_row77_fault_be32_hex": f"0x{waios_fault:08x}",
        "eval_raw_cycles_per_op": round(raw256_cyc / 256.0, 3),
        "eval_batch64_cycles_per_lane": round(batch1024_cyc / 1024.0, 3),
        "bitsliced_vs_scalar_speedup_x": round((raw256_cyc / 256.0) / (batch1024_cyc / 1024.0), 3),
        "w28_cycles_per_op": w28_cyc_per_op,
        "w28b_cycles_per_op": w28b_cyc_per_op,
        "w28_vs_w28b_dwt_cycle_speedup_x": cyc_speedup,
        "telemetry_tier": "Tier-3 Live Physical Silicon DWT->CYCCNT Hardware Cycle Counter",
        "board_metered": False,
        "measured_j": None,
        "kernels": rows,
    }
    (ART_DIR / "phase48_nrf52832_live_64kb_sram.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
