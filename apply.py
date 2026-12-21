#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Safe installer / reverter for omlx-muse-glimmer-optimized-kernels patches (oMLX 0.8.7).

Usage:
  python3 apply.py --check                # Inspect oMLX install & patch status
  python3 apply.py --dry-run              # Test patch application without modifying files
  python3 apply.py                        # Backup originals & apply all 3 patches
  python3 apply.py --stage 1              # Apply Patch 01 only (Compact NAX + SwiGLU)
  python3 apply.py --stage 2              # Apply Patches 01 + 02 (+ Muse Glimmer/DFlash2 fusion)
  python3 apply.py --stage 3              # Apply Patches 01 + 02 + 03 (full stack, default)
  python3 apply.py --tree-only            # Apply ONLY GPU Speculative Tree Verify on stock oMLX
  python3 apply.py --revert               # Restore byte-exact stock oMLX 0.8.7 backups
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import pathlib
import py_compile
import shutil
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent
PATCH_DIR = REPO_ROOT / "patches"
DEFAULT_BACKUP_DIR = pathlib.Path.home() / ".omlx-turbo-backups" / "0.8.7"

# rel_path -> (stock_omlx_0_8_7_sha256_prefix, full_patched_sha256_prefix)
MANIFEST: dict[str, tuple[str, str]] = {
    "custom_kernels/nax_skinny_qmm.py": ("04c2d91cf1ae33f1", "3753dbaf038fa9a6"),
    "patches/qwen35_packed_linear.py": ("9ffa309fc185fc4b", "63a318f05d39ffd8"),
    "patches/mlx_vlm_muse_glimmer_compat/vendor/mlx_vlm/models/muse_glimmer/language.py": (
        "47ffa08711370990",
        "55cbc7d379e5fd22",
    ),
    "speculative/dflash/variants.py": ("7aefa53940948751", "531c0f0eeace7b60"),
    "speculative/dflash/depth.py": ("3db75d4056c346fe", "745207bfe0c9994c"),
    "speculative/dflash/vocabulary.py": ("13ea7e5ec3e61fe4", "f8a9d4f6eb35beb6"),
    "speculative/dflash/kernels.py": ("9231ef623a5e71fc", "2d1fb2d3cb910af7"),
    "speculative/dflash/selection.py": ("3f5dcfd0f92924e4", "bae7859d16f03e5c"),
    "patches/mlx_lm_mtp/batch_generator.py": ("3f316738584e1e44", "34e29858a86af5ec"),
}

STAGES: dict[int, list[str]] = {
    1: ["01_compact_nax_and_fused_swiglu.patch"],
    2: [
        "01_compact_nax_and_fused_swiglu.patch",
        "02_muse_glimmer_and_dflash2_fusion.patch",
    ],
    3: [
        "01_compact_nax_and_fused_swiglu.patch",
        "02_muse_glimmer_and_dflash2_fusion.patch",
        "03_gpu_speculative_tree_verify.patch",
    ],
}


def sha16(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def find_omlx_dir(explicit: str | None) -> pathlib.Path:
    if explicit:
        p = pathlib.Path(explicit).expanduser().resolve()
        if not (p / "patches" / "mlx_lm_mtp" / "batch_generator.py").exists():
            sys.exit(f"ERROR: {p} does not look like an oMLX package directory.")
        return p

    spec = importlib.util.find_spec("omlx")
    if spec and spec.submodule_search_locations:
        p = pathlib.Path(list(spec.submodule_search_locations)[0]).resolve()
        if (p / "patches" / "mlx_lm_mtp" / "batch_generator.py").exists():
            return p

    candidates = sorted(
        glob.glob("/opt/homebrew/Cellar/omlx/*/libexec/lib/python*/site-packages/omlx")
        + glob.glob("/usr/local/Cellar/omlx/*/libexec/lib/python*/site-packages/omlx"),
        reverse=True,
    )
    for c in candidates:
        p = pathlib.Path(c)
        if (p / "patches" / "mlx_lm_mtp" / "batch_generator.py").exists():
            return p

    sys.exit(
        "ERROR: Could not auto-locate oMLX. Pass --omlx-dir /path/to/site-packages/omlx "
        "or run with oMLX's own python3."
    )


def inspect_status(omlx_dir: pathlib.Path) -> tuple[int, int, int]:
    stock = patched = other = 0
    for rel, (s_hash, p_hash) in MANIFEST.items():
        fp = omlx_dir / rel
        if not fp.exists():
            print(f"  MISSING : {rel}")
            other += 1
            continue
        cur = sha16(fp)
        if cur == s_hash:
            tag = "STOCK 0.8.7"
            stock += 1
        elif cur == p_hash:
            tag = "PATCHED (full)"
            patched += 1
        else:
            tag = f"MODIFIED ({cur})"
            other += 1
        print(f"  {tag:18s} | {rel}")
    return stock, patched, other


def backup_originals(omlx_dir: pathlib.Path, backup_dir: pathlib.Path) -> None:
    backup_dir.mkdir(parents=True, exist_ok=True)
    created = 0
    for rel in MANIFEST:
        src = omlx_dir / rel
        dst = backup_dir / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            created += 1
    if created:
        print(f"Backed up {created} original file(s) to {backup_dir}")
    else:
        print(f"Existing backups preserved untouched at {backup_dir}")


def revert_backups(omlx_dir: pathlib.Path, backup_dir: pathlib.Path) -> None:
    if not backup_dir.exists():
        sys.exit(f"ERROR: Backup directory not found: {backup_dir}")
    restored = 0
    for rel in MANIFEST:
        src = backup_dir / rel
        dst = omlx_dir / rel
        if not src.exists():
            sys.exit(f"ERROR: Missing backup file {src}; aborting revert.")
        shutil.copy2(src, dst)
        restored += 1
    print(f"Restored {restored} original stock files from {backup_dir}")
    print("Restart oMLX to take effect (e.g.: launchctl kickstart -k gui/$(id -u)/sh.brew.omlx)")


def run_patch(omlx_dir: pathlib.Path, patch_file: pathlib.Path, dry_run: bool) -> None:
    cmd = ["patch", "-p1", "--batch", "--forward"]
    if dry_run:
        cmd.append("--dry-run")
    cmd.extend(["-i", str(patch_file)])
    res = subprocess.run(cmd, cwd=omlx_dir, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"patch failed for {patch_file.name}:\n{res.stdout}\n{res.stderr}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply or revert omlx-muse-glimmer-optimized-kernels patches.")
    ap.add_argument("--omlx-dir", help="Path to installed site-packages/omlx directory")
    ap.add_argument(
        "--backup-dir",
        default=str(DEFAULT_BACKUP_DIR),
        help=f"Backup directory (default: {DEFAULT_BACKUP_DIR})",
    )
    ap.add_argument(
        "--stage",
        type=int,
        choices=[1, 2, 3],
        default=3,
        help="1=Compact NAX+SwiGLU, 2=+Muse Glimmer/DFlash2 fusion, 3=+GPU Tree Verify (default: 3)",
    )
    ap.add_argument(
        "--tree-only",
        action="store_true",
        help="Apply ONLY GPU Speculative Tree Verify (03_standalone_tree_only.patch) on stock oMLX",
    )
    ap.add_argument("--check", action="store_true", help="Print status of target oMLX files")
    ap.add_argument("--dry-run", action="store_true", help="Verify patches apply cleanly without writing")
    ap.add_argument("--revert", action="store_true", help="Restore backed-up stock oMLX files")
    ap.add_argument("--force", action="store_true", help="Allow patching non-0.8.7 checksums")
    args = ap.parse_args()

    omlx_dir = find_omlx_dir(args.omlx_dir)
    backup_dir = pathlib.Path(args.backup_dir).expanduser().resolve()
    print(f"Target oMLX directory: {omlx_dir}")

    if args.check:
        inspect_status(omlx_dir)
        return

    if args.revert:
        revert_backups(omlx_dir, backup_dir)
        return

    stock, patched, other = inspect_status(omlx_dir)
    if patched == len(MANIFEST) and args.stage == 3:
        print("\nAll 9 files are already at the full patched state. Nothing to do.")
        return
    if stock != len(MANIFEST) and not args.force:
        sys.exit(
            "\nERROR: Not all target files match stock oMLX 0.8.7 checksums. "
            "Run --revert first if partially patched, or pass --force if porting to another 0.8.x version."
        )

    patch_files = (
        [PATCH_DIR / "03_standalone_tree_only.patch"]
        if args.tree_only
        else [PATCH_DIR / name for name in STAGES[args.stage]]
    )
    if args.dry_run:
        if not args.tree_only and args.stage == 3:
            # Combined patch tests all 9 files in one dry-run pass
            run_patch(omlx_dir, PATCH_DIR / "combined_omlx_0.8.7.patch", dry_run=True)
            print("\nDRY-RUN OK: combined_omlx_0.8.7.patch applies cleanly to all 9 files.")
        else:
            for pf in patch_files:
                run_patch(omlx_dir, pf, dry_run=True)
                print(f"  DRY-RUN OK: {pf.name}")
        return

    backup_originals(omlx_dir, backup_dir)
    try:
        for pf in patch_files:
            run_patch(omlx_dir, pf, dry_run=False)
            print(f"  Applied {pf.name}")
        for rel in MANIFEST:
            py_compile.compile(str(omlx_dir / rel), doraise=True)
        print("  Syntax-checked all 9 files: OK")
    except Exception as exc:
        print(f"\nERROR during patch/compile: {exc}\nRolling back automatically...")
        revert_backups(omlx_dir, backup_dir)
        sys.exit(1)

    if not args.tree_only and args.stage == 3:
        _, patched_now, _ = inspect_status(omlx_dir)
        assert patched_now == len(MANIFEST), "Post-patch checksum verification failed!"
        print("\nSUCCESS: All 9 files patched and SHA-256 verified!")
    elif args.tree_only:
        print("\nSUCCESS: Applied standalone GPU Speculative Tree Verify cleanly!")
    else:
        print(f"\nSUCCESS: Applied Stage {args.stage} cleanly!")

    print("\nNext step: restart oMLX, e.g.:")
    print("  launchctl kickstart -k gui/$(id -u)/sh.brew.omlx")


if __name__ == "__main__":
    main()
