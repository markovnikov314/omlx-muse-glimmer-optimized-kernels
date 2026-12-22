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
  python3 apply.py --revert               # Restore byte-exact backed-up oMLX 0.8.7 files
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import pathlib
import py_compile
import shutil
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent
PATCH_DIR = REPO_ROOT / "patches"
DEFAULT_BACKUP_DIR = pathlib.Path.home() / ".omlx-turbo-backups" / "0.8.7"
META_FILENAME = ".backup_meta.json"

# rel_path -> (stock_omlx_0_8_7_sha256_prefix, full_patched_sha256_prefix)
MANIFEST: dict[str, tuple[str, str]] = {
    "custom_kernels/nax_skinny_qmm.py": ("04c2d91cf1ae33f1", "3753dbaf038fa9a6"),
    "patches/qwen35_packed_linear.py": ("9ffa309fc185fc4b", "63a318f05d39ffd8"),
    "patches/mlx_vlm_muse_glimmer_compat/vendor/mlx_vlm/models/muse_glimmer/language.py": (
        "47ffa08711370990",
        "9ac09da7c9d95ad0",
    ),
    "speculative/dflash/variants.py": ("7aefa53940948751", "11cb560d854f145e"),
    "speculative/dflash/depth.py": ("3db75d4056c346fe", "745207bfe0c9994c"),
    "speculative/dflash/vocabulary.py": ("13ea7e5ec3e61fe4", "4c3b9f7f8b358c26"),
    "speculative/dflash/kernels.py": ("9231ef623a5e71fc", "68d6a014dc70e5ab"),
    "speculative/dflash/selection.py": ("3f5dcfd0f92924e4", "65a3f80fdff4bc6c"),
    "patches/mlx_lm_mtp/batch_generator.py": ("3f316738584e1e44", "9fdd584f7014e179"),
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


def _snapshot_files(omlx_dir: pathlib.Path) -> dict[str, bytes]:
    snap: dict[str, bytes] = {}
    for rel in MANIFEST:
        fp = omlx_dir / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing target file before operation: {fp}")
        snap[rel] = fp.read_bytes()
    return snap


def _restore_snapshot(omlx_dir: pathlib.Path, snap: dict[str, bytes]) -> None:
    for rel, data in snap.items():
        dst = omlx_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)


def backup_originals(omlx_dir: pathlib.Path, backup_dir: pathlib.Path) -> None:
    resolved_dir = str(omlx_dir.resolve())
    meta_path = backup_dir / META_FILENAME
    current_hashes = {rel: sha16(omlx_dir / rel) for rel in MANIFEST}

    if backup_dir.exists():
        existing_files = [rel for rel in MANIFEST if (backup_dir / rel).exists()]
        if existing_files:
            if len(existing_files) != len(MANIFEST):
                sys.exit(
                    f"ERROR: Incomplete backup directory at {backup_dir} "
                    f"({len(existing_files)}/{len(MANIFEST)} files). "
                    "Pass a clean --backup-dir or remove the partial backup."
                )
            if meta_path.exists():
                meta = json.loads(meta_path.read_text())
                if meta.get("omlx_dir") != resolved_dir:
                    sys.exit(
                        f"ERROR: Backup at {backup_dir} belongs to {meta.get('omlx_dir')}, "
                        f"not {resolved_dir}. Pass a separate --backup-dir."
                    )
            backup_hashes = {rel: sha16(backup_dir / rel) for rel in MANIFEST}
            if backup_hashes != current_hashes:
                sys.exit(
                    f"ERROR: Existing backup at {backup_dir} does not match the current files "
                    f"in {resolved_dir}. Refusing to reuse a mismatched snapshot; pass a new --backup-dir."
                )
            print(f"Existing matching backups preserved untouched at {backup_dir}")
            return

    backup_dir.mkdir(parents=True, exist_ok=True)
    for rel in MANIFEST:
        src = omlx_dir / rel
        dst = backup_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    meta_path.write_text(
        json.dumps({"omlx_dir": resolved_dir, "hashes": current_hashes}, indent=2) + "\n"
    )
    print(f"Backed up {len(MANIFEST)} original file(s) to {backup_dir}")


def revert_backups(omlx_dir: pathlib.Path, backup_dir: pathlib.Path) -> None:
    if not backup_dir.exists():
        sys.exit(f"ERROR: Backup directory not found: {backup_dir}")
    meta_path = backup_dir / META_FILENAME
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("omlx_dir") and meta["omlx_dir"] != str(omlx_dir.resolve()):
            sys.exit(
                f"ERROR: Backup at {backup_dir} belongs to {meta['omlx_dir']}, "
                f"not {omlx_dir.resolve()}; aborting revert."
            )
    # Pre-validate ALL backup files and read into memory before touching any target file.
    payloads: dict[str, bytes] = {}
    missing = [rel for rel in MANIFEST if not (backup_dir / rel).is_file()]
    if missing:
        sys.exit(
            f"ERROR: Incomplete backup at {backup_dir}; missing {len(missing)} file(s): "
            f"{', '.join(missing)}. No target files were modified."
        )
    for rel in MANIFEST:
        payloads[rel] = (backup_dir / rel).read_bytes()
    if meta_path.exists():
        expected = json.loads(meta_path.read_text()).get("hashes") or {}
        for rel, exp_h in expected.items():
            if rel in payloads:
                got_h = hashlib.sha256(payloads[rel]).hexdigest()[:16]
                if got_h != exp_h:
                    sys.exit(
                        f"ERROR: Corrupted backup file {backup_dir / rel} "
                        f"(expected {exp_h}, got {got_h}). No target files were modified."
                    )

    pre_snap = _snapshot_files(omlx_dir)
    try:
        for rel, data in payloads.items():
            dst = omlx_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
    except Exception as exc:
        _restore_snapshot(omlx_dir, pre_snap)
        sys.exit(f"ERROR during revert ({exc}); rolled back target files to pre-revert state.")

    print(f"Restored {len(payloads)} original file(s) from {backup_dir}")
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
        default=None,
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

    if args.tree_only and args.stage is not None:
        sys.exit("ERROR: --tree-only cannot be combined with --stage.")
    requested_stage = 3 if (not args.tree_only and args.stage is None) else args.stage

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
    if not args.tree_only and requested_stage == 3 and patched == len(MANIFEST):
        print("\nAll 9 files are already at the full Stage 3 patched state. Nothing to do.")
        return
    if stock != len(MANIFEST) and not args.force:
        mode_desc = "--tree-only" if args.tree_only else f"--stage {requested_stage}"
        sys.exit(
            f"\nERROR: Cannot apply {mode_desc}: target files are not stock oMLX 0.8.7 "
            f"(stock={stock}, full_patched={patched}, other={other}). "
            "Run --revert first to restore stock 0.8.7, or pass --force if porting to another 0.8.x version."
        )

    patch_files = (
        [PATCH_DIR / "03_standalone_tree_only.patch"]
        if args.tree_only
        else [PATCH_DIR / name for name in STAGES[requested_stage]]
    )
    if args.dry_run:
        if not args.tree_only and requested_stage == 3:
            run_patch(omlx_dir, PATCH_DIR / "combined_omlx_0.8.7.patch", dry_run=True)
            print("\nDRY-RUN OK: combined_omlx_0.8.7.patch applies cleanly to all 9 files.")
        else:
            for pf in patch_files:
                run_patch(omlx_dir, pf, dry_run=True)
                print(f"  DRY-RUN OK: {pf.name}")
        return

    pre_snap = _snapshot_files(omlx_dir)
    backup_originals(omlx_dir, backup_dir)
    try:
        for pf in patch_files:
            run_patch(omlx_dir, pf, dry_run=False)
            print(f"  Applied {pf.name}")
        for rel in MANIFEST:
            py_compile.compile(str(omlx_dir / rel), doraise=True)
        print("  Syntax-checked all 9 files: OK")
        if not args.tree_only and requested_stage == 3 and not args.force:
            _, patched_now, _ = inspect_status(omlx_dir)
            if patched_now != len(MANIFEST):
                raise RuntimeError(
                    f"Post-patch SHA-256 verification failed ({patched_now}/{len(MANIFEST)} matched)"
                )
    except Exception as exc:
        print(f"\nERROR during patch/verify: {exc}\nRolling back automatically...")
        _restore_snapshot(omlx_dir, pre_snap)
        print("Rolled back all target files to pre-apply snapshot.")
        sys.exit(1)

    if not args.tree_only and requested_stage == 3:
        print("\nSUCCESS: All 9 files patched and SHA-256 verified!")
    elif args.tree_only:
        print("\nSUCCESS: Applied standalone GPU Speculative Tree Verify cleanly!")
    else:
        print(f"\nSUCCESS: Applied Stage {requested_stage} cleanly!")

    print("\nNext step: restart oMLX, e.g.:")
    print("  launchctl kickstart -k gui/$(id -u)/sh.brew.omlx")


if __name__ == "__main__":
    main()
