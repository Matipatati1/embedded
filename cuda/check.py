import csv
import argparse
from pathlib import Path

try:
    from PIL import Image, ImageChops
    import numpy as np
    PILLOW_AVAILABLE = True
except ImportError:
    PILLOW_AVAILABLE = False

IMAGE_EXTENSIONS = {".tiff", ".tif"}


def collect_images(folder: Path) -> dict[str, Path]:
    """Return {relative_name_lowercase: absolute_path} for every image in folder."""
    result = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            key = p.relative_to(folder).as_posix().lower()
            result[key] = p
    return result


def pixels_identical(path_a: Path, path_b: Path) -> tuple[bool, str]:
    """
    Compare images pixel by pixel.
    Returns (identical: bool, detail: str).
    Uses numpy for fast comparison if available, falls back to getdata().
    """
    try:
        with Image.open(path_a) as img_a, Image.open(path_b) as img_b:
            # Normalise mode so JPEG/PNG don't differ on RGB vs RGBA
            a = img_a.convert("RGB")
            b = img_b.convert("RGB")

            if a.size != b.size:
                return False, f"different dimensions ({a.size[0]}x{a.size[1]} vs {b.size[0]}x{b.size[1]})"

            try:
                import numpy as np
                arr_a = np.array(a)
                arr_b = np.array(b)
                diff = np.sum(arr_a != arr_b)
                if diff == 0:
                    return True, "identical"
                total = arr_a.size
                pct = diff / total * 100
                return False, f"{diff}/{total} values differ ({pct:.2f}%)"
            except ImportError:
                # Fallback without numpy
                diff = ImageChops.difference(a, b)
                bbox = diff.getbbox()
                if bbox is None:
                    return True, "identical"
                return False, f"pixels differ in region {bbox}"

    except Exception as e:
        return False, f"error: {e}"


def compare(folder_a: Path, folder_b: Path, csv_path: Path):
    images_a = collect_images(folder_a)
    images_b = collect_images(folder_b)

    all_files = sorted(set(images_a) | set(images_b))

    rows = []
    n_missing_b = 0
    n_missing_a = 0
    n_pixel_diff = 0
    n_ok = 0

    print(f"\nComparing {len(all_files)} images...")

    for i, filename in enumerate(all_files, 1):
        in_a = filename in images_a
        in_b = filename in images_b

        pixel_result = ""
        if not in_b:
            status = "MISSING in B"
            n_missing_b += 1
        elif not in_a:
            status = "MISSING in A"
            n_missing_a += 1
        else:
            identical, detail = pixels_identical(images_a[filename], images_b[filename])
            pixel_result = detail
            if identical:
                status = "OK"
                n_ok += 1
            else:
                status = "PIXELS DIFFER"
                n_pixel_diff += 1

        rows.append({
            "file": filename,
            "in_a": "yes" if in_a else "no",
            "in_b": "yes" if in_b else "no",
            "pixel_check": pixel_result,
            "status": status,
        })

        # Progress indicator every 50 files
        if i % 50 == 0 or i == len(all_files):
            print(f"  [{i}/{len(all_files)}] processed...", end="\r")

    print()  # newline after progress

    # Write CSV
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "in_a", "in_b", "pixel_check", "status"])
        writer.writeheader()
        writer.writerows(rows)

    # Console summary
    total = len(all_files)
    print(f"\nFolders compared:")
    print(f"  A: {folder_a}")
    print(f"  B: {folder_b}")
    print(f"\nTotal images        : {total}")
    print(f"  ✓ Identical       : {n_ok}")
    print(f"  ✗ Pixels differ   : {n_pixel_diff}")
    print(f"  ✗ Missing in B    : {n_missing_b}")
    print(f"  ✗ Missing in A    : {n_missing_a}")
    print(f"\nReport saved to: {csv_path.resolve()}")

    # Print differing files
    issues = [r for r in rows if r["status"] != "OK"]
    if issues:
        print(f"\nFiles with issues ({len(issues)}):")
        for r in issues:
            print(f"  [{r['status']}] {r['file']}", end="")
            if r["pixel_check"]:
                print(f"  → {r['pixel_check']}", end="")
            print()
    else:
        print("\n✓ All images are pixel-perfect matches!")

    return len(issues)


def main():
    parser = argparse.ArgumentParser(
        description="Compare image filenames and pixel values in two folders."
    )
    parser.add_argument("folder_a", help="Reference folder (e.g. originals)")
    parser.add_argument("folder_b", help="Comparison folder (e.g. copies)")
    parser.add_argument("--csv", default="image_comparison_report.csv", metavar="FILE",
                        help="Output CSV file (default: image_comparison_report.csv)")
    cfg = parser.parse_args()

    if not PILLOW_AVAILABLE:
        print("Error: Pillow is required for pixel comparison.")
        print("  Install with: pip install Pillow")
        raise SystemExit(1)

    folder_a = Path(cfg.folder_a)
    folder_b = Path(cfg.folder_b)

    for f, label in [(folder_a, "folder_a"), (folder_b, "folder_b")]:
        if not f.is_dir():
            print(f"Error: {label} '{f}' is not a directory.")
            raise SystemExit(1)

    issues = compare(folder_a, folder_b, Path(cfg.csv))
    raise SystemExit(0 if issues == 0 else 1)


if __name__ == "__main__":
    main()