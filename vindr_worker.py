# 3. Helper module for the conversion processes.
# On Windows, multiprocessing cannot use functions defined inside a notebook,
# so this cell writes them to a .py file that the worker processes can import.
import io, os, zipfile

# Changes whenever the pixel processing changes; stored in conversion_settings.json.
CONVERSION_VERSION = "vindr_png_v2_padding_mask"

_zf = None
_cfg = {}

def init_worker(zip_path, out_dir, target_long_side, bit_depth, target_spacing_mm=None):
    global _zf, _cfg
    _zf = zipfile.ZipFile(zip_path)
    _cfg = dict(out_dir=out_dir, target_long_side=target_long_side, bit_depth=bit_depth,
                target_spacing_mm=target_spacing_mm)

def out_path_for(name, out_dir):
    # .../images/<study_id>/<image_id>.dicom -> out_dir/images/<study_id>/<image_id>.png
    parts = name.replace("\\", "/").split("/")
    return os.path.join(out_dir, "images", parts[-2], os.path.splitext(parts[-1])[0] + ".png")

def pixel_spacing_mm(ds):
    """Detector pixel spacing in mm (Imager Pixel Spacing, else Pixel Spacing). Raises if missing or not square."""
    for key in ("ImagerPixelSpacing", "PixelSpacing"):
        value = getattr(ds, key, None)
        if value:
            row, col = float(value[0]), float(value[1] if len(value) > 1 else value[0])
            if abs(row - col) > 1e-6 * max(row, col):
                raise ValueError(f"non-square pixels {row} x {col} mm")
            return row
    raise ValueError("no pixel spacing in the DICOM header")

def padding_mask(raw, ds):
    """Pixels marked as padding by Pixel Padding Value (and Pixel Padding Range Limit), DICOM PS3.3 C.7.5.1.1.2.
    The test is made on the stored values, before any LUT. Returns None when nothing is padded."""
    ppv = getattr(ds, "PixelPaddingValue", None)
    if ppv is None:
        return None
    lim = getattr(ds, "PixelPaddingRangeLimit", None)
    if lim is None:
        mask = raw == ppv
    else:
        a, b = sorted((int(ppv), int(lim)))
        mask = (raw >= a) & (raw <= b)
    if not mask.any() or mask.all():
        return None
    return mask

def dicom_bytes_to_png(data, out_path, target_long_side, bit_depth, target_spacing_mm=None):
    """target_spacing_mm (if given) resamples every image to the same physical pixel size, so that a
    PNG pixel covers the same tissue on every scanner; otherwise the long side is limited to target_long_side.
    Images are only downsampled, never enlarged."""
    import cv2, numpy as np, pydicom
    try:
        from pydicom.pixels import apply_voi_lut
    except ImportError:
        from pydicom.pixel_data_handlers.util import apply_voi_lut

    ds = pydicom.dcmread(io.BytesIO(data))
    raw = ds.pixel_array
    pad = padding_mask(raw, ds)
    try:
        arr = apply_voi_lut(raw, ds)        # apply windowing stored in the file, if any
    except Exception:
        arr = raw
    arr = arr.astype(np.float32)
    valid = arr if pad is None else arr[~pad]   # padding is excluded from the intensity range
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = float(valid.max()) - arr      # invert so that tissue is bright
        valid = arr if pad is None else arr[~pad]
    lo, hi = float(valid.min()), float(valid.max())
    arr = np.clip((arr - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    if pad is not None:
        arr[pad] = 0.0                      # padding becomes black background
    pad_fraction = 0.0 if pad is None else float(pad.mean())

    h, w = arr.shape[:2]
    if target_spacing_mm:
        s = pixel_spacing_mm(ds) / float(target_spacing_mm)
    elif target_long_side:
        s = target_long_side / max(h, w)
    else:
        s = 1.0
    if s < 1:
        arr = cv2.resize(arr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    nh, nw = arr.shape[:2]
    img = (arr * 65535).astype(np.uint16) if bit_depth == 16 else (arr * 255).astype(np.uint8)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp.png"
    ok, buf = cv2.imencode(".png", img)     # imencode + write also works with non-ASCII paths
    if not ok:
        raise IOError("PNG encoding failed")
    with open(tmp, "wb") as f:
        f.write(buf.tobytes())
    os.replace(tmp, out_path)               # atomic: no half-written PNGs
    return h, w, nh, nw, pad_fraction

def process(name):
    try:
        out = out_path_for(name, _cfg["out_dir"])
        h, w, nh, nw, pf = dicom_bytes_to_png(_zf.read(name), out, _cfg["target_long_side"],
                                              _cfg["bit_depth"], _cfg.get("target_spacing_mm"))
        parts = name.replace("\\", "/").split("/")
        return ("OK", [parts[-2], os.path.splitext(parts[-1])[0], h, w, nh, nw, round(pf, 6)])
    except Exception as e:
        return ("ERROR", name, repr(e))
