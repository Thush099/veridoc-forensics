"""Computer-vision document quality forensics, deskewing, restoration, and ELA tamper auditing."""

from __future__ import annotations

import base64
import html
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from veridoc.models import ForensicReport, SuspiciousRegion

ImageInput = bytes | str | Path | np.ndarray | Image.Image
MAX_IMAGE_PIXELS = 20_000_000


class _ImageTooLargeError(ValueError):
    pass


def encode_image_base64(image_bytes: bytes, mime: str = "image/png") -> str:
    """Encode raw image bytes as a data URI suitable for JSON, HTML, or SVG embedding."""
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_before_after_svg(
    raw_bytes: bytes,
    restored_bytes: bytes,
    report: ForensicReport,
    width: int = 920,
    height: int = 560,
) -> str:
    """Render a standalone SVG comparing the raw input scan and forensic-restored document."""
    raw_uri = encode_image_base64(raw_bytes, "image/png")
    restored_uri = encode_image_base64(restored_bytes, "image/png")

    panel_w = 420
    panel_h = 460
    left_x = 24
    right_x = 476
    panel_y = 66

    # Map suspicious regions from image coordinates into the left preview panel.
    img_w = max(report.width, 1)
    img_h = max(report.height, 1)
    scale = min(panel_w / img_w, panel_h / img_h)
    rendered_w = img_w * scale
    rendered_h = img_h * scale
    offset_x = left_x + (panel_w - rendered_w) / 2.0
    offset_y = panel_y + (panel_h - rendered_h) / 2.0

    overlay_rects = []
    for region in report.suspicious_regions[:6]:
        rx = offset_x + region.x * scale
        ry = offset_y + region.y * scale
        rw = max(region.width * scale, 10.0)
        rh = max(region.height * scale, 10.0)
        overlay_rects.append(
            f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" '
            f'fill="rgba(244,63,94,0.18)" stroke="#f43f5e" stroke-width="2" stroke-dasharray="5,3"/>'
        )

    tamper_color = "#f43f5e" if report.tamper_flagged else "#10b981"
    tamper_label = (
        f"TAMPER ALERT ({report.tamper_suspicion_score:.2f})"
        if report.tamper_flagged
        else f"AUTHENTIC ({report.tamper_suspicion_score:.2f})"
    )
    restorations = (
        ", ".join(report.restoration_applied) if report.restoration_applied else "none needed"
    )
    summary_text = html.escape(
        f"Quality {report.quality_score:.1f}/100 | Skew {report.skew_angle_deg:+.2f} deg | "
        f"Blur Var {report.blur_laplacian_var:.1f} | Restored: {restorations}"
    )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="Before and after forensic comparison">'
        f'<rect width="{width}" height="{height}" rx="12" fill="#0b0f17" stroke="#1f2a3d"/>'
        f'<text x="24" y="30" fill="#e2e8f0" font-family="ui-sans-serif,system-ui,sans-serif" '
        f'font-size="16" font-weight="700">VeriDoc Forensic Comparison</text>'
        f'<text x="24" y="50" fill="#94a3b8" font-family="ui-monospace,monospace" '
        f'font-size="11">{summary_text}</text>'
        f'<rect x="{width - 210}" y="16" width="186" height="26" rx="13" fill="#131a26" stroke="{tamper_color}"/>'
        f'<text x="{width - 117}" y="33" text-anchor="middle" fill="{tamper_color}" '
        f'font-family="ui-monospace,monospace" font-size="11" font-weight="700">{html.escape(tamper_label)}</text>'
        f'<rect x="{left_x}" y="{panel_y}" width="{panel_w}" height="{panel_h}" rx="8" fill="#111827" stroke="#263248"/>'
        f'<image href="{raw_uri}" x="{left_x}" y="{panel_y}" width="{panel_w}" height="{panel_h}" preserveAspectRatio="xMidYMid meet"/>'
        f"{''.join(overlay_rects)}"
        f'<text x="{left_x + panel_w / 2}" y="{panel_y + panel_h + 20}" text-anchor="middle" '
        f'fill="#94a3b8" font-family="ui-sans-serif,system-ui,sans-serif" font-size="12">Raw Input Scan</text>'
        f'<rect x="{right_x}" y="{panel_y}" width="{panel_w}" height="{panel_h}" rx="8" fill="#111827" stroke="#263248"/>'
        f'<image href="{restored_uri}" x="{right_x}" y="{panel_y}" width="{panel_w}" height="{panel_h}" preserveAspectRatio="xMidYMid meet"/>'
        f'<text x="{right_x + panel_w / 2}" y="{panel_y + panel_h + 20}" text-anchor="middle" '
        f'fill="#38bdf8" font-family="ui-sans-serif,system-ui,sans-serif" font-size="12">Forensic-Restored Output</text>'
        f"</svg>"
    )


def run_tamper_forensics(
    bgr: np.ndarray,
    gray: np.ndarray,
    tile_size: int,
    tamper_threshold: float,
) -> tuple[float, float, float, float, float, list[SuspiciousRegion], bytes]:
    """Compute ELA residual tiles and local smooth-background noise inconsistencies."""
    ok, jpg_buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("Failed to run in-memory JPEG re-compression for ELA.")
    recomp = cv2.imdecode(jpg_buf, cv2.IMREAD_COLOR)
    if recomp is None:
        raise RuntimeError("Failed to decode ELA JPEG buffer.")
    ela_diff = np.abs(bgr.astype(np.float32) - recomp.astype(np.float32))
    ela_map = np.mean(ela_diff, axis=2)

    gray_f = gray.astype(np.float32)
    smooth_ref = cv2.GaussianBlur(gray_f, (5, 5), 1.0)
    gx = cv2.Sobel(smooth_ref, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth_ref, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)

    # Dilate strong edges so smooth-paper mask never includes glyph anti-aliasing halos.
    edge_dilated = cv2.dilate((grad_mag > 18.0).astype(np.uint8), np.ones((7, 7), np.uint8))
    smooth_mask = edge_dilated == 0
    hf_residual = np.abs(gray_f - smooth_ref)

    h, w = gray.shape
    ts = max(32, min(tile_size, min(h, w) // 2)) if min(h, w) >= 64 else max(16, min(h, w))

    tile_smooth_ela: list[float] = []
    tile_noise_stds: list[float] = []
    tile_bg_meds: list[float] = []
    tile_raw_ela: list[float] = []
    tile_records: list[dict[str, float | int]] = []

    for y in range(0, h - ts + 1, ts):
        for x in range(0, w - ts + 1, ts):
            ela_tile = ela_map[y : y + ts, x : x + ts]
            hf_tile = hf_residual[y : y + ts, x : x + ts]
            gray_tile = gray_f[y : y + ts, x : x + ts]
            sm_tile = smooth_mask[y : y + ts, x : x + ts]

            mean_ela = float(np.mean(ela_tile))
            if int(np.count_nonzero(sm_tile)) >= max(64, (ts * ts) // 8):
                smooth_ela = float(np.mean(ela_tile[sm_tile]))
                noise_std = float(np.std(hf_tile[sm_tile]))
                bg_med = float(np.median(gray_tile[sm_tile]))
            else:
                continue

            tile_raw_ela.append(mean_ela)
            tile_smooth_ela.append(smooth_ela)
            tile_noise_stds.append(noise_std)
            tile_bg_meds.append(bg_med)
            tile_records.append(
                {
                    "x": x,
                    "y": y,
                    "width": ts,
                    "height": ts,
                    "mean_ela": mean_ela,
                    "smooth_ela": smooth_ela,
                    "noise_std": noise_std,
                    "bg_med": bg_med,
                }
            )

    if not tile_records:
        heatmap_png = render_ela_heatmap(ela_map, [])
        return 0.0, 0.0, 0.0, 0.0, 0.0, [], heatmap_png

    ela_arr = np.asarray(tile_smooth_ela, dtype=np.float64)
    noise_arr = np.asarray(tile_noise_stds, dtype=np.float64)
    bg_arr = np.asarray(tile_bg_meds, dtype=np.float64)
    raw_ela_arr = np.asarray(tile_raw_ela, dtype=np.float64)

    ela_med = float(np.median(ela_arr))
    ela_mad = float(np.median(np.abs(ela_arr - ela_med)))
    raw_ela_z = np.maximum(0.0, 0.6745 * (ela_arr - ela_med) / (ela_mad + 0.14))
    ela_zscores = np.where(ela_arr >= 0.90, raw_ela_z, 0.0)

    noise_med = float(np.median(noise_arr))
    noise_mad = float(np.median(np.abs(noise_arr - noise_med)))
    raw_noise_z = np.maximum(0.0, 0.6745 * (noise_arr - noise_med) / (noise_mad + 0.08))
    noise_zscores = np.where(noise_arr >= 0.40, raw_noise_z, 0.0)

    bg_med_all = float(np.median(bg_arr))
    bg_mad_all = float(np.median(np.abs(bg_arr - bg_med_all)))
    raw_bg_z = np.maximum(0.0, 0.6745 * np.abs(bg_arr - bg_med_all) / (bg_mad_all + 2.5))
    bg_zscores = np.where(np.abs(bg_arr - bg_med_all) >= 4.0, raw_bg_z, 0.0)

    ela_mean_residual = float(np.mean(ela_map))
    ela_max_tile_residual = float(np.max(raw_ela_arr))
    ela_tile_variance = float(np.var(ela_arr))

    max_noise_z = float(np.max(noise_zscores))
    local_noise_anomaly_score = float(np.clip((max_noise_z - 1.5) / 6.0, 0.0, 1.0))

    combined_tile_z = 0.45 * noise_zscores + 0.35 * ela_zscores + 0.20 * bg_zscores
    peak_z = float(np.max(combined_tile_z))
    tamper_score = float(np.clip((peak_z - 2.2) / 6.0, 0.0, 1.0))

    suspicious: list[SuspiciousRegion] = []
    ranked_indices = np.argsort(-combined_tile_z)
    for idx in ranked_indices:
        if combined_tile_z[idx] < 3.0:
            break
        rec = tile_records[int(idx)]
        suspicious.append(
            SuspiciousRegion(
                x=int(rec["x"]),
                y=int(rec["y"]),
                width=int(rec["width"]),
                height=int(rec["height"]),
                ela_zscore=round(float(ela_zscores[idx]), 2),
                noise_anomaly=round(float(noise_zscores[idx]), 2),
            )
        )
        if len(suspicious) >= 8:
            break

    heatmap_png = render_ela_heatmap(
        ela_map, suspicious if tamper_score >= tamper_threshold else []
    )
    return (
        ela_mean_residual,
        ela_max_tile_residual,
        ela_tile_variance,
        local_noise_anomaly_score,
        tamper_score,
        suspicious,
        heatmap_png,
    )


def render_ela_heatmap(ela_map: np.ndarray, suspicious: list[SuspiciousRegion]) -> bytes:
    scaled = np.clip(ela_map * 14.0, 0.0, 255.0).astype(np.uint8)
    heat = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    for region in suspicious:
        cv2.rectangle(
            heat,
            (region.x, region.y),
            (region.x + region.width, region.y + region.height),
            (0, 255, 255),
            2,
        )
    ok, buf = cv2.imencode(".png", heat)
    if not ok:
        raise RuntimeError("Failed to encode ELA heatmap PNG.")
    return buf.tobytes()
