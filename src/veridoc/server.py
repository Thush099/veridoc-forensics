"""FastAPI backend and zero-build dark-mode Document Forensics & Claim Verification Studio."""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs

import structlog
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ValidationError

from veridoc.models import AuditResult
from veridoc.ocr import check_tesseract_available
from veridoc.pipeline import VeriDocPipeline, render_audit_html
from veridoc.synthetic import get_reference_corpus_jsonl

_START_TIME = time.monotonic()
logging.basicConfig(
    level=getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(message)s",
)
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.add_log_level,
        structlog.processors.JSONRenderer(),
    ],
    logger_factory=structlog.stdlib.LoggerFactory(),
)
logger = structlog.get_logger("veridoc")

_sentry_dsn = os.environ.get("SENTRY_DSN")
if _sentry_dsn:  # pragma: no cover
    try:
        import sentry_sdk

        sentry_sdk.init(dsn=_sentry_dsn, traces_sample_rate=0.1)
    except ImportError:
        logger.warning("sentry_sdk_not_installed")

MAX_REQUEST_BODY_BYTES = 10 * 1024 * 1024


class AnalyzeDemoRequest(BaseModel):
    """Request payload for running a built-in synthetic demo scenario."""

    scenario: str = "clean"


async def _read_limited_body(request: Request) -> bytes:
    """Read a request body without buffering more than the configured limit."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > MAX_REQUEST_BODY_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Request body exceeds the {MAX_REQUEST_BODY_BYTES}-byte limit.",
                )
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.") from None

    chunks: list[bytes] = []
    body_size = 0
    async for chunk in request.stream():
        body_size += len(chunk)
        if body_size > MAX_REQUEST_BODY_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Request body exceeds the {MAX_REQUEST_BODY_BYTES}-byte limit.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _parse_multipart_form(
    body: bytes, content_type: str
) -> tuple[dict[str, str], dict[str, bytes]]:
    """Binary-safe RFC 7578 multipart/form-data parser using Python stdlib only."""
    match = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, flags=re.IGNORECASE)
    if not match:
        raise ValueError("Missing multipart boundary in Content-Type header.")
    boundary = (match.group(1) or match.group(2)).encode("latin-1")
    delimiter = b"--" + boundary

    fields: dict[str, str] = {}
    files: dict[str, bytes] = {}

    for raw_part in body.split(delimiter)[1:]:
        if raw_part.startswith(b"--"):
            break
        part = raw_part
        if part.startswith(b"\r\n"):
            part = part[2:]
        elif part.startswith(b"\n"):
            part = part[1:]

        sep_idx = part.find(b"\r\n\r\n")
        sep_len = 4
        if sep_idx == -1:
            sep_idx = part.find(b"\n\n")
            sep_len = 2
        if sep_idx == -1:
            continue

        header_bytes = part[:sep_idx]
        payload = part[sep_idx + sep_len :]
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        elif payload.endswith(b"\n"):
            payload = payload[:-1]

        header_text = header_bytes.decode("utf-8", errors="replace")
        disp_match = re.search(
            r"Content-Disposition:\s*form-data;([^\r\n]+)", header_text, flags=re.IGNORECASE
        )
        if not disp_match:
            continue
        disp = disp_match.group(1)
        name_match = re.search(r'name="([^"]+)"', disp)
        if not name_match:
            continue
        field_name = name_match.group(1)
        filename_match = re.search(r'filename="([^"]*)"', disp)

        if filename_match and filename_match.group(1):
            files[field_name] = payload
        elif filename_match is not None and not filename_match.group(1):
            # Empty file input field selected in browser form.
            continue
        else:
            fields[field_name] = payload.decode("utf-8", errors="replace")

    return fields, files


_STUDIO_TEMPLATE = (Path(__file__).parent / "static" / "studio.html").read_text(encoding="utf-8")


def _build_studio_html(default_corpus_jsonl: str) -> str:
    return _STUDIO_TEMPLATE.replace("__DEFAULT_CORPUS_JSON__", json.dumps(default_corpus_jsonl))


def create_app(pipeline: VeriDocPipeline | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    svc = pipeline or VeriDocPipeline()
    app = FastAPI(
        title="VeriDoc Forensics",
        description="Multimodal Document OCR, Forensic Image Quality Auditor & Citation-Grounded Claim Verification Studio",
        version="0.3.0",
    )

    @app.get("/", response_class=HTMLResponse)
    async def studio_ui() -> HTMLResponse:
        return HTMLResponse(content=_build_studio_html(get_reference_corpus_jsonl()))

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "veridoc-forensics",
            "version": "0.3.0",
            "uptime_sec": round(time.monotonic() - _START_TIME, 2),
        }

    @app.get("/health")
    async def health() -> dict[str, Any]:
        available, version = check_tesseract_available()
        return {
            "status": "ok",
            "service": "veridoc-forensics",
            "version": "0.2.0",
            "tesseract_available": available,
            "tesseract_version": version,
        }

    @app.post("/api/analyze-demo", response_model=AuditResult)
    async def analyze_demo(request: Request, scenario: str | None = None) -> AuditResult:
        selected = scenario
        if selected is None:
            raw_body = await _read_limited_body(request)
            if raw_body.strip():
                try:
                    payload = AnalyzeDemoRequest.model_validate_json(raw_body)
                    selected = payload.scenario
                except ValidationError as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
            else:
                selected = "clean"

        try:
            return svc.audit_demo(selected, include_previews=True)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/verify", response_model=AuditResult)
    async def verify_document(request: Request) -> AuditResult:
        content_type = request.headers.get("content-type", "")
        body = await _read_limited_body(request)

        file_bytes: bytes | None = None
        claim_text: str | None = None
        corpus_jsonl: str | None = None

        if "multipart/form-data" in content_type.lower():
            try:
                fields, files = _parse_multipart_form(body, content_type)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            file_bytes = files.get("file") or (next(iter(files.values())) if files else None)
            claim_text = fields.get("claim_text")
            corpus_jsonl = fields.get("corpus_jsonl")
        elif "application/x-www-form-urlencoded" in content_type.lower():
            parsed_qs = parse_qs(body.decode("utf-8", errors="replace"), keep_blank_values=True)
            claim_text = parsed_qs.get("claim_text", [None])[0]
            corpus_jsonl = parsed_qs.get("corpus_jsonl", [None])[0]
        else:
            if not body.strip():
                raise HTTPException(
                    status_code=400,
                    detail="Provide multipart form data, URL-encoded form data, or JSON payload.",
                )
            try:
                data = json.loads(body.decode("utf-8"))
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc
            if not isinstance(data, dict):
                raise HTTPException(status_code=400, detail="JSON body must be an object.")
            img_b64 = data.get("image_base64")
            if isinstance(img_b64, str) and img_b64.strip():
                raw_b64 = img_b64.split(",", 1)[1] if "," in img_b64 else img_b64
                try:
                    file_bytes = base64.b64decode(raw_b64, validate=True)
                except (binascii.Error, ValueError) as exc:
                    raise HTTPException(
                        status_code=400,
                        detail="Invalid image_base64: expected valid base64 data.",
                    ) from exc
            claim_text = data.get("claim_text")
            corpus_jsonl = data.get("corpus_jsonl")

        corpus_arg = (
            corpus_jsonl.strip() if isinstance(corpus_jsonl, str) and corpus_jsonl.strip() else None
        )

        if file_bytes:
            try:
                return svc.audit_image(
                    image_input=file_bytes,
                    corpus=corpus_arg,
                    scenario_id="uploaded_image",
                    include_raw_ocr=True,
                    include_previews=True,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        if isinstance(claim_text, str) and claim_text.strip():
            try:
                return svc.audit_text(
                    claim_text=claim_text,
                    corpus=corpus_arg,
                    scenario_id="direct_claim_text",
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        raise HTTPException(
            status_code=400,
            detail="Request must include either an uploaded image file ('file'/'image_base64') or non-empty 'claim_text'.",
        )

    @app.post("/api/export-html")
    async def export_html(request: Request, theme: Literal["dark", "light"] = "dark") -> Response:
        raw_body = await _read_limited_body(request)
        if not raw_body.strip():
            raise HTTPException(
                status_code=400, detail="Request body must contain an AuditResult JSON payload."
            )
        try:
            parsed = json.loads(raw_body.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc

        req_theme: Literal["dark", "light"] = theme
        audit_payload = parsed
        if isinstance(parsed, dict) and "audit" in parsed:
            audit_payload = parsed["audit"]
            if parsed.get("theme") in {"dark", "light"}:
                req_theme = parsed["theme"]

        try:
            audit = AuditResult.model_validate(audit_payload)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        rendered = render_audit_html(audit, theme=req_theme)
        return HTMLResponse(
            content=rendered,
            headers={"Content-Disposition": 'attachment; filename="veridoc-audit-report.html"'},
        )

    @app.exception_handler(ValueError)
    async def value_error_handler(_: Request, exc: ValueError) -> JSONResponse:
        logger.warning("Rejected invalid request payload: %s", exc)
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    return app


app = create_app()
