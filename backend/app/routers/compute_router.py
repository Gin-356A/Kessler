"""Compute telemetry and authenticated process policy controls."""
import hmac
from typing import Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from app import config
from app.services import compute_engine as engine

router = APIRouter(prefix="/api/compute", tags=["Compute"])


class Preference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["auto", "cpu", "gpu", "hybrid"]


def authorize(request: Request):
    if config.COMPUTE_ADMIN:
        supplied = request.headers.get("x-kessler-compute-admin", "")
        if hmac.compare_digest(supplied.encode(), config.COMPUTE_ADMIN.encode()):
            return
    elif not config.KESSLER_REQUIRE_AUTH and not config.KESSLER_DEMO_ACCESS_CODE:
        # Default local development only. Reject forwarded traffic and DNS rebinding.
        local = {"localhost", "127.0.0.1", "::1"}
        forwarded = any(k.startswith(("forwarded", "x-forwarded-", "cf-", "x-real-ip"))
                        for k in request.headers)
        try:
            origin = urlsplit(request.headers.get("origin", "")).hostname
            if (request.client and request.client.host in local and request.url.hostname in local
                    and origin in local and not forwarded
                    and request.headers.get("x-kessler-local") == "dashboard"):
                return
        except ValueError:
            pass
    raise HTTPException(403, "Compute administrator authorization required.")


@router.get("/status")
def status():
    return engine.status()


@router.post("/mode", dependencies=[Depends(authorize)])
def mode(body: Preference):
    try:
        engine.save(body.mode)
    except ValueError:
        raise HTTPException(409, "Mode pinned by server configuration.") from None
    except OSError:
        raise HTTPException(503, "Compute settings storage unavailable.") from None
    return engine.status()


@router.post("/probe", dependencies=[Depends(authorize)])
def probe():
    if engine.requested() == "cpu":
        raise HTTPException(409, "CPU mode disables CUDA initialization.")
    try:
        engine.probe()
    except engine.Unavailable as exc:
        if str(exc) == "Compute capacity busy":
            raise HTTPException(429, str(exc)) from exc
    return engine.status()
