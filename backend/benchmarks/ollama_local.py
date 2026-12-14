"""Opt-in local ACE check. Run python -m benchmarks.ollama_local with an idle server."""
import asyncio
import json
import time

import httpx
import numpy as np

from app.services import compute_engine as ace, compute_metrics as metrics, ollama_runtime as runtime
from app.services.llm_config_service import build_and_validate_ai_settings
from app.services.llm_provider_service import OllamaProviderAdapter, StructuredMode
from app.services.llm_prompt_service import estimate_and_check_context_budget


async def main():
    settings = build_and_validate_ai_settings(dict(
        AI_ENABLED=True, AI_PROVIDER="ollama", AI_MODEL_ID="qwen3:4b-instruct",
        AI_BASE_URL="http://127.0.0.1:11434", AI_MAX_OUTPUT_TOKENS=128,
        AI_THINKING_MODE="off",
        AI_CONTEXT_BUDGET_TOKENS=4096, AI_OLLAMA_KEEP_ALIVE="10s"))
    schema = {"type": "object", "properties": {"distance": {"type": "number"}},
              "required": ["distance"], "additionalProperties": False}

    def sample():
        return metrics.memory()[1], metrics.device(0)["used_vram_mib"]

    async with httpx.AsyncClient(trust_env=False) as client:
        if (await client.get(settings.base_url + "/api/ps")).raise_for_status().json()["models"]:
            raise RuntimeError("Local server already occupied")
        print("initial free RAM / used VRAM MiB", sample())
        for i in range(4):
            evidence = "".join(f"Encounter {n}: miss distance {n+1} km.\n" for n in range(100 if i == 1 else 0))
            messages = [{"role": "system", "content": "Use only supplied orbital evidence. Return JSON."},
                        {"role": "user", "content": evidence + f"Encounter 441: miss distance {i+2}.25 km. "
                         "Report distance in km for encounter 441."}]
            estimate_and_check_context_budget(messages, settings, schema)
            start = time.monotonic()
            task = asyncio.create_task(OllamaProviderAdapter().generate(
                client, settings, messages, schema, StructuredMode.NATIVE_JSON_SCHEMA, settings.total_deadline_seconds))
            samples = [sample()]
            while not task.done():
                await asyncio.wait([task], timeout=.1)
                samples.append(sample())
            result = await task
            print(i, result.raw_text, result.provider_prompt_tokens, runtime._last,
                  "min free RAM / max VRAM", min(x for x,y in samples), max(y for x,y in samples),
                  "elapsed", round(time.monotonic()-start, 2))
            assert runtime._last["placement"] == "full GPU"
            assert runtime._last["actual_ctx"] == (4096 if i == 1 else 2048)
            assert json.loads(result.raw_text) == {"distance": i+2.25} and result.finish_reason == "stop"
            if i == 1:
                job = ace.Job("collision", "gpu")
                job.heavy = True
                a = np.zeros(160000, "i")
                mask = job.mask("shell", a, a, np.zeros(1), np.ones(1))
                print("shell", job.engine, job.reason, sample(), runtime._last)
                assert mask is not None and not mask.any() and runtime._last["loaded"] is False
                from unittest.mock import patch
                from benchmarks.hybrid import catalog, START, ScreeningMode, DataSourceStatus, cs
                records = catalog(40)
                pairs = [(a,b) for a in range(20) for b in range(20,40)]
                with patch.object(ace, "requested", return_value="gpu"):
                    summary, events, complete = cs._run_screening_core(
                        ScreeningMode.SATELLITES_VS_DEBRIS, START, START, "explicit", .25, 60, 5.,
                        None, None, records, pairs, len(records), 0, [],
                        {r.category: DataSourceStatus.PERSISTED for r in records},
                        DataSourceStatus.PERSISTED, False, True, cs.compute_dataset_id(records))
                print("screen", summary.fully_screened_pairs, summary.compute["stages"], sample())
                assert complete and events and "distance" in summary.compute["stages"]


if __name__ == "__main__":
    asyncio.run(main())
