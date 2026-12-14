import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { apiFetchJson } from '@/api/client';

import type { ComputeJob } from '@/types/api';

type Status = {
  mode: string; effective: string; locked: boolean; invalid: boolean;
  cuda: string; name?: string; cupy: boolean; error?: string; cooldown_s: number;
  cores: number; threads: number; jobs: number; workers: number; budget_mib: number;
  free_vram_mib?: number; queued?: number; reserved_mib?: number;
  ollama?: { model?: string; placement: string; configured_ctx?: number; ctx?: number;
    queued: number; reason?: string; tps?: number; duration_ms?: number; load_ms?: number };
  ollama_active?: boolean; last_success_ms?: number | null;
  host_cpu?: number; process_cpu?: number; ram_mib?: number; free_ram_mib?: number;
  device_gpu?: number; used_vram_mib?: number; total_vram_mib?: number; temperature_c?: number;
  pool_used?: number; pool_reserved?: number; active: ComputeJob[]; last?: ComputeJob | null;
};

const key = ['compute-status'];
const metric = (n?: number, unit = '%') => n == null ? 'Unavailable' : n + unit;

export function ComputePanel() {
  const [open, setOpen] = useState(false);
  return (
    <details className="rounded-xl border border-[#0B1220]/15 p-3 text-sm" onToggle={e => setOpen(e.currentTarget.open)}>
      <summary className="cursor-pointer text-base font-semibold">Compute Engine</summary>
      {open && <ComputeControls />}
    </details>
  );
}

function ComputeControls() {
  const [admin, setAdmin] = useState('');
  const client = useQueryClient();
  const status = useQuery({
    queryKey: key, retry: false, refetchInterval: 15000,
    queryFn: ({ signal }) => apiFetchJson<Status>('/api/compute/status', { signal }),
  });
  const update = useMutation({
    mutationFn: (mode: string) => apiFetchJson<Status>('/api/compute/' + (mode ? 'mode' : 'probe'), {
      method: 'POST', body: mode ? { mode } : undefined, timeoutMs: 30000,
      headers: { 'X-Kessler-Local': 'dashboard', ...(admin ? { 'X-Kessler-Compute-Admin': admin } : {}) },
    }),
    onSuccess: async data => {
      await client.cancelQueries({ queryKey: key });
      client.setQueryData(key, data);
      setAdmin('');
    },
  });
  const s = status.data;
  return (
    <div className="mt-3 space-y-3 break-words tabular-nums">
        {status.isLoading && <p>Reading host counters…</p>}
        {status.isError && <p role="alert">Compute telemetry unavailable.</p>}
        {s && <>
          <label className="block">Requested mode
            <select className="ml-2 rounded-lg border p-2" value={s.mode} disabled={s.locked || update.isPending}
              onChange={e => update.mutate(e.target.value)}>
              {['auto', 'cpu', 'gpu', 'hybrid'].map(m => <option key={m} value={m}>{m === 'auto' ? 'Auto' : m === 'hybrid' ? 'Hybrid' : m.toUpperCase()}</option>)}
            </select>
          </label>
          <p>Effective policy · {s.effective.toUpperCase()} {s.locked && '(server locked)'}</p>
          {s.invalid && <p role="alert">Invalid server configuration. CPU fallback active.</p>}
          <p>Changes affect subsequent jobs on this backend. Auto requires a measured benefit.</p>
          <input aria-label="Compute administrator key" autoComplete="off" type="password" value={admin}
            placeholder="Admin key if required" onChange={e => setAdmin(e.target.value)}
            className="w-full rounded-lg border p-2" />
          <button type="button" className="rounded-lg border px-3 py-2 disabled:opacity-50"
            disabled={s.mode === 'cpu' || update.isPending || s.cooldown_s > 0}
            onClick={() => update.mutate('')}>Check CUDA</button>
          {update.isPending && <span role="status"> Working…</span>}
          {update.isError && <p role="alert">{update.error.message}</p>}
          <p>{s.name ?? 'Device unavailable'} · CUDA {s.cuda} · CuPy {s.cupy ? 'installed' : 'unavailable'}</p>
          {s.error && <p>{s.error} {s.cooldown_s > 0 && '· Retry after ' + s.cooldown_s + ' s'}</p>}
          <div>
            <strong>Host and device</strong>
            <p>CPU {metric(s.host_cpu)} · {s.cores} logical cores</p>
            <p>RAM {s.ram_mib && s.free_ram_mib != null ? (s.ram_mib - s.free_ram_mib) + ' / ' + s.ram_mib + ' MiB' : 'Unavailable'}</p>
            <p>Available RAM {metric(s.free_ram_mib, ' MiB')} / Dedicated VRAM free {metric(s.free_vram_mib, ' MiB')}</p>
            <p>GPU {metric(s.device_gpu)} · {metric(s.temperature_c, ' °C')}</p>
            <p>VRAM {s.used_vram_mib != null ? s.used_vram_mib + ' / ' + s.total_vram_mib + ' MiB' : 'Unavailable'}</p>
          </div>
          <div>
            <strong>Kessler process</strong>
            <p>CPU {metric(s.process_cpu)} · {s.threads} native threads per pool</p>
            <p>{s.jobs} job slots · {s.workers} collision workers</p>
            <p>{s.queued ?? 0} waiting / {s.reserved_mib ?? 0} MiB reserved {s.ollama_active && '/ Ollama generating'}</p>
            {s.ollama && <div>
              <strong>Ollama {s.ollama.model}</strong>
              <p>Last placement {s.ollama.placement} / {s.ollama.queued} queued</p>
              {s.ollama.ctx && <p>Context {s.ollama.ctx} / {s.ollama.configured_ctx} configured</p>}
              {s.ollama.duration_ms != null && <p>{metric(s.ollama.tps, ' tokens/s')} / {s.ollama.duration_ms} ms including {metric(s.ollama.load_ms, ' ms')} load</p>}
              {s.ollama.reason && <p>{s.ollama.reason}</p>}
            </div>}
            {s.last_success_ms != null && <p>Last success {s.last_success_ms.toFixed(1)} ms</p>}
            <p>GPU budget {s.budget_mib} MiB</p>
            <p>Pool used {metric(s.pool_used, ' B')} · reserved {metric(s.pool_reserved, ' B')}</p>
          </div>
          {s.active.map(j => <p key={j.sequence}>Running {j.kind} · {j.engine}</p>)}
          {s.last ? <div>
            <strong>Last calculation · {s.last.state}</strong>
            <p>{s.last.kind.replaceAll('_',' ')} · {s.last.duration_ms.toFixed(1)} ms</p>
            <p>{s.last.mode} requested · {s.last.engine} used · {s.last.gpu_batches} CUDA batches</p>
            {!!s.last.window_samples && <p>Window {s.last.window_samples} samples ? Host budget {s.last.host_budget_mib} MiB</p>}
            {s.last.gpu_batches > 0 && <>
              <p>CUDA {s.last.stages?.join(', ')} ? Peak batch {s.last.peak_batch} elements</p>
              <p>Kernels {s.last.kernel_ms?.toFixed(2)} ms ? Transfers {s.last.transfer_ms?.toFixed(2)} ms ? {s.last.retries ?? 0} retries</p>
            </>}
            <p>Peak pool {s.last.peak_pool_mib.toFixed(2)} MiB</p>
            {s.last.reason && <p>{s.last.reason}</p>}
          </div> : <p>No completed calculations in this process.</p>}
        </>}
    </div>
  );
}
