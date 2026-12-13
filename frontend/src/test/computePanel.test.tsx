import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { ComputePanel } from '@/components/dashboard/ComputePanel';

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it('polls only after opening and separates host, effective policy and prior execution', async () => {
  const fetch = vi.fn(async (_url: string, init: RequestInit) => new Response(JSON.stringify({
    mode: init.body ? JSON.parse(String(init.body)).mode : 'auto',
    effective: 'cpu', active: [], cuda: 'unprobed', cupy: true, cores: 12, threads: 2,
    jobs: 2, workers: 1, budget_mib: 1024, host_cpu: 41, process_cpu: 3,
    last: { mode: 'gpu', engine: 'cpu', state: 'partial', reason: 'GPU busy',
      duration_ms: 14, gpu_batches: 0, peak_pool_mib: 0, kind: 'collision' },
  })));
  vi.stubGlobal('fetch', fetch);
  render(<QueryClientProvider client={new QueryClient()}><ComputePanel /></QueryClientProvider>);
  expect(fetch).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText('Compute Engine'));
  expect(await screen.findByText('GPU busy')).toBeInTheDocument();
  expect(screen.getByText(/GPU Unavailable/)).toBeInTheDocument();
  expect(screen.getByText(/CPU 41%/)).toBeInTheDocument();
  expect(screen.getByText(/CPU 3%/)).toBeInTheDocument();
  const select = screen.getByRole('combobox');
  expect(select.querySelectorAll('option')).toHaveLength(4);
  fireEvent.change(select, { target: { value: 'cpu' } });
  await waitFor(() => expect(select).toHaveValue('cpu'));
  expect(screen.getByText('Check CUDA')).toBeDisabled();
  expect(fetch.mock.calls[1]?.[0]).toMatch(/compute\/mode$/);
});
