import os

files = {
'dashboard/frontend/package.json': '''{
  "name": "pixelscale-hpc-dashboard",
  "private": true,
  "version": "1.0.0",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "tsc && vite build",
    "preview": "vite preview"
  },
  "dependencies": {
    "lucide-react": "^0.400.0",
    "react": "^18.3.1",
    "react-dom": "^18.3.1",
    "recharts": "^2.12.7"
  },
  "devDependencies": {
    "@types/react": "^18.3.3",
    "@types/react-dom": "^18.3.0",
    "@vitejs/plugin-react": "^4.3.1",
    "autoprefixer": "^10.4.19",
    "postcss": "^8.4.38",
    "tailwindcss": "^3.4.4",
    "typescript": "^5.5.2",
    "vite": "^5.3.1"
  }
}
''',

'dashboard/frontend/tsconfig.json': '''{
  "compilerOptions": {
    "target": "ES2020",
    "useDefineForClassFields": true,
    "lib": ["ES2020", "DOM", "DOM.Iterable"],
    "module": "ESNext",
    "skipLibCheck": true,
    "moduleResolution": "bundler",
    "allowImportingTsExtensions": true,
    "resolveJsonModule": true,
    "isolatedModules": true,
    "noEmit": true,
    "jsx": "react-jsx",
    "strict": true
  },
  "include": ["src"]
}
''',

'dashboard/frontend/vite.config.ts': '''import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true
      }
    }
  }
})
''',

'dashboard/frontend/tailwind.config.js': '''/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {}
  },
  plugins: []
}
''',

'dashboard/frontend/postcss.config.js': '''export default {
  plugins: {
    tailwindcss: {},
    autoprefixer: {},
  },
}
''',

'dashboard/frontend/index.html': '''<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>PixelScale HPC — Distributed Image Processing Console</title>
  </head>
  <body class="bg-slate-950 text-slate-100 antialiased">
    <div id="root"></div>
    <script type="module" src="/src/main.tsx"></script>
  </body>
</html>
''',

'dashboard/frontend/src/index.css': '''@tailwind base;
@tailwind components;
@tailwind utilities;

body {
  background-color: #020617;
  color: #f1f5f9;
  font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
''',

'dashboard/frontend/src/types.ts': '''export interface SystemSpecs {
  os: string;
  processor: string;
  logical_cores: number;
  ram_total_gb: number;
  ram_available_gb: number;
  engine_ready: boolean;
  mpi_ready: boolean;
  engine_path: string;
  mpiexec_path: string;
}

export interface JobRecord {
  job_id: string;
  type: 'single_image' | 'batch' | 'benchmark';
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  created_at: string;
  started_at?: string;
  finished_at?: string;
  input_file?: string;
  output_file?: string;
  input_dir?: string;
  output_dir?: string;
  config: Record<string, any>;
  metrics: Record<string, any>;
  stdout: string;
  stderr: string;
}

export interface BenchmarkResult {
  experiment_label: string;
  mode: string;
  mpi_processes: number;
  omp_threads: number;
  total_workers: number;
  partition: string;
  tile_size: number;
  schedule: string;
  width: number;
  height: number;
  mean_ms: number;
  compute_ms: number;
  scatter_ms: number;
  halo_ms: number;
  gather_ms: number;
  speedup: number;
  efficiency_pct: number;
  throughput_mp_sec: number;
  comm_overhead_pct: number;
  peak_ram_mb: number;
  suite: string;
}

export interface OverviewData {
  total_processed_images: number;
  total_processed_megapixels: number;
  completed_jobs: number;
  failed_jobs: number;
  running_jobs: number;
  recent_jobs: JobRecord[];
  latest_best_benchmark: BenchmarkResult | null;
  current_config: Record<string, any>;
}
''',

'dashboard/frontend/src/main.tsx': '''import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App.tsx'
import './index.css'

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
)
''',

'dashboard/frontend/src/App.tsx': '''import React, { useState, useEffect } from 'react';
import {
  Activity, Image as ImageIcon, Layers, Gauge, BarChart3,
  History, Cpu, Settings as SettingsIcon, Terminal, Download,
  Play, RefreshCw, XCircle, CheckCircle2, AlertTriangle, Upload
} from 'lucide-react';
import {
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip,
  CartesianGrid, LineChart, Line, Legend
} from 'recharts';
import { SystemSpecs, JobRecord, BenchmarkResult, OverviewData } from './types';

type Page = 'overview' | 'process' | 'batch' | 'benchmark' | 'analytics' | 'history' | 'system' | 'settings';

export default function App() {
  const [page, setPage] = useState<Page>('overview');
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [systemSpecs, setSystemSpecs] = useState<SystemSpecs | null>(null);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [suiteResults, setSuiteResults] = useState<BenchmarkResult[]>([]);
  const [interactiveResults, setInteractiveResults] = useState<BenchmarkResult[]>([]);
  const [settingsJson, setSettingsJson] = useState<any>(null);

  const fetchAll = async () => {
    try {
      const [ov, sys, jbs, an, st] = await Promise.all([
        fetch('/api/overview').then(r => r.json()),
        fetch('/api/system-info').then(r => r.json()),
        fetch('/api/jobs').then(r => r.json()),
        fetch('/api/analytics').then(r => r.json()),
        fetch('/api/settings').then(r => r.json()),
      ]);
      setOverview(ov);
      setSystemSpecs(sys);
      setJobs(jbs);
      setSuiteResults(an.suite_results || []);
      setInteractiveResults(an.interactive_results || []);
      setSettingsJson(st);
    } catch (e) {
      console.error('API poll failed:', e);
    }
  };

  useEffect(() => {
    fetchAll();
    const timer = setInterval(fetchAll, 2500);
    return () => clearInterval(timer);
  }, []);

  const navItems: { id: Page; label: string; icon: React.ReactNode }[] = [
    { id: 'overview', label: 'Overview', icon: <Activity className="w-4 h-4" /> },
    { id: 'process', label: 'Image Processing', icon: <ImageIcon className="w-4 h-4" /> },
    { id: 'batch', label: 'Batch Processing', icon: <Layers className="w-4 h-4" /> },
    { id: 'benchmark', label: 'Benchmarking', icon: <Gauge className="w-4 h-4" /> },
    { id: 'analytics', label: 'Performance Analytics', icon: <BarChart3 className="w-4 h-4" /> },
    { id: 'history', label: 'Processing History', icon: <History className="w-4 h-4" /> },
    { id: 'system', label: 'System Information', icon: <Cpu className="w-4 h-4" /> },
    { id: 'settings', label: 'Settings', icon: <SettingsIcon className="w-4 h-4" /> },
  ];

  return (
    <div className="min-h-screen flex bg-slate-950 text-slate-100">
      {/* Sidebar */}
      <aside className="w-64 bg-slate-900/90 border-r border-slate-800 flex flex-col">
        <div className="p-5 border-b border-slate-800">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-indigo-500 to-cyan-400 flex items-center justify-center font-bold text-slate-950">
              PS
            </div>
            <div>
              <h1 className="font-bold tracking-tight text-sm text-white">PIXELSCALE HPC</h1>
              <p className="text-[11px] text-cyan-400 font-mono">Hybrid MPI + OpenMP</p>
            </div>
          </div>
        </div>

        <nav className="flex-1 p-3 space-y-1">
          {navItems.map(item => (
            <button
              key={item.id}
              onClick={() => setPage(item.id)}
              className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors ${
                page === item.id
                  ? 'bg-indigo-600/20 text-indigo-300 border border-indigo-500/30'
                  : 'text-slate-400 hover:bg-slate-800/70 hover:text-slate-200'
              }`}
            >
              {item.icon}
              {item.label}
            </button>
          ))}
        </nav>

        <div className="p-4 border-t border-slate-800 text-xs space-y-1.5">
          <div className="flex items-center justify-between text-slate-400">
            <span>C++ Engine</span>
            <span className={systemSpecs?.engine_ready ? 'text-emerald-400 font-mono' : 'text-rose-400'}>
              {systemSpecs?.engine_ready ? 'ONLINE' : 'OFFLINE'}
            </span>
          </div>
          <div className="flex items-center justify-between text-slate-400">
            <span>MS-MPI Runtime</span>
            <span className={systemSpecs?.mpi_ready ? 'text-emerald-400 font-mono' : 'text-rose-400'}>
              {systemSpecs?.mpi_ready ? 'READY' : 'MISSING'}
            </span>
          </div>
          <div className="flex items-center justify-between text-slate-400">
            <span>Active Workers</span>
            <span className="text-slate-200 font-mono">{systemSpecs?.logical_cores || 8} Threads</span>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto p-6 md:p-8">
        {page === 'overview' && <OverviewPage overview={overview} onNavigate={setPage} />}
        {page === 'process' && <ImageProcessingPage jobs={jobs} onRefresh={fetchAll} />}
        {page === 'batch' && <BatchProcessingPage jobs={jobs} onRefresh={fetchAll} />}
        {page === 'benchmark' && <BenchmarkingPage jobs={jobs} onRefresh={fetchAll} />}
        {page === 'analytics' && <AnalyticsPage suiteResults={suiteResults} interactiveResults={interactiveResults} />}
        {page === 'history' && <HistoryPage jobs={jobs} onRefresh={fetchAll} />}
        {page === 'system' && <SystemPage specs={systemSpecs} />}
        {page === 'settings' && <SettingsPage settings={settingsJson} onRefresh={fetchAll} />}
      </main>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 1. OVERVIEW PAGE                                                           */
/* -------------------------------------------------------------------------- */
function OverviewPage({ overview, onNavigate }: { overview: OverviewData | null; onNavigate: (p: Page) => void }) {
  const best = overview?.latest_best_benchmark;
  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold text-white">Cluster & Engine Overview</h2>
          <p className="text-slate-400 text-sm">Real-time telemetry from the Hybrid MPI + OpenMP C++17 Engine</p>
        </div>
        <button onClick={() => onNavigate('process')} className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-sm font-medium flex items-center gap-2">
          <Play className="w-4 h-4" /> New Processing Job
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <StatCard title="Processed Images" value={String(overview?.total_processed_images ?? 0)} sub="Real UI/Batch Executions" color="text-cyan-400" />
        <StatCard title="Processed Pixels" value={`${overview?.total_processed_megapixels ?? 0} MP`} sub="Total Megapixels Computed" color="text-indigo-400" />
        <StatCard title="Completed / Failed" value={`${overview?.completed_jobs ?? 0} / ${overview?.failed_jobs ?? 0}`} sub={`${overview?.running_jobs ?? 0} currently running`} color="text-emerald-400" />
        <StatCard
          title="Peak Benchmark Speedup"
          value={best ? `${best.speedup.toFixed(2)}x` : 'N/A'}
          sub={best ? `${best.experiment_label} (${best.throughput_mp_sec.toFixed(1)} MP/s)` : 'Run suite'}
          color="text-amber-400"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
          <h3 className="font-semibold text-white mb-4 flex items-center gap-2"><History className="w-4 h-4 text-indigo-400" /> Recent Jobs</h3>
          {overview?.recent_jobs?.length ? (
            <div className="space-y-2.5">
              {overview.recent_jobs.slice(0, 6).map(j => (
                <div key={j.job_id} className="flex items-center justify-between p-3 rounded-lg bg-slate-950/70 border border-slate-800/80 text-sm">
                  <div>
                    <span className="font-mono text-xs text-indigo-400 mr-2">#{j.job_id}</span>
                    <span className="font-medium capitalize">{j.type.replace('_', ' ')}</span>
                    <span className="text-slate-500 text-xs ml-2">({j.config?.filter || j.config?.filter_name})</span>
                  </div>
                  <StatusBadge status={j.status} />
                </div>
              ))}
            </div>
          ) : (
            <p className="text-slate-500 text-sm">No jobs launched from dashboard yet. Try Image Processing or Benchmarking!</p>
          )}
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
          <h3 className="font-semibold text-white mb-4 flex items-center gap-2"><SettingsIcon className="w-4 h-4 text-cyan-400" /> Default Engine Configuration</h3>
          <pre className="bg-slate-950 p-4 rounded-lg text-xs text-cyan-300 font-mono overflow-x-auto border border-slate-800">
            {JSON.stringify(overview?.current_config || {}, null, 2)}
          </pre>
        </div>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 2. IMAGE PROCESSING PAGE                                                   */
/* -------------------------------------------------------------------------- */
function ImageProcessingPage({ jobs, onRefresh }: { jobs: JobRecord[]; onRefresh: () => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>('');
  const [mode, setMode] = useState('hybrid');
  const [procs, setProcs] = useState(4);
  const [threads, setThreads] = useState(2);
  const [filterName, setFilterName] = useState('sobel');
  const [partition, setPartition] = useState('tile');
  const [tileSize, setTileSize] = useState(256);
  const [border, setBorder] = useState('replicate');
  const [kernelSize, setKernelSize] = useState(3);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (f) {
      setFile(f);
      setPreviewUrl(URL.createObjectURL(f));
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    setSubmitting(true);
    const fd = new FormData();
    fd.append('file', file);
    fd.append('mode', mode);
    fd.append('mpi_processes', String(procs));
    fd.append('omp_threads', String(threads));
    fd.append('filter_name', filterName);
    fd.append('partition', partition);
    fd.append('tile_size', String(tileSize));
    fd.append('border', border);
    fd.append('kernel_size', String(kernelSize));

    const res = await fetch('/api/process-image', { method: 'POST', body: fd });
    const data = await res.json();
    setActiveJobId(data.job_id);
    setSubmitting(false);
    onRefresh();
  };

  const activeJob = jobs.find(j => j.job_id === activeJobId) || jobs.find(j => j.type === 'single_image');

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">Distributed Image Processing</h2>
        <p className="text-slate-400 text-sm">Upload an image to execute real parallel C++ convolution via MPI + OpenMP</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <form onSubmit={handleSubmit} className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4">
          <div>
            <label className="block text-xs font-medium text-slate-400 mb-2">Upload Image (PNG / JPG / BMP)</label>
            <label className="flex flex-col items-center justify-center border-2 border-dashed border-slate-700 hover:border-indigo-500 rounded-lg p-4 cursor-pointer bg-slate-950/50">
              <Upload className="w-6 h-6 text-indigo-400 mb-1" />
              <span className="text-xs text-slate-300">{file ? file.name : 'Click to select image'}</span>
              <input type="file" accept="image/*" onChange={handleFileChange} className="hidden" />
            </label>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Execution Mode</label>
              <select value={mode} onChange={e => setMode(e.target.value)} className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-sm">
                <option value="hybrid">Hybrid (MPI+OMP)</option>
                <option value="mpi">MPI-Only</option>
                <option value="openmp">OpenMP-Only</option>
                <option value="sequential">Sequential</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Filter</label>
              <select value={filterName} onChange={e => setFilterName(e.target.value)} className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-sm">
                <option value="sobel">Sobel Edge</option>
                <option value="gaussian">Gaussian Blur</option>
                <option value="box">Box Blur</option>
                <option value="laplacian">Laplacian Edge</option>
                <option value="sharpen">Sharpen</option>
                <option value="emboss">Emboss</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-slate-400 mb-1">MPI Processes</label>
              <input type="number" min={1} max={16} value={procs} onChange={e => setProcs(Number(e.target.value))} className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-sm" />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">OpenMP Threads</label>
              <input type="number" min={1} max={16} value={threads} onChange={e => setThreads(Number(e.target.value))} className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-sm" />
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Partition</label>
              <select value={partition} onChange={e => setPartition(e.target.value)} className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-xs">
                <option value="tile">2D Tiles</option>
                <option value="row">1D Row</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Tile Size</label>
              <select value={tileSize} onChange={e => setTileSize(Number(e.target.value))} className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-xs">
                <option value={128}>128</option>
                <option value={256}>256</option>
                <option value={512}>512</option>
                <option value={1024}>1024</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Kernel</label>
              <select value={kernelSize} onChange={e => setKernelSize(Number(e.target.value))} className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-xs">
                <option value={3}>3x3</option>
                <option value={5}>5x5</option>
                <option value={7}>7x7</option>
              </select>
            </div>
          </div>

          <div>
            <label className="block text-xs text-slate-400 mb-1">Border Policy</label>
            <select value={border} onChange={e => setBorder(e.target.value)} className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-sm">
              <option value="replicate">Replicate (Clamp)</option>
              <option value="reflect">Reflect (Mirror)</option>
              <option value="constant">Constant (Zero)</option>
            </select>
          </div>

          <button disabled={!file || submitting} className="w-full py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 font-medium text-sm flex items-center justify-center gap-2">
            <Play className="w-4 h-4" /> {submitting ? 'Dispatching...' : 'Run C++ Parallel Filter'}
          </button>
        </form>

        {/* Before / After & Telemetry */}
        <div className="lg:col-span-2 space-y-4">
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
            <div className="flex items-center justify-between mb-4">
              <h3 className="font-semibold text-white">Before & After Visual Inspection</h3>
              {activeJob && <StatusBadge status={activeJob.status} />}
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="bg-slate-950 border border-slate-800 rounded-lg p-3">
                <p className="text-xs text-slate-400 mb-2">Original Input</p>
                {activeJob?.input_file ? (
                  <img src={`/api/files/uploads/${activeJob.input_file}`} alt="Original" className="w-full h-64 object-contain rounded" />
                ) : previewUrl ? (
                  <img src={previewUrl} alt="Preview" className="w-full h-64 object-contain rounded" />
                ) : (
                  <div className="h-64 flex items-center justify-center text-slate-600 text-xs">No image uploaded</div>
                )}
              </div>

              <div className="bg-slate-950 border border-slate-800 rounded-lg p-3">
                <div className="flex items-center justify-between mb-2">
                  <p className="text-xs text-slate-400">Processed Output</p>
                  {activeJob?.status === 'completed' && activeJob.output_file && (
                    <a href={`/api/files/outputs/${activeJob.output_file}`} download className="text-xs text-cyan-400 hover:underline flex items-center gap-1">
                      <Download className="w-3 h-3" /> Download
                    </a>
                  )}
                </div>
                {activeJob?.status === 'completed' && activeJob.output_file ? (
                  <img src={`/api/files/outputs/${activeJob.output_file}`} alt="Output" className="w-full h-64 object-contain rounded" />
                ) : (
                  <div className="h-64 flex items-center justify-center text-slate-600 text-xs">
                    {activeJob?.status === 'running' ? 'Executing parallel convolution...' : 'Output will appear here'}
                  </div>
                )}
              </div>
            </div>

            {activeJob?.metrics && Object.keys(activeJob.metrics).length > 0 && (
              <div className="grid grid-cols-4 gap-3 mt-4 pt-4 border-t border-slate-800 text-xs">
                <div><span className="text-slate-400">Mean Time:</span> <span className="font-mono text-white">{activeJob.metrics.mean_ms?.toFixed(2)} ms</span></div>
                <div><span className="text-slate-400">Throughput:</span> <span className="font-mono text-emerald-400">{activeJob.metrics.throughput_mp_sec?.toFixed(2)} MP/s</span></div>
                <div><span className="text-slate-400">Peak RAM:</span> <span className="font-mono text-cyan-400">{activeJob.metrics.peak_ram_mb?.toFixed(1)} MB</span></div>
                <div><span className="text-slate-400">Dimensions:</span> <span className="font-mono text-white">{activeJob.metrics.width}x{activeJob.metrics.height}</span></div>
              </div>
            )}
          </div>

          {activeJob?.stdout && (
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
              <p className="text-xs font-mono text-slate-400 mb-2 flex items-center gap-1.5"><Terminal className="w-3.5 h-3.5" /> C++ Engine Output</p>
              <pre className="text-xs font-mono text-emerald-300 bg-slate-950 p-3 rounded-lg overflow-x-auto max-h-40">{activeJob.stdout}</pre>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 3. BATCH PROCESSING PAGE                                                   */
/* -------------------------------------------------------------------------- */
function BatchProcessingPage({ jobs, onRefresh }: { jobs: JobRecord[]; onRefresh: () => void }) {
  const [subdir, setSubdir] = useState('examples/batch_input');
  const [filterName, setFilterName] = useState('sobel');
  const [procs, setProcs] = useState(4);
  const [threads, setThreads] = useState(2);
  const [recursive, setRecursive] = useState(false);

  const runBatch = async (e: React.FormEvent) => {
    e.preventDefault();
    await fetch('/api/process-batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ input_subdir: subdir, filter_name: filterName, mpi_processes: procs, omp_threads: threads, recursive })
    });
    onRefresh();
  };

  const batchJobs = jobs.filter(j => j.type === 'batch');

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">Distributed Batch Directory Queue</h2>
        <p className="text-slate-400 text-sm">Dynamic Master-Worker MPI task queue processing directories with bounded memory</p>
      </div>

      <form onSubmit={runBatch} className="bg-slate-900 border border-slate-800 rounded-xl p-5 grid grid-cols-1 md:grid-cols-5 gap-4 items-end">
        <div className="md:col-span-2">
          <label className="block text-xs text-slate-400 mb-1">Project Subdirectory</label>
          <input value={subdir} onChange={e => setSubdir(e.target.value)} className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-sm font-mono" />
        </div>
        <div>
          <label className="block text-xs text-slate-400 mb-1">Filter</label>
          <select value={filterName} onChange={e => setFilterName(e.target.value)} className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-sm">
            <option value="sobel">Sobel</option>
            <option value="gaussian">Gaussian</option>
            <option value="box">Box Blur</option>
            <option value="laplacian">Laplacian</option>
            <option value="sharpen">Sharpen</option>
          </select>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="block text-xs text-slate-400 mb-1">MPI Ranks</label>
            <input type="number" min={2} max={16} value={procs} onChange={e => setProcs(Number(e.target.value))} className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-sm" />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">OMP Thr</label>
            <input type="number" min={1} max={16} value={threads} onChange={e => setThreads(Number(e.target.value))} className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-sm" />
          </div>
        </div>
        <button className="py-2 px-4 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-sm font-medium flex items-center justify-center gap-2">
          <Play className="w-4 h-4" /> Start Batch
        </button>
      </form>

      <div className="space-y-3">
        {batchJobs.map(j => (
          <div key={j.job_id} className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-2">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-3">
                <span className="font-mono text-xs text-indigo-400">#{j.job_id}</span>
                <span className="text-sm font-medium">{j.input_dir}</span>
                <span className="text-xs text-slate-400">→ {j.output_dir}</span>
              </div>
              <StatusBadge status={j.status} />
            </div>
            {j.metrics && j.metrics.completed !== undefined && (
              <div className="grid grid-cols-5 gap-3 text-xs bg-slate-950 p-3 rounded-lg border border-slate-800">
                <div>Completed: <span className="text-emerald-400 font-mono">{j.metrics.completed}</span></div>
                <div>Failed: <span className="text-rose-400 font-mono">{j.metrics.failed}</span></div>
                <div>Skipped: <span className="text-amber-400 font-mono">{j.metrics.skipped}</span></div>
                <div>Time: <span className="text-white font-mono">{j.metrics.total_time_ms?.toFixed(1)} ms</span></div>
                <div>Throughput: <span className="text-cyan-400 font-mono">{j.metrics.throughput_mp_sec?.toFixed(2)} MP/s</span></div>
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 4. BENCHMARKING PAGE                                                       */
/* -------------------------------------------------------------------------- */
function BenchmarkingPage({ jobs, onRefresh }: { jobs: JobRecord[]; onRefresh: () => void }) {
  const [mode, setMode] = useState('hybrid');
  const [procs, setProcs] = useState(4);
  const [threads, setThreads] = useState(2);
  const [width, setWidth] = useState(2048);
  const [height, setHeight] = useState(2048);
  const [partition, setPartition] = useState('tile');
  const [tileSize, setTileSize] = useState(256);
  const [schedule, setSchedule] = useState('static');
  const [iterations, setIterations] = useState(3);

  const launchBench = async (e: React.FormEvent) => {
    e.preventDefault();
    await fetch('/api/benchmark', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        mode, mpi_processes: procs, omp_threads: threads, width, height,
        filter_name: 'sobel', partition, tile_size: tileSize, schedule, iterations
      })
    });
    onRefresh();
  };

  const benchJobs = jobs.filter(j => j.type === 'benchmark');

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">Interactive HPC Benchmark Runner</h2>
        <p className="text-slate-400 text-sm">Execute live warm-up + multi-iteration experiments across configurations</p>
      </div>

      <form onSubmit={launchBench} className="bg-slate-900 border border-slate-800 rounded-xl p-5 grid grid-cols-2 md:grid-cols-5 gap-4 items-end">
        <div>
          <label className="block text-xs text-slate-400 mb-1">Mode</label>
          <select value={mode} onChange={e => setMode(e.target.value)} className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-sm">
            <option value="hybrid">Hybrid</option>
            <option value="mpi">MPI-Only</option>
            <option value="openmp">OpenMP-Only</option>
            <option value="sequential">Sequential</option>
          </select>
        </div>
        <div>
          <label className="block text-xs text-slate-400 mb-1">MPI Procs / OMP Thr</label>
          <div className="flex gap-2">
            <input type="number" min={1} max={16} value={procs} onChange={e => setProcs(Number(e.target.value))} className="w-1/2 bg-slate-950 border border-slate-700 rounded-lg p-2 text-sm" />
            <input type="number" min={1} max={16} value={threads} onChange={e => setThreads(Number(e.target.value))} className="w-1/2 bg-slate-950 border border-slate-700 rounded-lg p-2 text-sm" />
          </div>
        </div>
        <div>
          <label className="block text-xs text-slate-400 mb-1">Image Size (NxN)</label>
          <select value={width} onChange={e => { const v = Number(e.target.value); setWidth(v); setHeight(v); }} className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-sm">
            <option value={1024}>1024 x 1024</option>
            <option value={2048}>2048 x 2048</option>
            <option value={4096}>4096 x 4096</option>
            <option value={8192}>8192 x 8192</option>
          </select>
        </div>
        <div>
          <label className="block text-xs text-slate-400 mb-1">Partition / Tile</label>
          <div className="flex gap-2">
            <select value={partition} onChange={e => setPartition(e.target.value)} className="w-1/2 bg-slate-950 border border-slate-700 rounded-lg p-2 text-xs">
              <option value="tile">2D Tile</option>
              <option value="row">Row</option>
            </select>
            <select value={tileSize} onChange={e => setTileSize(Number(e.target.value))} className="w-1/2 bg-slate-950 border border-slate-700 rounded-lg p-2 text-xs">
              <option value={128}>128</option>
              <option value={256}>256</option>
              <option value={512}>512</option>
            </select>
          </div>
        </div>
        <button className="py-2 px-4 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-sm font-medium flex items-center justify-center gap-2">
          <Gauge className="w-4 h-4" /> Run Experiment
        </button>
      </form>

      <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
        <table className="w-full text-sm text-left">
          <thead className="bg-slate-950 text-slate-400 text-xs uppercase">
            <tr>
              <th className="p-3">Job</th><th className="p-3">Config</th><th className="p-3">Dims</th>
              <th className="p-3">Mean (ms)</th><th className="p-3">Throughput</th><th className="p-3">Comm %</th><th className="p-3">Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800">
            {benchJobs.map(j => (
              <tr key={j.job_id} className="hover:bg-slate-800/30">
                <td className="p-3 font-mono text-xs text-indigo-400">#{j.job_id}</td>
                <td className="p-3">{j.config.mode} ({j.config.mpi_processes}x{j.config.omp_threads}, {j.config.partition})</td>
                <td className="p-3 font-mono text-xs">{j.config.width}x{j.config.height}</td>
                <td className="p-3 font-mono">{j.metrics?.mean_ms ? j.metrics.mean_ms.toFixed(2) : '—'}</td>
                <td className="p-3 font-mono text-emerald-400">{j.metrics?.throughput_mp_sec ? `${j.metrics.throughput_mp_sec.toFixed(2)} MP/s` : '—'}</td>
                <td className="p-3 font-mono">{j.metrics?.comm_overhead_pct !== undefined ? `${j.metrics.comm_overhead_pct.toFixed(1)}%` : '—'}</td>
                <td className="p-3"><StatusBadge status={j.status} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 5. PERFORMANCE ANALYTICS PAGE (RECHARTS)                                   */
/* -------------------------------------------------------------------------- */
function AnalyticsPage({ suiteResults, interactiveResults }: { suiteResults: BenchmarkResult[]; interactiveResults: BenchmarkResult[] }) {
  const strong = suiteResults.filter(r => r.suite === 'strong_scaling');
  const tiles = suiteResults.filter(r => r.suite === 'tile_sweep' || r.suite === 'schedule_sweep');

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">Performance Analytics</h2>
          <p className="text-slate-400 text-sm">Measured strong scaling, parallel efficiency, cache locality & communication overhead</p>
        </div>
        <div className="flex gap-2">
          <a href="/api/analytics/download/csv" className="px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium flex items-center gap-1.5 border border-slate-700">
            <Download className="w-3.5 h-3.5" /> Export CSV
          </a>
          <a href="/api/analytics/download/json" className="px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium flex items-center gap-1.5 border border-slate-700">
            <Download className="w-3.5 h-3.5" /> Export JSON
          </a>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">Execution Time (ms) — 4096×4096 Sobel</h3>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={strong} layout="vertical" margin={{ left: 30, right: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis type="number" stroke="#94a3b8" fontSize={11} />
              <YAxis dataKey="experiment_label" type="category" width={140} stroke="#94a3b8" fontSize={10} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
              <Bar dataKey="mean_ms" fill="#6366f1" radius={[0, 4, 4, 0]} name="Mean Time (ms)" />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">Speedup S(p) & Parallel Efficiency (%)</h3>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={strong}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="experiment_label" stroke="#94a3b8" fontSize={9} angle={-25} textAnchor="end" height={60} />
              <YAxis stroke="#94a3b8" fontSize={11} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
              <Legend />
              <Line type="monotone" dataKey="speedup" stroke="#22d3ee" strokeWidth={2.5} name="Speedup S(p)" />
              <Line type="monotone" dataKey="throughput_mp_sec" stroke="#10b981" strokeWidth={2} name="Throughput (MP/s)" />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">Compute vs MPI Communication Breakdown (ms)</h3>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={strong.filter(r => r.mpi_processes > 1 || r.mode === 'MPI' || r.mode === 'Hybrid')}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="experiment_label" stroke="#94a3b8" fontSize={9} angle={-20} textAnchor="end" height={55} />
              <YAxis stroke="#94a3b8" fontSize={11} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
              <Legend />
              <Bar dataKey="compute_ms" stackId="a" fill="#3b82f6" name="Compute" />
              <Bar dataKey="scatter_ms" stackId="a" fill="#f59e0b" name="Scatter" />
              <Bar dataKey="halo_ms" stackId="a" fill="#ef4444" name="Halo" />
              <Bar dataKey="gather_ms" stackId="a" fill="#10b981" name="Gather" />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">2D Tile Size (L2 Cache Locality) & OpenMP Scheduling</h3>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={tiles}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="experiment_label" stroke="#94a3b8" fontSize={10} angle={-15} textAnchor="end" height={50} />
              <YAxis stroke="#94a3b8" fontSize={11} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
              <Bar dataKey="mean_ms" fill="#ec4899" radius={[4, 4, 0, 0]} name="Mean Time (ms)" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {interactiveResults.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-3">UI-Triggered Benchmark Runs ({interactiveResults.length})</h3>
          <div className="text-xs text-slate-400">Live experiments launched from the Benchmarking tab appear in your Processing History.</div>
        </div>
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 6. PROCESSING HISTORY PAGE                                                 */
/* -------------------------------------------------------------------------- */
function HistoryPage({ jobs, onRefresh }: { jobs: JobRecord[]; onRefresh: () => void }) {
  const [selected, setSelected] = useState<JobRecord | null>(null);

  const cancelJob = async (id: string) => {
    await fetch(`/api/jobs/${id}`, { method: 'DELETE' });
    onRefresh();
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold text-white">Processing History & Logs</h2>
          <p className="text-slate-400 text-sm">Inspect C++ stdout, stderr, and job execution metadata</p>
        </div>
        <button onClick={onRefresh} className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs flex items-center gap-1.5">
          <RefreshCw className="w-3.5 h-3.5" /> Refresh
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
          <table className="w-full text-sm text-left">
            <thead className="bg-slate-950 text-slate-400 text-xs uppercase">
              <tr>
                <th className="p-3">ID</th><th className="p-3">Type</th><th className="p-3">Created</th><th className="p-3">Status</th><th className="p-3">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800">
              {jobs.map(j => (
                <tr key={j.job_id} onClick={() => setSelected(j)} className="hover:bg-slate-800/40 cursor-pointer">
                  <td className="p-3 font-mono text-xs text-indigo-400">#{j.job_id}</td>
                  <td className="p-3 capitalize">{j.type.replace('_', ' ')}</td>
                  <td className="p-3 text-xs text-slate-400">{new Date(j.created_at).toLocaleTimeString()}</td>
                  <td className="p-3"><StatusBadge status={j.status} /></td>
                  <td className="p-3">
                    {j.status === 'running' && (
                      <button onClick={e => { e.stopPropagation(); cancelJob(j.job_id); }} className="text-xs text-rose-400 hover:underline">
                        Cancel
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
          <h3 className="text-sm font-semibold text-white mb-3">Job Inspector</h3>
          {selected ? (
            <div className="space-y-3 text-xs">
              <div><span className="text-slate-400">Job ID:</span> <span className="font-mono text-indigo-400">#{selected.job_id}</span></div>
              <div>
                <p className="text-slate-400 mb-1">STDOUT:</p>
                <pre className="bg-slate-950 p-2.5 rounded text-emerald-300 font-mono overflow-x-auto max-h-48">{selected.stdout || '(empty)'}</pre>
              </div>
              {selected.stderr && (
                <div>
                  <p className="text-slate-400 mb-1">STDERR:</p>
                  <pre className="bg-slate-950 p-2.5 rounded text-rose-300 font-mono overflow-x-auto max-h-32">{selected.stderr}</pre>
                </div>
              )}
            </div>
          ) : (
            <p className="text-xs text-slate-500">Click any job row to inspect its console output.</p>
          )}
        </div>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 7. SYSTEM INFORMATION PAGE                                                 */
/* -------------------------------------------------------------------------- */
function SystemPage({ specs }: { specs: SystemSpecs | null }) {
  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">Hardware & Toolchain Diagnostics</h2>
        <p className="text-slate-400 text-sm">Verified host processor topology, memory capacity, and MPI/C++ binary status</p>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-3 text-sm">
          <h3 className="font-semibold text-indigo-300">Host Compute Node</h3>
          <div className="flex justify-between border-b border-slate-800 pb-2"><span className="text-slate-400">OS</span><span className="font-mono">{specs?.os}</span></div>
          <div className="flex justify-between border-b border-slate-800 pb-2"><span className="text-slate-400">Processor</span><span className="font-mono text-xs">{specs?.processor}</span></div>
          <div className="flex justify-between border-b border-slate-800 pb-2"><span className="text-slate-400">Logical Hardware Threads</span><span className="font-mono">{specs?.logical_cores}</span></div>
          <div className="flex justify-between"><span className="text-slate-400">RAM (Available / Total)</span><span className="font-mono">{specs?.ram_available_gb} GB / {specs?.ram_total_gb} GB</span></div>
        </div>
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-3 text-sm">
          <h3 className="font-semibold text-cyan-300">HPC Engine Integration</h3>
          <div className="flex justify-between border-b border-slate-800 pb-2"><span className="text-slate-400">C++ Engine Status</span><span className={specs?.engine_ready ? 'text-emerald-400 font-mono' : 'text-rose-400'}>{specs?.engine_ready ? 'COMPILED & READY' : 'NOT FOUND'}</span></div>
          <div className="flex justify-between border-b border-slate-800 pb-2"><span className="text-slate-400">MS-MPI Runtime</span><span className={specs?.mpi_ready ? 'text-emerald-400 font-mono' : 'text-rose-400'}>{specs?.mpi_ready ? 'INSTALLED' : 'MISSING'}</span></div>
          <div className="text-xs text-slate-400 pt-1">Engine Binary:<div className="font-mono text-slate-300 truncate mt-0.5">{specs?.engine_path}</div></div>
          <div className="text-xs text-slate-400">MPI Launcher:<div className="font-mono text-slate-300 truncate mt-0.5">{specs?.mpiexec_path}</div></div>
        </div>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 8. SETTINGS PAGE                                                           */
/* -------------------------------------------------------------------------- */
function SettingsPage({ settings, onRefresh }: { settings: any; onRefresh: () => void }) {
  const [text, setText] = useState('');
  const [savedMsg, setSavedMsg] = useState('');

  useEffect(() => {
    if (settings) setText(JSON.stringify(settings, null, 2));
  }, [settings]);

  const handleSave = async () => {
    try {
      const parsed = JSON.parse(text);
      const res = await fetch('/api/settings', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(parsed)
      });
      if (res.ok) {
        setSavedMsg('Saved default_config.json!');
        onRefresh();
        setTimeout(() => setSavedMsg(''), 3000);
      }
    } catch {
      setSavedMsg('Invalid JSON syntax.');
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold text-white">Framework Settings</h2>
          <p className="text-slate-400 text-sm">Edit <code>config/default_config.json</code> used by CLI and automated runners</p>
        </div>
        <button onClick={handleSave} className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-sm font-medium">
          Save Configuration
        </button>
      </div>
      {savedMsg && <div className="text-xs text-emerald-400 font-mono">{savedMsg}</div>}
      <textarea
        value={text}
        onChange={e => setText(e.target.value)}
        rows={18}
        className="w-full bg-slate-900 border border-slate-800 rounded-xl p-4 font-mono text-sm text-cyan-300 focus:outline-none focus:border-indigo-500"
      />
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* SHARED UI COMPONENTS                                                       */
/* -------------------------------------------------------------------------- */
function StatCard({ title, value, sub, color }: { title: string; value: string; sub: string; color: string }) {
  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
      <p className="text-xs text-slate-400 font-medium">{title}</p>
      <p className={`text-2xl font-bold mt-1 font-mono ${color}`}>{value}</p>
      <p className="text-[11px] text-slate-500 mt-1">{sub}</p>
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  const map: Record<string, { cls: string; icon: React.ReactNode }> = {
    completed: { cls: 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30', icon: <CheckCircle2 className="w-3 h-3" /> },
    running: { cls: 'bg-indigo-500/10 text-indigo-400 border-indigo-500/30 animate-pulse', icon: <RefreshCw className="w-3 h-3 animate-spin" /> },
    queued: { cls: 'bg-amber-500/10 text-amber-400 border-amber-500/30', icon: <RefreshCw className="w-3 h-3" /> },
    failed: { cls: 'bg-rose-500/10 text-rose-400 border-rose-500/30', icon: <AlertTriangle className="w-3 h-3" /> },
    cancelled: { cls: 'bg-slate-500/10 text-slate-400 border-slate-500/30', icon: <XCircle className="w-3 h-3" /> },
  };
  const cfg = map[status] || map.queued;
  return (
    <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium border ${cfg.cls}`}>
      {cfg.icon} {status}
    </span>
  );
}
'''
}

for path, content in files.items():
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f'[CREATED] {path}')

print('\\n[SUCCESS] Phase 9B React + TypeScript + Tailwind + Recharts Dashboard ready!')