export interface SystemSpecs {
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
