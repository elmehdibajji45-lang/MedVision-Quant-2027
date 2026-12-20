/**
 * Typed REST API client for MedVision-Quant 2027 FastAPI Backend (100% Local).
 * Uses Next.js rewrites (`/api/*`, `/dicomweb/*`) so everything works seamlessly over 127.0.0.1:3000.
 */

export interface TelemetryData {
  device_name: string;
  cuda_available: boolean;
  architecture: string;
  vram_total_mb: number;
  vram_cap_mb: number;
  vram_driver_used_mb: number;
  vram_pytorch_allocated_mb: number;
  vram_pytorch_reserved_mb: number;
  vram_pytorch_peak_mb: number;
  vram_guardrail_ok: boolean;
  vram_utilization_pct: number;
  gpu_utilization_pct: number;
  gpu_temp_c: number | null;
  ram_used_gb: number;
  ram_available_gb: number;
  ram_total_gb: number;
  ram_percent: number;
  cpu_percent: number;
  active_cuda_model: string | null;
  cuda_resident_count: number;
  offloaded_models: string[];
  offline_mode: boolean;
  security_badge: string;
  cloud_connections: number;
}

export interface StudyRecord {
  study_uid: string;
  patient_id: string;
  modality: string;
  study_description: string;
  study_date: string;
  body_part: string;
  is_sample: boolean;
  anonymized: boolean;
  shape: number[];
  spacing: number[];
  is_2d: boolean;
  metadata: Record<string, unknown>;
}

export interface RadiomicsData {
  empty: boolean;
  voxel_count: number;
  volume_cm3: number;
  volume_mm3: number;
  recist_max_diameter_mm: number;
  recist_slice_z: number;
  recist_endpoints_yx: number[][];
  surface_area_cm2: number;
  sphericity: number;
  centroid_zyx: number[];
  bbox_zyx: number[];
  intensity: {
    mean: number;
    std: number;
    min: number;
    max: number;
    p10: number;
    p50: number;
    p90: number;
    iqr: number;
    skewness: number;
    kurtosis: number;
    entropy: number;
  };
  texture: {
    glcm_contrast: number;
    glcm_dissimilarity: number;
    glcm_homogeneity: number;
    glcm_energy: number;
    glcm_correlation: number;
    glcm_asm: number;
  };
}

export interface VolumeInfo {
  study_uid: string;
  study_description: string;
  patient_id: string;
  modality: string;
  is_2d: boolean;
  shape: number[];
  spacing: number[];
  default_indices: { axial: number; coronal: number; sagittal: number };
  intensity_min: number;
  intensity_max: number;
  radiomics: RadiomicsData | null;
}

export interface SliceResponse {
  study_uid: string;
  axis: string;
  index: number;
  max_index: number;
  shape_2d: number[];
  modality: string;
  image_b64: string;
  overlays: Record<string, string>;
  intensity_min: number;
  intensity_max: number;
}

export interface SegmentResponse {
  study_uid: string;
  radiomics: RadiomicsData;
  engine: string;
  modality: string;
  latency_ms: number | null;
  peak_vram_mb: number;
  device: string;
  cardiothoracic_ratio?: number | null;
  xray_findings?: Record<string, number> | null;
}

export interface MeshResponse {
  vertex_count: number;
  face_count: number;
  surface_area_cm2: number;
  volume_cm3: number;
  bounds_mm: number[][];
  stl_url: string;
  obj_url: string;
  preview: {
    vertices: number[];
    faces: number[];
    normals: number[];
  };
}

export interface DigitalTwinMilestone {
  month: number;
  untreated_volume_cm3: number;
  simulated_volume_cm3: number;
  microscopic_infiltration_halo_cm3: number;
  total_at_risk_cm3: number;
}

export interface DigitalTwinResponse {
  study_uid: string;
  slice_z: number;
  base_slice_b64: string;
  horizon_overlays: Record<string, { visible_b64: string; infiltration_b64: string }>;
  therapy_mode: string;
  resection_margin_mm: number;
  total_dose_gy: number;
  fractions: number;
  runtime_seconds: number;
  baseline_volume_cm3: number;
  untreated_12m_volume_cm3: number;
  projected_12m_volume_cm3: number;
  volume_reduction_vs_untreated_pct: number;
  time_to_progression_days: number | null;
  recurrence_risk_pct: number;
  milestones: DigitalTwinMilestone[];
  trajectory_untreated: { day: number; month: number; visible_volume_cm3: number; infiltration_volume_cm3: number }[];
  trajectory_simulated: { day: number; month: number; visible_volume_cm3: number; infiltration_volume_cm3: number }[];
  pde_equation: string;
}

export interface XAIResponse {
  study_uid: string;
  slice_z: number;
  original_probability: number;
  healthy_twin_probability: number;
  causal_drop_delta_p: number;
  conformal_alpha: number;
  conformal_coverage_guarantee: number;
  conformal_q_hat: number;
  zone_volumes_cm3?: Record<string, number> | null;
  zone_areas_px?: Record<string, number> | null;
  intensity_shift_histogram: { bin: string; original_count: number; healthy_twin_count: number }[];
  original_b64: string;
  healthy_twin_b64: string;
  causal_delta_b64: string;
  conformal_rings_b64: string;
}

export interface BenchmarkMode {
  id: string;
  name: string;
  latency_ms: number;
  pass1_int8_ms?: number;
  pass2_fp32_ms?: number;
  peak_vram_mb: number;
  model_size_mb: number;
  hybrid_weights_mb?: number;
  dice: number;
  nsd_2mm: number;
  roi_bounds?: number[];
  device: string;
}

export interface BenchmarkResponse {
  benchmark_timestamp_utc: string;
  hardware: {
    gpu: string;
    cuda_available: boolean;
    vram_guardrail_mb: number;
    volume_shape: number[];
    sw_roi_size: number[];
  };
  modes: BenchmarkMode[];
  kpis: {
    speedup_vs_fp32: number;
    vram_saved_pct: number;
    pure_int8_vram_saved_pct: number;
    footprint_reduction_mb: number;
    dice_retention_pct: number;
    nsd_retention_pct: number;
  };
}

export interface LongitudinalResponse {
  t0_study_uid: string;
  t1_study_uid: string;
  days_between: number;
  baseline_volume_cm3: number;
  followup_volume_cm3: number;
  delta_volume_cm3: number;
  delta_volume_pct: number;
  baseline_recist_mm: number;
  followup_recist_mm: number;
  delta_recist_mm: number;
  delta_recist_pct: number;
  volumetric_doubling_time_days: number | null;
  recist_class: "CR" | "PR" | "SD" | "PD";
  recist_label: string;
  recist_color: string;
  growth_voxels: number;
  regression_voxels: number;
  stable_overlap_voxels: number;
  registration_ncc_before: number;
  registration_ncc_after: number;
  slice_z: number;
  t0_slice_b64: string;
  t1_registered_slice_b64: string;
  change_heatmap_b64: string;
  t0_contour_b64: string;
  t1_contour_b64: string;
}

export interface CopilotResponse {
  reply: string;
  tool_trace: string[];
  verified_facts: { claim: string; value: string; status: string }[];
  corrections: { claim: string; hallucinated: string; corrected: string }[];
  hallucination_count: number;
  ollama_connected: boolean;
  model_used: string;
}

export interface VoiceIntentResponse {
  matched: boolean;
  action: string;
  params: Record<string, unknown>;
  transcript: string;
  confirmation: string;
}

export const API_BASE =
  typeof window !== "undefined"
    ? process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000"
    : "http://127.0.0.1:8000";

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const fullUrl = url.startsWith("http") ? url : `${API_BASE}${url}`;
  const resp = await fetch(fullUrl, init);
  if (!resp.ok) {
    const txt = await resp.text().catch(() => resp.statusText);
    throw new Error(`API ${resp.status}: ${txt}`);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  telemetry: () => fetchJson<TelemetryData>("/api/system/telemetry"),
  listStudies: () => fetchJson<StudyRecord[]>("/dicomweb/studies"),
  uploadStudy: async (file: File, description?: string, bodyPart?: string) => {
    const fd = new FormData();
    fd.append("file", file);
    if (description) fd.append("study_description", description);
    if (bodyPart) fd.append("body_part", bodyPart);
    return fetchJson<StudyRecord>("/dicomweb/studies", { method: "POST", body: fd });
  },
  getVolumeInfo: (uid: string) => fetchJson<VolumeInfo>(`/api/studies/${encodeURIComponent(uid)}/volume-info`),
  getSlice: (
    uid: string,
    axis: string,
    index: number,
    opts?: { preset?: string; wl?: number; ww?: number }
  ) => {
    const params = new URLSearchParams({ axis, index: String(index) });
    if (opts?.preset && opts.preset !== "auto") params.set("preset", opts.preset);
    if (opts?.wl !== undefined && opts?.ww !== undefined) {
      params.set("wl", String(opts.wl));
      params.set("ww", String(opts.ww));
    }
    return fetchJson<SliceResponse>(`/api/studies/${encodeURIComponent(uid)}/slice?${params.toString()}`);
  },
  segmentStudy: (uid: string, mode = "auto") =>
    fetchJson<SegmentResponse>(`/api/studies/${encodeURIComponent(uid)}/segment`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode }),
    }),
  promptSegment: (uid: string, sliceZ: number, pointYx?: [number, number], boxYxyx?: [number, number, number, number]) =>
    fetchJson<{ study_uid: string; slice_z: number; area_px: number; radiomics: RadiomicsData }>(
      `/api/studies/${encodeURIComponent(uid)}/prompt-segment`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ slice_z: sliceZ, point_yx: pointYx, box_yxyx: boxYxyx }),
      }
    ),
  getMesh: (uid: string) => fetchJson<MeshResponse>(`/api/studies/${encodeURIComponent(uid)}/mesh`),
  simulateDigitalTwin: (payload: {
    study_uid: string;
    therapy_mode: string;
    resection_margin_mm: number;
    total_dose_gy: number;
  }) =>
    fetchJson<DigitalTwinResponse>("/api/digital-twin/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  runCounterfactualXAI: (study_uid: string, slice_z?: number) =>
    fetchJson<XAIResponse>("/api/xai/counterfactual", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ study_uid, slice_z }),
    }),
  getBenchmark: () => fetchJson<BenchmarkResponse>("/api/quantization/benchmark"),
  runBenchmark: () => fetchJson<BenchmarkResponse>("/api/quantization/benchmark", { method: "POST" }),
  compareLongitudinal: (t0_study_uid: string, t1_study_uid: string) =>
    fetchJson<LongitudinalResponse>("/api/longitudinal/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ t0_study_uid, t1_study_uid, days_between: 90 }),
    }),
  exportDicomSeg: (study_uid: string) =>
    fetchJson<{ filename: string; download_url: string }>("/api/exports/dicom-seg", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ study_uid }),
    }),
  exportClinicalPdf: (study_uid: string) =>
    fetchJson<{ filename: string; download_url: string }>("/api/exports/clinical-pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ study_uid }),
    }),
  copilotChat: (prompt: string, study_uid?: string) =>
    fetchJson<CopilotResponse>("/api/copilot/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, study_uid }),
    }),
  voiceCommand: (transcript: string) =>
    fetchJson<VoiceIntentResponse>("/api/voice/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ transcript }),
    }),
};
