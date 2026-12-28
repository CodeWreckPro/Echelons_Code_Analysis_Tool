export interface SubsystemHealth {
  name: string;
  status: 'healthy' | 'stable' | 'warning' | 'critical';
  complexity_trend: 'increasing' | 'decreasing' | 'stable';
  last_updated: string;
  score: number;
  issues: string[];
}

export interface RefactorAlert {
  file_path: string;
  reason: string;
  severity: 'high' | 'medium' | 'low';
  suggested_action: string;
  estimated_effort: string;
  message: string;
  impact: string;
}

export interface CodebaseMetrics {
  total_files: number;
  total_commits: number;
  average_complexity: number;
  technical_debt_ratio: number;
  code_quality_score: number;
  maintainability_index: number;
  test_coverage: number;
  complexity_score: number;
  total_loc: number;
  last_analyzed: string;
}

export interface ResourcePrediction {
  resource_type: string;
  predicted_need: number;
  confidence_score: number;
  timeframe: string;
}

export interface RiskArea {
  area_name: string;
  risk_level: 'high' | 'medium' | 'low';
  potential_impact: string;
  mitigation_strategy: string;
}

export interface MaintenancePrediction {
  maintenance_type: string;
  predicted_frequency: number;
  timeframe: string;
  confidence_score: number;
}

export interface ComplexityPrediction {
  component: string;
  predicted_complexity: number;
  trend: 'increasing' | 'decreasing' | 'stable';
  confidence_score: number;
}

export interface BusFactorEntry {
  file_path: string;
  primary_author: string;
  author_count: number;
  primary_share_pct: number;
  is_silo: boolean;
}

export interface TemporalCouplingPair {
  file_a: string;
  file_b: string;
  co_change_count: number;
  confidence: number;
}

export interface TestCoEvolutionMetrics {
  test_file_count: number;
  source_file_count: number;
  test_to_code_ratio: number;
  commits_with_tests_pct: number;
}

export interface DangerZonePoint {
  file_path: string;
  churn: number;
  complexity: number;
  lines: number;
  hotspot_score: number;
}

export interface EvolutionTimelineEntry {
  sha: string;
  date: string;
  author: string;
  message: string;
  files_changed: number;
  insertions: number;
  deletions: number;
  complexity_delta: number;
}

export interface AiCommitStory {
  sha: string;
  title: string;
  purpose: string;
  impact: string;
  affected_components: string[];
  risk_level: string;
}

export interface AiEvolutionPhase {
  phase: string;
  timeframe: string;
  summary: string;
  key_areas: string[];
}

export interface AiOnboardingStep {
  step: number;
  file_path: string;
  role: string;
  reason: string;
}

export interface AiRefactorGuideItem {
  file_path: string;
  severity: string;
  code_smells: string[];
  recommended_pattern: string;
  concrete_steps: string[];
  estimated_effort: string;
  expected_impact: string;
}

export type AnalysisMode = 'full' | 'stage1' | 'storytelling' | 'refactor';

export interface AnalysisSections {
  stage1: boolean;
  storytelling: boolean;
  refactor: boolean;
}

export interface AiInsightsPayload {
  status: 'completed' | 'partial' | 'skipped' | 'missing_api_key' | 'error';
  provider: string;
  models_used: {
    storytellingAndSummary: string;
    refactorAndArchitecture: string;
  };
  sections?: AnalysisSections;
  error_message?: string;
  executive_summary?: string;
  evolution_phases: AiEvolutionPhase[];
  commit_stories: AiCommitStory[];
  onboarding_guide: AiOnboardingStep[];
  refactor_guides: AiRefactorGuideItem[];
}

export interface DashboardData {
  subsystem_health: SubsystemHealth[];
  refactor_alerts: RefactorAlert[];
  codebase_metrics: CodebaseMetrics;
  resource_predictions: ResourcePrediction[];
  risk_areas: RiskArea[];
  maintenance_predictions: MaintenancePrediction[];
  complexity_predictions: ComplexityPrediction[];
  generated_at: string;
  metrics: {
    maintainability_index: number;
    test_coverage: number;
    complexity_score: number;
  };
  alerts: Array<{
    severity: string;
    message: string;
    impact: string;
    suggested_action: string;
  }>;
  predictions: {
    complexity_trend: {
      trend: string;
      rate: number;
    };
    maintenance_needs: {
      priority: string;
      recommended_timeline: string;
    };
  };
}

export interface ModuleNode {
  id: string;
  name: string;
  type: string;
  size: number;
  color: string;
  health_score: number;
  x: number;
  y: number;
  z: number;
  position: {
    x: number;
    y: number;
    z: number;
  };
  issues?: string[];
}

export interface ModuleConnection {
  source: string;
  target: string;
  strength: number;
  type: string;
}

export interface CodeMap {
  nodes: ModuleNode[];
  connections: ModuleConnection[];
  links: Array<{ source: number; target: number }>;
  metadata: Record<string, unknown>;
}

export interface RefactorSuggestion {
  file_path: string;
  suggestion_type: 'duplication' | 'complexity' | 'dependency';
  description: string;
  impact: string;
  effort_estimate: string;
  code_snippet?: string;
  suggested_changes?: string;
}

export interface RefactorAnalysis {
  suggestions: RefactorSuggestion[];
  overall_health: number;
  priority_order: string[];
}

export interface SuggestionLocation {
  file_path: string;
  start_line?: number;
  end_line?: number;
}

export interface ActionableSuggestion {
  id: string;
  title: string;
  description: string;
  priority: 'high' | 'medium' | 'low';
  confidence_score: number;
  estimated_roi: number;
  estimated_effort: string;
  scope: 'project' | 'subsystem' | 'file' | 'pattern';
  categories: string[];
  locations: SuggestionLocation[];
  actions: string[];
  suggested_diff?: string;
  rationale: string[];
  horizon: '1w' | '1m' | '3m';
  metadata: Record<string, unknown>;
}

export interface SuggestionsBundle {
  generated_at: string;
  project_scope: ActionableSuggestion[];
  subsystem_scope: ActionableSuggestion[];
  file_scope: ActionableSuggestion[];
  pattern_scope: ActionableSuggestion[];
  version: string;
}

export interface ChangeMetrics {
  file_path: string;
  lines_added: number;
  lines_deleted: number;
  complexity_before: number;
  complexity_after: number;
  change_type: string;
}

export interface AnalyzedFile {
  relativePath: string;
  absolutePath: string;
  subsystem: string;
  extension: string;
  content: string;
  lines: number;
  complexity: number;
  maxFunctionComplexity: number;
  maintainabilityIndex: number;
  todoCount: number;
  imports: string[];
  changeFrequency: number;
}

export interface UnifiedInsightsBundle {
  repo: {
    owner: string;
    name: string;
    url: string;
    head_sha: string;
    analyzed_at: string;
  };
  dashboard: DashboardData;
  subsystem_health: SubsystemHealth[];
  refactor_alerts: RefactorAlert[];
  metrics: CodebaseMetrics;
  predictions: {
    resource: ResourcePrediction[];
    maintenance: MaintenancePrediction[];
    complexity: ComplexityPrediction[];
  };
  risk_areas: RiskArea[];
  bus_factor: BusFactorEntry[];
  temporal_coupling: TemporalCouplingPair[];
  test_coevolution: TestCoEvolutionMetrics;
  danger_zone: DangerZonePoint[];
  ai: AiInsightsPayload;
}

export interface CodeMapAndEvolutionBundle {
  generated_at: string;
  codemap: CodeMap;
  evolution_timeline: EvolutionTimelineEntry[];
  evolution_phases: AiEvolutionPhase[];
  commit_stories: AiCommitStory[];
}
