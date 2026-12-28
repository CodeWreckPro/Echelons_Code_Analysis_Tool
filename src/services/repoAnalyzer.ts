import path from 'node:path';
import { loadAiConfig } from '../config/aiConfig.js';
import type {
  ActionableSuggestion,
  AnalysisMode,
  AnalysisSections,
  CodeMapAndEvolutionBundle,
  SuggestionsBundle,
  UnifiedInsightsBundle,
} from '../types.js';
import { codeMapService } from './codeMapService.js';
import { GeminiInsightsService, geminiInsightsService } from './geminiInsightsService.js';
import { gitAnalysisService } from './gitAnalysisService.js';
import { insightsService } from './insightsService.js';
import { suggestionsService } from './suggestionsService.js';

export interface FullAnalysisResult {
  insights: UnifiedInsightsBundle;
  suggestions: SuggestionsBundle;
  codemapBundle: CodeMapAndEvolutionBundle;
  mode: AnalysisMode;
  sections: AnalysisSections;
}

export async function runFullRepositoryAnalysis(
  repoPath: string,
  meta?: { owner?: string; name?: string; url?: string },
  mode: AnalysisMode = 'full'
): Promise<FullAnalysisResult> {
  const aiConfig = loadAiConfig();
  const resolved = gitAnalysisService.resolveRepoPath(repoPath);
  const repoName = meta?.name || path.basename(resolved) || 'workspace';
  const owner = meta?.owner || 'local';
  const url = meta?.url || '';
  const runStorytelling = mode === 'full' || mode === 'storytelling';
  const runRefactor = mode === 'full' || mode === 'refactor';

  const [headSha, { files, commits }, dashboard, codemap, baseSuggestions] = await Promise.all([
    gitAnalysisService.getHeadSha(resolved),
    gitAnalysisService.analyzeFilesWithHistory(resolved),
    insightsService.generateDashboardInsights(resolved),
    codeMapService.generateMap(resolved),
    suggestionsService.generateSuggestions(resolved),
  ]);

  const busFactor = gitAnalysisService.computeBusFactor(commits);
  const temporalCoupling = gitAnalysisService.computeTemporalCoupling(commits);
  const testCoEvolution = gitAnalysisService.computeTestCoEvolution(files, commits);
  const dangerZone = gitAnalysisService.computeDangerZone(files);
  const evolutionTimeline = gitAnalysisService.buildEvolutionTimeline(commits);

  const { hotspotFiles, commitsDigest, entryPoints } = GeminiInsightsService.compressFilesForDossier(
    files,
    commits,
    aiConfig.budgets.maxHotspotFiles,
    aiConfig.budgets.maxLinesPerHotspotFile,
    aiConfig.budgets.maxCommitsInDigest
  );

  const notableCommits = runStorytelling
    ? [...commits]
        .sort((a, b) => b.insertions + b.deletions - (a.insertions + a.deletions))
        .slice(0, aiConfig.budgets.maxCommitDiffs)
    : [];

  const commitDiffs = runStorytelling
    ? await Promise.all(
        notableCommits.map(async (c) => ({
          sha: c.hash.slice(0, 8),
          message: c.message.slice(0, 120),
          diff: await gitAnalysisService.getCommitDiffSnippet(resolved, c.hash, 45),
        }))
      )
    : [];

  const ai = await geminiInsightsService.generateInsights(
    {
      repoName: `${owner}/${repoName}`,
      metrics: dashboard.codebase_metrics,
      subsystemHealth: dashboard.subsystem_health,
      temporalCoupling,
      commitsDigest,
      commitDiffs,
      hotspotFiles,
      entryPoints,
    },
    { runStorytelling, runRefactor }
  );

  const sections: AnalysisSections = {
    stage1: true,
    storytelling: Boolean(ai.sections?.storytelling),
    refactor: Boolean(ai.sections?.refactor),
  };

  // Merge Stage 2 AI refactor guides into the SuggestionsBundle file_scope so UI displays both deterministic + AI advice
  const aiSuggestions: ActionableSuggestion[] = (ai.refactor_guides || []).map((g, idx) => {
    const filePath = g.file_path || 'unknown';
    const baseName = path.basename(filePath);
    const smells = Array.isArray(g.code_smells) ? g.code_smells : [];
    const steps = Array.isArray(g.concrete_steps) ? g.concrete_steps : [];
    const pattern = g.recommended_pattern || 'Modular Refactoring';
    const impact = g.expected_impact || 'Improves maintainability and clarity';
    return {
      id: `ai-refactor-${idx + 1}-${baseName}`,
      title: `${pattern} in ${baseName}`,
      description: smells.join('; ') || impact,
      priority: g.severity === 'high' || g.severity === 'critical' ? 'high' : g.severity === 'low' ? 'low' : 'medium',
      confidence_score: 0.88,
      estimated_roi: g.severity === 'high' || g.severity === 'critical' ? 88 : 74,
      estimated_effort: g.estimated_effort || 'medium',
      scope: 'file',
      categories: ['ai-refactor', ...smells.slice(0, 2)],
      locations: [{ file_path: filePath }],
      actions: steps,
      rationale: [impact],
      horizon: '1w',
      metadata: { source: 'gemini', model: ai.models_used.refactorAndArchitecture },
    };
  });

  const suggestions: SuggestionsBundle = {
    ...baseSuggestions,
    file_scope: [...aiSuggestions, ...baseSuggestions.file_scope].slice(0, 18),
  };

  const insights: UnifiedInsightsBundle = {
    repo: {
      owner,
      name: repoName,
      url,
      head_sha: headSha,
      analyzed_at: new Date().toISOString(),
    },
    dashboard,
    subsystem_health: dashboard.subsystem_health,
    refactor_alerts: dashboard.refactor_alerts,
    metrics: dashboard.codebase_metrics,
    predictions: {
      resource: dashboard.resource_predictions,
      maintenance: dashboard.maintenance_predictions,
      complexity: dashboard.complexity_predictions,
    },
    risk_areas: dashboard.risk_areas,
    bus_factor: busFactor,
    temporal_coupling: temporalCoupling,
    test_coevolution: testCoEvolution,
    danger_zone: dangerZone,
    ai,
  };

  const codemapBundle: CodeMapAndEvolutionBundle = {
    generated_at: new Date().toISOString(),
    codemap,
    evolution_timeline: evolutionTimeline,
    evolution_phases: ai.evolution_phases,
    commit_stories: ai.commit_stories,
  };

  return { insights, suggestions, codemapBundle, mode, sections };
}
