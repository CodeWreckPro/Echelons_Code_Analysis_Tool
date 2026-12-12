import path from 'node:path';
import type { ActionableSuggestion, SuggestionsBundle } from '../types.js';
import { gitAnalysisService } from './gitAnalysisService.js';

export class SuggestionsService {
  private detectDuplicationRatio(contents: string[]): number {
    if (contents.length === 0) return 0;
    const normalized = contents.map((body) =>
      body
        .split('\n')
        .map((line) => line.replace(/\s+/g, ''))
        .join('')
    );
    const unique = new Set(normalized).size;
    return Number(Math.max(0, Math.min(1, 1 - unique / Math.max(1, normalized.length))).toFixed(3));
  }

  private priorityLabel(score: number): 'high' | 'medium' | 'low' {
    if (score >= 0.72) return 'high';
    if (score >= 0.45) return 'medium';
    return 'low';
  }

  async generateSuggestions(repoPath = '.'): Promise<SuggestionsBundle> {
    const { files } = await gitAnalysisService.analyzeFilesWithHistory(repoPath);
    const duplicationRatio = this.detectDuplicationRatio(files.map((f) => f.content));

    const projectScope: ActionableSuggestion[] = [];
    const subsystemScope: ActionableSuggestion[] = [];
    const fileScope: ActionableSuggestion[] = [];
    const patternScope: ActionableSuggestion[] = [];

    const avgComplexity =
      files.length > 0 ? files.reduce((acc, f) => acc + f.complexity, 0) / files.length : 3.0;
    const avgFreq =
      files.length > 0 ? files.reduce((acc, f) => acc + f.changeFrequency, 0) / files.length : 1.0;

    const projPriorityScore = Math.min(1, 0.5 * (avgComplexity / 10) + 0.3 * duplicationRatio + 0.2 * (avgFreq / 10));
    const projRoi = Number(Math.min(100, Math.max(45, 60 + 30 * duplicationRatio + 20 * (avgComplexity / 10))).toFixed(1));

    projectScope.push({
      id: 'proj-test-ci',
      title: 'Establish test pyramid and stabilize CI',
      description: 'Adopt unit -> integration -> e2e mix; gate PRs; add flaky test quarantine',
      priority: this.priorityLabel(projPriorityScore),
      confidence_score: 0.78,
      estimated_roi: projRoi,
      estimated_effort: 'medium',
      scope: 'project',
      categories: ['testability', 'ci', 'quality'],
      locations: [],
      actions: [
        'Add coverage thresholds (80% unit, 50% integration)',
        'Enable PR checks: lint, tests, security scan',
        'Introduce flaky test quarantine with retries and tagging',
      ],
      rationale: ['Volatility and duplication increase change risk; solid tests reduce regressions'],
      horizon: '1m',
      metadata: { duplication_ratio: duplicationRatio, files_analyzed: files.length },
    });

    for (const file of files) {
      const fileScore = Math.min(1, (file.maxFunctionComplexity / 20) * 0.6 + (file.changeFrequency / 10) * 0.4);
      if (file.maxFunctionComplexity >= 10 || file.lines >= 220) {
        fileScope.push({
          id: `complexity-${path.basename(file.relativePath)}`,
          title: `Decompose complex functions in ${path.basename(file.relativePath)}`,
          description: `Split functions with CC>=${Math.round(file.maxFunctionComplexity)} and flatten nesting`,
          priority: this.priorityLabel(fileScore),
          confidence_score: 0.76,
          estimated_roi: Number(Math.min(100, 68 + file.maxFunctionComplexity * 1.1).toFixed(1)),
          estimated_effort: file.lines > 300 ? 'high' : file.lines > 140 ? 'medium' : 'low',
          scope: 'file',
          categories: ['refactor', 'complexity'],
          locations: [{ file_path: file.relativePath }],
          actions: ['Extract helper functions', 'Unnest conditionals', 'Introduce guard clauses'],
          rationale: ['High cyclomatic complexity harms readability and testability'],
          horizon: '1w',
          metadata: { maintainability_index: file.maintainabilityIndex, lines: file.lines },
        });
      }

      if (file.todoCount > 0) {
        patternScope.push({
          id: `todo-${path.basename(file.relativePath)}`,
          title: `Resolve ${file.todoCount} deferred TODO/FIXME marker(s) in ${path.basename(file.relativePath)}`,
          description: 'Track or resolve inline TODO/FIXME comments before technical debt compounds',
          priority: file.todoCount >= 3 ? 'medium' : 'low',
          confidence_score: 0.72,
          estimated_roi: 64.0,
          estimated_effort: 'low',
          scope: 'pattern',
          categories: ['tech_debt', 'hygiene'],
          locations: [{ file_path: file.relativePath }],
          actions: ['Convert open TODOs into tracked issues', 'Remove stale FIXME blocks'],
          rationale: ['Unresolved inline markers indicate incomplete error handling or edge cases'],
          horizon: '1w',
          metadata: { todo_count: file.todoCount },
        });
      }
    }

    if (duplicationRatio >= 0.15 && files.length > 0) {
      patternScope.push({
        id: 'dup-shared-helpers',
        title: 'Consolidate duplicate logic into shared helpers',
        description: 'Extract repeated validation and transformation steps into shared utilities',
        priority: 'medium',
        confidence_score: 0.7,
        estimated_roi: Number(Math.min(100, 60 + duplicationRatio * 40).toFixed(1)),
        estimated_effort: 'low',
        scope: 'pattern',
        categories: ['refactor', 'duplication'],
        locations: files.slice(0, 3).map((f) => ({ file_path: f.relativePath })),
        actions: ['Create shared helper modules', 'Centralize input validation'],
        rationale: ['Duplicate code increases defect probability and maintenance overhead'],
        horizon: '1w',
        metadata: { duplication_ratio: duplicationRatio },
      });
    }

    const subsysMap = new Map<string, string[]>();
    for (const file of files) {
      if (file.subsystem === 'root') continue;
      const list = subsysMap.get(file.subsystem) ?? [];
      list.push(file.relativePath);
      subsysMap.set(file.subsystem, list);
    }

    for (const [subsys, fps] of subsysMap.entries()) {
      if (fps.length >= 2) {
        subsystemScope.push({
          id: `subsys-mod-${subsys}`,
          title: `Modularize ${subsys} boundaries`,
          description: 'Extract clear interfaces, reduce coupling, define anti-corruption layer',
          priority: fps.length >= 6 ? 'high' : 'medium',
          confidence_score: 0.69,
          estimated_roi: 75.0,
          estimated_effort: 'medium',
          scope: 'subsystem',
          categories: ['architecture', 'modularity'],
          locations: fps.slice(0, 3).map((fp) => ({ file_path: fp })),
          actions: ['Define service interfaces', 'Encapsulate shared state', 'Introduce dependency inversion'],
          rationale: ['Subsystem sprawl complicates ownership and review'],
          horizon: '1m',
          metadata: { files: fps.length },
        });
      }
    }

    return {
      generated_at: new Date().toISOString(),
      project_scope: projectScope,
      subsystem_scope: subsystemScope,
      file_scope: fileScope.slice(0, 12),
      pattern_scope: patternScope.slice(0, 12),
      version: 'v1',
    };
  }
}

export const suggestionsService = new SuggestionsService();
