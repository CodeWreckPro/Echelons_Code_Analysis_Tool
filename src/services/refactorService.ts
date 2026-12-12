import type { RefactorAnalysis, RefactorSuggestion } from '../types.js';
import { gitAnalysisService } from './gitAnalysisService.js';

export class RefactorService {
  async analyzeCode(repoPath = '.'): Promise<RefactorAnalysis> {
    const [duplicates, complexityIssues, dependencyIssues] = await Promise.all([
      this.findDuplicates(repoPath),
      this.analyzeComplexity(repoPath),
      this.analyzeDependencies(repoPath),
    ]);

    const suggestions = [...duplicates, ...complexityIssues, ...dependencyIssues];
    const files = gitAnalysisService.scanCodeFiles(repoPath);
    const totalFiles = Math.max(1, files.length);
    const weights: Record<RefactorSuggestion['suggestion_type'], number> = {
      duplication: 1.0,
      complexity: 1.5,
      dependency: 2.0,
    };
    const issueScore = suggestions.reduce((sum, s) => sum + weights[s.suggestion_type], 0);
    const overallHealth = Number(Math.max(15, 100 - (issueScore / totalFiles) * 20).toFixed(2));

    const priorityOrder = [...suggestions]
      .sort((a, b) => weights[b.suggestion_type] - weights[a.suggestion_type])
      .map((s) => s.file_path);

    return {
      suggestions,
      overall_health: overallHealth,
      priority_order: priorityOrder,
    };
  }

  async findDuplicates(repoPath = '.', minLines = 5): Promise<RefactorSuggestion[]> {
    const files = gitAnalysisService.scanCodeFiles(repoPath);
    const blockLocations = new Map<string, Array<{ filePath: string; start: number; snippet: string }>>();
    const duplicates: RefactorSuggestion[] = [];

    for (const file of files) {
      const lines = file.content.split('\n');
      for (let i = 0; i <= lines.length - minLines; i++) {
        const slice = lines.slice(i, i + minLines);
        const normalized = slice.map((l) => l.trim()).filter(Boolean).join('\n');
        if (normalized.length < 60) continue;
        const list = blockLocations.get(normalized) ?? [];
        list.push({ filePath: file.relativePath, start: i + 1, snippet: slice.join('\n') });
        blockLocations.set(normalized, list);
      }
    }

    const reportedFiles = new Set<string>();
    for (const locs of blockLocations.values()) {
      if (locs.length > 1 && !reportedFiles.has(locs[0].filePath)) {
        reportedFiles.add(locs[0].filePath);
        duplicates.push({
          file_path: locs[0].filePath,
          suggestion_type: 'duplication',
          description: `Found duplicate code block (${minLines}+ lines) across ${locs.length} locations`,
          impact: 'Code duplication increases maintenance burden and risk of inconsistent updates',
          effort_estimate: 'Medium',
          code_snippet: locs[0].snippet,
          suggested_changes: 'Consider extracting this code into a shared function or utility',
        });
      }
      if (duplicates.length >= 10) break;
    }

    return duplicates;
  }

  async analyzeComplexity(repoPath = '.', threshold = 10): Promise<RefactorSuggestion[]> {
    const files = gitAnalysisService.scanCodeFiles(repoPath);
    const suggestions: RefactorSuggestion[] = [];

    for (const file of files) {
      if (file.maxFunctionComplexity > threshold) {
        suggestions.push({
          file_path: file.relativePath,
          suggestion_type: 'complexity',
          description: `Module has high cyclomatic complexity (max ${file.maxFunctionComplexity}, avg ${file.complexity})`,
          impact: 'High complexity makes code harder to understand and maintain',
          effort_estimate: file.maxFunctionComplexity > 18 ? 'High' : 'Medium',
          suggested_changes: 'Break complex functions into smaller helpers and introduce guard clauses',
        });
      }
    }

    return suggestions.slice(0, 15);
  }

  async analyzeDependencies(repoPath = '.'): Promise<RefactorSuggestion[]> {
    const files = gitAnalysisService.scanCodeFiles(repoPath);
    const suggestions: RefactorSuggestion[] = [];

    for (const file of files) {
      if (file.imports.length > 10) {
        suggestions.push({
          file_path: file.relativePath,
          suggestion_type: 'dependency',
          description: `Module has high outgoing coupling (${file.imports.length} imports)`,
          impact: 'High coupling makes the codebase more rigid and harder to change',
          effort_estimate: 'Medium',
          suggested_changes: 'Consider splitting this module into smaller, more focused modules',
        });
      }
    }

    return suggestions;
  }
}

export const refactorService = new RefactorService();
