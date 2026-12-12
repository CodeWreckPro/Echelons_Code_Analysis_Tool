import path from 'node:path';
import type {
  CodebaseMetrics,
  ComplexityPrediction,
  DashboardData,
  MaintenancePrediction,
  RefactorAlert,
  ResourcePrediction,
  RiskArea,
  SubsystemHealth,
} from '../types.js';
import { gitAnalysisService } from './gitAnalysisService.js';

export class InsightsService {
  async generateDashboardInsights(repoPath = '.'): Promise<DashboardData> {
    const [
      subsystemHealth,
      refactorAlerts,
      codebaseMetrics,
      resourcePredictions,
      riskAreas,
      maintenancePredictions,
      complexityPredictions,
    ] = await Promise.all([
      this.analyzeSubsystemHealth(repoPath),
      this.identifyRefactorOpportunities(repoPath),
      this.calculateCodebaseMetrics(repoPath),
      this.predictResourceNeeds(repoPath),
      this.identifyRiskAreas(repoPath),
      this.predictMaintenanceNeeds(repoPath),
      this.predictComplexityTrends(repoPath),
    ]);

    const mainComplexityPred = complexityPredictions[0];
    const mainMaint = maintenancePredictions[0];

    return {
      subsystem_health: subsystemHealth,
      refactor_alerts: refactorAlerts,
      codebase_metrics: codebaseMetrics,
      resource_predictions: resourcePredictions,
      risk_areas: riskAreas,
      maintenance_predictions: maintenancePredictions,
      complexity_predictions: complexityPredictions,
      generated_at: new Date().toISOString(),
      metrics: {
        maintainability_index: codebaseMetrics.maintainability_index,
        test_coverage: codebaseMetrics.test_coverage,
        complexity_score: codebaseMetrics.complexity_score,
      },
      alerts: refactorAlerts.map((a) => ({
        severity: a.severity,
        message: a.message,
        impact: a.impact,
        suggested_action: a.suggested_action,
      })),
      predictions: {
        complexity_trend: {
          trend: mainComplexityPred ? mainComplexityPred.trend : 'stable',
          rate: mainComplexityPred ? Number((mainComplexityPred.predicted_complexity * 0.05).toFixed(2)) : 0.25,
        },
        maintenance_needs: {
          priority: refactorAlerts.some((a) => a.severity === 'high') ? 'High' : 'Moderate',
          recommended_timeline: mainMaint ? mainMaint.timeframe.replace('_', ' ') : '30 days',
        },
      },
    };
  }

  async analyzeSubsystemHealth(repoPath = '.'): Promise<SubsystemHealth[]> {
    const { files, commits } = await gitAnalysisService.analyzeFilesWithHistory(repoPath);
    const nowIso = new Date().toISOString();

    const bySubsys = new Map<string, typeof files>();
    for (const f of files) {
      const list = bySubsys.get(f.subsystem) ?? [];
      list.push(f);
      bySubsys.set(f.subsystem, list);
    }

    const commitBySubsys = new Map<string, typeof commits>();
    for (const c of commits) {
      for (const fp of c.files) {
        const sub = fp.includes('/') ? fp.split('/')[0] : 'root';
        const list = commitBySubsys.get(sub) ?? [];
        list.push(c);
        commitBySubsys.set(sub, list);
      }
    }

    const results: SubsystemHealth[] = [];
    for (const [name, subFiles] of bySubsys.entries()) {
      const subCommits = commitBySubsys.get(name) ?? [];
      const avgMi = subFiles.reduce((acc, f) => acc + f.maintainabilityIndex, 0) / Math.max(1, subFiles.length);
      const avgComplexity = subFiles.reduce((acc, f) => acc + f.complexity, 0) / Math.max(1, subFiles.length);
      const totalTodos = subFiles.reduce((acc, f) => acc + f.todoCount, 0);
      const bugFixes = subCommits.filter((c) => c.message.toLowerCase().includes('fix')).length;
      const bugRatio = bugFixes / Math.max(1, subCommits.length);

      const issues: string[] = [];
      if (avgComplexity > 10) issues.push(`Elevated average complexity (${avgComplexity.toFixed(1)})`);
      if (totalTodos > 0) issues.push(`${totalTodos} TODO/FIXME marker(s)`);
      if (bugRatio > 0.25) issues.push('Frequent bug-fix churn');

      const score = Number(Math.max(25, Math.min(98, avgMi - avgComplexity * 1.2 - totalTodos * 1.5)).toFixed(1));
      const complexity_trend: SubsystemHealth['complexity_trend'] =
        avgComplexity > 12 ? 'increasing' : avgComplexity < 4 ? 'decreasing' : 'stable';

      let status: SubsystemHealth['status'] = 'stable';
      if (score < 55 || (avgComplexity > 15 && bugRatio > 0.2)) status = 'critical';
      else if (score < 72 || complexity_trend === 'increasing') status = 'warning';
      else if (score >= 82 && issues.length === 0) status = 'healthy';

      results.push({
        name,
        status,
        complexity_trend,
        last_updated: nowIso,
        score,
        issues,
      });
    }

    return results.length > 0
      ? results.sort((a, b) => a.score - b.score)
      : [
          {
            name: 'core',
            status: 'healthy',
            complexity_trend: 'stable',
            last_updated: nowIso,
            score: 86,
            issues: [],
          },
        ];
  }

  async identifyRefactorOpportunities(repoPath = '.'): Promise<RefactorAlert[]> {
    const { files } = await gitAnalysisService.analyzeFilesWithHistory(repoPath);
    const codeExts = new Set(['.ts', '.tsx', '.js', '.jsx', '.py', '.go', '.java', '.rb', '.php', '.cs', '.cpp', '.c', '.rs']);

    const alerts: RefactorAlert[] = [];
    for (const file of files) {
      if (!codeExts.has(file.extension)) continue;
      const hotspotScore = Math.min(1, file.complexity / 25 * 0.55 + file.changeFrequency / 15 * 0.45);
      const trigger = hotspotScore > 0.42 || file.maxFunctionComplexity >= 12 || file.lines >= 250;
      if (!trigger) continue;

      const severity: RefactorAlert['severity'] =
        hotspotScore > 0.72 || file.maxFunctionComplexity >= 20 ? 'high' : hotspotScore > 0.45 ? 'medium' : 'low';

      const reasons: string[] = [];
      if (file.maxFunctionComplexity >= 12) reasons.push(`High complexity (max CC ${file.maxFunctionComplexity})`);
      if (file.lines >= 250) reasons.push(`Large module size (${file.lines} lines)`);
      if (file.changeFrequency >= 5) reasons.push(`Frequent churn (${file.changeFrequency} changes)`);
      const reason = reasons.join('; ') || 'Maintainability improvement opportunity';

      const suggested_action =
        severity === 'high'
          ? 'Decompose large functions and extract cohesive helper modules'
          : 'Simplify branching logic and add targeted unit tests';

      alerts.push({
        file_path: file.relativePath,
        reason,
        severity,
        suggested_action,
        estimated_effort: file.lines > 350 ? 'high' : file.lines > 150 ? 'medium' : 'low',
        message: `${path.basename(file.relativePath)}: ${reason}`,
        impact:
          severity === 'high'
            ? 'High risk of regressions and slower feature delivery'
            : 'Moderate maintainability and review overhead',
      });
    }

    alerts.sort((a, b) => {
      const order = { high: 0, medium: 1, low: 2 };
      return order[a.severity] - order[b.severity];
    });

    return alerts.slice(0, 6);
  }

  async calculateCodebaseMetrics(repoPath = '.'): Promise<CodebaseMetrics> {
    const { files, commits } = await gitAnalysisService.analyzeFilesWithHistory(repoPath);
    const totalFiles = files.length;
    const totalCommits = commits.length;

    const avgComplexity =
      totalFiles > 0 ? files.reduce((sum, f) => sum + f.complexity, 0) / totalFiles : 2.5;
    const avgMi =
      totalFiles > 0 ? files.reduce((sum, f) => sum + f.maintainabilityIndex, 0) / totalFiles : 80;

    const highComplexityCount = files.filter((f) => f.maxFunctionComplexity > 12).length;
    const technicalDebtRatio = totalFiles > 0 ? highComplexityCount / totalFiles : 0;

    const testFiles = files.filter((f) => /test|spec/i.test(f.relativePath)).length;
    const estimatedCoverage = totalFiles > 0 ? Math.min(95, Math.max(25, 35 + (testFiles / totalFiles) * 140)) : 65;
    const qualityScore = Math.max(20, Math.min(98, 100 - technicalDebtRatio * 45 - avgComplexity * 1.8));
    const totalLoc = files.reduce((sum, f) => sum + f.lines, 0);

    return {
      total_files: totalFiles,
      total_commits: totalCommits,
      average_complexity: Number(avgComplexity.toFixed(2)),
      technical_debt_ratio: Number(technicalDebtRatio.toFixed(3)),
      code_quality_score: Number(qualityScore.toFixed(1)),
      maintainability_index: Number(avgMi.toFixed(1)),
      test_coverage: Number(estimatedCoverage.toFixed(1)),
      complexity_score: Number(avgComplexity.toFixed(2)),
      total_loc: totalLoc,
      last_analyzed: new Date().toISOString(),
    };
  }

  async predictResourceNeeds(repoPath = '.'): Promise<ResourcePrediction[]> {
    const { files, commits } = await gitAnalysisService.analyzeFilesWithHistory(repoPath);
    const velocityBase = Math.max(4, Math.min(40, Math.round(commits.length * 0.4 + files.length * 0.25)));

    return [
      {
        resource_type: 'development_velocity',
        predicted_need: velocityBase,
        confidence_score: 0.78,
        timeframe: '7_days',
      },
      {
        resource_type: 'code_review_capacity',
        predicted_need: Math.max(2, Math.round(velocityBase * 0.35)),
        confidence_score: 0.72,
        timeframe: '7_days',
      },
      {
        resource_type: 'testing_effort',
        predicted_need: Math.max(2, Math.round(velocityBase * 0.5)),
        confidence_score: 0.68,
        timeframe: '7_days',
      },
    ];
  }

  async identifyRiskAreas(repoPath = '.'): Promise<RiskArea[]> {
    const { files } = await gitAnalysisService.analyzeFilesWithHistory(repoPath);
    const scored = files
      .map((f) => {
        const risk = Math.min(1, (f.complexity / 20) * 0.45 + (f.changeFrequency / 15) * 0.35 + (f.lines / 400) * 0.2);
        return { file: f, risk };
      })
      .sort((a, b) => b.risk - a.risk)
      .slice(0, 5);

    return scored
      .filter((item) => item.risk > 0.25)
      .map(({ file, risk }) => ({
        area_name: file.relativePath,
        risk_level: risk > 0.7 ? 'high' : risk > 0.45 ? 'medium' : 'low',
        potential_impact:
          risk > 0.7
            ? 'High impact on system stability and change velocity'
            : 'Moderate impact on maintainability and defect rate',
        mitigation_strategy:
          risk > 0.7
            ? 'Prioritize refactoring, split responsibilities, and expand automated tests'
            : 'Monitor churn and introduce modular boundaries',
      }));
  }

  async predictMaintenanceNeeds(repoPath = '.'): Promise<MaintenancePrediction[]> {
    const { files, commits } = await gitAnalysisService.analyzeFilesWithHistory(repoPath);
    const fixCommits = commits.filter((c) => /fix|bug|patch|repair/i.test(c.message)).length;
    const highComplexity = files.filter((f) => f.maxFunctionComplexity > 12).length;

    return [
      {
        maintenance_type: 'bug_fixes',
        predicted_frequency: Math.max(1, Math.round(fixCommits * 0.3 + 2)),
        timeframe: '30_days',
        confidence_score: 0.74,
      },
      {
        maintenance_type: 'refactoring',
        predicted_frequency: Math.max(1, Math.round(highComplexity * 0.4 + 1)),
        timeframe: '30_days',
        confidence_score: 0.69,
      },
      {
        maintenance_type: 'documentation',
        predicted_frequency: Math.max(1, Math.round(files.length * 0.08 + 1)),
        timeframe: '30_days',
        confidence_score: 0.81,
      },
    ];
  }

  async predictComplexityTrends(repoPath = '.'): Promise<ComplexityPrediction[]> {
    const metrics = await this.calculateCodebaseMetrics(repoPath);
    const trend: ComplexityPrediction['trend'] =
      metrics.average_complexity > 10 ? 'increasing' : metrics.average_complexity < 3.5 ? 'decreasing' : 'stable';
    const projected = Number((metrics.average_complexity * (trend === 'increasing' ? 1.08 : 1.02)).toFixed(2));

    return [
      {
        component: 'overall',
        predicted_complexity: projected,
        trend,
        confidence_score: 0.72,
      },
    ];
  }
}

export const insightsService = new InsightsService();
