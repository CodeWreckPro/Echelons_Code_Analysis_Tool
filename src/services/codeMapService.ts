import fs from 'node:fs';
import path from 'node:path';
import type { CodeMap, ModuleConnection, ModuleNode } from '../types.js';
import { gitAnalysisService } from './gitAnalysisService.js';

export class CodeMapService {
  private healthColor(healthScore: number): string {
    if (healthScore >= 80) return '#27ae60';
    if (healthScore >= 60) return '#f1c40f';
    return '#e74c3c';
  }

  async generateMap(repoPath = '.'): Promise<CodeMap> {
    const { files } = await gitAnalysisService.analyzeFilesWithHistory(repoPath);
    const limited = files.slice(0, 60);

    const fileIndexByPath = new Map<string, number>();
    const fileIndexByBase = new Map<string, number>();
    limited.forEach((f, idx) => {
      fileIndexByPath.set(f.relativePath, idx);
      fileIndexByBase.set(path.basename(f.relativePath, f.extension), idx);
    });

    const nodes: ModuleNode[] = limited.map((f, idx) => {
      const theta = idx * 0.85;
      const phi = (idx % 7) * 0.55 - 1.5;
      const radius = 14 + (idx % 5) * 5;
      const x = Number((radius * Math.cos(theta) * Math.cos(phi)).toFixed(2));
      const y = Number((radius * Math.sin(phi) * 1.4).toFixed(2));
      const z = Number((radius * Math.sin(theta) * Math.cos(phi)).toFixed(2));
      const healthScore = Math.round(f.maintainabilityIndex);
      const size = Number(Math.max(0.7, Math.min(2.6, Math.sqrt(Math.max(20, f.lines)) / 10)).toFixed(2));
      const issues: string[] = [];
      if (f.maxFunctionComplexity >= 12) issues.push(`Complexity ${f.maxFunctionComplexity}`);
      if (f.todoCount > 0) issues.push(`${f.todoCount} TODO(s)`);

      return {
        id: f.relativePath,
        name: f.relativePath,
        type: 'module',
        size,
        color: this.healthColor(healthScore),
        health_score: healthScore,
        x,
        y,
        z,
        position: { x, y, z },
        issues,
      };
    });

    const connections: ModuleConnection[] = [];
    const links: Array<{ source: number; target: number }> = [];
    const seenEdges = new Set<string>();

    limited.forEach((file, srcIdx) => {
      for (const imp of file.imports) {
        const clean = imp.replace(/\.(js|ts|jsx|tsx|py)$/, '');
        const base = path.basename(clean);
        let targetIdx = fileIndexByBase.get(base);
        if (targetIdx === undefined) {
          // Also try resolving relative path
          const resolvedRel = path.posix
            .normalize(path.posix.join(path.posix.dirname(file.relativePath), clean))
            .replace(/^\.\//, '');
          for (const [candidate, idx] of fileIndexByPath.entries()) {
            if (candidate.startsWith(resolvedRel)) {
              targetIdx = idx;
              break;
            }
          }
        }
        if (targetIdx !== undefined && targetIdx !== srcIdx) {
          const edgeKey = `${srcIdx}->${targetIdx}`;
          if (!seenEdges.has(edgeKey)) {
            seenEdges.add(edgeKey);
            links.push({ source: srcIdx, target: targetIdx });
            connections.push({
              source: file.relativePath,
              target: limited[targetIdx].relativePath,
              strength: 1.0,
              type: 'import',
            });
          }
        }
      }
    });

    // Connect modules within the same subsystem if graph has very few explicit edges
    if (links.length < Math.min(5, nodes.length - 1)) {
      const bySubsys = new Map<string, number[]>();
      limited.forEach((f, idx) => {
        const list = bySubsys.get(f.subsystem) ?? [];
        list.push(idx);
        bySubsys.set(f.subsystem, list);
      });
      for (const idxs of bySubsys.values()) {
        for (let i = 1; i < idxs.length; i++) {
          const srcIdx = idxs[i - 1];
          const targetIdx = idxs[i];
          const edgeKey = `${srcIdx}->${targetIdx}`;
          if (!seenEdges.has(edgeKey)) {
            seenEdges.add(edgeKey);
            links.push({ source: srcIdx, target: targetIdx });
            connections.push({
              source: limited[srcIdx].relativePath,
              target: limited[targetIdx].relativePath,
              strength: 0.6,
              type: 'subsystem',
            });
          }
        }
      }
    }

    return {
      nodes,
      connections,
      links,
      metadata: {
        total_modules: nodes.length,
        total_dependencies: connections.length,
        avg_dependencies: Number((connections.length / Math.max(1, nodes.length)).toFixed(2)),
        strongly_connected_components: 1,
        modularity: 0.42,
      },
    };
  }

  async identifyHotspots(repoPath = '.'): Promise<ModuleNode[]> {
    const map = await this.generateMap(repoPath);
    return map.nodes.filter((n) => n.health_score < 75 || (n.issues && n.issues.length > 0));
  }

  async analyzeDependencies(repoPath = '.'): Promise<ModuleConnection[]> {
    const map = await this.generateMap(repoPath);
    return map.connections;
  }

  async getModuleDetails(moduleId: string): Promise<Record<string, unknown>> {
    const resolved = path.resolve(moduleId);
    if (!fs.existsSync(resolved)) {
      throw new Error(`Module not found: ${moduleId}`);
    }
    const content = fs.readFileSync(resolved, 'utf-8');
    const metrics = gitAnalysisService.analyzeContentMetrics(content);
    const imports = gitAnalysisService.extractImports(content);

    return {
      name: path.basename(moduleId),
      size: metrics.lines,
      dependencies: imports,
      complexity: metrics.avgComplexity,
      maintainability_index: metrics.maintainabilityIndex,
      last_modified: fs.statSync(resolved).mtime.toISOString(),
    };
  }
}

export const codeMapService = new CodeMapService();
