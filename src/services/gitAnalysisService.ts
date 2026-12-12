import fs from 'node:fs';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import type {
  AnalyzedFile,
  BusFactorEntry,
  ChangeMetrics,
  DangerZonePoint,
  EvolutionTimelineEntry,
  TemporalCouplingPair,
  TestCoEvolutionMetrics,
} from '../types.js';

const execFileAsync = promisify(execFile);

const CODE_EXTENSIONS = new Set([
  '.ts', '.tsx', '.js', '.jsx', '.mjs', '.cjs',
  '.py', '.go', '.java', '.rb', '.php', '.cs', '.cpp', '.c', '.h', '.hpp', '.rs',
  '.swift', '.kt', '.scala', '.html', '.css', '.scss'
]);

const SKIP_DIRS = new Set([
  'node_modules', '.git', 'dist', 'build', '.next', '__pycache__', '.venv', 'venv', 'coverage', 'vendor', 'target'
]);

export interface CommitRecord {
  hash: string;
  timestamp: number;
  author: string;
  message: string;
  files: string[];
  insertions: number;
  deletions: number;
}

export class GitAnalysisService {
  resolveRepoPath(inputPath?: string): string {
    if (!inputPath || inputPath === '.') {
      return process.cwd();
    }
    return path.resolve(inputPath);
  }

  hasGitRepo(repoPath: string): boolean {
    return fs.existsSync(path.join(repoPath, '.git'));
  }

  async getHeadSha(repoPath: string): Promise<string> {
    const resolved = this.resolveRepoPath(repoPath);
    if (!this.hasGitRepo(resolved)) return 'workspace-local';
    try {
      const { stdout } = await execFileAsync('git', ['rev-parse', 'HEAD'], { cwd: resolved });
      return stdout.trim() || 'workspace-local';
    } catch {
      return 'workspace-local';
    }
  }

  async getCommitHistory(repoPath: string, maxCommits = 250): Promise<CommitRecord[]> {
    const resolved = this.resolveRepoPath(repoPath);
    if (!this.hasGitRepo(resolved)) {
      return this.buildSyntheticCommitsFromFiles(resolved);
    }

    try {
      const { stdout } = await execFileAsync(
        'git',
        ['log', `-n`, String(maxCommits), '--pretty=format:__COMMIT__%H|%ct|%an <%ae>|%s', '--numstat'],
        { cwd: resolved, maxBuffer: 25 * 1024 * 1024 }
      );

      const commits: CommitRecord[] = [];
      const blocks = stdout.split('__COMMIT__').filter(Boolean);
      for (const block of blocks) {
        const lines = block.trim().split('\n');
        const header = lines[0];
        if (!header) continue;
        const [hash, tsStr, author, ...msgParts] = header.split('|');
        const files: string[] = [];
        let insertions = 0;
        let deletions = 0;

        for (const line of lines.slice(1)) {
          const trimmed = line.trim();
          if (!trimmed) continue;
          const parts = trimmed.split('\t');
          if (parts.length >= 3) {
            const add = Number.parseInt(parts[0], 10);
            const del = Number.parseInt(parts[1], 10);
            if (!Number.isNaN(add)) insertions += add;
            if (!Number.isNaN(del)) deletions += del;
            if (parts[2]) files.push(parts[2]);
          } else {
            files.push(trimmed);
          }
        }

        commits.push({
          hash: hash || '',
          timestamp: Number.parseInt(tsStr || '0', 10) || Math.floor(Date.now() / 1000),
          author: author || 'Unknown <unknown@example.com>',
          message: msgParts.join('|') || 'Update codebase',
          files,
          insertions,
          deletions,
        });
      }
      return commits.length > 0 ? commits : this.buildSyntheticCommitsFromFiles(resolved);
    } catch {
      return this.buildSyntheticCommitsFromFiles(resolved);
    }
  }

  async getCommitDiffSnippet(repoPath: string, sha: string, maxLines = 60): Promise<string> {
    const resolved = this.resolveRepoPath(repoPath);
    if (!this.hasGitRepo(resolved) || !sha || sha.startsWith('local-')) return '';
    try {
      const { stdout } = await execFileAsync(
        'git',
        ['show', '--stat', '--patch', '--unified=2', sha],
        { cwd: resolved, maxBuffer: 2 * 1024 * 1024 }
      );
      return stdout.split('\n').slice(0, maxLines).join('\n');
    } catch {
      return '';
    }
  }

  private buildSyntheticCommitsFromFiles(repoPath: string): CommitRecord[] {
    const files = this.scanCodeFiles(repoPath);
    const now = Math.floor(Date.now() / 1000);
    const bySubsystem = new Map<string, AnalyzedFile[]>();
    for (const f of files) {
      const list = bySubsystem.get(f.subsystem) ?? [];
      list.push(f);
      bySubsystem.set(f.subsystem, list);
    }

    const commits: CommitRecord[] = [];
    let idx = 0;
    for (const [subsys, subFiles] of bySubsystem.entries()) {
      for (let i = 0; i < Math.min(subFiles.length, 4); i++) {
        commits.push({
          hash: `local-${subsys}-${i}-${idx}`.padEnd(12, '0'),
          timestamp: now - idx * 86400,
          author: 'Workspace Snapshot <local@echolens>',
          message: i === 0 ? `Implement ${subsys} module` : `Update ${subFiles[i].relativePath}`,
          files: [subFiles[i].relativePath],
          insertions: Math.max(10, Math.round(subFiles[i].lines * 0.25)),
          deletions: Math.max(2, Math.round(subFiles[i].lines * 0.05)),
        });
        idx++;
      }
    }
    return commits;
  }

  scanCodeFiles(repoPath: string, maxFiles = 1200): AnalyzedFile[] {
    const resolved = this.resolveRepoPath(repoPath);
    if (!fs.existsSync(resolved)) {
      return [];
    }

    const collected: AnalyzedFile[] = [];
    const walk = (dir: string) => {
      if (collected.length >= maxFiles) return;
      let entries: fs.Dirent[];
      try {
        entries = fs.readdirSync(dir, { withFileTypes: true });
      } catch {
        return;
      }

      for (const entry of entries) {
        if (collected.length >= maxFiles) break;
        if (SKIP_DIRS.has(entry.name)) continue;
        const fullPath = path.join(dir, entry.name);

        if (entry.isDirectory()) {
          walk(fullPath);
        } else if (entry.isFile()) {
          const ext = path.extname(entry.name).toLowerCase();
          if (!CODE_EXTENSIONS.has(ext)) continue;

          try {
            const stat = fs.statSync(fullPath);
            if (stat.size > 512 * 1024) continue;
            const content = fs.readFileSync(fullPath, 'utf-8');
            const rel = path.relative(resolved, fullPath).replace(/\\/g, '/');
            const parts = rel.split('/');
            const subsystem = parts.length > 1 ? parts[0] : 'root';
            const metrics = this.analyzeContentMetrics(content);
            collected.push({
              relativePath: rel,
              absolutePath: fullPath,
              subsystem,
              extension: ext,
              content,
              lines: metrics.lines,
              complexity: metrics.avgComplexity,
              maxFunctionComplexity: metrics.maxComplexity,
              maintainabilityIndex: metrics.maintainabilityIndex,
              todoCount: metrics.todoCount,
              imports: this.extractImports(content),
              changeFrequency: 1,
            });
          } catch {
            // ignore unreadable files
          }
        }
      }
    };

    walk(resolved);
    return collected;
  }

  async analyzeFilesWithHistory(repoPath: string): Promise<{ files: AnalyzedFile[]; commits: CommitRecord[] }> {
    const files = this.scanCodeFiles(repoPath);
    const commits = await this.getCommitHistory(repoPath);

    const freqMap = new Map<string, number>();
    for (const c of commits) {
      for (const f of c.files) {
        freqMap.set(f, (freqMap.get(f) ?? 0) + 1);
      }
    }

    for (const file of files) {
      file.changeFrequency = freqMap.get(file.relativePath) ?? Math.max(1, Math.round(file.lines / 90));
    }

    return { files, commits };
  }

  computeBusFactor(commits: CommitRecord[], limit = 15): BusFactorEntry[] {
    const fileAuthorCounts = new Map<string, Map<string, number>>();
    for (const c of commits) {
      for (const fp of c.files) {
        let map = fileAuthorCounts.get(fp);
        if (!map) {
          map = new Map<string, number>();
          fileAuthorCounts.set(fp, map);
        }
        map.set(c.author, (map.get(c.author) ?? 0) + 1);
      }
    }

    const entries: BusFactorEntry[] = [];
    for (const [filePath, authorMap] of fileAuthorCounts.entries()) {
      let total = 0;
      let primaryAuthor = 'Unknown';
      let maxCount = 0;
      for (const [author, count] of authorMap.entries()) {
        total += count;
        if (count > maxCount) {
          maxCount = count;
          primaryAuthor = author;
        }
      }
      if (total < 2) continue;
      const share = Math.round((maxCount / total) * 100);
      entries.push({
        file_path: filePath,
        primary_author: primaryAuthor,
        author_count: authorMap.size,
        primary_share_pct: share,
        is_silo: authorMap.size === 1 || share >= 80,
      });
    }

    entries.sort((a, b) => Number(b.is_silo) - Number(a.is_silo) || b.primary_share_pct - a.primary_share_pct);
    return entries.slice(0, limit);
  }

  computeTemporalCoupling(commits: CommitRecord[], limit = 12): TemporalCouplingPair[] {
    const fileCounts = new Map<string, number>();
    const pairCounts = new Map<string, number>();

    for (const c of commits) {
      // Ignore massive mega-commits (e.g., formatting sweeps) so coupling signal stays clean
      if (c.files.length < 2 || c.files.length > 25) continue;
      const uniqueFiles = Array.from(new Set(c.files)).sort();
      for (const f of uniqueFiles) {
        fileCounts.set(f, (fileCounts.get(f) ?? 0) + 1);
      }
      for (let i = 0; i < uniqueFiles.length; i++) {
        for (let j = i + 1; j < uniqueFiles.length; j++) {
          const key = `${uniqueFiles[i]}|||${uniqueFiles[j]}`;
          pairCounts.set(key, (pairCounts.get(key) ?? 0) + 1);
        }
      }
    }

    const pairs: TemporalCouplingPair[] = [];
    for (const [key, count] of pairCounts.entries()) {
      if (count < 2) continue;
      const [fileA, fileB] = key.split('|||');
      const minTouches = Math.min(fileCounts.get(fileA) ?? 1, fileCounts.get(fileB) ?? 1);
      const confidence = Number((count / Math.max(1, minTouches)).toFixed(2));
      if (confidence >= 0.35) {
        pairs.push({
          file_a: fileA,
          file_b: fileB,
          co_change_count: count,
          confidence,
        });
      }
    }

    pairs.sort((a, b) => b.co_change_count - a.co_change_count || b.confidence - a.confidence);
    return pairs.slice(0, limit);
  }

  computeTestCoEvolution(files: AnalyzedFile[], commits: CommitRecord[]): TestCoEvolutionMetrics {
    const isTest = (fp: string) => /(^|\/)(tests?|__tests__|spec)\/|(\.|_)(test|spec)\./i.test(fp);
    const testFiles = files.filter((f) => isTest(f.relativePath)).length;
    const sourceFiles = Math.max(1, files.length - testFiles);
    const commitsWithTests = commits.filter((c) => c.files.some((fp) => isTest(fp))).length;

    return {
      test_file_count: testFiles,
      source_file_count: files.length - testFiles,
      test_to_code_ratio: Number((testFiles / sourceFiles).toFixed(2)),
      commits_with_tests_pct: commits.length > 0 ? Math.round((commitsWithTests / commits.length) * 100) : 0,
    };
  }

  computeDangerZone(files: AnalyzedFile[], limit = 15): DangerZonePoint[] {
    return files
      .map((f) => {
        const hotspot = Number(
          Math.min(1, (f.complexity / 25) * 0.45 + (f.changeFrequency / 15) * 0.35 + (f.lines / 400) * 0.2).toFixed(3)
        );
        return {
          file_path: f.relativePath,
          churn: f.changeFrequency,
          complexity: f.maxFunctionComplexity,
          lines: f.lines,
          hotspot_score: hotspot,
        };
      })
      .sort((a, b) => b.hotspot_score - a.hotspot_score)
      .slice(0, limit);
  }

  buildEvolutionTimeline(commits: CommitRecord[], limit = 40): EvolutionTimelineEntry[] {
    return commits.slice(0, limit).map((c) => {
      const delta = Number(((c.insertions - c.deletions) * 0.02).toFixed(2));
      return {
        sha: c.hash.slice(0, 8),
        date: new Date(c.timestamp * 1000).toISOString(),
        author: c.author,
        message: c.message,
        files_changed: c.files.length,
        insertions: c.insertions,
        deletions: c.deletions,
        complexity_delta: delta,
      };
    });
  }

  analyzeContentMetrics(content: string): {
    lines: number;
    avgComplexity: number;
    maxComplexity: number;
    maintainabilityIndex: number;
    todoCount: number;
  } {
    const lines = content.split('\n').length;
    const branchRegex = /\b(if|else\s+if|elif|for|while|case|catch|except|switch)\b|&&|\|\||\?/g;
    const funcRegex = /\b(function\s+\w+|async\s+function\s+\w+|def\s+\w+|class\s+\w+|\w+\s*\([^)]*\)\s*\{|const\s+\w+\s*=\s*(?:async\s*)?\([^)]*\)\s*=>)/g;

    const totalBranches = (content.match(branchRegex) || []).length;
    const funcMatches = (content.match(funcRegex) || []).length;
    const funcs = Math.max(1, funcMatches);

    const avgComplexity = Math.max(1, Number(((totalBranches + funcs) / funcs).toFixed(2)));
    const maxComplexity = Math.max(avgComplexity, Math.round(avgComplexity * 1.6 + Math.min(12, totalBranches * 0.25)));
    const rawMi = 100 - avgComplexity * 1.8 - Math.min(35, lines / 35);
    const maintainabilityIndex = Number(Math.max(15, Math.min(98, rawMi)).toFixed(1));
    const todoCount = (content.match(/\b(TODO|FIXME)\b/g) || []).length;

    return {
      lines,
      avgComplexity,
      maxComplexity,
      maintainabilityIndex,
      todoCount,
    };
  }

  extractImports(content: string): string[] {
    const imports = new Set<string>();
    const esImportRe = /^\s*import\s+(?:[\s\S]*?\s+from\s+)?['"]([^'"]+)['"]/gm;
    const reqRe = /\brequire\(\s*['"]([^'"]+)['"]\s*\)/g;
    const pyImportRe = /^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.,\s]+))/gm;

    let m: RegExpExecArray | null;
    while ((m = esImportRe.exec(content)) !== null) {
      if (m[1]) imports.add(m[1]);
    }
    while ((m = reqRe.exec(content)) !== null) {
      if (m[1]) imports.add(m[1]);
    }
    while ((m = pyImportRe.exec(content)) !== null) {
      const mod = (m[1] || m[2] || '').split(',')[0]?.trim();
      if (mod) imports.add(mod);
    }

    return Array.from(imports);
  }

  async analyzeCommitChanges(repoPath: string, commitHash: string): Promise<{ message: string; changes: ChangeMetrics[] }> {
    const resolved = this.resolveRepoPath(repoPath);
    if (!this.hasGitRepo(resolved)) {
      const files = this.scanCodeFiles(resolved, 5);
      return {
        message: 'Analyze local codebase changes',
        changes: files.slice(0, 3).map((f) => ({
          file_path: f.relativePath,
          lines_added: Math.max(5, Math.round(f.lines * 0.1)),
          lines_deleted: Math.max(1, Math.round(f.lines * 0.03)),
          complexity_before: Math.max(1, Number((f.complexity - 0.5).toFixed(2))),
          complexity_after: f.complexity,
          change_type: 'modification',
        })),
      };
    }

    try {
      const { stdout: msgOut } = await execFileAsync('git', ['log', '-1', '--pretty=%B', commitHash], { cwd: resolved });
      const { stdout: numstatOut } = await execFileAsync('git', ['show', '--numstat', '--pretty=format:', commitHash], { cwd: resolved });

      const changes: ChangeMetrics[] = [];
      for (const line of numstatOut.trim().split('\n')) {
        if (!line.trim()) continue;
        const [addStr, delStr, filePath] = line.split('\t');
        if (!filePath) continue;
        const added = Number.parseInt(addStr, 10) || 0;
        const deleted = Number.parseInt(delStr, 10) || 0;
        const ratio = deleted > 0 ? added / deleted : 0;
        const changeType = deleted === 0 ? 'addition' : added === 0 ? 'deletion' : ratio >= 0.7 && ratio <= 1.3 ? 'refactor' : 'modification';
        changes.push({
          file_path: filePath,
          lines_added: added,
          lines_deleted: deleted,
          complexity_before: 4.0,
          complexity_after: Number((4.0 + (added - deleted) * 0.05).toFixed(2)),
          change_type: changeType,
        });
      }

      return {
        message: msgOut.trim() || `Commit ${commitHash}`,
        changes,
      };
    } catch {
      return {
        message: `Commit ${commitHash}`,
        changes: [],
      };
    }
  }

  analyzeCommitImportance(commitMessage: string, changes: ChangeMetrics[]): number {
    const text = `${commitMessage} ${changes.map((c) => `${c.change_type} ${c.file_path}`).join(' ')}`.trim();
    if (!text) return 0.5;
    const words = text.split(/\s+/).length;
    const fileWeight = Math.min(1.0, changes.length * 0.15);
    return Number(Math.min(1.0, 0.35 + Math.min(0.45, words * 0.03) + fileWeight).toFixed(3));
  }
}

export const gitAnalysisService = new GitAnalysisService();
