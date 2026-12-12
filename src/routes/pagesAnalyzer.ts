import { Router } from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { runFullRepositoryAnalysis, type FullAnalysisResult } from '../services/repoAnalyzer.js';

const execFileAsync = promisify(execFile);

interface CachedAnalysis {
  status: 'queued' | 'cloning' | 'analyzing' | 'completed' | 'error';
  step_label: string;
  sha?: string;
  result?: FullAnalysisResult;
  error?: string;
  updated_at: number;
}

const analysisCache = new Map<string, CachedAnalysis>();

function parseOwnerRepo(repoUrl: string): { owner: string; repo: string; cleanUrl: string } | null {
  const cleaned = repoUrl.trim().replace(/\.git$/, '').replace(/\/$/, '');
  const match = cleaned.match(/^https:\/\/github\.com\/([^/]+)\/([^/]+)$/i);
  if (!match) return null;
  const owner = match[1].replace(/[^a-zA-Z0-9._-]/g, '');
  const repo = match[2].replace(/[^a-zA-Z0-9._-]/g, '');
  if (!owner || !repo) return null;
  return { owner, repo, cleanUrl: `https://github.com/${owner}/${repo}.git` };
}

async function runRepoJob(owner: string, repo: string, cloneUrl: string) {
  const key = `${owner}/${repo}`.toLowerCase();
  const targetDir = path.join('/tmp', 'echolens-repos', `${owner}-${repo}`);

  try {
    analysisCache.set(key, {
      status: 'cloning',
      step_label: 'Cloning repository history...',
      updated_at: Date.now(),
    });

    fs.mkdirSync(path.dirname(targetDir), { recursive: true });
    if (fs.existsSync(targetDir)) {
      fs.rmSync(targetDir, { recursive: true, force: true });
    }

    await execFileAsync('git', ['clone', '--depth', '250', cloneUrl, targetDir], {
      timeout: 90000,
      maxBuffer: 25 * 1024 * 1024,
    });

    analysisCache.set(key, {
      status: 'analyzing',
      step_label: 'Computing codebase metrics, 3D map, and AI synthesis...',
      updated_at: Date.now(),
    });

    const result = await runFullRepositoryAnalysis(targetDir, {
      owner,
      name: repo,
      url: cloneUrl,
    });

    analysisCache.set(key, {
      status: 'completed',
      step_label: 'Completed',
      sha: result.insights.repo.head_sha,
      result,
      updated_at: Date.now(),
    });
  } catch (err) {
    analysisCache.set(key, {
      status: 'error',
      step_label: 'Failed',
      error: err instanceof Error ? err.message : String(err),
      updated_at: Date.now(),
    });
  }
}

export const pagesAnalyzerRouter = Router();

pagesAnalyzerRouter.post('/api/dispatch', (req, res) => {
  const repoUrl = typeof req.body?.repo_url === 'string' ? req.body.repo_url : '';
  const parsed = parseOwnerRepo(repoUrl);
  if (!parsed) {
    res.status(400).json({ error: 'Invalid GitHub URL. Expected https://github.com/owner/repo.git' });
    return;
  }

  const key = `${parsed.owner}/${parsed.repo}`.toLowerCase();
  const existing = analysisCache.get(key);
  const oneHourMs = 60 * 60 * 1000;
  if (existing?.status === 'completed' && Date.now() - existing.updated_at < oneHourMs) {
    res.json({
      status: 'cached',
      owner: parsed.owner,
      repo: parsed.repo,
      sha: existing.sha,
    });
    return;
  }

  analysisCache.set(key, {
    status: 'queued',
    step_label: 'Queued for analysis...',
    updated_at: Date.now(),
  });
  void runRepoJob(parsed.owner, parsed.repo, parsed.cleanUrl);

  res.json({
    status: 'queued',
    owner: parsed.owner,
    repo: parsed.repo,
  });
});

pagesAnalyzerRouter.get('/api/status', (req, res) => {
  const owner = typeof req.query.owner === 'string' ? req.query.owner : '';
  const repo = typeof req.query.repo === 'string' ? req.query.repo : '';
  const key = `${owner}/${repo}`.toLowerCase();
  const entry = analysisCache.get(key);

  if (!entry) {
    res.status(404).json({ status: 'not_found', step_label: 'No active job' });
    return;
  }

  res.json({
    status: entry.status,
    step_label: entry.step_label,
    sha: entry.sha,
    error: entry.error,
  });
});

pagesAnalyzerRouter.get('/api/analyze-workspace', async (_req, res) => {
  try {
    const result = await runFullRepositoryAnalysis('.', {
      owner: 'local',
      name: path.basename(process.cwd()),
      url: 'local://workspace',
    });
    res.json(result);
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : String(err) });
  }
});

pagesAnalyzerRouter.get('/insights/:owner/:filename', (req, res) => {
  const { owner, filename } = req.params;
  const isSuggestions = filename.endsWith('-suggestions.json');
  const isCodemap = filename.endsWith('-codemap.json');
  const repo = filename
    .replace(/-suggestions\.json$/, '')
    .replace(/-codemap\.json$/, '')
    .replace(/\.json$/, '');
  const key = `${owner}/${repo}`.toLowerCase();
  const entry = analysisCache.get(key);

  if (!entry || entry.status === 'queued' || entry.status === 'cloning' || entry.status === 'analyzing') {
    res.status(404).json({ status: entry?.status || 'pending' });
    return;
  }

  if (entry.status === 'error' || !entry.result) {
    res.status(500).json({ error: entry?.error || 'Repository analysis failed' });
    return;
  }

  if (isSuggestions) {
    res.json(entry.result.suggestions);
  } else if (isCodemap) {
    res.json(entry.result.codemapBundle);
  } else {
    res.json(entry.result.insights);
  }
});
