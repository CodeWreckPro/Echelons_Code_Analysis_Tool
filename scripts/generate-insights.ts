import fs from 'node:fs';
import path from 'node:path';
import { runFullRepositoryAnalysis } from '../src/services/repoAnalyzer.js';

interface CliArgs {
  repoPath: string;
  outputDir: string;
  owner: string;
  repo: string;
  repoUrl: string;
}

function parseArgs(argv: string[]): CliArgs {
  const map = new Map<string, string>();
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg.startsWith('--') && i + 1 < argv.length) {
      map.set(arg.slice(2), argv[i + 1]);
      i++;
    }
  }

  const repoPath = map.get('repo-path');
  const outputDir = map.get('output-dir');
  const owner = map.get('owner') || 'unknown';
  const repo = map.get('repo') || 'repository';
  const repoUrl = map.get('repo-url') || '';

  if (!repoPath || !outputDir) {
    console.error(
      'Usage: tsx scripts/generate-insights.ts --repo-path <path> --output-dir <dir> --owner <owner> --repo <repo> [--repo-url <url>]'
    );
    process.exit(1);
  }

  return { repoPath, outputDir, owner, repo, repoUrl };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  console.log(`[EchoLens] Analyzing ${args.owner}/${args.repo} at ${args.repoPath}...`);

  const result = await runFullRepositoryAnalysis(args.repoPath, {
    owner: args.owner,
    name: args.repo,
    url: args.repoUrl,
  });

  fs.mkdirSync(args.outputDir, { recursive: true });

  const insightsPath = path.join(args.outputDir, `${args.repo}.json`);
  const suggestionsPath = path.join(args.outputDir, `${args.repo}-suggestions.json`);
  const codemapPath = path.join(args.outputDir, `${args.repo}-codemap.json`);
  const metaPath = path.join(args.outputDir, `${args.repo}-meta.json`);

  fs.writeFileSync(insightsPath, JSON.stringify(result.insights, null, 2), 'utf-8');
  fs.writeFileSync(suggestionsPath, JSON.stringify(result.suggestions, null, 2), 'utf-8');
  fs.writeFileSync(codemapPath, JSON.stringify(result.codemapBundle, null, 2), 'utf-8');
  fs.writeFileSync(
    metaPath,
    JSON.stringify(
      {
        owner: args.owner,
        repo: args.repo,
        repo_url: args.repoUrl,
        head_sha: result.insights.repo.head_sha,
        generated_at: result.insights.repo.analyzed_at,
        ai_status: result.insights.ai.status,
      },
      null,
      2
    ),
    'utf-8'
  );

  console.log(`[EchoLens] Generated insights (AI status: ${result.insights.ai.status}) -> ${args.outputDir}`);
}

main().catch((err) => {
  console.error('[EchoLens] Fatal generation error:', err);
  process.exit(1);
});
