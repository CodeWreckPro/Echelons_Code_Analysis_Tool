import fs from 'node:fs';
import path from 'node:path';
import { runFullRepositoryAnalysis } from '../src/services/repoAnalyzer.js';
import type {
  AnalysisMode,
  AnalysisSections,
  CodeMapAndEvolutionBundle,
  SuggestionsBundle,
  UnifiedInsightsBundle,
} from '../src/types.js';

interface CliArgs {
  repoPath: string;
  outputDir: string;
  owner: string;
  repo: string;
  repoUrl: string;
  mode: AnalysisMode;
  existingDir?: string;
}

const VALID_MODES = new Set<AnalysisMode>(['full', 'stage1', 'storytelling', 'refactor']);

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
  const rawMode = (map.get('mode') || 'full').trim().toLowerCase() as AnalysisMode;
  const mode: AnalysisMode = VALID_MODES.has(rawMode) ? rawMode : 'full';
  const existingDir = map.get('existing-dir');

  if (!repoPath || !outputDir) {
    console.error(
      'Usage: tsx scripts/generate-insights.ts --repo-path <path> --output-dir <dir> --owner <owner> --repo <repo> [--repo-url <url>] [--mode full|stage1|storytelling|refactor] [--existing-dir <dir>]'
    );
    process.exit(1);
  }

  return { repoPath, outputDir, owner, repo, repoUrl, mode, existingDir };
}

function readJsonIfExists<T>(filePath: string): T | null {
  if (!fs.existsSync(filePath)) return null;
  try {
    return JSON.parse(fs.readFileSync(filePath, 'utf-8')) as T;
  } catch {
    return null;
  }
}

interface StoredMeta {
  head_sha?: string;
  ai_status?: string;
  sections?: Partial<AnalysisSections>;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  console.log(`[EchoLens] Analyzing ${args.owner}/${args.repo} (mode: ${args.mode}) at ${args.repoPath}...`);

  const result = await runFullRepositoryAnalysis(
    args.repoPath,
    {
      owner: args.owner,
      name: args.repo,
      url: args.repoUrl,
    },
    args.mode
  );

  const mergedSections: AnalysisSections = { ...result.sections };

  // When running a partial mode on the same HEAD SHA as an existing cache, preserve already-computed AI sections
  if (args.existingDir) {
    const existingMeta = readJsonIfExists<StoredMeta>(path.join(args.existingDir, `${args.repo}-meta.json`));
    if (existingMeta && existingMeta.head_sha === result.insights.repo.head_sha) {
      const existingInsights = readJsonIfExists<UnifiedInsightsBundle>(
        path.join(args.existingDir, `${args.repo}.json`)
      );
      const existingSuggestions = readJsonIfExists<SuggestionsBundle>(
        path.join(args.existingDir, `${args.repo}-suggestions.json`)
      );
      const existingCodemap = readJsonIfExists<CodeMapAndEvolutionBundle>(
        path.join(args.existingDir, `${args.repo}-codemap.json`)
      );

      const legacyCompleted = !existingMeta.sections && existingMeta.ai_status === 'completed';
      const hadStorytelling = Boolean(existingMeta.sections?.storytelling) || legacyCompleted;
      const hadRefactor = Boolean(existingMeta.sections?.refactor) || legacyCompleted;

      if (!mergedSections.storytelling && hadStorytelling && existingInsights?.ai) {
        result.insights.ai.executive_summary = existingInsights.ai.executive_summary;
        result.insights.ai.evolution_phases = existingInsights.ai.evolution_phases || [];
        result.insights.ai.commit_stories = existingInsights.ai.commit_stories || [];
        result.insights.ai.onboarding_guide = existingInsights.ai.onboarding_guide || [];
        result.codemapBundle.evolution_phases = existingCodemap?.evolution_phases || result.insights.ai.evolution_phases;
        result.codemapBundle.commit_stories = existingCodemap?.commit_stories || result.insights.ai.commit_stories;
        mergedSections.storytelling = true;
      }

      if (!mergedSections.refactor && hadRefactor && existingInsights?.ai) {
        result.insights.ai.refactor_guides = existingInsights.ai.refactor_guides || [];
        const existingAiSuggestions = (existingSuggestions?.file_scope || []).filter(
          (s) => s.metadata?.source === 'gemini'
        );
        if (existingAiSuggestions.length > 0) {
          const baseFileScope = result.suggestions.file_scope.filter((s) => s.metadata?.source !== 'gemini');
          result.suggestions.file_scope = [...existingAiSuggestions, ...baseFileScope].slice(0, 18);
        }
        mergedSections.refactor = true;
      }

      result.insights.ai.sections = mergedSections;
      if (mergedSections.storytelling && mergedSections.refactor) {
        result.insights.ai.status = 'completed';
        delete result.insights.ai.error_message;
      } else if (mergedSections.storytelling || mergedSections.refactor) {
        if (result.insights.ai.status === 'skipped') {
          result.insights.ai.status = 'partial';
        }
      }
    }
  }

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
        sections: mergedSections,
      },
      null,
      2
    ),
    'utf-8'
  );

  console.log(
    `[EchoLens] Generated insights (mode: ${args.mode}, AI status: ${result.insights.ai.status}, sections: ${JSON.stringify(mergedSections)}) -> ${args.outputDir}`
  );
}

main().catch((err) => {
  console.error('[EchoLens] Fatal generation error:', err);
  process.exit(1);
});
