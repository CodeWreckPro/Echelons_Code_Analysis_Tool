import { GoogleGenAI, Type } from '@google/genai';
import { loadAiConfig } from '../config/aiConfig.js';
import type {
  AiCommitStory,
  AiEvolutionPhase,
  AiInsightsPayload,
  AiOnboardingStep,
  AiRefactorGuideItem,
  AnalyzedFile,
  CodebaseMetrics,
  SubsystemHealth,
  TemporalCouplingPair,
} from '../types.js';
import type { CommitRecord } from './gitAnalysisService.js';

export interface AiDossierInput {
  repoName: string;
  metrics: CodebaseMetrics;
  subsystemHealth: SubsystemHealth[];
  temporalCoupling: TemporalCouplingPair[];
  commitsDigest: string;
  commitDiffs: Array<{ sha: string; message: string; diff: string }>;
  hotspotFiles: Array<{ path: string; complexity: number; churn: number; snippet: string }>;
  entryPoints: string[];
}

interface StorytellingResponse {
  executive_summary: string;
  evolution_phases: AiEvolutionPhase[];
  commit_stories: AiCommitStory[];
  onboarding_guide: AiOnboardingStep[];
}

interface RefactorResponse {
  refactor_guides: AiRefactorGuideItem[];
}

async function sleep(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export class GeminiInsightsService {
  async generateInsights(
    dossier: AiDossierInput,
    options?: { runStorytelling?: boolean; runRefactor?: boolean }
  ): Promise<AiInsightsPayload> {
    const runStorytelling = options?.runStorytelling ?? true;
    const runRefactor = options?.runRefactor ?? true;
    const config = loadAiConfig();

    if (!runStorytelling && !runRefactor) {
      return {
        status: 'skipped',
        provider: config.provider,
        models_used: config.models,
        sections: { stage1: true, storytelling: false, refactor: false },
        evolution_phases: [],
        commit_stories: [],
        onboarding_guide: [],
        refactor_guides: [],
      };
    }

    const apiKey = process.env[config.apiKeyEnvVar]?.trim();

    if (!apiKey) {
      return {
        status: 'missing_api_key',
        provider: config.provider,
        models_used: config.models,
        sections: { stage1: true, storytelling: false, refactor: false },
        error_message: `${config.apiKeyEnvVar} is not configured. Stage 1 metrics, 3D code map, and evolution timeline are active; add ${config.apiKeyEnvVar} in Secrets to enable AI storytelling and refactoring synthesis.`,
        evolution_phases: [],
        commit_stories: [],
        onboarding_guide: [],
        refactor_guides: [],
      };
    }

    const ai = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });

    const isRetryableError = (err: unknown): boolean => {
      const text = err instanceof Error ? err.message : String(err);
      const status = (err as { status?: number })?.status;
      if (status === 429 || (typeof status === 'number' && status >= 500 && status <= 504)) {
        return true;
      }
      if (status === 400 || status === 401 || status === 403 || status === 404) {
        return false;
      }
      return /429|resource_exhausted|rate[\s_-]?limit|quota|500|502|503|504|unavailable|timeout|timed out|econnreset|etimedout|fetch failed/i.test(
        text
      );
    };

    const getRetryDelayMs = (err: unknown, attempt: number): number => {
      const text = err instanceof Error ? err.message : String(err);
      const hintMatch = text.match(/retry(?:[\s_-]?after|[\s_-]?in)?["']?\s*[:=]?\s*"?(\d+(?:\.\d+)?)\s*s/i);
      const hintedMs = hintMatch ? Math.ceil(Number(hintMatch[1]) * 1000) : 0;
      const expMs = config.retry.baseDelayMs * Math.pow(2, attempt - 1);
      const jitterMs = Math.floor(Math.random() * Math.max(1000, Math.round(config.retry.baseDelayMs * 0.5)));
      return Math.min(60000, Math.max(expMs, hintedMs) + jitterMs);
    };

    const callWithRetry = async <T>(fn: () => Promise<T>): Promise<T> => {
      let lastError: unknown;
      for (let attempt = 1; attempt <= config.retry.maxAttempts; attempt++) {
        try {
          return await fn();
        } catch (err) {
          lastError = err;
          if (attempt >= config.retry.maxAttempts || !isRetryableError(err)) {
            throw err;
          }
          await sleep(getRetryDelayMs(err, attempt));
        }
      }
      throw lastError;
    };

    try {
      const storytellingPromise = runStorytelling
        ? callWithRetry(() =>
            ai.models.generateContent({
              model: config.models.storytellingAndSummary,
              contents: this.buildStorytellingPrompt(dossier, config.budgets.maxInputCharsPerCall),
              config: {
                systemInstruction:
                  'You are an expert staff software engineer analyzing a repository. Produce concise, grounded insights strictly from the provided telemetry and git history. Do not invent file paths or commits.',
                responseMimeType: 'application/json',
                responseSchema: {
                  type: Type.OBJECT,
                  required: ['executive_summary', 'evolution_phases', 'commit_stories', 'onboarding_guide'],
                  properties: {
                    executive_summary: { type: Type.STRING },
                    evolution_phases: {
                      type: Type.ARRAY,
                      items: {
                        type: Type.OBJECT,
                        required: ['phase', 'timeframe', 'summary', 'key_areas'],
                        properties: {
                          phase: { type: Type.STRING },
                          timeframe: { type: Type.STRING },
                          summary: { type: Type.STRING },
                          key_areas: { type: Type.ARRAY, items: { type: Type.STRING } },
                        },
                      },
                    },
                    commit_stories: {
                      type: Type.ARRAY,
                      items: {
                        type: Type.OBJECT,
                        required: ['sha', 'title', 'purpose', 'impact', 'affected_components', 'risk_level'],
                        properties: {
                          sha: { type: Type.STRING },
                          title: { type: Type.STRING },
                          purpose: { type: Type.STRING },
                          impact: { type: Type.STRING },
                          affected_components: { type: Type.ARRAY, items: { type: Type.STRING } },
                          risk_level: { type: Type.STRING },
                        },
                      },
                    },
                    onboarding_guide: {
                      type: Type.ARRAY,
                      items: {
                        type: Type.OBJECT,
                        required: ['step', 'file_path', 'role', 'reason'],
                        properties: {
                          step: { type: Type.INTEGER },
                          file_path: { type: Type.STRING },
                          role: { type: Type.STRING },
                          reason: { type: Type.STRING },
                        },
                      },
                    },
                  },
                },
              },
            })
          )
        : Promise.resolve(null);

      const refactorPromise = runRefactor
        ? callWithRetry(() =>
            ai.models.generateContent({
              model: config.models.refactorAndArchitecture,
              contents: this.buildRefactorPrompt(dossier, config.budgets.maxInputCharsPerCall),
              config: {
                systemInstruction:
                  'You are a principal software architect. Analyze the ranked hotspot files and coupling pairs and return concrete, actionable refactoring steps grounded in the actual code shown.',
                responseMimeType: 'application/json',
                responseSchema: {
                  type: Type.OBJECT,
                  required: ['refactor_guides'],
                  properties: {
                    refactor_guides: {
                      type: Type.ARRAY,
                      items: {
                        type: Type.OBJECT,
                        required: [
                          'file_path',
                          'severity',
                          'code_smells',
                          'recommended_pattern',
                          'concrete_steps',
                          'estimated_effort',
                          'expected_impact',
                        ],
                        properties: {
                          file_path: { type: Type.STRING },
                          severity: { type: Type.STRING },
                          code_smells: { type: Type.ARRAY, items: { type: Type.STRING } },
                          recommended_pattern: { type: Type.STRING },
                          concrete_steps: { type: Type.ARRAY, items: { type: Type.STRING } },
                          estimated_effort: { type: Type.STRING },
                          expected_impact: { type: Type.STRING },
                        },
                      },
                    },
                  },
                },
              },
            })
          )
        : Promise.resolve(null);

      const [storytellingRes, refactorRes] = await Promise.all([storytellingPromise, refactorPromise]);

      const cleanJson = (raw?: string) =>
        (raw ?? '{}')
          .trim()
          .replace(/^```json\s*/i, '')
          .replace(/^```\s*/i, '')
          .replace(/\s*```$/, '');

      const storyParsed = storytellingRes
        ? (JSON.parse(cleanJson(storytellingRes.text)) as Partial<StorytellingResponse>)
        : {};
      const refactorParsed = refactorRes
        ? (JSON.parse(cleanJson(refactorRes.text)) as Partial<RefactorResponse>)
        : {};

      const evolution_phases: AiEvolutionPhase[] = Array.isArray(storyParsed.evolution_phases)
        ? storyParsed.evolution_phases
            .filter((p): p is AiEvolutionPhase => Boolean(p && typeof p === 'object'))
            .map((p) => ({
              phase: String(p.phase || 'Evolution Phase'),
              timeframe: String(p.timeframe || 'Recent'),
              summary: String(p.summary || ''),
              key_areas: Array.isArray(p.key_areas) ? p.key_areas.map(String) : [],
            }))
        : [];

      const commit_stories: AiCommitStory[] = Array.isArray(storyParsed.commit_stories)
        ? storyParsed.commit_stories
            .filter((c): c is AiCommitStory => Boolean(c && typeof c === 'object'))
            .map((c) => ({
              sha: String(c.sha || ''),
              title: String(c.title || 'Commit Update'),
              purpose: String(c.purpose || ''),
              impact: String(c.impact || ''),
              affected_components: Array.isArray(c.affected_components) ? c.affected_components.map(String) : [],
              risk_level: String(c.risk_level || 'medium'),
            }))
        : [];

      const onboarding_guide: AiOnboardingStep[] = Array.isArray(storyParsed.onboarding_guide)
        ? storyParsed.onboarding_guide
            .filter((s): s is AiOnboardingStep => Boolean(s && typeof s === 'object'))
            .map((s, idx) => ({
              step: typeof s.step === 'number' ? s.step : idx + 1,
              file_path: String(s.file_path || ''),
              role: String(s.role || 'Module'),
              reason: String(s.reason || ''),
            }))
        : [];

      const refactor_guides: AiRefactorGuideItem[] = Array.isArray(refactorParsed.refactor_guides)
        ? refactorParsed.refactor_guides
            .filter((g): g is AiRefactorGuideItem => Boolean(g && typeof g === 'object'))
            .map((g) => ({
              file_path: String(g.file_path || 'unknown'),
              severity: (g.severity as AiRefactorGuideItem['severity']) || 'medium',
              code_smells: Array.isArray(g.code_smells) ? g.code_smells.map(String) : [],
              recommended_pattern: String(g.recommended_pattern || 'Modular Refactoring'),
              concrete_steps: Array.isArray(g.concrete_steps) ? g.concrete_steps.map(String) : [],
              estimated_effort: (g.estimated_effort as AiRefactorGuideItem['estimated_effort']) || 'medium',
              expected_impact: String(g.expected_impact || 'Improves maintainability and clarity'),
            }))
        : [];

      const bothDone = runStorytelling && runRefactor;
      return {
        status: bothDone ? 'completed' : 'partial',
        provider: config.provider,
        models_used: config.models,
        sections: {
          stage1: true,
          storytelling: runStorytelling,
          refactor: runRefactor,
        },
        executive_summary: runStorytelling ? storyParsed.executive_summary || 'Analysis completed.' : undefined,
        evolution_phases,
        commit_stories,
        onboarding_guide,
        refactor_guides,
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return {
        status: 'error',
        provider: config.provider,
        models_used: config.models,
        sections: { stage1: true, storytelling: false, refactor: false },
        error_message: `Gemini API call failed: ${msg}`,
        evolution_phases: [],
        commit_stories: [],
        onboarding_guide: [],
        refactor_guides: [],
      };
    }
  }

  private buildStorytellingPrompt(dossier: AiDossierInput, maxChars: number): string {
    const payload = {
      repository: dossier.repoName,
      metrics: dossier.metrics,
      subsystem_health: dossier.subsystemHealth,
      key_entry_points: dossier.entryPoints,
      recent_commits_digest: dossier.commitsDigest,
      notable_commit_diffs: dossier.commitDiffs,
    };
    const serialized = JSON.stringify(payload, null, 2).slice(0, maxChars);
    return `Analyze this repository telemetry and commit history.\nReturn JSON with:\n- executive_summary (3-4 sentences summarizing architecture, risk, and quality)\n- evolution_phases (2-4 chronological phases of work)\n- commit_stories (4-8 notable commits with sha, title, purpose, impact, affected_components, risk_level)\n- onboarding_guide (4-5 ordered steps for a new developer reading key entry points)\n\nDATA:\n${serialized}`;
  }

  private buildRefactorPrompt(dossier: AiDossierInput, maxChars: number): string {
    const payload = {
      repository: dossier.repoName,
      temporal_coupling: dossier.temporalCoupling,
      hotspot_files: dossier.hotspotFiles,
    };
    const serialized = JSON.stringify(payload, null, 2).slice(0, maxChars);
    return `Inspect these ranked hotspot files and temporal coupling pairs.\nReturn JSON with refactor_guides (up to 8 high-value guides referencing exact file_path values, detected code_smells, recommended_pattern, concrete_steps, estimated_effort [low|medium|high], and expected_impact).\n\nDATA:\n${serialized}`;
  }

  static compressFilesForDossier(
    files: AnalyzedFile[],
    commits: CommitRecord[],
    maxHotspots: number,
    maxLinesPerFile: number,
    maxCommits: number
  ): {
    hotspotFiles: Array<{ path: string; complexity: number; churn: number; snippet: string }>;
    commitsDigest: string;
    entryPoints: string[];
  } {
    const ranked = [...files]
      .sort(
        (a, b) =>
          b.maxFunctionComplexity * 0.5 + b.changeFrequency * 0.35 + (b.lines / 100) * 0.15 -
          (a.maxFunctionComplexity * 0.5 + a.changeFrequency * 0.35 + (a.lines / 100) * 0.15)
      )
      .slice(0, maxHotspots);

    const hotspotFiles = ranked.map((f) => ({
      path: f.relativePath,
      complexity: f.maxFunctionComplexity,
      churn: f.changeFrequency,
      snippet: f.content.split('\n').slice(0, maxLinesPerFile).join('\n'),
    }));

    const commitsDigest = commits
      .slice(0, maxCommits)
      .map(
        (c) =>
          `${c.hash.slice(0, 8)} | ${new Date(c.timestamp * 1000).toISOString().slice(0, 10)} | ${c.author} | +${c.insertions}/-${c.deletions} | ${c.message.replace(/\s+/g, ' ').slice(0, 90)} | [${c.files.slice(0, 4).join(', ')}]`
      )
      .join('\n');

    const entryPoints = files
      .filter((f) => /(index|main|app|server|cli)\./i.test(f.relativePath) || f.imports.length >= 4)
      .slice(0, 10)
      .map((f) => f.relativePath);

    return { hotspotFiles, commitsDigest, entryPoints };
  }
}

export const geminiInsightsService = new GeminiInsightsService();
