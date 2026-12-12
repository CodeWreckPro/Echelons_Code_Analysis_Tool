import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export interface AiConfig {
  provider: 'gemini';
  apiKeyEnvVar: string;
  models: {
    storytellingAndSummary: string;
    refactorAndArchitecture: string;
  };
  budgets: {
    maxCommitsInDigest: number;
    maxCommitDiffs: number;
    maxHotspotFiles: number;
    maxLinesPerHotspotFile: number;
    maxInputCharsPerCall: number;
  };
  retry: {
    maxAttempts: number;
    baseDelayMs: number;
  };
}

const DEFAULT_CONFIG: AiConfig = {
  provider: 'gemini',
  apiKeyEnvVar: 'GEMINI_API_KEY',
  models: {
    storytellingAndSummary: 'gemini-3.5-flash-lite',
    refactorAndArchitecture: 'gemini-4-hydrogen',
  },
  budgets: {
    maxCommitsInDigest: 120,
    maxCommitDiffs: 10,
    maxHotspotFiles: 12,
    maxLinesPerHotspotFile: 240,
    maxInputCharsPerCall: 150000,
  },
  retry: {
    maxAttempts: 3,
    baseDelayMs: 6000,
  },
};

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export function loadAiConfig(): AiConfig {
  const candidates = [
    path.resolve(process.cwd(), 'config', 'ai.config.json'),
    path.resolve(__dirname, '..', '..', 'config', 'ai.config.json'),
    path.resolve(__dirname, '..', '..', '..', 'config', 'ai.config.json'),
  ];

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      try {
        const raw = fs.readFileSync(candidate, 'utf-8');
        const parsed = JSON.parse(raw) as Partial<AiConfig>;
        return {
          provider: parsed.provider || DEFAULT_CONFIG.provider,
          apiKeyEnvVar: parsed.apiKeyEnvVar || DEFAULT_CONFIG.apiKeyEnvVar,
          models: { ...DEFAULT_CONFIG.models, ...(parsed.models || {}) },
          budgets: { ...DEFAULT_CONFIG.budgets, ...(parsed.budgets || {}) },
          retry: { ...DEFAULT_CONFIG.retry, ...(parsed.retry || {}) },
        };
      } catch {
        break;
      }
    }
  }

  return DEFAULT_CONFIG;
}
