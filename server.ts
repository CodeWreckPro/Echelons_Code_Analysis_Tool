import express from 'express';
import cors from 'cors';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { insightsRouter } from './src/routes/insights.js';
import { codeMapRouter } from './src/routes/codeMap.js';
import { suggestionsRouter } from './src/routes/suggestions.js';
import { codeEvolutionRouter } from './src/routes/codeEvolution.js';
import { changeStorytellingRouter, refactorGuideRouter } from './src/routes/storytellingAndRefactor.js';
import { pagesAnalyzerRouter } from './src/routes/pagesAnalyzer.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const rootDir = __dirname.endsWith(`${path.sep}dist`) ? path.resolve(__dirname, '..') : __dirname;

const app = express();
const PORT = Number(process.env.PORT) || 3000;

app.use(cors());
app.use(express.json());

const docsDir = path.join(rootDir, 'docs');
const staticDir = path.join(rootDir, 'app', 'static');

// Serve docs/ as the primary EchoLens frontend (mirrors GitHub Pages deployment)
app.use('/pages', express.static(docsDir));
app.use('/static', express.static(staticDir));
app.use(express.static(docsDir));

// API routes
app.use('/api/insights', insightsRouter);
app.use('/api/code-map', codeMapRouter);
app.use('/api/code_map', codeMapRouter);
app.use('/api/suggestions', suggestionsRouter);
app.use('/api/code-evolution', codeEvolutionRouter);
app.use('/api/change-storytelling', changeStorytellingRouter);
app.use('/api/refactor-guide', refactorGuideRouter);

// Dispatch, status polling, and insights JSON routes
app.use('/', pagesAnalyzerRouter);
app.use('/pages', pagesAnalyzerRouter);

app.get('/', (_req, res) => {
  res.sendFile(path.join(docsDir, 'index.html'));
});

app.get('/healthz', (_req, res) => {
  res.json({ status: 'ok', service: 'EchoLens' });
});

app.listen(PORT, '0.0.0.0', () => {
  console.log(`EchoLens server listening on http://0.0.0.0:${PORT}`);
});
