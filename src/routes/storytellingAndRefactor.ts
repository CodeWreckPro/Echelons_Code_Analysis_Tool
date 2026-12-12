import { Router } from 'express';
import { gitAnalysisService } from '../services/gitAnalysisService.js';
import { storytellingService } from '../services/storytellingService.js';
import { refactorService } from '../services/refactorService.js';

export const changeStorytellingRouter = Router();

changeStorytellingRouter.post('/analyze-commit', async (req, res) => {
  try {
    const commitHash = (req.body?.commit_hash as string) || (req.query.commit_hash as string) || 'HEAD';
    const { message, changes } = await gitAnalysisService.analyzeCommitChanges('.', commitHash);
    const story = storytellingService.generateCommitStory(message, changes);
    res.json({
      commit_hash: commitHash,
      purpose: story.purpose,
      system_impact: story.impact,
      affected_components: story.components,
    });
  } catch (err) {
    res.status(500).json({ detail: String(err) });
  }
});

changeStorytellingRouter.post('/analyze-pr', (req, res) => {
  const prUrl = (req.body?.pr_url as string) || (req.query.pr_url as string) || '';
  res.json(storytellingService.generatePrSummary(prUrl));
});

export const refactorGuideRouter = Router();

refactorGuideRouter.get('/analyze', async (req, res) => {
  try {
    const targetPath = typeof req.query.path === 'string' && req.query.path ? req.query.path : '.';
    res.json(await refactorService.analyzeCode(targetPath));
  } catch (err) {
    res.status(500).json({ detail: String(err) });
  }
});

refactorGuideRouter.get('/duplicates', async (req, res) => {
  try {
    const targetPath = typeof req.query.path === 'string' && req.query.path ? req.query.path : '.';
    const minLines = Number.parseInt(String(req.query.min_lines || '5'), 10) || 5;
    res.json(await refactorService.findDuplicates(targetPath, minLines));
  } catch (err) {
    res.status(500).json({ detail: String(err) });
  }
});

refactorGuideRouter.get('/complexity', async (req, res) => {
  try {
    const targetPath = typeof req.query.path === 'string' && req.query.path ? req.query.path : '.';
    const threshold = Number.parseFloat(String(req.query.threshold || '10')) || 10;
    res.json(await refactorService.analyzeComplexity(targetPath, threshold));
  } catch (err) {
    res.status(500).json({ detail: String(err) });
  }
});

refactorGuideRouter.get('/dependencies', async (req, res) => {
  try {
    const targetPath = typeof req.query.path === 'string' && req.query.path ? req.query.path : '.';
    res.json(await refactorService.analyzeDependencies(targetPath));
  } catch (err) {
    res.status(500).json({ detail: String(err) });
  }
});
