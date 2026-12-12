import { Router } from 'express';
import { insightsService } from '../services/insightsService.js';

export const insightsRouter = Router();

insightsRouter.get('/dashboard', async (req, res) => {
  try {
    const repoPath = typeof req.query.repo_path === 'string' && req.query.repo_path ? req.query.repo_path : '.';
    const data = await insightsService.generateDashboardInsights(repoPath);
    res.json(data);
  } catch (err) {
    res.status(500).json({ detail: `Failed to generate dashboard insights: ${String(err)}` });
  }
});

insightsRouter.get('/health', async (req, res) => {
  try {
    const repoPath = typeof req.query.repo_path === 'string' && req.query.repo_path ? req.query.repo_path : '.';
    res.json(await insightsService.analyzeSubsystemHealth(repoPath));
  } catch (err) {
    res.status(500).json({ detail: `Failed to analyze subsystem health: ${String(err)}` });
  }
});

insightsRouter.get('/alerts', async (req, res) => {
  try {
    const repoPath = typeof req.query.repo_path === 'string' && req.query.repo_path ? req.query.repo_path : '.';
    res.json(await insightsService.identifyRefactorOpportunities(repoPath));
  } catch (err) {
    res.status(500).json({ detail: `Failed to identify refactor opportunities: ${String(err)}` });
  }
});

insightsRouter.get('/metrics', async (req, res) => {
  try {
    const repoPath = typeof req.query.repo_path === 'string' && req.query.repo_path ? req.query.repo_path : '.';
    res.json(await insightsService.calculateCodebaseMetrics(repoPath));
  } catch (err) {
    res.status(500).json({ detail: `Failed to calculate codebase metrics: ${String(err)}` });
  }
});

insightsRouter.get('/predictions/resource', async (req, res) => {
  try {
    const repoPath = typeof req.query.repo_path === 'string' && req.query.repo_path ? req.query.repo_path : '.';
    res.json(await insightsService.predictResourceNeeds(repoPath));
  } catch (err) {
    res.status(500).json({ detail: `Failed to predict resource needs: ${String(err)}` });
  }
});

insightsRouter.get('/predictions/maintenance', async (req, res) => {
  try {
    const repoPath = typeof req.query.repo_path === 'string' && req.query.repo_path ? req.query.repo_path : '.';
    res.json(await insightsService.predictMaintenanceNeeds(repoPath));
  } catch (err) {
    res.status(500).json({ detail: `Failed to predict maintenance needs: ${String(err)}` });
  }
});

insightsRouter.get('/predictions/complexity', async (req, res) => {
  try {
    const repoPath = typeof req.query.repo_path === 'string' && req.query.repo_path ? req.query.repo_path : '.';
    res.json(await insightsService.predictComplexityTrends(repoPath));
  } catch (err) {
    res.status(500).json({ detail: `Failed to predict complexity trends: ${String(err)}` });
  }
});

insightsRouter.get('/risks', async (req, res) => {
  try {
    const repoPath = typeof req.query.repo_path === 'string' && req.query.repo_path ? req.query.repo_path : '.';
    res.json(await insightsService.identifyRiskAreas(repoPath));
  } catch (err) {
    res.status(500).json({ detail: `Failed to identify risk areas: ${String(err)}` });
  }
});

insightsRouter.post('/notify/:platform', (req, res) => {
  const { platform } = req.params;
  const message = (req.body?.message as string) || (req.query.message as string) || '';
  res.json({
    status: 'success',
    platform,
    message,
    sent_at: new Date().toISOString(),
    note: 'Notification logged in local mode',
  });
});
