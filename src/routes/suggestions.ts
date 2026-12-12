import { Router } from 'express';
import { suggestionsService } from '../services/suggestionsService.js';

export const suggestionsRouter = Router();

suggestionsRouter.get('/bundle', async (req, res) => {
  try {
    const repoPath = typeof req.query.repo_path === 'string' && req.query.repo_path ? req.query.repo_path : '.';
    res.json(await suggestionsService.generateSuggestions(repoPath));
  } catch (err) {
    res.status(500).json({ detail: `Failed to generate suggestions: ${String(err)}` });
  }
});

suggestionsRouter.get('/file', async (req, res) => {
  try {
    const repoPath = typeof req.query.repo_path === 'string' && req.query.repo_path ? req.query.repo_path : '.';
    const filePath = typeof req.query.file_path === 'string' ? req.query.file_path : '';
    const bundle = await suggestionsService.generateSuggestions(repoPath);
    const matches = bundle.file_scope.filter((s) =>
      s.locations.some((loc) => loc.file_path.endsWith(filePath))
    );
    res.json(matches);
  } catch (err) {
    res.status(500).json({ detail: `Failed to generate file suggestions: ${String(err)}` });
  }
});
