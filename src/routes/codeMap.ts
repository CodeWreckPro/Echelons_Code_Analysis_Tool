import { Router } from 'express';
import { codeMapService } from '../services/codeMapService.js';

export const codeMapRouter = Router();

codeMapRouter.get('/generate', async (req, res) => {
  try {
    const targetPath = typeof req.query.path === 'string' && req.query.path ? req.query.path : '.';
    res.json(await codeMapService.generateMap(targetPath));
  } catch (err) {
    res.status(500).json({ detail: String(err) });
  }
});

codeMapRouter.get('/map', async (req, res) => {
  try {
    const targetPath = typeof req.query.path === 'string' && req.query.path ? req.query.path : '.';
    res.json(await codeMapService.generateMap(targetPath));
  } catch (err) {
    res.status(500).json({ detail: String(err) });
  }
});

codeMapRouter.get('/hotspots', async (req, res) => {
  try {
    const targetPath = typeof req.query.path === 'string' && req.query.path ? req.query.path : '.';
    res.json(await codeMapService.identifyHotspots(targetPath));
  } catch (err) {
    res.status(500).json({ detail: String(err) });
  }
});

codeMapRouter.get('/dependencies', async (req, res) => {
  try {
    const targetPath = typeof req.query.path === 'string' && req.query.path ? req.query.path : '.';
    res.json(await codeMapService.analyzeDependencies(targetPath));
  } catch (err) {
    res.status(500).json({ detail: String(err) });
  }
});

codeMapRouter.get('/module-info/:moduleId', async (req, res) => {
  try {
    res.json(await codeMapService.getModuleDetails(req.params.moduleId));
  } catch (err) {
    res.status(404).json({ detail: String(err) });
  }
});
