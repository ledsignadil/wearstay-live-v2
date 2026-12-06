import { build } from 'esbuild';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const entryFile = path.join(rootDir, 'server.ts');
const outFile = path.join(rootDir, 'api', '_server.mjs');

await build({
  entryPoints: [entryFile],
  outfile: outFile,
  bundle: true,
  platform: 'node',
  target: 'node20',
  format: 'esm',
  packages: 'external',
  legalComments: 'none',
  sourcemap: false,
  define: {
    'process.env.VERCEL': '"1"',
  },
});

const stats = fs.statSync(outFile);
console.log(`[build-vercel-api] Built ${path.relative(rootDir, outFile)} (${(stats.size / 1024).toFixed(1)} KB)`);
