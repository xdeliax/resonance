import { execFileSync } from 'node:child_process';
import { createReadStream } from 'node:fs';
import { mkdtemp, readFile, rm, stat, symlink } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { extname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'vite';
import react from '@vitejs/plugin-react';

const frontend = fileURLToPath(new URL('.', import.meta.url));
const repository = resolve(frontend, '..');
const prefix = '/__resonance_revisions__/';
const firstRevision = '8da4787';
const contentTypes = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.ttf': 'font/ttf',
  '.jpeg': 'image/jpeg',
  '.jpg': 'image/jpeg',
  '.png': 'image/png',
};

function git(...args) {
  return execFileSync('git', args, { cwd: repository, encoding: 'utf8' }).trimEnd();
}

function listRevisions() {
  return [
    git('show', '-s', '--format=%h%x09%s', firstRevision),
    ...git('log', '--ancestry-path', '--reverse', '--format=%h%x09%s', `${firstRevision}..HEAD`).split('\n').filter(Boolean),
  ].map((line) => {
    const [hash, ...subject] = line.split('\t');
    return { hash, subject: subject.join('\t') };
  });
}

async function buildRevision(revision, scratch) {
  const root = await mkdtemp(join(scratch, 'checkout-'));
  const archive = join(root, 'frontend.tar');
  git('archive', '--format=tar', '-o', archive, `${revision}:frontend`);
  execFileSync('tar', ['-xf', archive, '-C', root]);
  await symlink(join(frontend, 'node_modules'), join(root, 'node_modules'), 'dir');

  // Keep each snapshot's asset URLs isolated while opening its Canvas route.
  const outDir = join(root, 'dist');
  await build({
    root,
    configFile: false,
    base: `${prefix}${revision}/`,
    logLevel: 'error',
    plugins: [react(), {
      name: 'open-historical-canvas',
      transformIndexHtml: {
        order: 'post',
        handler: () => [{
          tag: 'script',
          children: 'history.replaceState(history.state, "", "/canvas");',
          injectTo: 'head-prepend',
        }],
      },
    }],
    build: { outDir },
  });
  return outDir;
}

export function revisionPreview() {
  return {
    name: 'resonance-revision-preview',
    apply: 'serve',
    configureServer(server) {
      let scratch;
      const builds = new Map();

      server.httpServer?.once('close', () => {
        void Promise.allSettled(builds.values()).then(async () => {
          if (scratch) await rm(await scratch, { recursive: true, force: true });
        }).catch((error) => server.config.logger.error(String(error)));
      });

      server.middlewares.use(async (request, response, next) => {
        const pathname = (request.url ?? '').split('?')[0];
        if (!pathname.startsWith(prefix)) return next();

        try {
          const revisions = listRevisions();
          if (pathname === `${prefix}list`) {
            response.setHeader('Content-Type', 'application/json');
            response.end(JSON.stringify(revisions));
            return;
          }

          const [hash, ...asset] = pathname.slice(prefix.length).split('/');
          if (!revisions.some((revision) => revision.hash === hash)) {
            response.statusCode = 404;
            response.end('Unknown Canvas revision.');
            return;
          }

          const relativePath = decodeURIComponent(asset.join('/')) || 'index.html';
          if (!builds.has(hash)) {
            scratch ??= mkdtemp(join(tmpdir(), 'resonance-revisions-'));
            const pending = scratch.then((directory) => buildRevision(hash, directory));
            builds.set(hash, pending);
            void pending.catch(() => builds.delete(hash));
          }

          const outDir = await builds.get(hash);
          const file = resolve(outDir, relativePath);
          if (!file.startsWith(outDir + sep) || !(await stat(file).catch(() => null))?.isFile()) {
            response.statusCode = 404;
            response.end('Canvas revision asset missing.');
            return;
          }

          response.setHeader('Content-Type', contentTypes[extname(file)] ?? 'application/octet-stream');
          if (file.endsWith('.html')) {
            response.end(await readFile(file));
          } else {
            const stream = createReadStream(file);
            stream.on('error', () => response.destroy());
            stream.pipe(response);
          }
        } catch (error) {
          server.config.logger.error(String(error));
          response.statusCode = 500;
          response.end('This Canvas revision could not be loaded. See the Vite terminal for details.');
        }
      });
    },
  };
}
