#!/usr/bin/env node
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');

function argVal(flag, fallback = '') {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 && idx + 1 < process.argv.length ? process.argv[idx + 1] : fallback;
}

const backend = argVal('--backend', 'cpu');
const portable = process.argv.includes('--portable');
const cudaArchs = argVal('--cuda-archs', portable ? '75;80;86;89;90;120-real;120-virtual' : 'native');
const platform = argVal('--platform', process.platform);
const arch = argVal('--arch', process.arch);
const outDir = path.resolve(argVal('--out', path.join(rootDir, 'dist')));
const buildDir = path.join(rootDir, `build-${backend}${portable ? '-portable' : ''}`);
const artifactBase = `whisperd-${platform}-${arch}-${backend}`;

const env = { ...process.env };
if (backend === 'cuda' && process.platform === 'linux') {
  for (const root of ['/opt/cuda', '/usr/local/cuda']) {
    const nvcc = path.join(root, 'bin', 'nvcc');
    if (fs.existsSync(nvcc)) {
      env.PATH = `${path.join(root, 'bin')}:${env.PATH || ''}`;
      env.CUDA_HOME = env.CUDA_HOME || root;
      env.CUDACXX = env.CUDACXX || nvcc;
      break;
    }
  }
}

const cmakeArgs = [
  '-S', rootDir,
  '-B', buildDir,
  '-DCMAKE_BUILD_TYPE=Release',
  `-DWHISPERD_BACKEND=${backend}`,
  `-DWHISPERD_PORTABLE=${portable ? 'ON' : 'OFF'}`,
];

if (process.platform !== 'win32') {
  try {
    execFileSync('ninja', ['--version'], { stdio: 'ignore' });
    cmakeArgs.push('-G', 'Ninja');
  } catch {
    // fall back to default generator
  }
}

if (backend === 'cuda') {
  cmakeArgs.push(`-DCMAKE_CUDA_ARCHITECTURES=${cudaArchs}`);
}

console.log(`[package] Configuring ${artifactBase}...`);
execFileSync('cmake', cmakeArgs, { cwd: rootDir, env, stdio: 'inherit' });

console.log(`[package] Building ${artifactBase}...`);
const buildArgs = ['--build', buildDir, '--parallel', String(os.cpus().length || 4)];
if (process.platform === 'win32') {
  buildArgs.push('--config', 'Release');
}
execFileSync('cmake', buildArgs, { cwd: rootDir, env, stdio: 'inherit' });

const exeName = process.platform === 'win32' ? 'whisperd.exe' : 'whisperd';
const builtCandidates = [
  path.join(buildDir, exeName),
  path.join(buildDir, 'Release', exeName),
];
const builtBin = builtCandidates.find((p) => fs.existsSync(p));
if (!builtBin) {
  throw new Error(`Built binary not found in ${builtCandidates.join(', ')}`);
}

const stageDir = path.join(outDir, artifactBase);
fs.rmSync(stageDir, { recursive: true, force: true });
fs.mkdirSync(stageDir, { recursive: true });
const stagedBin = path.join(stageDir, exeName);
fs.copyFileSync(builtBin, stagedBin);

if (process.platform !== 'win32') {
  fs.chmodSync(stagedBin, 0o755);
  try {
    execFileSync('strip', process.platform === 'darwin' ? ['-x', stagedBin] : ['--strip-unneeded', stagedBin], {
      stdio: 'ignore',
    });
  } catch {
    // strip optional
  }
}

// Bundle minimal CUDA runtime libraries beside whisperd so users only need the NVIDIA driver (no CUDA toolkit).
if (backend === 'cuda' && process.platform === 'linux') {
  const lddOut = execFileSync('ldd', [stagedBin], { encoding: 'utf8' });
  const wanted = /^(libcudart|libcublas|libcublasLt)\.so/;
  for (const line of lddOut.split('\n')) {
    const match = line.trim().match(/^(\S+)\s*=>\s*(\S+)/);
    if (!match) continue;
    const [, soname, resolved] = match;
    if (!wanted.test(soname) || !fs.existsSync(resolved)) continue;
    const real = fs.realpathSync(resolved);
    console.log(`[package] Bundling ${soname} (${real})`);
    fs.copyFileSync(real, path.join(stageDir, soname));
  }
} else if (backend === 'cuda' && process.platform === 'win32') {
  const cudaBin = path.join(process.env.CUDA_PATH || '', 'bin');
  if (fs.existsSync(cudaBin)) {
    for (const f of fs.readdirSync(cudaBin)) {
      if (/^(cudart64_|cublas64_|cublasLt64_).*\.dll$/i.test(f)) {
        console.log(`[package] Bundling ${f}`);
        fs.copyFileSync(path.join(cudaBin, f), path.join(stageDir, f));
      }
    }
  }
}

fs.mkdirSync(outDir, { recursive: true });
const archiveExt = process.platform === 'win32' ? '.zip' : '.tar.gz';
const archivePath = path.join(outDir, `${artifactBase}${archiveExt}`);
fs.rmSync(archivePath, { force: true });

if (process.platform === 'win32') {
  execFileSync(
    'powershell',
    ['-NoProfile', '-Command', `Compress-Archive -Path '${stageDir}\\*' -DestinationPath '${archivePath}' -Force`],
    { stdio: 'inherit' }
  );
} else {
  execFileSync('tar', ['-czf', archivePath, '-C', stageDir, '.'], { stdio: 'inherit' });
}

const hash = crypto.createHash('sha256').update(fs.readFileSync(archivePath)).digest('hex');
fs.writeFileSync(`${archivePath}.sha256`, `${hash}  ${path.basename(archivePath)}\n`, 'utf8');

const sizeMb = (fs.statSync(archivePath).size / (1024 * 1024)).toFixed(1);
console.log(`[package] Done: ${archivePath} (${sizeMb} MB, sha256=${hash})`);
