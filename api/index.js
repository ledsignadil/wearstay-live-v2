// =============================================================
// VERCEL SERVERLESS ENTRYPOINT (ESM)
// =============================================================
// Runs environment normalization BEFORE importing the compiled Express server
// bundle (./_server.mjs), avoiding Node ESM extensionless-import failures.

function normalizeVercelEnvironment() {
  const targetKeys = [
    'DATABASE_URL',
    'SUPABASE_URL',
    'VITE_SUPABASE_URL',
    'NEXT_PUBLIC_SUPABASE_URL',
    'SUPABASE_CONFIG',
    'SUPABASE_CREDENTIALS',
    'NEW_PUBLISHABLE_KEY',
    'NEW_SECRET_KEY',
    'LEGACY_ANON_KEY',
    'LEGACY_SERVICE_ROLE_KEY',
    'SUPABASE_ANON_KEY',
    'VITE_SUPABASE_ANON_KEY',
    'NEXT_PUBLIC_SUPABASE_ANON_KEY',
    'SUPABASE_SERVICE_ROLE_KEY',
    'GEMINI_API_KEY',
    'VITE_GEMINI_API_KEY',
    'GOOGLE_GENAI_API_KEY',
    'GOOGLE_API_KEY',
    'RAZORPAY_KEY_ID',
    'RAZORPAY_KEY_SECRET',
    'RAZORPAY_WEBHOOK_SECRET',
    'RAZORPAY_CONFIG',
    'ADMIN_EMAILS',
    'OWNER_EMAIL',
    'APP_URL',
    'PRODUCTION_DOMAIN',
  ];

  for (const key of targetKeys) {
    const raw = process.env[key];
    if (raw && typeof raw === 'string') {
      const trimmed = raw.trim();
      if ((trimmed.startsWith('{') && trimmed.endsWith('}')) || (trimmed.startsWith('[') && trimmed.endsWith(']'))) {
        try {
          const parsed = JSON.parse(trimmed);
          if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
            Object.assign(process.env, parsed);
          }
        } catch {
          // Retain original string if not JSON
        }
      }
    }
  }
}

normalizeVercelEnvironment();

let cachedAppPromise = null;

function loadExpressApp() {
  if (!cachedAppPromise) {
    cachedAppPromise = import('./_server.mjs').then((mod) => {
      const app = mod.default || mod.app;
      if (typeof app !== 'function') {
        throw new Error('Compiled server module did not export an Express handler.');
      }
      return app;
    });
  }
  return cachedAppPromise;
}

export default async function handler(req, res) {
  try {
    const app = await loadExpressApp();
    return app(req, res);
  } catch (err) {
    cachedAppPromise = null;
    console.error('[WearStay API] Serverless handler error:', err?.message || err);
    if (!res.headersSent) {
      res.status(500).json({
        error: 'Backend service temporarily unavailable',
      });
    }
  }
}
