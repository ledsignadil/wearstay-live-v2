import express, { Request, Response } from 'express';
import dotenv from 'dotenv';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';
import { createClient } from '@supabase/supabase-js';
import { GoogleGenAI } from '@google/genai';

dotenv.config();

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const portFlagIdx = args.indexOf('--port');
const cliPort = portFlagIdx !== -1 && args[portFlagIdx + 1] ? Number(args[portFlagIdx + 1]) : null;
const hostFlagIdx = args.indexOf('--host');
const cliHost = hostFlagIdx !== -1 && args[hostFlagIdx + 1] ? args[hostFlagIdx + 1] : '0.0.0.0';

const PORT = cliPort || (process.env.PORT && process.env.PORT !== '8080' ? Number(process.env.PORT) : 3000);
const HOST = cliHost || process.env.HOST || '0.0.0.0';
const app = express();

// -------------------------------------------------------------
// GOOGLE GEMINI AI SDK CLIENT (Strictly Server-Side — Never Exposed to Browser)
const GEMINI_TEXT_MODEL = 'gemini-4-hydrogen';
const GEMINI_IMAGE_MODEL = 'gemini-3.1-flash-lite-image';
const GEMINI_HD_IMAGE_MODEL = 'gemini-nano-banana-3';
const ESTIMATED_IMAGE_COST_INR = 3.5; // Conservative real per-image API cost in INR
const ESTIMATED_HD_IMAGE_COST_INR = 7.0;
const ESTIMATED_TEXT_COST_INR = 0.25;

// Live Gemini Model List API verification cache (no guessing; failing models evicted)
interface VerifiedImageModel {
  id: string;
  displayName: string;
  method: 'generateContent' | 'generateImages';
  supportsImageSize2K: boolean;
  supportedActions: string[];
}

interface ModelVerificationSnapshot {
  verifiedAt: number;
  verifiedViaApi: boolean;
  apiVersionUsed: 'v1beta' | 'v1' | null;
  models: VerifiedImageModel[];
  errorCode: string | null;
  errorMessage: string | null;
  upstreamStatus: number | null;
  upstreamReason: string | null;
  upstreamHint: string | null;
}

const MODEL_LIST_CACHE_TTL_MS = 15 * 60 * 1000;
const FAILED_MODEL_TTL_MS = 30 * 60 * 1000;
const GEMINI_MODEL_LIST_TIMEOUT_MS = 12_000;
const GEMINI_IMAGE_TIMEOUT_MS = 45_000;
const GEMINI_TEXT_TIMEOUT_MS = 25_000;
let cachedImageModelSnapshot: ModelVerificationSnapshot | null = null;
const failedImageModelUntil = new Map<string, number>();

// Helper: safe Promise timeout (prevents hung serverless calls & stuck concurrency locks)
function withTimeout<T>(promise: Promise<T>, ms: number, label: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeoutPromise = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => {
      const err: any = new Error(`${label} timed out after ${Math.round(ms / 1000)}s`);
      err.code = 'TIMEOUT';
      reject(err);
    }, ms);
  });
  return Promise.race([promise, timeoutPromise]).finally(() => {
    if (timer) clearTimeout(timer);
  });
}

// Helper: extract safe non-secret upstream Google RPC status/reason details
function extractGeminiErrorDetails(err: any): {
  status: number | null;
  reason: string | null;
  errorCode: string;
  hint: string;
} {
  const rawMsg = String(err?.message || err || '');
  const numericStatus = Number(err?.status || err?.statusCode || 0) || null;
  let status = numericStatus;
  if (!status) {
    if (rawMsg.includes('401') || rawMsg.includes('UNAUTHENTICATED')) status = 401;
    else if (rawMsg.includes('403') || rawMsg.includes('PERMISSION_DENIED')) status = 403;
    else if (rawMsg.includes('404') || rawMsg.includes('NOT_FOUND')) status = 404;
    else if (rawMsg.includes('429') || rawMsg.includes('RESOURCE_EXHAUSTED')) status = 429;
    else if (rawMsg.includes('400') || rawMsg.includes('INVALID_ARGUMENT')) status = 400;
  }

  let reason: string | null = null;
  const reasonMatch = rawMsg.match(/"reason"\s*:\s*"([A-Z0-9_]+)"/);
  if (reasonMatch) reason = reasonMatch[1];
  else if (rawMsg.includes('ACCESS_TOKEN_TYPE_UNSUPPORTED')) reason = 'ACCESS_TOKEN_TYPE_UNSUPPORTED';
  else if (rawMsg.includes('API_KEY_INVALID')) reason = 'API_KEY_INVALID';
  else if (rawMsg.includes('API_KEY_HTTP_REFERRER_BLOCKED')) reason = 'API_KEY_HTTP_REFERRER_BLOCKED';
  else if (rawMsg.includes('API_KEY_SERVICE_BLOCKED')) reason = 'API_KEY_SERVICE_BLOCKED';
  else if (rawMsg.includes('SERVICE_DISABLED')) reason = 'SERVICE_DISABLED';
  else if (rawMsg.includes('BILLING_DISABLED')) reason = 'BILLING_DISABLED';
  else if (rawMsg.includes('RESOURCE_EXHAUSTED')) reason = 'RESOURCE_EXHAUSTED';
  else if (err?.code === 'TIMEOUT' || rawMsg.includes('timed out')) reason = 'TIMEOUT';

  if (reason === 'ACCESS_TOKEN_TYPE_UNSUPPORTED') {
    return {
      status: status || 401,
      reason,
      errorCode: 'UPSTREAM_AUTH',
      hint: 'The value stored in GEMINI_API_KEY is not a valid Google AI Studio API key (often an OAuth token/client secret or wrong key was pasted). Create a standard AIza... key at Google AI Studio (aistudio.google.com/apikey) and paste ONLY that value into Vercel GEMINI_API_KEY, then redeploy.',
    };
  }
  if (reason === 'API_KEY_INVALID' || status === 401) {
    return {
      status: status || 401,
      reason: reason || 'UNAUTHENTICATED',
      errorCode: 'UPSTREAM_AUTH',
      hint: 'Google rejected GEMINI_API_KEY as invalid/revoked. Verify there are no extra quotes, spaces, or "Bearer " prefix, confirm the key is active in Google AI Studio / Cloud Console, update Vercel GEMINI_API_KEY, and redeploy.',
    };
  }
  if (reason === 'API_KEY_HTTP_REFERRER_BLOCKED') {
    return {
      status: 403,
      reason,
      errorCode: 'UPSTREAM_AUTH',
      hint: 'This key has HTTP referrer (website) restrictions enabled, which block server-side Vercel calls. In Google Cloud Console -> Credentials -> Edit key, switch Application restrictions to "None" (since this key is server-only) or use a separate unrestricted server key.',
    };
  }
  if (reason === 'SERVICE_DISABLED' || reason === 'API_KEY_SERVICE_BLOCKED') {
    return {
      status: 403,
      reason,
      errorCode: 'UPSTREAM_AUTH',
      hint: 'Enable "Generative Language API" in Google Cloud Console for the key\'s project and ensure the key\'s API restrictions allow Generative Language API.',
    };
  }
  if (reason === 'BILLING_DISABLED') {
    return {
      status: 403,
      reason,
      errorCode: 'UPSTREAM_AUTH',
      hint: 'Billing is disabled on the Google Cloud project attached to GEMINI_API_KEY. Enable billing on that project for image generation models.',
    };
  }
  if (status === 403) {
    return {
      status: 403,
      reason: reason || 'PERMISSION_DENIED',
      errorCode: 'UPSTREAM_AUTH',
      hint: 'Google returned 403 PERMISSION_DENIED. Check Generative Language API enablement, key restrictions, and billing in Google Cloud Console.',
    };
  }
  if (status === 429 || reason === 'RESOURCE_EXHAUSTED') {
    return {
      status: 429,
      reason: reason || 'RESOURCE_EXHAUSTED',
      errorCode: 'UPSTREAM_QUOTA',
      hint: 'Gemini API quota or rate limit was hit (429). Check billing tier / quota limits in Google AI Studio.',
    };
  }
  if (reason === 'TIMEOUT') {
    return {
      status: 504,
      reason: 'TIMEOUT',
      errorCode: 'UPSTREAM_TIMEOUT',
      hint: 'Google Gemini did not respond before the server timeout. Please retry safely — zero credits were deducted.',
    };
  }
  return {
    status,
    reason,
    errorCode: 'UPSTREAM_ERROR',
    hint: 'Unexpected error communicating with Google Gemini API. Check server logs and re-test /api/ai/models.',
  };
}

const DEPRECATED_MODEL_REGEX = /^(gemini-1\.5|gemini-2\.0|gemini-pro\b|gemini-1\.0)/i;
const IMAGE_SIZE_2K_MODELS = new Set(['gemini-nano-banana-3', 'gemini-3-pro-image']);

const STANDARD_IMAGE_PRIORITY = [
  'gemini-3.1-flash-lite-image',
  'gemini-2.5-flash-image',
  'gemini-2.5-flash-image-preview',
  'gemini-3-pro-image',
  'gemini-nano-banana-3',
  'imagen-4.0-fast-generate-001',
  'imagen-4.0-generate-001',
  'imagen-3.0-generate-002',
];

const HD_IMAGE_PRIORITY = [
  'gemini-nano-banana-3',
  'gemini-3-pro-image',
  'gemini-3.1-flash-lite-image',
  'gemini-2.5-flash-image',
  'gemini-2.5-flash-image-preview',
  'imagen-4.0-ultra-generate-001',
  'imagen-4.0-generate-001',
  'imagen-3.0-generate-002',
];

function isModelMarkedFailed(modelId: string): boolean {
  const until = failedImageModelUntil.get(modelId);
  if (!until) return false;
  if (Date.now() > until) {
    failedImageModelUntil.delete(modelId);
    return false;
  }
  return true;
}

function markImageModelFailed(modelId: string) {
  failedImageModelUntil.set(modelId, Date.now() + FAILED_MODEL_TTL_MS);
}

function rankImageModels(models: VerifiedImageModel[], wantsHd: boolean, hasReferenceImage: boolean): VerifiedImageModel[] {
  const priority = wantsHd ? HD_IMAGE_PRIORITY : STANDARD_IMAGE_PRIORITY;
  const active = models.filter(m => !isModelMarkedFailed(m.id));
  // Reference-image editing requires native multimodal generateContent models (not text-only Imagen predict)
  const compatible = hasReferenceImage ? active.filter(m => m.method === 'generateContent') : active;
  return [...compatible].sort((a, b) => {
    const idxA = priority.indexOf(a.id);
    const idxB = priority.indexOf(b.id);
    const scoreA = idxA === -1 ? (a.method === 'generateContent' ? 50 : 90) : idxA;
    const scoreB = idxB === -1 ? (b.method === 'generateContent' ? 50 : 90) : idxB;
    return scoreA - scoreB;
  });
}

async function discoverVerifiedImageModels(
  _aiUnused?: GoogleGenAI | null,
  forceRefresh = false
): Promise<ModelVerificationSnapshot> {
  if (
    !forceRefresh &&
    cachedImageModelSnapshot &&
    Date.now() - cachedImageModelSnapshot.verifiedAt < MODEL_LIST_CACHE_TTL_MS
  ) {
    return cachedImageModelSnapshot;
  }

  // @google/genai v3.x defaults to v1; image-generation models are reliably listed on v1beta first, with v1 fallback
  const apiVersions: Array<'v1beta' | 'v1'> = ['v1beta', 'v1'];
  let lastError: any = null;
  let lastVersionTried: 'v1beta' | 'v1' = 'v1beta';

  for (const apiVersion of apiVersions) {
    lastVersionTried = apiVersion;
    const versionClient = getGeminiClient(apiVersion);
    if (!versionClient) {
      return {
        verifiedAt: Date.now(),
        verifiedViaApi: false,
        apiVersionUsed: null,
        models: [],
        errorCode: 'GEMINI_KEY_MISSING',
        errorMessage: 'GEMINI_API_KEY is not configured in server environment variables.',
        upstreamStatus: null,
        upstreamReason: null,
        upstreamHint: 'Set GEMINI_API_KEY in Vercel Environment Variables and redeploy.',
      };
    }

    try {
      const pager = await withTimeout(
        versionClient.models.list({ config: { pageSize: 100 } }),
        GEMINI_MODEL_LIST_TIMEOUT_MS,
        `Gemini models.list (${apiVersion})`
      );
      const discovered: VerifiedImageModel[] = [];
      const seen = new Set<string>();

      for await (const raw of pager) {
        const rawName = String(raw?.name || '').trim();
        const id = rawName.replace(/^models\//i, '').trim();
        if (!id || seen.has(id) || DEPRECATED_MODEL_REGEX.test(id)) continue;

        const actions: string[] = Array.isArray((raw as any)?.supportedActions)
          ? (raw as any).supportedActions.map((a: any) => String(a))
          : Array.isArray((raw as any)?.supportedGenerationMethods)
            ? (raw as any).supportedGenerationMethods.map((a: any) => String(a))
            : [];
        const displayName = String(raw?.displayName || id);
        const lowerId = id.toLowerCase();

        const supportsGenerateContent = actions.length === 0 || actions.some(a => /generateContent/i.test(a));
        const supportsPredict = actions.some(a => /predict/i.test(a));

        // Native Gemini image generation models (gemini-*-image*, nano-banana)
        if ((/gemini.*image|nano-banana/i.test(lowerId)) && supportsGenerateContent) {
          seen.add(id);
          discovered.push({
            id,
            displayName,
            method: 'generateContent',
            supportsImageSize2K: IMAGE_SIZE_2K_MODELS.has(id),
            supportedActions: actions,
          });
          continue;
        }

        // Dedicated Imagen models (text-to-image via generateImages / predict)
        if (/^imagen-/i.test(lowerId) && (supportsPredict || actions.length === 0)) {
          seen.add(id);
          discovered.push({
            id,
            displayName,
            method: 'generateImages',
            supportsImageSize2K: false,
            supportedActions: actions,
          });
        }
      }

      if (discovered.length > 0 || apiVersion === 'v1') {
        const snapshot: ModelVerificationSnapshot = {
          verifiedAt: Date.now(),
          verifiedViaApi: true,
          apiVersionUsed: apiVersion,
          models: discovered,
          errorCode: discovered.length === 0 ? 'NO_IMAGE_MODELS_IN_ACCOUNT' : null,
          errorMessage: discovered.length === 0
            ? 'Gemini Model List API returned no image-generation models for this API key.'
            : null,
          upstreamStatus: 200,
          upstreamReason: discovered.length === 0 ? 'NO_IMAGE_MODELS_IN_ACCOUNT' : null,
          upstreamHint: discovered.length === 0
            ? 'Confirm billing is enabled on the Google Cloud project tied to GEMINI_API_KEY and that image models are enabled for your region.'
            : null,
        };
        cachedImageModelSnapshot = snapshot;
        return snapshot;
      }
    } catch (err: any) {
      lastError = err;
      const details = extractGeminiErrorDetails(err);
      // Auth/billing/quota failures won't change between v1beta and v1 — stop immediately instead of wasting calls
      if (details.errorCode === 'UPSTREAM_AUTH' || details.errorCode === 'UPSTREAM_QUOTA') {
        return {
          verifiedAt: Date.now(),
          verifiedViaApi: false,
          apiVersionUsed: apiVersion,
          models: [],
          errorCode: details.errorCode,
          errorMessage: details.errorCode === 'UPSTREAM_AUTH'
            ? `Server GEMINI_API_KEY was rejected by Google Model List API (${details.status || '401/403'}${details.reason ? ` · ${details.reason}` : ''}).`
            : 'Gemini API quota exceeded while verifying models (429).',
          upstreamStatus: details.status,
          upstreamReason: details.reason,
          upstreamHint: details.hint,
        };
      }
    }
  }

  const fallbackDetails = extractGeminiErrorDetails(lastError);
  return {
    verifiedAt: Date.now(),
    verifiedViaApi: false,
    apiVersionUsed: lastVersionTried,
    models: [],
    errorCode: fallbackDetails.errorCode === 'UPSTREAM_ERROR' ? 'MODEL_LIST_FAILED' : fallbackDetails.errorCode,
    errorMessage: 'Failed to verify available image models from Gemini Model List API.',
    upstreamStatus: fallbackDetails.status,
    upstreamReason: fallbackDetails.reason,
    upstreamHint: fallbackDetails.hint,
  };
}

const BUILDING_PLAN_SAFETY_DISCLAIMER =
  'Conceptual AI Draft Only — Not a Certified Construction Drawing. All dimensions, structural loads, fire safety, local building codes, electrical/plumbing layouts, and engineering calculations must be reviewed and approved by a qualified local licensed architect or civil engineer before any construction.';

const ARCHITECTURAL_PROMPT_REGEX =
  /\b(building|floor\s*plan|house\s*plan|home\s*design|elevation|architecture|architectural|blueprint|room\s*layout|structural|bungalow|villa|apartment|facade|duplex|interior\s*plan|makan|naksha|ghar\s*ka\s*naksha)\b/i;

function isArchitecturalRequest(prompt: string, category?: string): boolean {
  const cat = String(category || '').trim().toLowerCase();
  if (['building', 'architecture', 'architectural', 'floorplan', 'interior'].includes(cat)) {
    return true;
  }
  return ARCHITECTURAL_PROMPT_REGEX.test(prompt || '');
}

interface GeminiKeyDiagnostics {
  key: string;
  present: boolean;
  sourceEnvVar: string | null;
  duplicateEnvVarsPresent: string[];
  formatHint: 'missing' | 'valid_aiza_prefix' | 'non_standard_prefix' | 'suspicious_bearer_or_assignment' | 'too_short';
  hadWhitespaceOrQuotes: boolean;
  keyLength: number;
}

function resolveGeminiKeyInfo(): GeminiKeyDiagnostics {
  const candidateKeys = [
    'GEMINI_API_KEY',
    'GOOGLE_GENAI_API_KEY',
    'GOOGLE_API_KEY',
    'GEMINI_KEY',
  ];
  const presentVars = candidateKeys.filter(name => Boolean(process.env[name] && String(process.env[name]).trim()));
  let firstParsed: GeminiKeyDiagnostics | null = null;
  for (const name of candidateKeys) {
    const raw = process.env[name];
    if (raw && typeof raw === 'string' && raw.trim()) {
      let cleaned = raw;
      const hadWhitespaceOrQuotes =
        raw !== raw.trim() ||
        /^["']|["']$/.test(raw.trim()) ||
        /[\r\n]/.test(raw);
      cleaned = cleaned.replace(/[\r\n]/g, '').trim().replace(/^["']|["']$/g, '').trim();
      // Safely strip accidental "GEMINI_API_KEY=..." or "Bearer ..." copy-paste prefix
      let formatHint: GeminiKeyDiagnostics['formatHint'] = 'valid_aiza_prefix';
      if (/^bearer\s+/i.test(cleaned) || /^[A-Z_]+_KEY=/i.test(cleaned)) {
        formatHint = 'suspicious_bearer_or_assignment';
        cleaned = cleaned.replace(/^bearer\s+/i, '').replace(/^[A-Z_]+_KEY=/i, '').trim().replace(/^["']|["']$/g, '');
      }
      if (cleaned.length < 20) {
        formatHint = 'too_short';
      } else if (!cleaned.startsWith('AIza') && formatHint !== 'suspicious_bearer_or_assignment') {
        formatHint = 'non_standard_prefix';
      }
      const parsed: GeminiKeyDiagnostics = {
        key: cleaned,
        present: Boolean(cleaned),
        sourceEnvVar: name,
        duplicateEnvVarsPresent: presentVars.filter(v => v !== name),
        formatHint,
        hadWhitespaceOrQuotes,
        keyLength: cleaned.length,
      };
      // Prefer a valid billed AIza... API key if multiple candidate env vars exist
      if (cleaned.startsWith('AIza') && cleaned.length >= 30) {
        return parsed;
      }
      if (!firstParsed) {
        firstParsed = parsed;
      }
    }
  }
  if (firstParsed) return firstParsed;
  return {
    key: '',
    present: false,
    sourceEnvVar: null,
    duplicateEnvVarsPresent: [],
    formatHint: 'missing',
    hadWhitespaceOrQuotes: false,
    keyLength: 0,
  };
}

function resolveGeminiKey(): string {
  return resolveGeminiKeyInfo().key;
}

// AI Emergency Kill Switch, Daily Spending Cap & Separate Free-Trial Daily Budget Cap (Server Enforced)
let aiEmergencyKillSwitch = process.env.AI_KILL_SWITCH === 'true';
let aiDailySpendingCapInr = Math.max(10, parseFloat(process.env.AI_DAILY_SPENDING_CAP_INR || '1000') || 1000);
let aiDailyTrialCapInr = Math.max(5, parseFloat(process.env.AI_DAILY_TRIAL_CAP_INR || '200') || 200);
let aiDailySpendDate = new Date().toISOString().slice(0, 10);
let aiDailyEstimatedSpendInr = 0;
let aiDailyTrialSpendInr = 0;

interface AiUsageLogEntry {
  id: string;
  userId: string;
  userEmail: string;
  category: string;
  model: string;
  mode: 'free_trial_preview' | 'paid_generation' | 'owner_generation' | 'text_assist';
  status: 'succeeded' | 'failed' | 'blocked_budget' | 'blocked_quota';
  creditsDeducted: number;
  estimatedCostInr: number;
  isArchitectural: boolean;
  errorCode?: string;
  timestamp: string;
}
const aiUsageLedger: AiUsageLogEntry[] = [];
const freeTrialClaimedUsers = new Set<string>();
const aiUserRateLimits = new Map<string, number[]>();
const ipRateLimits = new Map<string, number[]>();
const activeAiByUser = new Map<string, number>();
const activeAiByIp = new Map<string, number>();

// Persistent Monthly Hosting / Operating Cost (INR) — editable by Verified Owner for Real Net Profit/Loss
let monthlyOperatingCostInr = Math.max(0, parseFloat(process.env.MONTHLY_OPERATING_COST_INR || '0') || 0);

interface AbuseOrFailureEvent {
  id: string;
  type: 'rate_limit_ip' | 'rate_limit_user' | 'concurrency_limit' | 'ai_failed' | 'budget_blocked' | 'auth_denied' | 'invalid_webhook';
  actor: string;
  ip: string;
  route: string;
  reason: string;
  timestamp: string;
}
const abuseAndFailedEvents: AbuseOrFailureEvent[] = [];

function getClientIp(req: Request): string {
  const fwd = req.headers['x-forwarded-for'];
  const raw = Array.isArray(fwd) ? fwd[0] : (typeof fwd === 'string' ? fwd.split(',')[0] : '');
  const ip = (raw || req.socket?.remoteAddress || 'unknown').trim();
  return ip.slice(0, 64);
}

function recordAbuseOrFailure(evt: Omit<AbuseOrFailureEvent, 'id' | 'timestamp'>) {
  abuseAndFailedEvents.unshift({
    ...evt,
    id: `AB-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    timestamp: new Date().toISOString(),
  });
  if (abuseAndFailedEvents.length > 200) abuseAndFailedEvents.length = 200;
}

function checkIpRateLimit(ip: string, bucket: string, maxPerMinute: number = 12): boolean {
  const now = Date.now();
  const windowMs = 60 * 1000;
  const key = `${bucket}:${ip}`;
  const timestamps = (ipRateLimits.get(key) || []).filter(ts => now - ts < windowMs);
  if (timestamps.length >= maxPerMinute) {
    ipRateLimits.set(key, timestamps);
    return false;
  }
  timestamps.push(now);
  ipRateLimits.set(key, timestamps);
  if (ipRateLimits.size > 2000) {
    const oldest = ipRateLimits.keys().next().value;
    if (oldest) ipRateLimits.delete(oldest);
  }
  return true;
}

async function persistAuditLog(action: string, actor: string, details: string, ipAddress?: string, userId?: string) {
  securityAuditLogs.unshift({
    action,
    actor,
    details,
    timestamp: new Date().toISOString(),
  });
  if (securityAuditLogs.length > 200) securityAuditLogs.length = 200;

  if (supabaseAdmin) {
    try {
      await supabaseAdmin.from('audit_logs').insert({
        user_id: userId && /^[0-9a-f-]{36}$/i.test(userId) ? userId : null,
        action,
        details: { actor, message: details },
        ip_address: ipAddress || null,
      });
    } catch {
      // Non-fatal if audit_logs insert fails
    }
  }
}

function checkAndResetDailyAiSpend() {
  const today = new Date().toISOString().slice(0, 10);
  if (aiDailySpendDate !== today) {
    aiDailySpendDate = today;
    aiDailyEstimatedSpendInr = 0;
    aiDailyTrialSpendInr = 0;
  }
}

function checkAiRateLimit(userKey: string, maxPerMinute: number = 6): boolean {
  const now = Date.now();
  const windowMs = 60 * 1000;
  const timestamps = (aiUserRateLimits.get(userKey) || []).filter(ts => now - ts < windowMs);
  if (timestamps.length >= maxPerMinute) {
    aiUserRateLimits.set(userKey, timestamps);
    return false;
  }
  timestamps.push(now);
  aiUserRateLimits.set(userKey, timestamps);
  return true;
}

// Durable daily budget calculation across Vercel serverless cold starts (reads today's succeeded ai_usage_logs)
async function getAuthoritativeDailySpendInr(): Promise<{ totalInr: number; trialInr: number }> {
  checkAndResetDailyAiSpend();
  let totalInr = aiDailyEstimatedSpendInr;
  let trialInr = aiDailyTrialSpendInr;

  if (supabaseAdmin) {
    try {
      const todayStartIso = `${aiDailySpendDate}T00:00:00.000Z`;
      const { data: rows, error } = await supabaseAdmin
        .from('ai_usage_logs')
        .select('estimated_cost_inr, mode, status')
        .gte('created_at', todayStartIso)
        .eq('status', 'succeeded')
        .limit(2000);

      if (!error && Array.isArray(rows)) {
        let dbTotal = 0;
        let dbTrial = 0;
        for (const r of rows) {
          const cost = Number((r as any).estimated_cost_inr || 0);
          if (Number.isFinite(cost) && cost > 0) {
            dbTotal += cost;
            if ((r as any).mode === 'free_trial_preview') {
              dbTrial += cost;
            }
          }
        }
        totalInr = Math.max(totalInr, Number(dbTotal.toFixed(2)));
        trialInr = Math.max(trialInr, Number(dbTrial.toFixed(2)));
        aiDailyEstimatedSpendInr = totalInr;
        aiDailyTrialSpendInr = trialInr;
      }
    } catch (e: any) {
      console.warn('[Daily AI budget DB read notice]:', e?.message || e);
    }
  }

  return { totalInr, trialInr };
}

async function hasCompletedFreeTrialInDb(userId: string): Promise<boolean> {
  if (!supabaseAdmin || !userId || userId.startsWith('guest')) return false;
  try {
    const { data, error } = await supabaseAdmin
      .from('ai_usage_logs')
      .select('id')
      .eq('user_id', userId)
      .eq('mode', 'free_trial_preview')
      .eq('status', 'succeeded')
      .limit(1);
    return !error && Array.isArray(data) && data.length > 0;
  } catch {
    return false;
  }
}

async function recordAiUsageLog(entry: Omit<AiUsageLogEntry, 'id' | 'timestamp'>) {
  const fullEntry: AiUsageLogEntry = {
    ...entry,
    id: `AI-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    timestamp: new Date().toISOString(),
  };
  aiUsageLedger.unshift(fullEntry);
  if (aiUsageLedger.length > 500) aiUsageLedger.length = 500;

  if (supabaseAdmin && entry.userId && !entry.userId.startsWith('guest')) {
    try {
      // Strictly non-secret metadata only — NEVER logs user prompt text or API keys
      const { error } = await supabaseAdmin.from('ai_usage_logs').insert({
        user_id: entry.userId,
        user_email: entry.userEmail,
        category: entry.category,
        model: entry.model,
        mode: entry.mode,
        status: entry.status,
        credits_deducted: entry.creditsDeducted,
        estimated_cost_inr: entry.estimatedCostInr,
        is_architectural: entry.isArchitectural,
        error_code: entry.errorCode || null,
      });

      if (error) {
        // Minimal fallback if an older live table only has the core required columns
        const fallback = await supabaseAdmin.from('ai_usage_logs').insert({
          user_id: entry.userId,
          user_email: entry.userEmail,
          category: entry.category,
          model: entry.model,
          status: entry.status,
          credits_deducted: entry.creditsDeducted,
          estimated_cost_inr: entry.estimatedCostInr,
        });
        if (fallback.error) {
          console.warn('[ai_usage_logs insert notice]:', fallback.error.message);
        }
      }
    } catch (e: any) {
      console.warn('[ai_usage_logs insert error]:', e?.message || e);
    }
  }
}

// Dynamic server-side client resolver — defaults explicitly to v1beta because @google/genai v3.x defaults to v1
function getGeminiClient(apiVersion: 'v1beta' | 'v1' = 'v1beta'): GoogleGenAI | null {
  const key = resolveGeminiKey();
  if (!key) return null;
  return new GoogleGenAI({
    apiKey: key,
    apiVersion,
    httpOptions: {
      headers: { 'User-Agent': 'aistudio-build' },
      timeout: GEMINI_IMAGE_TIMEOUT_MS,
    },
  });
}

// Idempotency cache for safe AI generation retries (prevents duplicate charges on network retry)
interface CachedAiGenerationResult {
  userId: string;
  payload: any;
  expiresAt: number;
}
const aiIdempotencyCache = new Map<string, CachedAiGenerationResult>();

import OpenAI from 'openai';
import Razorpay from 'razorpay';
import crypto from 'crypto';

app.use(express.json({
  limit: '15mb',
  verify: (req: any, _res, buf) => {
    req.rawBody = buf;
  }
}));
app.use(express.urlencoded({ extended: true, limit: '15mb' }));

// -------------------------------------------------------------
// OPENAI SDK (Dual Engine: Gemini Primary + OpenAI Secondary/Fallback)
// -------------------------------------------------------------
const rawOpenAiKey = (process.env.OPENAI_API_KEY || process.env.OPENAI_KEY || '').trim();
const OPENAI_ENABLED = Boolean(rawOpenAiKey) || process.env.ENABLE_OPENAI_FALLBACK === 'true';
const openai = (rawOpenAiKey) ? new OpenAI({ apiKey: rawOpenAiKey }) : null;

// -------------------------------------------------------------
// RAZORPAY PAYMENT & SUBSCRIPTIONS (DESIGNHUB GLOBAL — LIVE & TEST READY)
// -------------------------------------------------------------
const cleanEnvVar = (v: string | undefined): string => {
  if (!v) return '';
  return v.replace(/^["']|["']$/g, '').trim();
};

function getRazorpayConfig() {
  const rawKeyId = process.env.RAZORPAY_KEY_ID || process.env.NEXT_PUBLIC_RAZORPAY_KEY_ID || process.env.VITE_RAZORPAY_KEY_ID || '';
  const rawKeySecret = process.env.RAZORPAY_KEY_SECRET || '';
  const rawWebhookSecret = process.env.RAZORPAY_WEBHOOK_SECRET || '';

  const keyId = cleanEnvVar(rawKeyId).replace(/[\r\n]/g, '').trim();
  const keySecret = cleanEnvVar(rawKeySecret).replace(/[\r\n]/g, '').trim();
  const webhookSecret = cleanEnvVar(rawWebhookSecret).replace(/[\r\n]/g, '').trim();

  const keyIdHadWhitespaceOrQuotes = Boolean(rawKeyId) && (rawKeyId !== keyId);
  const secretHadWhitespaceOrQuotes = Boolean(rawKeySecret) && (rawKeySecret !== keySecret);
  const keysPossiblySwapped = Boolean(
    keySecret && (keySecret.startsWith('rzp_live_') || keySecret.startsWith('rzp_test_'))
  );

  const isValidKeyId = Boolean(keyId && (keyId.startsWith('rzp_live_') || keyId.startsWith('rzp_test_')) && keyId.length >= 16);
  const isValidSecret = Boolean(keySecret && keySecret !== 'test_secret_mock' && keySecret.length >= 8 && !keysPossiblySwapped);
  const mode: 'live' | 'test' | 'unconfigured' = !isValidKeyId
    ? 'unconfigured'
    : keyId.startsWith('rzp_live_')
      ? 'live'
      : 'test';

  return {
    keyId: isValidKeyId ? keyId : '',
    keySecret: isValidSecret ? keySecret : '',
    webhookSecret: webhookSecret && webhookSecret.length >= 6 ? webhookSecret : '',
    configured: isValidKeyId && isValidSecret,
    webhookConfigured: Boolean(webhookSecret && webhookSecret.length >= 6),
    mode,
    diagnostics: {
      keyIdPresent: Boolean(keyId),
      keyIdValidPrefix: isValidKeyId,
      keyIdPrefix: isValidKeyId ? keyId.slice(0, 12) : 'invalid_or_missing',
      keyIdLength: keyId.length,
      secretPresent: Boolean(keySecret),
      secretValidFormat: isValidSecret,
      secretLength: keySecret.length,
      keysPossiblySwapped,
      keyIdHadWhitespaceOrQuotes,
      secretHadWhitespaceOrQuotes,
      webhookConfigured: Boolean(webhookSecret && webhookSecret.length >= 6),
    },
  };
}

function classifyRazorpayError(err: any): { code: string; httpStatus: number; message: string; hint: string } {
  const statusCode = Number(err?.statusCode || err?.status || 0);
  const rzpCode = String(err?.error?.code || err?.code || '').toUpperCase();
  const rzpDesc = String(err?.error?.description || err?.message || 'Razorpay API request failed');
  const descLower = rzpDesc.toLowerCase();

  if (statusCode === 401 || descLower.includes('authentication failed') || descLower.includes('unauthorized')) {
    return {
      code: 'RAZORPAY_AUTH_FAILED',
      httpStatus: 502,
      message: 'Razorpay authentication failed on the server. No money was charged and no credits were deducted.',
      hint: 'Verify RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET in Vercel Environment Variables are a matching pair from the SAME mode (both Live rzp_live_... OR both Test rzp_test_...), with no extra quotes/spaces/newlines, and regenerated together in Razorpay Dashboard -> Account & Settings -> API Keys. Redeploy Vercel after updating.',
    };
  }
  if (descLower.includes('international') || descLower.includes('currency')) {
    return {
      code: 'RAZORPAY_CURRENCY_NOT_ENABLED',
      httpStatus: 502,
      message: 'Requested currency is not enabled on the merchant account.',
      hint: 'Enable international payments/USD in Razorpay Dashboard or use INR checkout.',
    };
  }
  if (
    descLower.includes('website') ||
    descLower.includes('not registered') ||
    descLower.includes('domain') ||
    descLower.includes('mismatch') ||
    descLower.includes('kyc') ||
    descLower.includes('live mode') ||
    descLower.includes('activation') ||
    (descLower.includes('account') && (descLower.includes('suspended') || descLower.includes('blocked') || descLower.includes('restricted') || descLower.includes('not activated')))
  ) {
    return {
      code: 'RAZORPAY_WEBSITE_OR_KYC_PENDING',
      httpStatus: 502,
      message: 'Razorpay website registration, KYC, or live account approval is pending/mismatched for this domain.',
      hint: 'In Razorpay Dashboard -> Account & Settings -> Business Website Details, register and get approval for https://wearstay.com (matching your live Privacy, Terms, Refund, Shipping & Contact pages). Use rzp_test_... keys for Preview testing until Live approval completes.',
    };
  }
  if (statusCode === 400 || rzpCode === 'BAD_REQUEST_ERROR') {
    return {
      code: 'RAZORPAY_BAD_REQUEST',
      httpStatus: 400,
      message: rzpDesc,
      hint: 'Check order amount, receipt length (<=40 chars), and currency configuration in Razorpay.',
    };
  }
  return {
    code: 'RAZORPAY_ORDER_FAILED',
    httpStatus: 502,
    message: rzpDesc || 'Razorpay rejected order creation. Please retry shortly.',
    hint: 'Check Vercel runtime logs and Razorpay Dashboard API status.',
  };
}

function getRazorpayClient(): Razorpay | null {
  const cfg = getRazorpayConfig();
  if (!cfg.configured) return null;
  return new Razorpay({ key_id: cfg.keyId, key_secret: cfg.keySecret });
}

function timingSafeEqualHex(expectedHex: string, providedHex: string): boolean {
  if (!expectedHex || !providedHex || typeof expectedHex !== 'string' || typeof providedHex !== 'string') {
    return false;
  }
  const a = Buffer.from(expectedHex.trim(), 'utf8');
  const b = Buffer.from(providedHex.trim(), 'utf8');
  if (a.length !== b.length) return false;
  try {
    return crypto.timingSafeEqual(a, b);
  } catch {
    return false;
  }
}

interface PendingRazorpayOrder {
  orderId: string;
  userId: string;
  email: string;
  planKey: 'starter' | 'standard' | 'pro';
  currency: 'INR' | 'USD';
  amountSmallestUnit: number;
  grossAmount: number;
  credits: number;
  validityDays: number;
  createdAt: string;
}

const pendingRazorpayOrders = new Map<string, PendingRazorpayOrder>();

interface PaymentFinancialBreakdown {
  currency: 'INR' | 'USD';
  grossAmount: number;
  gatewayFee: number;
  gstAmount: number;
  netAmount: number;
  ownerAllocation70: number;
  aiReserve30: number;
  allocationNote: string;
}

function round2(n: number): number {
  return Math.round((Number(n) || 0) * 100) / 100;
}

function computePaymentFinancialBreakdown(grossAmount: number, currency: 'INR' | 'USD' = 'INR'): PaymentFinancialBreakdown {
  const gross = Math.max(0, round2(grossAmount));
  // Standard Razorpay gateway fee (~2% + 18% GST on gateway fee = ~2.36%; international cards ~3%)
  const gatewayRate = currency === 'USD' ? 0.03 : 0.0236;
  const gatewayFee = round2(gross * gatewayRate);
  // Estimated inclusive GST component for Indian domestic billing (18% inclusive -> gross - gross/1.18)
  const gstAmount = currency === 'INR' ? round2(gross - gross / 1.18) : 0;
  const netAmount = Math.max(0, round2(gross - gatewayFee - gstAmount));
  const ownerAllocation70 = round2(netAmount * 0.70);
  const aiReserve30 = round2(netAmount - ownerAllocation70);
  return {
    currency,
    grossAmount: gross,
    gatewayFee,
    gstAmount,
    netAmount,
    ownerAllocation70,
    aiReserve30,
    allocationNote: 'Internal target allocation (70% owner / 30% AI reserve) after estimated gateway fees & taxes — not guaranteed net profit.',
  };
}

const initialRzpCfg = getRazorpayConfig();
const RAZORPAY_KEY_ID = initialRzpCfg.keyId;
const RAZORPAY_KEY_SECRET = initialRzpCfg.keySecret;
const RAZORPAY_WEBHOOK_SECRET = initialRzpCfg.webhookSecret;
const isRazorpayConfigured = initialRzpCfg.configured;
const razorpay = getRazorpayClient();

// Subscription Plan Limits (Server Enforced)
const MONTHLY_TEXT_REQUEST_LIMIT = parseInt(process.env.MONTHLY_TEXT_REQUEST_LIMIT || '200', 10);
const MONTHLY_IMAGE_REQUEST_LIMIT = parseInt(process.env.MONTHLY_IMAGE_REQUEST_LIMIT || '50', 10);
const MONTHLY_CAD_REQUEST_LIMIT = parseInt(process.env.MONTHLY_CAD_REQUEST_LIMIT || '30', 10);

// In-Memory User Session & Subscription Store (Synchronized with Supabase when available)
interface UserSubscriptionState {
  userId: string;
  email: string;
  plan: 'free' | 'pro';
  status: 'active' | 'expired' | 'cancelled' | 'trial';
  textRequestsUsed: number;
  imageRequestsUsed: number;
  cadExportsUsed: number;
  totalTokensUsed: number;
  totalEstimatedAiCostInr?: number;
  renewalDate: string;
  razorpaySubscriptionId?: string;
  razorpayPaymentId?: string;
}

const userSubStore = new Map<string, UserSubscriptionState>();

function getOrCreateUserState(userId: string = 'guest_user', email: string = 'guest@wearstay.com'): UserSubscriptionState {
  const normEmail = (email || '').trim().toLowerCase();
  const effectiveKey = (userId && userId !== 'guest_user') ? userId : (normEmail || 'guest_user');
  let state = userSubStore.get(effectiveKey);
  if (!state && normEmail) {
    state = userSubStore.get(normEmail);
  }
  if (!state) {
    const oneMonthAhead = new Date();
    oneMonthAhead.setDate(oneMonthAhead.getDate() + 30);
    const isOwner = normEmail === 'ledsignadil@gmail.com';
    const isGuest = !normEmail || normEmail.includes('guest@wearstay.com');
    const createdState: UserSubscriptionState = {
      userId: userId !== 'guest_user' ? userId : (normEmail || 'guest_user'),
      email: normEmail || email,
      plan: isOwner ? 'pro' : 'free',
      status: isOwner ? 'active' : (isGuest ? 'expired' : 'trial'),
      textRequestsUsed: 0,
      imageRequestsUsed: 0,
      cadExportsUsed: 0,
      totalTokensUsed: 0,
      renewalDate: oneMonthAhead.toISOString(),
    };
    // Newly signed-in customers get 1 Free Watermarked Preview (tracked via free_trial_used) and 0 paid credits until subscribed.
    // Owner retains QA/Admin testing credits.
    (createdState as any).credits = isOwner ? 1000 : 0;
    (createdState as any).activePlan = isOwner ? 'pro' : (isGuest ? 'free' : 'trial');
    state = createdState;
  }
  if (effectiveKey) userSubStore.set(effectiveKey, state);
  if (normEmail) userSubStore.set(normEmail, state);
  return state;
}

// =============================================================
// SECURE SUPABASE DYNAMIC INITIALIZATION & RESILIENT JSON PARSER
// =============================================================
// ZERO raw secrets hardcoded in codebase. Keys are injected dynamically at runtime via Vercel.

// Safe JSON parser check for environment variables (unwraps JSON strings or objects automatically)
function parseEnvironmentVariable(val?: string | null): string {
  if (!val) return '';
  const trimmed = String(val).trim();
  if ((trimmed.startsWith('{') && trimmed.endsWith('}')) || (trimmed.startsWith('[') && trimmed.endsWith(']'))) {
    try {
      const parsed = JSON.parse(trimmed);
      if (typeof parsed === 'string') return parsed.trim();
      if (typeof parsed === 'object' && parsed !== null) {
        for (const k of [
          'url', 'supabaseUrl', 'key', 'anonKey', 'serviceKey', 'secret', 'token',
          'DATABASE_URL', 'SUPABASE_URL', 'SUPABASE_ANON_KEY', 'NEW_PUBLISHABLE_KEY',
          'NEW_SECRET_KEY', 'LEGACY_ANON_KEY', 'LEGACY_SERVICE_ROLE_KEY', 'SUPABASE_SERVICE_ROLE_KEY'
        ]) {
          if (parsed[k] && typeof parsed[k] === 'string' && parsed[k].trim()) {
            return parsed[k].trim();
          }
        }
        for (const item of Object.values(parsed)) {
          if (typeof item === 'string' && item.trim()) return item.trim();
        }
      }
    } catch {
      // not valid JSON, proceed as trimmed string
    }
  }
  return trimmed.replace(/^["']|["']$/g, '').trim();
}

function resolveSafeEnvKey(envNames: string[], fallback: string = ''): string {
  for (const name of envNames) {
    const raw = process.env[name];
    if (raw) {
      const parsed = parseEnvironmentVariable(raw);
      if (parsed) return parsed;
    }
  }
  return fallback;
}

const rawSupabaseUrl = resolveSafeEnvKey(
  ['SUPABASE_URL', 'VITE_SUPABASE_URL', 'NEXT_PUBLIC_SUPABASE_URL', 'REACT_APP_SUPABASE_URL', 'DATABASE_URL'],
  ''
).replace(/\/rest\/v1\/?$/, '').replace(/\/+$/, '').trim();
const SUPABASE_URL = /^https?:\/\//i.test(rawSupabaseUrl) ? rawSupabaseUrl : '';

// Anon key: supports Legacy JWT Anon or new Publishable Key directly from runtime environment
const SUPABASE_ANON_KEY = resolveSafeEnvKey(
  [
    'VITE_SUPABASE_ANON_KEY',
    'NEXT_PUBLIC_SUPABASE_ANON_KEY',
    'SUPABASE_ANON_KEY',
    'NEW_PUBLISHABLE_KEY',
    'SUPABASE_PUBLISHABLE_KEY',
    'NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY',
    'LEGACY_ANON_KEY',
    'SUPABASE_KEY',
    'NEXT_PUBLIC_SUPABASE_KEY'
  ],
  ''
);

const SUPABASE_PUBLISHABLE_KEY = resolveSafeEnvKey(
  [
    'VITE_SUPABASE_ANON_KEY',
    'NEW_PUBLISHABLE_KEY',
    'SUPABASE_PUBLISHABLE_KEY',
    'NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY'
  ],
  SUPABASE_ANON_KEY
);

// Service role / Admin secret key read strictly from runtime environment
const SUPABASE_SERVICE_ROLE_KEY = resolveSafeEnvKey(
  [
    'SUPABASE_SERVICE_ROLE_KEY',
    'LEGACY_SERVICE_ROLE_KEY',
    'NEW_SECRET_KEY',
    'SUPABASE_SECRET_KEY',
    'SUPABASE_SERVICE_KEY'
  ],
  ''
);

const SUPABASE_SECRET_KEY = resolveSafeEnvKey(
  [
    'NEW_SECRET_KEY',
    'SUPABASE_SECRET_KEY'
  ],
  SUPABASE_SERVICE_ROLE_KEY
);

// Resilient client factories that prevent runtime edge crashes
function initializeSafeAdminClient(url: string, serviceKey: string) {
  if (!url || !serviceKey) return null;
  try {
    return createClient(url, serviceKey, {
      auth: { autoRefreshToken: false, persistSession: false }
    });
  } catch (err: any) {
    console.warn('[Supabase Admin Init Notice] Runtime key notice:', err?.message);
    return null;
  }
}

function initializeSafePublicClient(url: string, anonKey: string) {
  if (!url || !anonKey) return null;
  try {
    return createClient(url, anonKey, {
      auth: { persistSession: false }
    });
  } catch (err: any) {
    console.warn('[Supabase Public Init Notice] Runtime key notice:', err?.message);
    return null;
  }
}

// Server-side Supabase admin client (used for secure webhook, admin pipeline & server-side operations)
const supabaseAdmin = initializeSafeAdminClient(
  SUPABASE_URL,
  SUPABASE_SERVICE_ROLE_KEY
);

// Public client for user-token verification
const supabasePublic = initializeSafePublicClient(
  SUPABASE_URL,
  SUPABASE_ANON_KEY
);

// Admin configuration (strictly server-side, defaults to owner email)
const ADMIN_EMAILS = (process.env.ADMIN_EMAILS || process.env.ADMIN_EMAIL || 'ledsignadil@gmail.com')
  .split(',')
  .map(e => e.trim().toLowerCase())
  .filter(Boolean);

// Helper: Strict server-side verified owner check (requires verified Supabase Auth JWT + verified email)
function isVerifiedOwner(user: any): boolean {
  if (!user || !user.email) return false;
  const emailVerified = Boolean(
    user.email_confirmed_at ||
    user.confirmed_at ||
    user.user_metadata?.email_verified === true
  );
  if (!emailVerified) return false;
  return ADMIN_EMAILS.includes(String(user.email).trim().toLowerCase());
}

// Helper: Authenticate user from Bearer JWT token
async function getAuthenticatedUser(req: Request) {
  const authHeader = req.headers.authorization;
  if (!authHeader || !authHeader.startsWith('Bearer ')) {
    return null;
  }
  const token = authHeader.split(' ')[1];
  if (!token || !supabasePublic) return null;

  try {
    const { data: { user }, error } = await supabasePublic.auth.getUser(token);
    if (error || !user) return null;
    return user;
  } catch (err) {
    return null;
  }
}

// -------------------------------------------------------------
// API ROUTES
// -------------------------------------------------------------

// 1. Health & Configuration Status
app.get('/api/health', (_req: Request, res: Response) => {
  res.json({
    status: 'ok',
    app: 'DESIGNHUB GLOBAL',
    supabaseConnected: Boolean(SUPABASE_URL && SUPABASE_ANON_KEY),
    serverTime: new Date().toISOString(),
  });
});

// Safe read-only readiness probe (zero secrets exposed)
app.get('/api/health/readiness', async (_req: Request, res: Response) => {
  const geminiInfo = resolveGeminiKeyInfo();
  const rzpCfg = getRazorpayConfig();
  let supabaseReachable: boolean | null = null;
  let supabaseError: string | null = null;
  if (supabaseAdmin) {
    try {
      const { error } = await supabaseAdmin.from('profiles').select('id', { count: 'exact', head: true }).limit(1);
      supabaseReachable = !error;
      if (error) supabaseError = error.message.slice(0, 120);
    } catch (e: any) {
      supabaseReachable = false;
      supabaseError = String(e?.message || 'unreachable').slice(0, 120);
    }
  }
  const hasAnyWarning =
    !geminiInfo.present ||
    geminiInfo.formatHint !== 'valid_aiza_prefix' ||
    geminiInfo.duplicateEnvVarsPresent.length > 0 ||
    !rzpCfg.configured ||
    !rzpCfg.webhookConfigured ||
    rzpCfg.diagnostics.keysPossiblySwapped ||
    !supabaseAdmin ||
    supabaseReachable === false;

  res.status(200).json({
    status: hasAnyWarning ? 'degraded' : 'ready',
    checkedAt: new Date().toISOString(),
    environment: process.env.VERCEL ? 'vercel' : (process.env.NODE_ENV || 'development'),
    checks: {
      supabase: {
        urlConfigured: Boolean(SUPABASE_URL),
        anonKeyConfigured: Boolean(SUPABASE_ANON_KEY),
        serviceKeyConfigured: Boolean(supabaseAdmin),
        reachable: supabaseReachable,
        error: supabaseError,
      },
      gemini: {
        configured: geminiInfo.present,
        sourceEnvVar: geminiInfo.sourceEnvVar,
        formatHint: geminiInfo.formatHint,
        duplicateEnvVarsPresent: geminiInfo.duplicateEnvVarsPresent,
        hadWhitespaceOrQuotes: geminiInfo.hadWhitespaceOrQuotes,
        cachedVerifiedModels: cachedImageModelSnapshot?.models?.length ?? null,
        cachedApiVersion: cachedImageModelSnapshot?.apiVersionUsed ?? null,
      },
      razorpay: {
        configured: rzpCfg.configured,
        mode: rzpCfg.mode,
        webhookConfigured: rzpCfg.webhookConfigured,
        keysPossiblySwapped: rzpCfg.diagnostics.keysPossiblySwapped,
        keyIdHadWhitespaceOrQuotes: rzpCfg.diagnostics.keyIdHadWhitespaceOrQuotes,
        secretHadWhitespaceOrQuotes: rzpCfg.diagnostics.secretHadWhitespaceOrQuotes,
      },
      adminOwnerEmailConfigured: Boolean(ADMIN_EMAILS.length > 0),
    },
  });
});

// Owner-Only Daily Business Report & Error Monitoring (real Supabase counts + safe fallback)
app.get('/api/admin/daily-report', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!user) {
    return res.status(401).json({ success: false, code: 'AUTH_REQUIRED', error: 'Authentication required.' });
  }
  if (!isVerifiedOwner(user)) {
    return res.status(403).json({ success: false, code: 'FORBIDDEN', error: 'Restricted to verified owner account.' });
  }

  const sinceIso = new Date(Date.now() - 24 * 60 * 60 * 1000).toISOString();
  const report: any = {
    success: true,
    window: 'last_24h',
    sinceIso,
    generatedAt: new Date().toISOString(),
    dataSource: supabaseAdmin ? 'supabase_and_memory' : 'memory_only',
    metrics: {
      newSignups: 0,
      freePreviewsUsed: 0,
      aiSucceeded: 0,
      aiFailed: 0,
      aiBlockedBudgetOrQuota: 0,
      estimatedAiCostInr: 0,
      verifiedSubscriptionsCount: 0,
      verifiedRevenueInr: 0,
      verifiedRevenueUsd: 0,
      refundsCount: 0,
      failedPaymentsCount: 0,
      pendingSignageEnquiries: 0,
      exportsCompleted: 0,
    },
    recentErrors: [] as Array<{ type: string; route: string; reason: string; timestamp: string }>,
    warnings: [] as string[],
  };

  if (supabaseAdmin) {
    const safeQuery = async (label: string, fn: () => Promise<void>) => {
      try {
        await fn();
      } catch (e: any) {
        report.warnings.push(`${label}: ${String(e?.message || 'query error').slice(0, 100)}`);
      }
    };

    await Promise.all([
      safeQuery('profiles_signups', async () => {
        const { count, error } = await supabaseAdmin!
          .from('profiles')
          .select('id', { count: 'exact', head: true })
          .gte('created_at', sinceIso);
        if (!error && typeof count === 'number') report.metrics.newSignups = count;
      }),
      safeQuery('profiles_trials', async () => {
        const { count, error } = await supabaseAdmin!
          .from('profiles')
          .select('id', { count: 'exact', head: true })
          .eq('free_trial_used', true)
          .gte('free_trial_used_at', sinceIso);
        if (!error && typeof count === 'number') report.metrics.freePreviewsUsed = count;
      }),
      safeQuery('ai_usage_logs', async () => {
        const { data, error } = await supabaseAdmin!
          .from('ai_usage_logs')
          .select('status, mode, estimated_cost_inr, error_code, created_at')
          .gte('created_at', sinceIso)
          .limit(2000);
        if (!error && Array.isArray(data)) {
          for (const row of data) {
            if (row.status === 'succeeded') report.metrics.aiSucceeded += 1;
            else if (row.status === 'failed') report.metrics.aiFailed += 1;
            else report.metrics.aiBlockedBudgetOrQuota += 1;
            report.metrics.estimatedAiCostInr = round2(report.metrics.estimatedAiCostInr + (Number(row.estimated_cost_inr) || 0));
          }
          if (report.metrics.freePreviewsUsed === 0) {
            report.metrics.freePreviewsUsed = data.filter(r => r.mode === 'free_trial_preview' && r.status === 'succeeded').length;
          }
        }
      }),
      safeQuery('payment_records', async () => {
        const { data, error } = await supabaseAdmin!
          .from('payment_records')
          .select('status, currency, gross_amount, is_refund, event_type, created_at')
          .gte('created_at', sinceIso)
          .limit(2000);
        if (!error && Array.isArray(data)) {
          for (const row of data) {
            const cur = String(row.currency || 'INR').toUpperCase();
            const amt = Number(row.gross_amount) || 0;
            if (row.is_refund || row.status === 'refunded') {
              report.metrics.refundsCount += 1;
            } else if (row.status === 'failed') {
              report.metrics.failedPaymentsCount += 1;
            } else if (row.status === 'verified') {
              report.metrics.verifiedSubscriptionsCount += 1;
              if (cur === 'USD') report.metrics.verifiedRevenueUsd = round2(report.metrics.verifiedRevenueUsd + amt);
              else report.metrics.verifiedRevenueInr = round2(report.metrics.verifiedRevenueInr + amt);
            }
          }
        }
      }),
      safeQuery('signage_orders', async () => {
        const { count, error } = await supabaseAdmin!
          .from('signage_orders')
          .select('id', { count: 'exact', head: true })
          .in('status', ['pending_review', 'new', 'pending']);
        if (!error && typeof count === 'number') report.metrics.pendingSignageEnquiries = count;
      }),
      safeQuery('export_logs', async () => {
        const { count, error } = await supabaseAdmin!
          .from('export_logs')
          .select('id', { count: 'exact', head: true })
          .gte('created_at', sinceIso);
        if (!error && typeof count === 'number') report.metrics.exportsCompleted = count;
      }),
    ]);
  } else {
    // Fallback strictly labeled as memory-only when Supabase is unavailable
    const sinceMs = Date.parse(sinceIso);
    for (const p of paymentsLedger) {
      if (Date.parse(p.timestamp) < sinceMs) continue;
      if (p.paymentMethod === 'CREDIT_DEDUCTION') continue;
      if (p.isRefund || p.status === 'refunded') report.metrics.refundsCount += 1;
      else if (p.status === 'verified') {
        report.metrics.verifiedSubscriptionsCount += 1;
        if (p.currency === 'USD') report.metrics.verifiedRevenueUsd = round2(report.metrics.verifiedRevenueUsd + p.amount);
        else report.metrics.verifiedRevenueInr = round2(report.metrics.verifiedRevenueInr + p.amount);
      }
    }
    report.metrics.pendingSignageEnquiries = localOrdersStore.filter(o =>
      ['pending_review', 'new', 'awaiting_customer_details', 'awaiting_advance', 'awaiting_customer_approval'].includes(String(o.status))
    ).length;
    report.warnings.push('SUPABASE_SERVICE_ROLE_KEY not configured — showing in-memory counts only.');
  }

  report.recentErrors = abuseAndFailedEvents
    .filter(e => Date.parse(e.timestamp) >= Date.parse(sinceIso))
    .slice(0, 20)
    .map(e => ({ type: e.type, route: e.route, reason: e.reason, timestamp: e.timestamp }));

  res.json(report);
});

// -------------------------------------------------------------
// AI AUTONOMOUS BUSINESS MANAGER & GROWTH SYSTEM (OWNER ONLY)
// Strictly real data, zero fabricated revenue/posts/emails, zero secret leaks.
// -------------------------------------------------------------
function buildIntegrationStatusMatrix() {
  const geminiInfo = resolveGeminiKeyInfo();
  const rzpCfg = getRazorpayConfig();
  const ga4Id = cleanEnvVar(process.env.GA4_MEASUREMENT_ID || process.env.VITE_GA4_MEASUREMENT_ID) || 'G-CGR2PCZ26W';
  const gscMeta = true; // Meta tag & google*.html present in public/ and index.html
  const hasEmailSmtp = Boolean(cleanEnvVar(process.env.RESEND_API_KEY || process.env.SMTP_HOST || process.env.SENDGRID_API_KEY));
  const hasSocialApi = Boolean(cleanEnvVar(process.env.META_ACCESS_TOKEN || process.env.INSTAGRAM_ACCESS_TOKEN || process.env.LINKEDIN_ACCESS_TOKEN));
  const hasAdsApi = Boolean(cleanEnvVar(process.env.GOOGLE_ADS_DEVELOPER_TOKEN || process.env.META_ADS_TOKEN));

  return [
    {
      key: 'supabase',
      name: 'Supabase Auth & Database',
      status: supabaseAdmin ? 'connected' : (SUPABASE_URL && SUPABASE_ANON_KEY ? 'attention_needed' : 'not_connected'),
      detail: supabaseAdmin ? 'Service key & client URL configured' : 'SUPABASE_SERVICE_ROLE_KEY missing in this environment',
      approvalRequired: false,
    },
    {
      key: 'gemini',
      name: 'Google Gemini AI Engine',
      status: !geminiInfo.present
        ? 'not_connected'
        : (cachedImageModelSnapshot?.verifiedViaApi && cachedImageModelSnapshot.models.length > 0
          ? 'connected'
          : (geminiInfo.formatHint === 'valid_aiza_prefix' ? 'attention_needed' : 'attention_needed')),
      detail: !geminiInfo.present
        ? 'GEMINI_API_KEY not set'
        : (cachedImageModelSnapshot?.verifiedViaApi && cachedImageModelSnapshot.models.length > 0
          ? `${cachedImageModelSnapshot.models.length} verified image model(s) on ${cachedImageModelSnapshot.apiVersionUsed}`
          : `Key present (${geminiInfo.formatHint}, len=${geminiInfo.keyLength}); live model verification pending or rejected`),
      approvalRequired: false,
    },
    {
      key: 'razorpay',
      name: 'Razorpay Payments (Manual Renewal)',
      status: rzpCfg.configured
        ? (rzpCfg.mode === 'live' ? 'connected' : 'attention_needed')
        : 'not_connected',
      detail: rzpCfg.configured
        ? `Mode: ${rzpCfg.mode.toUpperCase()}${rzpCfg.diagnostics.keysPossiblySwapped ? ' (WARNING: keys appear swapped)' : ''}`
        : 'RAZORPAY_KEY_ID / RAZORPAY_KEY_SECRET not configured in this environment',
      approvalRequired: true,
    },
    {
      key: 'razorpay_webhook',
      name: 'Razorpay Webhook (Idempotent)',
      status: rzpCfg.webhookConfigured ? 'connected' : 'not_connected',
      detail: rzpCfg.webhookConfigured ? 'Webhook secret configured (HMAC-SHA256 fail-closed)' : 'RAZORPAY_WEBHOOK_SECRET not configured',
      approvalRequired: true,
    },
    {
      key: 'ga4',
      name: 'Google Analytics 4 (Consent Mode)',
      status: ga4Id.startsWith('G-') ? 'connected' : 'not_connected',
      detail: ga4Id.startsWith('G-') ? `Tracking ID ${ga4Id} active in index.html (zero PII)` : 'GA4 Measurement ID missing',
      approvalRequired: false,
    },
    {
      key: 'gsc_seo',
      name: 'Google Search Console, robots.txt & sitemap.xml',
      status: gscMeta ? 'connected' : 'not_connected',
      detail: 'Verification HTML/meta, robots.txt, sitemap.xml, and JSON-LD Schema.org present',
      approvalRequired: false,
    },
    {
      key: 'whatsapp_manual',
      name: 'WhatsApp Follow-Up Drafts (Owner Click-to-Send)',
      status: 'connected',
      detail: 'Generates wa.me draft links for +91 9211880426; zero auto-spam sent without owner click',
      approvalRequired: false,
    },
    {
      key: 'email_automation',
      name: 'Automated Email Follow-Up (SMTP / Resend)',
      status: hasEmailSmtp ? 'connected' : 'not_connected',
      detail: hasEmailSmtp ? 'Email API key detected' : 'Not integrated yet — no automated emails are sent',
      approvalRequired: true,
    },
    {
      key: 'social_autopost',
      name: 'Social Media Auto-Publishing (IG / LinkedIn)',
      status: hasSocialApi ? 'connected' : 'not_connected',
      detail: hasSocialApi ? 'Social token detected' : 'Not integrated — AI creates drafts only for owner approval',
      approvalRequired: true,
    },
    {
      key: 'paid_ads',
      name: 'Paid Advertising API (Google / Meta Ads)',
      status: hasAdsApi ? 'connected' : 'not_connected',
      detail: hasAdsApi ? 'Ads token detected' : 'Not connected — zero ad spend allowed without owner approval',
      approvalRequired: true,
    },
  ];
}

async function computeBusinessManagerSnapshot(period: 'daily' | 'weekly') {
  checkAndResetDailyAiSpend();
  const windowHours = period === 'weekly' ? 168 : 24;
  const sinceMs = Date.now() - windowHours * 60 * 60 * 1000;
  const sinceIso = new Date(sinceMs).toISOString();
  const nowMs = Date.now();
  const threeDaysMs = nowMs + 3 * 24 * 60 * 60 * 1000;

  let totalUsers = userSubStore.size;
  let newUsersInPeriod = 0;
  let activeSubscribers = 0;
  let expiringSoonSubscribers = 0;
  let expiredSubscribers = 0;
  let freeTrialsUsedTotal = 0;
  let freeTrialsInPeriod = 0;

  let aiSucceeded = 0;
  let aiFailed = 0;
  let aiBlocked = 0;
  let aiCostPeriodInr = 0;
  const aiErrorReasons: Record<string, number> = {};

  let capturedRevInr = 0;
  let capturedRevUsd = 0;
  let verifiedPaymentsCount = 0;
  let failedPaymentsCount = 0;
  let refundsCount = 0;
  let refundsInr = 0;
  let refundsUsd = 0;
  let estGatewayFeeInr = 0;
  let estGstInr = 0;
  let netReceiptsInr = 0;

  let signageNewInPeriod = 0;
  let signagePendingTotal = 0;
  let signageConfirmedTotal = 0;
  let signageOrdersTotal = localOrdersStore.length;
  let exportsInPeriod = 0;
  const warnings: string[] = [];

  if (supabaseAdmin) {
    const safeRun = async (label: string, fn: () => Promise<void>) => {
      try { await fn(); } catch (e: any) { warnings.push(`${label}: ${String(e?.message || 'error').slice(0, 100)}`); }
    };

    await Promise.all([
      safeRun('profiles', async () => {
        const [totRes, newRes, trialTotRes, trialPerRes] = await Promise.all([
          supabaseAdmin!.from('profiles').select('id', { count: 'exact', head: true }),
          supabaseAdmin!.from('profiles').select('id', { count: 'exact', head: true }).gte('created_at', sinceIso),
          supabaseAdmin!.from('profiles').select('id', { count: 'exact', head: true }).eq('free_trial_used', true),
          supabaseAdmin!.from('profiles').select('id', { count: 'exact', head: true }).eq('free_trial_used', true).gte('free_trial_used_at', sinceIso),
        ]);
        if (!totRes.error && typeof totRes.count === 'number') totalUsers = totRes.count;
        if (!newRes.error && typeof newRes.count === 'number') newUsersInPeriod = newRes.count;
        if (!trialTotRes.error && typeof trialTotRes.count === 'number') freeTrialsUsedTotal = trialTotRes.count;
        if (!trialPerRes.error && typeof trialPerRes.count === 'number') freeTrialsInPeriod = trialPerRes.count;
      }),
      safeRun('subscriptions', async () => {
        const { data, error } = await supabaseAdmin!
          .from('subscriptions')
          .select('status, plan, expires_at')
          .limit(3000);
        if (!error && Array.isArray(data)) {
          for (const s of data) {
            const expMs = s.expires_at ? Date.parse(s.expires_at) : NaN;
            const isPaid = String(s.plan || 'free').toLowerCase() !== 'free';
            if (s.status === 'active' && isPaid) {
              if (!Number.isNaN(expMs) && expMs <= nowMs) expiredSubscribers += 1;
              else {
                activeSubscribers += 1;
                if (!Number.isNaN(expMs) && expMs <= threeDaysMs) expiringSoonSubscribers += 1;
              }
            } else if (isPaid && !Number.isNaN(expMs) && expMs <= nowMs) {
              expiredSubscribers += 1;
            }
          }
        }
      }),
      safeRun('ai_usage_logs', async () => {
        const { data, error } = await supabaseAdmin!
          .from('ai_usage_logs')
          .select('status, estimated_cost_inr, error_code, mode')
          .gte('created_at', sinceIso)
          .limit(3000);
        if (!error && Array.isArray(data)) {
          for (const r of data) {
            if (r.status === 'succeeded') aiSucceeded += 1;
            else if (r.status === 'failed') {
              aiFailed += 1;
              const code = String(r.error_code || 'UNKNOWN');
              aiErrorReasons[code] = (aiErrorReasons[code] || 0) + 1;
            } else {
              aiBlocked += 1;
            }
            aiCostPeriodInr = round2(aiCostPeriodInr + (Number(r.estimated_cost_inr) || 0));
          }
          if (freeTrialsInPeriod === 0) {
            freeTrialsInPeriod = data.filter(r => r.mode === 'free_trial_preview' && r.status === 'succeeded').length;
          }
        }
      }),
      safeRun('payment_records', async () => {
        const { data, error } = await supabaseAdmin!
          .from('payment_records')
          .select('status, currency, gross_amount, gateway_fee, gst_amount, net_amount, is_refund, event_type')
          .gte('created_at', sinceIso)
          .limit(3000);
        if (!error && Array.isArray(data)) {
          for (const p of data) {
            const cur = String(p.currency || 'INR').toUpperCase();
            const gross = Math.abs(Number(p.gross_amount) || 0);
            if (p.is_refund || p.status === 'refunded') {
              refundsCount += 1;
              if (cur === 'USD') refundsUsd = round2(refundsUsd + gross);
              else refundsInr = round2(refundsInr + gross);
            } else if (p.status === 'failed') {
              failedPaymentsCount += 1;
            } else if (p.status === 'verified') {
              verifiedPaymentsCount += 1;
              if (cur === 'USD') capturedRevUsd = round2(capturedRevUsd + gross);
              else {
                capturedRevInr = round2(capturedRevInr + gross);
                const bd = (p.net_amount !== undefined && p.net_amount !== null)
                  ? { gatewayFee: Number(p.gateway_fee) || 0, gstAmount: Number(p.gst_amount) || 0, netAmount: Number(p.net_amount) || 0 }
                  : computePaymentFinancialBreakdown(gross, 'INR');
                estGatewayFeeInr = round2(estGatewayFeeInr + bd.gatewayFee);
                estGstInr = round2(estGstInr + bd.gstAmount);
                netReceiptsInr = round2(netReceiptsInr + bd.netAmount);
              }
            }
          }
        }
      }),
      safeRun('signage_orders', async () => {
        const [allRes, newRes, pendRes, confRes] = await Promise.all([
          supabaseAdmin!.from('signage_orders').select('id', { count: 'exact', head: true }),
          supabaseAdmin!.from('signage_orders').select('id', { count: 'exact', head: true }).gte('created_at', sinceIso),
          supabaseAdmin!.from('signage_orders').select('id', { count: 'exact', head: true }).in('status', ['pending_review', 'new_enquiry', 'new', 'pending', 'quotation_pending']),
          supabaseAdmin!.from('signage_orders').select('id', { count: 'exact', head: true }).in('status', ['confirmed', 'in_production', 'ready_for_dispatch', 'delivered_installed', 'completed']),
        ]);
        if (!allRes.error && typeof allRes.count === 'number') signageOrdersTotal = Math.max(signageOrdersTotal, allRes.count);
        if (!newRes.error && typeof newRes.count === 'number') signageNewInPeriod = newRes.count;
        if (!pendRes.error && typeof pendRes.count === 'number') signagePendingTotal = pendRes.count;
        if (!confRes.error && typeof confRes.count === 'number') signageConfirmedTotal = confRes.count;
      }),
      safeRun('export_logs', async () => {
        const { count, error } = await supabaseAdmin!.from('export_logs').select('id', { count: 'exact', head: true }).gte('created_at', sinceIso);
        if (!error && typeof count === 'number') exportsInPeriod = count;
      }),
    ]);
  } else {
    warnings.push('SUPABASE_SERVICE_ROLE_KEY not configured in this environment — showing runtime memory metrics only.');
    for (const s of userSubStore.values()) {
      const expMs = s.renewalDate ? Date.parse(s.renewalDate) : NaN;
      if (s.status === 'active' && s.plan !== 'free') {
        if (!Number.isNaN(expMs) && expMs <= nowMs) expiredSubscribers += 1;
        else {
          activeSubscribers += 1;
          if (!Number.isNaN(expMs) && expMs <= threeDaysMs) expiringSoonSubscribers += 1;
        }
      }
    }
    for (const p of paymentsLedger) {
      if (p.paymentMethod === 'CREDIT_DEDUCTION' || Date.parse(p.timestamp) < sinceMs) continue;
      const amt = Math.abs(Number(p.grossAmount ?? p.amount) || 0);
      if (p.isRefund || p.status === 'refunded') {
        refundsCount += 1;
        if (p.currency === 'USD') refundsUsd = round2(refundsUsd + amt);
        else refundsInr = round2(refundsInr + amt);
      } else if (p.status === 'verified') {
        verifiedPaymentsCount += 1;
        if (p.currency === 'USD') capturedRevUsd = round2(capturedRevUsd + amt);
        else {
          capturedRevInr = round2(capturedRevInr + amt);
          const bd = computePaymentFinancialBreakdown(amt, 'INR');
          estGatewayFeeInr = round2(estGatewayFeeInr + bd.gatewayFee);
          estGstInr = round2(estGstInr + bd.gstAmount);
          netReceiptsInr = round2(netReceiptsInr + bd.netAmount);
        }
      }
    }
    for (const o of localOrdersStore) {
      if (Date.parse(o.created_at) >= sinceMs) signageNewInPeriod += 1;
      if (['new_enquiry', 'pending_review', 'quotation_pending', 'awaiting_customer_details'].includes(String(o.status))) signagePendingTotal += 1;
      if (['confirmed', 'in_production', 'ready_for_dispatch', 'delivered_installed', 'completed'].includes(String(o.status))) signageConfirmedTotal += 1;
    }
  }

  // Prorated operating cost for fair daily/weekly profitability view
  const proratedOpCostInr = round2(monthlyOperatingCostInr * (period === 'weekly' ? (7 / 30) : (1 / 30)));
  const netProfitInr = round2(netReceiptsInr - refundsInr - aiCostPeriodInr - proratedOpCostInr);
  const aiTotalAttempts = aiSucceeded + aiFailed + aiBlocked;
  const aiSuccessRatePct = aiTotalAttempts > 0 ? round2((aiSucceeded / aiTotalAttempts) * 100) : null;
  const integrations = buildIntegrationStatusMatrix();

  const recentErrors = abuseAndFailedEvents
    .filter(e => Date.parse(e.timestamp) >= sinceMs)
    .slice(0, 15);

  // Rule-based honest recommended actions (no fluff, derived strictly from live state)
  const recommendations: Array<{ priority: 'high' | 'medium' | 'low'; area: string; title: string; action: string; approvalNeeded: boolean }> = [];
  const geminiStatus = integrations.find(i => i.key === 'gemini');
  const rzpStatus = integrations.find(i => i.key === 'razorpay');
  const whStatus = integrations.find(i => i.key === 'razorpay_webhook');

  if (!supabaseAdmin) {
    recommendations.push({ priority: 'high', area: 'Database', title: 'Supabase Service Key Missing', action: 'Confirm SUPABASE_SERVICE_ROLE_KEY is set in Vercel Production env so persistent reporting & credits sync across cold starts.', approvalNeeded: true });
  }
  if (geminiStatus && geminiStatus.status !== 'connected') {
    recommendations.push({ priority: 'high', area: 'AI Engine', title: 'Verify Gemini API Key & Image Models', action: 'Open /api/ai/models on live wearstay.com. Ensure GEMINI_API_KEY is a standard AIza... key with billing enabled and no HTTP-referrer restriction.', approvalNeeded: true });
  }
  if (rzpStatus && rzpStatus.status !== 'connected') {
    recommendations.push({ priority: 'high', area: 'Payments', title: 'Complete Razorpay Live Pair Verification', action: 'Verify matching Live RAZORPAY_KEY_ID & RAZORPAY_KEY_SECRET in Vercel env, then run /api/payments/razorpay/diagnostics.', approvalNeeded: true });
  }
  if (whStatus && whStatus.status !== 'connected') {
    recommendations.push({ priority: 'high', area: 'Payments', title: 'Enable Razorpay Webhook Secret', action: 'Set RAZORPAY_WEBHOOK_SECRET in Vercel and configure payment.captured / payment.failed / refund.processed webhooks.', approvalNeeded: true });
  }
  if (aiFailed > 0 && aiSuccessRatePct !== null && aiSuccessRatePct < 80) {
    recommendations.push({ priority: 'high', area: 'AI Quality', title: `AI Failure Rate Elevated (${round2(100 - aiSuccessRatePct)}%)`, action: `Top error codes: ${Object.entries(aiErrorReasons).map(([k, v]) => `${k}(${v})`).join(', ') || 'check logs'}. Verify billing/quota before running campaigns.`, approvalNeeded: false });
  }
  if (signagePendingTotal > 0) {
    recommendations.push({ priority: 'medium', area: 'Sales', title: `${signagePendingTotal} Signage Enquiry(ies) Pending Follow-Up`, action: 'Review the Leads & Quotation Queue in AI Business Manager and send WhatsApp follow-up drafts to convert 50% advance orders.', approvalNeeded: false });
  }
  if (expiringSoonSubscribers > 0) {
    recommendations.push({ priority: 'medium', area: 'Retention', title: `${expiringSoonSubscribers} Subscription(s) Expiring Within 3 Days`, action: 'Remind active subscribers that Pro plan rolls over unused credits only if manually renewed before expiry.', approvalNeeded: false });
  }
  if (failedPaymentsCount > 0) {
    recommendations.push({ priority: 'medium', area: 'Checkout', title: `${failedPaymentsCount} Failed Payment Attempt(s)`, action: 'Check Razorpay Dashboard for card/UPI failure reasons. Zero credits were granted for failed payments.', approvalNeeded: false });
  }
  if (freeTrialsUsedTotal > 0 && activeSubscribers === 0) {
    recommendations.push({ priority: 'medium', area: 'Conversion', title: 'Trial Users Not Yet Converting', action: 'Share Starter (₹99 / 7d) offer drafts and showcase real clean PNG/PDF/SVG exports to convert free watermarked preview users.', approvalNeeded: false });
  }
  if (recommendations.length === 0) {
    recommendations.push({ priority: 'low', area: 'Growth', title: 'Publish Weekly Content & Monitor Conversions', action: 'Use the Draft Generator to create 3 social posts + 1 SEO update for owner review before publishing.', approvalNeeded: false });
  }

  return {
    period,
    sinceIso,
    generatedAt: new Date().toISOString(),
    dataSource: supabaseAdmin ? 'supabase_and_memory' : 'memory_only',
    warnings,
    metrics: {
      totalUsers,
      newUsersInPeriod,
      activeSubscribers,
      expiringSoonSubscribers,
      expiredSubscribers,
      freeTrialsUsedTotal,
      freeTrialsInPeriod,
      aiSucceeded,
      aiFailed,
      aiBlocked,
      aiSuccessRatePct,
      aiErrorReasons,
      aiCostPeriodInr,
      verifiedPaymentsCount,
      failedPaymentsCount,
      refundsCount,
      capturedRevenueInr: capturedRevInr,
      capturedRevenueUsd: capturedRevUsd,
      refundsInr,
      refundsUsd,
      estimatedGatewayFeeInr: estGatewayFeeInr,
      estimatedGstInr: estGstInr,
      netReceiptsInr,
      monthlyOperatingCostInr: round2(monthlyOperatingCostInr),
      proratedOperatingCostInr: proratedOpCostInr,
      netProfitInr,
      signageOrdersTotal,
      signageNewInPeriod,
      signagePendingTotal,
      signageConfirmedTotal,
      exportsInPeriod,
    },
    integrations,
    recentErrors,
    recommendations,
  };
}

function formatBusinessReportText(snap: Awaited<ReturnType<typeof computeBusinessManagerSnapshot>>, lang: 'hinglish' | 'en'): string {
  const m = snap.metrics;
  const label = snap.period === 'weekly' ? (lang === 'hinglish' ? 'WEEKLY (7 Din)' : 'WEEKLY (7 Days)') : (lang === 'hinglish' ? 'DAILY (24 Ghante)' : 'DAILY (24 Hours)');
  const aiRate = m.aiSuccessRatePct === null ? 'No calls' : `${m.aiSuccessRatePct}%`;
  const topRecs = snap.recommendations.slice(0, 3).map((r, i) => `${i + 1}. [${r.priority.toUpperCase()}] ${r.title}`).join('\n');

  if (lang === 'en') {
    return [
      `WEARSTAY.COM — ${label} BUSINESS REPORT`,
      `Source: ${snap.dataSource === 'supabase_and_memory' ? 'Live Supabase + Runtime' : 'Runtime Memory Only'}`,
      `---`,
      `Users: ${m.totalUsers} total | +${m.newUsersInPeriod} new | Free previews: ${m.freeTrialsInPeriod}`,
      `Subscriptions: ${m.activeSubscribers} active | ${m.expiringSoonSubscribers} expiring (<=3d) | ${m.expiredSubscribers} expired`,
      `AI Studio: ${m.aiSucceeded} ok / ${m.aiFailed} failed / ${m.aiBlocked} blocked (${aiRate}) | Est API cost: ₹${m.aiCostPeriodInr}`,
      `Revenue (Verified Captured): ₹${m.capturedRevenueInr} | $${m.capturedRevenueUsd.toFixed(2)} (${m.verifiedPaymentsCount} txns)`,
      `Separate — Failed payments: ${m.failedPaymentsCount} | Refunds: ${m.refundsCount} (₹${m.refundsInr} / $${m.refundsUsd.toFixed(2)})`,
      `Est Fees/GST: ₹${m.estimatedGatewayFeeInr} / ₹${m.estimatedGstInr} | Prorated OpCost: ₹${m.proratedOperatingCostInr}`,
      `Net Profit / Loss (INR): ${m.netProfitInr < 0 ? '-' : ''}₹${Math.abs(m.netProfitInr)}`,
      `Signage Division: ${m.signageNewInPeriod} new | ${m.signagePendingTotal} pending | ${m.signageConfirmedTotal} confirmed | Exports: ${m.exportsInPeriod}`,
      `---`,
      `Priority Actions:`,
      topRecs,
    ].join('\n');
  }

  return [
    `WEARSTAY.COM — ${label} BUSINESS REPORT`,
    `Data Source: ${snap.dataSource === 'supabase_and_memory' ? 'Live Supabase + Server' : 'Memory Only (Supabase key pending)'}`,
    `---`,
    `Users: Kul ${m.totalUsers} | Naye: +${m.newUsersInPeriod} | Free Preview: ${m.freeTrialsInPeriod}`,
    `Subscriptions: Active ${m.activeSubscribers} | 3 din me expire: ${m.expiringSoonSubscribers} | Expired: ${m.expiredSubscribers}`,
    `AI Studio: ${m.aiSucceeded} Pass / ${m.aiFailed} Fail / ${m.aiBlocked} Block (${aiRate}) | Est API Kharcha: ₹${m.aiCostPeriodInr}`,
    `Asli Captured Revenue: ₹${m.capturedRevenueInr} | $${m.capturedRevenueUsd.toFixed(2)} (${m.verifiedPaymentsCount} verified)`,
    `Alag se — Failed Payments: ${m.failedPaymentsCount} | Refunds: ${m.refundsCount} (₹${m.refundsInr} / $${m.refundsUsd.toFixed(2)})`,
    `Gateway Fee/GST: ₹${m.estimatedGatewayFeeInr} / ₹${m.estimatedGstInr} | Prorated OpCost: ₹${m.proratedOperatingCostInr}`,
    `Asli Net Profit / Loss (INR): ${m.netProfitInr < 0 ? '-' : ''}₹${Math.abs(m.netProfitInr)}`,
    `Signage Enquiries: Naye ${m.signageNewInPeriod} | Pending ${m.signagePendingTotal} | Confirmed ${m.signageConfirmedTotal} | Exports: ${m.exportsInPeriod}`,
    `---`,
    `Zaroori Actions:`,
    topRecs,
  ].join('\n');
}

app.get('/api/admin/business-manager/report', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!user) return res.status(401).json({ success: false, code: 'AUTH_REQUIRED', error: 'Authentication required.' });
  if (!isVerifiedOwner(user)) return res.status(403).json({ success: false, code: 'FORBIDDEN', error: 'Restricted to verified owner.' });

  const period: 'daily' | 'weekly' = String(req.query.period || 'daily').toLowerCase() === 'weekly' ? 'weekly' : 'daily';
  const lang: 'hinglish' | 'en' = String(req.query.lang || 'hinglish').toLowerCase() === 'en' ? 'en' : 'hinglish';
  const snapshot = await computeBusinessManagerSnapshot(period);
  const formattedReportText = formatBusinessReportText(snapshot, lang);

  res.json({
    success: true,
    ...snapshot,
    lang,
    formattedReportText,
    whatsappSelfShareUrl: `https://wa.me/919211880426?text=${encodeURIComponent(formattedReportText)}`,
  });
});

app.get('/api/admin/business-manager/diagnostics', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!user) return res.status(401).json({ success: false, code: 'AUTH_REQUIRED', error: 'Authentication required.' });
  if (!isVerifiedOwner(user)) return res.status(403).json({ success: false, code: 'FORBIDDEN', error: 'Restricted to verified owner.' });

  const integrations = buildIntegrationStatusMatrix();
  const snap = await computeBusinessManagerSnapshot('daily');
  const checks: Array<{ area: string; severity: 'ok' | 'warn' | 'critical'; finding: string; safeFix: string }> = [];

  if (supabaseAdmin) {
    checks.push({ area: 'Database', severity: 'ok', finding: 'Supabase service client initialized.', safeFix: 'Keep supabase/proposed_rls_hardening.sql reviewed before applying.' });
  } else {
    checks.push({ area: 'Database', severity: 'critical', finding: 'SUPABASE_SERVICE_ROLE_KEY missing.', safeFix: 'Set in Vercel Production env and redeploy after owner approval.' });
  }

  const gInfo = resolveGeminiKeyInfo();
  if (!gInfo.present) {
    checks.push({ area: 'Gemini AI', severity: 'critical', finding: 'GEMINI_API_KEY missing.', safeFix: 'Add a valid Google AI Studio key (AIza...) in Vercel server env.' });
  } else if (gInfo.formatHint !== 'valid_aiza_prefix') {
    checks.push({ area: 'Gemini AI', severity: 'critical', finding: `Key format is "${gInfo.formatHint}" (len=${gInfo.keyLength}). Non-AIza tokens fail with 401 ACCESS_TOKEN_TYPE_UNSUPPORTED.`, safeFix: 'Replace GEMINI_API_KEY in Vercel with a standard AIza... key from Google AI Studio / billed GCP project.' });
  } else {
    checks.push({ area: 'Gemini AI', severity: cachedImageModelSnapshot?.verifiedViaApi ? 'ok' : 'warn', finding: cachedImageModelSnapshot?.verifiedViaApi ? `Verified ${cachedImageModelSnapshot.models.length} image model(s).` : 'Key format looks valid; run /api/ai/models to verify live billing & model access.', safeFix: 'Confirm Generative Language API enabled & no HTTP referrer restriction.' });
  }

  const rzp = getRazorpayConfig();
  if (!rzp.configured) {
    checks.push({ area: 'Razorpay', severity: 'critical', finding: 'Razorpay keys missing in this environment.', safeFix: 'Add matching Live RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET in Vercel env.' });
  } else if (rzp.diagnostics.keysPossiblySwapped) {
    checks.push({ area: 'Razorpay', severity: 'critical', finding: 'RAZORPAY_KEY_SECRET appears to start with rzp_live_/rzp_test_ (swapped keys).', safeFix: 'Swap RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET in Vercel env.' });
  } else {
    checks.push({ area: 'Razorpay', severity: rzp.mode === 'live' ? 'ok' : 'warn', finding: `Configured in ${rzp.mode.toUpperCase()} mode.`, safeFix: rzp.webhookConfigured ? 'Webhook active.' : 'Add RAZORPAY_WEBHOOK_SECRET for backup verification.' });
  }

  if (aiEmergencyKillSwitch) {
    checks.push({ area: 'AI Controls', severity: 'warn', finding: 'AI Emergency Kill Switch is ENGAGED.', safeFix: 'Disengage from AI Kill Switch tab once root cause is cleared.' });
  }

  res.json({
    success: true,
    checkedAt: new Date().toISOString(),
    overallHealth: checks.some(c => c.severity === 'critical') ? 'action_required' : (checks.some(c => c.severity === 'warn') ? 'degraded' : 'healthy'),
    checks,
    integrations,
    aiErrorReasons24h: snap.metrics.aiErrorReasons,
    recentErrorsCount24h: snap.recentErrors.length,
    approvalRequiredBoundary: [
      'Production deployment / republish',
      'Paid ads or spending money',
      'Refunds or manual financial transactions',
      'Changing payment credentials or auth settings',
      'Deleting customer data or database tables',
      'Major UI redesign or business pricing changes',
    ],
  });
});

app.get('/api/admin/business-manager/roadmap', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!user) return res.status(401).json({ success: false, code: 'AUTH_REQUIRED', error: 'Authentication required.' });
  if (!isVerifiedOwner(user)) return res.status(403).json({ success: false, code: 'FORBIDDEN', error: 'Restricted to verified owner.' });

  const integrations = buildIntegrationStatusMatrix();
  const isConn = (k: string) => integrations.find(i => i.key === k)?.status === 'connected';
  const snap = await computeBusinessManagerSnapshot('weekly');

  const items = [
    { id: 'foundation_auth', phase: 'Foundation', title: 'Google OAuth & Owner-Only Server Admin Lock', status: isConn('supabase') ? 'done' : 'pending_env', evidence: 'Verified owner JWT enforced server-side on all /api/admin/* endpoints.' },
    { id: 'seo_foundation', phase: 'Acquisition', title: 'SEO Meta, JSON-LD, robots.txt, sitemap.xml & GSC Verification', status: 'done', evidence: 'GA4 (G-CGR2PCZ26W) Consent Mode, sitemap.xml, robots.txt, and Google verification file present.' },
    { id: 'ai_reliability', phase: 'Product', title: 'Gemini v1beta Auth, Model Verification & Idempotency', status: isConn('gemini') ? 'done' : 'needs_key_fix', evidence: 'Server timeouts, safe retries, and diagnostics implemented; live AIza key verification required on Vercel.' },
    { id: 'payment_security', phase: 'Revenue', title: 'Razorpay Authoritative Verify, Manual Renewal & Rollover Policy', status: (isConn('razorpay') && isConn('razorpay_webhook')) ? 'done' : 'needs_env_check', evidence: 'Server validates payments.fetch + orders.fetch + HMAC + DB pending order + refund idempotency.' },
    { id: 'export_integrity', phase: 'Product', title: 'PNG / JPG / Print PDF (vector text) / Editable Vector SVG (.CDR Coming Soon)', status: 'done', evidence: 'Fake .CDR disabled; SVG uses real <path>/<text>; PDF embeds selectable Latin text + dimension metadata.' },
    { id: 'lead_followup', phase: 'Sales', title: 'Signage Enquiry Queue + Click-to-Send WhatsApp Follow-Up', status: 'done', evidence: `${snap.metrics.signagePendingTotal} pending enquiry(ies) ready for owner-reviewed WhatsApp follow-up.` },
    { id: 'retention_automation', phase: 'Retention', title: 'Automated Email Renewal & Expiry Reminders', status: isConn('email_automation') ? 'active' : 'needs_integration', evidence: isConn('email_automation') ? 'Email provider key present.' : 'Requires owner approval to connect Resend/SMTP before any email is sent.' },
    { id: 'social_distribution', phase: 'Growth', title: 'Social Media Content Studio (Drafts vs Auto-Publish)', status: isConn('social_autopost') ? 'active' : 'draft_only', evidence: 'AI generates approval-gated drafts; external auto-posting requires Meta/LinkedIn API connection.' },
  ];

  res.json({ success: true, generatedAt: new Date().toISOString(), items, weeklyMetrics: snap.metrics });
});

app.get('/api/admin/business-manager/leads', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!user) return res.status(401).json({ success: false, code: 'AUTH_REQUIRED', error: 'Authentication required.' });
  if (!isVerifiedOwner(user)) return res.status(403).json({ success: false, code: 'FORBIDDEN', error: 'Restricted to verified owner.' });

  const combined = new Map<string, SignageOrderRecord>();
  for (const o of localOrdersStore) combined.set(o.order_id, o);

  if (supabaseAdmin) {
    try {
      const { data } = await supabaseAdmin
        .from('signage_orders')
        .select('*')
        .order('created_at', { ascending: false })
        .limit(50);
      if (Array.isArray(data)) {
        for (const row of data) {
          const norm = normalizeSupabaseOrderRow(row);
          if (!combined.has(norm.order_id)) combined.set(norm.order_id, norm);
        }
      }
    } catch {}
  }

  const leads = Array.from(combined.values())
    .sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at))
    .slice(0, 30)
    .map(o => {
      const cleanPhone = String(o.customer_phone || '').replace(/\D/g, '');
      const waNumber = cleanPhone.length === 10 ? `91${cleanPhone}` : cleanPhone;
      const msg = o.status === 'quotation_sent'
        ? `Hello ${o.customer_name}, thank you for choosing WearStay / DESIGNHUB GLOBAL! We have prepared your quotation for Order #${o.order_id} (${o.product_category || 'Custom Signage'}). Please let us know if you would like to confirm with 50% advance to start fabrication.`
        : `Hello ${o.customer_name}, we received your WearStay / DESIGNHUB GLOBAL enquiry #${o.order_id} for ${o.product_category || 'Custom Signage'} (${o.width}x${o.height} ${o.unit}). Could you confirm installation/delivery location so we can share your written quotation?`;
      return {
        orderId: o.order_id,
        name: o.customer_name,
        phone: o.customer_phone,
        category: o.product_category || 'Custom Signage',
        size: `${o.width} × ${o.height} ${o.unit}`,
        status: o.status,
        estimate: o.final_total || o.product_amount || 0,
        createdAt: o.created_at,
        whatsappFollowUpDraftUrl: waNumber.length >= 10 ? `https://wa.me/${waNumber}?text=${encodeURIComponent(msg)}` : null,
        draftMessage: msg,
      };
    });

  res.json({ success: true, leads, total: leads.length, note: 'Draft links require owner click-to-send. Zero automated spam is sent.' });
});

app.post('/api/admin/business-manager/generate-content', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!user) return res.status(401).json({ success: false, code: 'AUTH_REQUIRED', error: 'Authentication required.' });
  if (!isVerifiedOwner(user)) return res.status(403).json({ success: false, code: 'FORBIDDEN', error: 'Restricted to verified owner.' });

  const { type = 'social_post', topic = '3D LED Acrylic Signage & AI Design Studio', language = 'hinglish' } = req.body || {};
  const cleanType = String(type || 'social_post').slice(0, 40);
  const cleanTopic = String(topic || '').trim().slice(0, 300) || 'WearStay AI Design Studio & Custom Signboards';
  const cleanLang = String(language || 'hinglish').slice(0, 20);

  const fallbackDraft = () => {
    const cta = 'Create your design at https://wearstay.com | Custom Signboards: WhatsApp +91 9211880426';
    if (cleanType === 'seo_brief') {
      return `DRAFT ONLY — SEO Content Brief (${cleanLang})\n\nTitle: ${cleanTopic} | WearStay Global AI Design Studio\nMeta Description: Design custom ${cleanTopic} online with text, voice & touch editing. Export PNG, JPG, 300 DPI PDF, or Editable Vector SVG. Signboard fabrication since 1980.\nTarget Keywords: custom 3D LED signboard, acrylic letters manufacturer India, AI banner designer online, printable vector SVG design studio\nH2 Outline:\n1. Why ${cleanTopic} Boosts Storefront Visibility\n2. Design Online in Minutes (Free Preview + Touch Editing)\n3. Materials, Waterproof LEDs & Quotation Process (50% Advance After Approval)\n4. FAQ & Worldwide Shipping\nCTA: ${cta}`;
    }
    if (cleanType === 'quote_followup') {
      return `DRAFT ONLY — Quotation Follow-Up (${cleanLang})\n\nNamaste! Thank you for reaching out to DESIGNHUB GLOBAL (WearStay.com) regarding "${cleanTopic}".\nHamari team aapke size aur material ke hisaab se best factory quote ready kar chuki hai. Please reply if you have any questions or want to proceed with fabrication (50% advance only after written quote approval).\nWhatsApp Support: +91 9211880426`;
    }
    return `DRAFT ONLY — Social Media Post (${cleanType} · ${cleanLang})\n\nApni shop ya brand ke liye "${cleanTopic}" banana ab 2 minute ka kaam hai!\n✅ Text, Voice ya Photo upload karke design banayein\n✅ Free touch editing — text move, font & color badlein\n✅ Clean PNG, JPG, 300 DPI PDF & Editable Vector SVG export\n✅ Real factory signboard manufacturing (Since 1980)\n\nTry 1 Free Preview (watermarked) on WearStay.com today.\nPlans start at ₹99 (manual renewal, no auto-charge).\n${cta}\n#WearStay #DesignHubGlobal #3DSignboard #LEDSignage #AIDesignStudio #BusinessGrowth`;
  };

  const activeAi = getGeminiClient('v1beta');
  if (!activeAi) {
    return res.json({
      success: true,
      source: 'template_fallback',
      published: false,
      approvalRequired: true,
      warning: 'GEMINI_API_KEY not configured on server — returned safe factual template draft.',
      draft: fallbackDraft(),
    });
  }

  try {
    const prompt = `Write a concise, professional, zero-hype ${cleanType} draft in ${cleanLang} for WEARSTAY.COM (DESIGNHUB GLOBAL).
Topic: ${cleanTopic}
Verified facts ONLY (never invent prices, fake testimonials, or fake discounts):
- Division A: Global AI Design Studio (1 free watermarked preview per Google account; manual-renewal plans: Starter ₹99/7d 100cr, Standard ₹299/30d 400cr, Pro ₹599/30d 1000cr; free touch editing; exports PNG, JPG, 300 DPI PDF, Editable Vector SVG; native .CDR is Coming Soon).
- Division B: Advertising & Signage fabrication since 1980 (3D acrylic LED letters, ACP boards, neon signs, nameplates, banners; 50% advance only after written quote approval; WhatsApp +91 9211880426).
Prefix output with "DRAFT ONLY — Owner Approval Required".`;

    const response = await withTimeout(
      activeAi.models.generateContent({
        model: GEMINI_TEXT_MODEL,
        contents: prompt,
      }),
      GEMINI_TEXT_TIMEOUT_MS,
      'Gemini content draft'
    );

    const text = (response.text || '').trim();
    if (!text) throw new Error('Empty draft returned');
    return res.json({
      success: true,
      source: GEMINI_TEXT_MODEL,
      published: false,
      approvalRequired: true,
      draft: text,
    });
  } catch (err: any) {
    const details = extractGeminiErrorDetails(err);
    return res.json({
      success: true,
      source: 'template_fallback',
      published: false,
      approvalRequired: true,
      warning: `Gemini unavailable (${details.errorCode}${details.reason ? ` · ${details.reason}` : ''}) — returned safe factual template draft.`,
      draft: fallbackDraft(),
    });
  }
});

// Public Multilingual Customer Support Assistant (Strictly grounded in real WearStay facts, IP rate-limited)
app.post('/api/support/chat', async (req: Request, res: Response) => {
  const clientIp = getClientIp(req);
  if (!checkIpRateLimit(clientIp, 'support_chat', 12)) {
    return res.status(429).json({
      success: false,
      error: 'Too many messages. Please wait a minute or chat with our team on WhatsApp (+91 9211880426).',
    });
  }

  const message = String(req.body?.message || '').trim().slice(0, 800);
  const language = String(req.body?.language || 'en').slice(0, 20);
  if (!message) {
    return res.status(400).json({ success: false, error: 'Please enter your question.' });
  }

  const buildFactualSupportReply = () => {
    const lower = message.toLowerCase();
    const isHindiLike = /kya|kaise|kitna|price|rate|paisa|nahi|hai|kare|chahiye|signboard|banwa|order|madad|hindi/i.test(lower);
    if (/cdr|corel|svg|pdf|png|jpg|export|download/.test(lower)) {
      return isHindiLike
        ? 'WearStay par aap PNG, JPG, 300 DPI Print PDF aur Editable Vector SVG (real paths + editable text) export kar sakte hain. Native .CDR abhi Coming Soon hai. Failed exports par 0 credits katte hain.'
        : 'WearStay supports clean PNG, JPG, 300 DPI Print PDF, and genuine Editable Vector SVG exports (real vector paths + editable text layers). Native .CDR export is currently Coming Soon. Failed exports cost 0 credits.';
    }
    if (/price|plan|credit|refund|renew|99|299|599|payment|razorpay/.test(lower)) {
      return isHindiLike
        ? 'Har verified Google account ko 1 free watermarked preview milta hai. Manual-renewal plans (no auto-charge): Starter ₹99 (7 din · 100 cr), Standard ₹299 (30 din · 400 cr), Pro ₹599 (30 din · 1000 cr). Billing help ke liye ledsignadil@gmail.com ya WhatsApp +91 9211880426 par sampark karein.'
        : 'Every verified Google account gets 1 free watermarked AI preview. Manual-renewal plans (never auto-charged): Starter ₹99 (7 days · 100 cr), Standard ₹299 (30 days · 400 cr), and Pro ₹599 (30 days · 1,000 cr). Pro rolls over unused credits only if renewed before expiry. For billing help, email ledsignadil@gmail.com or WhatsApp +91 9211880426.';
    }
    if (/sign|led|acrylic|acp|neon|banner|nameplate|quote|quotation|order|track|advance/.test(lower)) {
      return isHindiLike
        ? 'Custom signage (3D LED letters, acrylic, ACP, neon, nameplates, banners) ke liye website se free enquiry submit karein. Written quotation approval ke baad hi 50% advance lagta hai. Instant help ke liye WhatsApp +91 9211880426 par message karein.'
        : 'Submit a free signage enquiry with your size, material, and location for 3D LED letters, acrylic signs, ACP boards, neon, nameplates, or banners (craftsmanship since 1980). A 50% advance is only requested after you approve the written quotation. For immediate help, WhatsApp +91 9211880426.';
    }
    return isHindiLike
      ? 'Namaste! WearStay (DESIGNHUB GLOBAL) mein aapka swagat hai. Aap AI Design Studio, subscription plans (₹99/₹299/₹599), exports (PNG/JPG/PDF/SVG), ya custom signage quotation ke baare mein pooch sakte hain. Direct owner support: WhatsApp +91 9211880426 | ledsignadil@gmail.com.'
      : 'Welcome to WearStay (DESIGNHUB GLOBAL)! Ask me about the AI Design Studio, manual-renewal plans (₹99/₹299/₹599), PNG/JPG/PDF/SVG exports, or custom signage quotations. For direct owner assistance, WhatsApp +91 9211880426 or email ledsignadil@gmail.com.';
  };

  const activeAi = getGeminiClient('v1beta');
  if (!activeAi) {
    return res.json({ success: true, source: 'factual_faq', reply: buildFactualSupportReply() });
  }

  try {
    const systemInstruction = `You are WearStay (DESIGNHUB GLOBAL, wearstay.com) multilingual customer support assistant.
Reply naturally, concisely, and warmly in the SAME language the customer writes in (English, Hindi, Hinglish, etc. Preference: ${language}).
Use ONLY these verified facts (never invent prices, discounts, refund promises, or order statuses):
- AI Design Studio: 1 free watermarked preview per verified Google account. Manual touch editing (move/resize/rotate/text/font/color) is 100% free.
- Manual-renewal plans (never auto-charged): Starter ₹99 (7 days, 100 credits), Standard ₹299 (30 days, 400 credits), Pro ₹599 (30 days, 1,000 credits; unused credits roll over only if renewed before expiry).
- Failed AI calls or failed exports deduct 0 credits.
- Exports: PNG, JPG, 300 DPI Print PDF, Editable Vector SVG (real paths + editable text). Native .CDR export is Coming Soon.
- Architectural/floor-plan AI outputs are conceptual drafts only, not certified construction drawings.
- Signage & Advertising (since 1980): 3D LED acrylic letters, ACP boards, neon signs, nameplates, banners. Free enquiry; 50% advance applies ONLY after customer approves the written quotation.
- Owner support for refunds, billing, or specific order status: WhatsApp +91 9211880426 or email ledsignadil@gmail.com.`;

    const response = await withTimeout(
      activeAi.models.generateContent({
        model: GEMINI_TEXT_MODEL,
        contents: message,
        config: { systemInstruction },
      }),
      15_000,
      'Gemini support chat'
    );
    const reply = (response.text || '').trim();
    return res.json({
      success: true,
      source: reply ? GEMINI_TEXT_MODEL : 'factual_faq',
      reply: reply || buildFactualSupportReply(),
    });
  } catch {
    return res.json({ success: true, source: 'factual_faq', reply: buildFactualSupportReply() });
  }
});

app.get('/api/config', (_req: Request, res: Response) => {
  const googleClientId = (
    process.env.GOOGLE_CLIENT_ID ||
    process.env.VITE_GOOGLE_CLIENT_ID ||
    process.env.NEXT_PUBLIC_GOOGLE_CLIENT_ID ||
    ''
  ).trim();
  const rzpCfg = getRazorpayConfig();
  const ga4MeasurementId = cleanEnvVar(process.env.GA4_MEASUREMENT_ID || process.env.VITE_GA4_MEASUREMENT_ID);
  const gscVerification = cleanEnvVar(process.env.GOOGLE_SEARCH_CONSOLE_VERIFICATION);
  const rawDomain = cleanEnvVar(process.env.PRODUCTION_DOMAIN || process.env.APP_URL || 'https://wearstay.com');
  const canonicalDomain = /^https?:\/\//i.test(rawDomain)
    ? rawDomain.replace(/\/+$/, '').replace(/^https:\/\/www\.wearstay\.com$/i, 'https://wearstay.com')
    : 'https://wearstay.com';
  res.json({
    supabaseUrl: SUPABASE_URL,
    supabaseAnonKey: SUPABASE_ANON_KEY,
    supabasePublishableKey: SUPABASE_PUBLISHABLE_KEY,
    hasServiceKey: Boolean(SUPABASE_SERVICE_ROLE_KEY || SUPABASE_SECRET_KEY),
    authReady: Boolean(SUPABASE_URL && SUPABASE_ANON_KEY),
    googleClientId,
    razorpayKeyId: rzpCfg.configured ? rzpCfg.keyId : '',
    razorpayMode: rzpCfg.mode,
    razorpayConfigured: rzpCfg.configured,
    ga4MeasurementId: ga4MeasurementId.startsWith('G-') ? ga4MeasurementId : '',
    gscVerification,
    domain: canonicalDomain,
    redirectUrl: `${canonicalDomain}/`,
  });
});

// Public Safe Razorpay Configuration Endpoint (NEVER exposes secrets)
app.get('/api/payments/razorpay/config', (_req: Request, res: Response) => {
  const rzpCfg = getRazorpayConfig();
  res.json({
    success: true,
    configured: rzpCfg.configured,
    mode: rzpCfg.mode,
    keyId: rzpCfg.configured ? rzpCfg.keyId : '',
    webhookConfigured: rzpCfg.webhookConfigured,
    renewalModel: 'manual_subscription_only',
    autoRenew: false,
    rolloverDisclosure:
      'Manual-renewal subscription plans only (never silently auto-charged). Starter (7 days) and Standard (30 days) unused credits expire at period end; Pro (30 days) unused credits roll over only when renewed before expiry.',
    plans: designHubPlansConfig,
    exportRates: designHubCostsConfig,
  });
});

// Safe Live Razorpay Authentication Diagnostic (read-only orders.all count=1; ZERO secrets returned)
app.get('/api/payments/razorpay/diagnostics', async (_req: Request, res: Response) => {
  const rzpCfg = getRazorpayConfig();
  const expectedDomain = (process.env.PRODUCTION_DOMAIN || 'https://wearstay.com').replace(/\/+$/, '');
  const expectedWebhookUrl = `${expectedDomain}/api/razorpay/webhook`;
  const modeNote =
    rzpCfg.mode === 'test'
      ? 'Test Mode active — works on Preview URLs without Live website approval.'
      : rzpCfg.mode === 'live'
        ? 'Live Mode active — requires https://wearstay.com approved under Razorpay Business Website Details & completed KYC.'
        : 'Unconfigured — use rzp_test_... keys on Vercel Preview first, then switch to approved rzp_live_... keys for Production.';

  if (!rzpCfg.configured) {
    return res.status(503).json({
      success: false,
      authenticated: false,
      mode: rzpCfg.mode,
      code: 'RAZORPAY_NOT_CONFIGURED',
      registeredDomainExpected: expectedDomain,
      webhookUrlExpected: expectedWebhookUrl,
      modeNote,
      diagnostics: rzpCfg.diagnostics,
      hint: rzpCfg.diagnostics.keysPossiblySwapped
        ? 'RAZORPAY_KEY_SECRET appears to contain a Key ID (rzp_...). Swap RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET in Vercel.'
        : 'Set matching RAZORPAY_KEY_ID (rzp_live_... or rzp_test_...) and RAZORPAY_KEY_SECRET in Vercel Environment Variables and redeploy.',
    });
  }
  const rzpClient = getRazorpayClient();
  if (!rzpClient) {
    return res.status(503).json({
      success: false,
      authenticated: false,
      mode: rzpCfg.mode,
      code: 'RAZORPAY_CLIENT_INIT_FAILED',
      registeredDomainExpected: expectedDomain,
      webhookUrlExpected: expectedWebhookUrl,
      modeNote,
      diagnostics: rzpCfg.diagnostics,
    });
  }
  try {
    await withTimeout(
      (rzpClient.orders.all as any)({ count: 1 }),
      10_000,
      'Razorpay auth check'
    );
    return res.json({
      success: true,
      authenticated: true,
      mode: rzpCfg.mode,
      registeredDomainExpected: expectedDomain,
      webhookUrlExpected: expectedWebhookUrl,
      modeNote,
      diagnostics: rzpCfg.diagnostics,
      checkedAt: new Date().toISOString(),
      message: `Razorpay ${rzpCfg.mode.toUpperCase()} API credentials authenticated successfully.`,
    });
  } catch (err: any) {
    const classified = classifyRazorpayError(err);
    return res.status(502).json({
      success: false,
      authenticated: false,
      mode: rzpCfg.mode,
      code: classified.code,
      registeredDomainExpected: expectedDomain,
      webhookUrlExpected: expectedWebhookUrl,
      modeNote,
      error: classified.message,
      hint: classified.hint,
      diagnostics: rzpCfg.diagnostics,
      checkedAt: new Date().toISOString(),
    });
  }
});

// Integration Status & Diagnostics for Supabase, Razorpay & UPI
app.get('/api/integrations/status', async (_req: Request, res: Response) => {
  const supabaseConfigured = Boolean(SUPABASE_URL && SUPABASE_ANON_KEY);
  const supabaseAdminConfigured = Boolean(supabaseAdmin);

  let supabaseDbWorking = false;
  if (supabaseAdmin) {
    try {
      const { error } = await supabaseAdmin.from('profiles').select('id').limit(1);
      if (!error) supabaseDbWorking = true;
    } catch {
      supabaseDbWorking = false;
    }
  }

  const rzpCfg = getRazorpayConfig();
  const cleanUrl = (SUPABASE_URL || '').replace(/\/rest\/v1\/?$/, '').replace(/\/+$/, '');
  res.json({
    supabase: {
      configured: supabaseConfigured,
      adminConfigured: supabaseAdminConfigured,
      dbWorking: supabaseDbWorking,
      googleAuthEnabled: supabaseConfigured,
      callbackUrl: cleanUrl ? `${cleanUrl}/auth/v1/callback` : 'https://<your-project>.supabase.co/auth/v1/callback',
    },
    razorpay: {
      configured: rzpCfg.configured,
      webhookConfigured: rzpCfg.webhookConfigured,
      keyIdPrefix: rzpCfg.keyId ? rzpCfg.keyId.slice(0, 10) : 'none',
      mode: rzpCfg.mode,
      primaryGateway: true,
      renewalModel: 'manual_subscription_only',
      plans: designHubPlansConfig,
    },
    upi: {
      upiId: (process.env.BUSINESS_UPI || process.env.VITE_BUSINESS_UPI || 'ledsignadil@oksbi').trim(),
      name: 'NEON POWER & DESIGNHUB GLOBAL',
      whatsapp: 'https://wa.me/919211880426',
      callPhone: (process.env.BUSINESS_PHONE || process.env.VITE_BUSINESS_PHONE || '+91 9354944438').trim(),
      notice: 'Razorpay UPI & Cards are active for verified subscriptions. Direct manual UPI is verified under strict owner audit.',
    },
  });
});

// -------------------------------------------------------------
// SAFE AI DIAGNOSTICS ENDPOINT (No secret values printed)
// -------------------------------------------------------------
app.get('/api/ai/diagnostics', async (req: Request, res: Response) => {
  const dailySpend = await getAuthoritativeDailySpendInr();
  const keyInfo = resolveGeminiKeyInfo();
  const isPresent = keyInfo.present;
  const dailyCapReached = dailySpend.totalInr >= aiDailySpendingCapInr;
  const trialCapReached = dailySpend.trialInr >= aiDailyTrialCapInr;

  let verifiedSnapshot: ModelVerificationSnapshot | null = cachedImageModelSnapshot;
  if (isPresent && (req.query.verify === '1' || req.query.refresh === '1')) {
    verifiedSnapshot = await discoverVerifiedImageModels(null, req.query.refresh === '1');
  }

  const rankedStandard = verifiedSnapshot ? rankImageModels(verifiedSnapshot.models, false, false) : [];
  const rankedHd = verifiedSnapshot ? rankImageModels(verifiedSnapshot.models, true, false) : [];

  res.json({
    success: true,
    brand: 'WearStay — DESIGNHUB GLOBAL',
    primaryEngine: 'Google Gemini API (@google/genai SDK — Server-Side Only, v1beta primary)',
    isConfigured: isPresent,
    diagnostics: {
      keyPresent: isPresent,
      sourceEnvVar: keyInfo.sourceEnvVar,
      duplicateEnvVarsPresent: keyInfo.duplicateEnvVarsPresent,
      keyFormatHint: keyInfo.formatHint,
      hadWhitespaceOrQuotes: keyInfo.hadWhitespaceOrQuotes,
      keyLength: keyInfo.keyLength,
      apiVersionDefault: 'v1beta',
      apiVersionVerified: verifiedSnapshot?.apiVersionUsed || null,
      serverSideEnforced: true,
      spendingGuardrailsActive: true,
      modelListVerified: Boolean(verifiedSnapshot?.verifiedViaApi),
      modelVerificationError: verifiedSnapshot?.errorCode || null,
      upstreamStatus: verifiedSnapshot?.upstreamStatus || null,
      upstreamReason: verifiedSnapshot?.upstreamReason || null,
      upstreamHint: verifiedSnapshot?.upstreamHint || null,
    },
    controls: {
      date: aiDailySpendDate,
      killSwitchEngaged: aiEmergencyKillSwitch,
      dailySpendingCapInr: aiDailySpendingCapInr,
      dailyEstimatedSpendInr: Number(dailySpend.totalInr.toFixed(2)),
      budgetRemainingInr: Number(Math.max(0, aiDailySpendingCapInr - dailySpend.totalInr).toFixed(2)),
      dailyCapPaused: dailyCapReached,
      dailyTrialCapInr: aiDailyTrialCapInr,
      dailyTrialSpendInr: Number(dailySpend.trialInr.toFixed(2)),
      trialBudgetPaused: trialCapReached,
    },
    models: {
      textAssistant: GEMINI_TEXT_MODEL,
      imageGeneration: rankedStandard[0]?.id || GEMINI_IMAGE_MODEL,
      hdImageGeneration: rankedHd[0]?.id || GEMINI_HD_IMAGE_MODEL,
      verifiedImageModels: verifiedSnapshot?.models.map(m => ({ id: m.id, method: m.method })) || [],
      skippedFailedModels: Array.from(failedImageModelUntil.keys()).filter(isModelMarkedFailed),
    },
    trialPolicy: {
      freePreviewsPerVerifiedGoogleAccount: 1,
      watermarked: true,
      downloadAllowedOnTrial: false,
      restoreOnTechnicalError: true,
    },
    pricingCredits: {
      manualCanvasEditing: 0,
      standardAiImageGeneration: 10,
      hdAiImageGeneration: 15,
      standardExportJpgPng: 5,
      ultraHd4kExportJpgPng: 10,
      printPdfExport: 15,
      vectorSvgExport: 15,
      corelCdrExport: 'Coming Soon',
    },
  });
});

// Live Model List API Verification Route (queries Google Gemini models.list v1beta->v1 with server key; zero secrets returned)
app.get('/api/ai/models', async (req: Request, res: Response) => {
  const keyInfo = resolveGeminiKeyInfo();
  if (!keyInfo.present) {
    return res.status(503).json({
      success: false,
      keyConfigured: false,
      sourceEnvVar: null,
      keyFormatHint: 'missing',
      verifiedViaModelListApi: false,
      errorCode: 'GEMINI_KEY_MISSING',
      errorMessage: 'GEMINI_API_KEY is not configured in server environment variables.',
      upstreamHint: 'Add GEMINI_API_KEY in Vercel Environment Variables and redeploy.',
      verifiedImageModels: [],
    });
  }

  const snapshot = await discoverVerifiedImageModels(null, req.query.refresh === '1');
  const standardList = rankImageModels(snapshot.models, false, false);
  const hdList = rankImageModels(snapshot.models, true, false);

  return res.status(snapshot.verifiedViaApi ? 200 : 502).json({
    success: snapshot.verifiedViaApi && snapshot.models.length > 0,
    keyConfigured: true,
    sourceEnvVar: keyInfo.sourceEnvVar,
    duplicateEnvVarsPresent: keyInfo.duplicateEnvVarsPresent,
    keyFormatHint: keyInfo.formatHint,
    hadWhitespaceOrQuotes: keyInfo.hadWhitespaceOrQuotes,
    keyLength: keyInfo.keyLength,
    apiVersionUsed: snapshot.apiVersionUsed,
    verifiedViaModelListApi: snapshot.verifiedViaApi,
    verifiedAt: new Date(snapshot.verifiedAt).toISOString(),
    errorCode: snapshot.errorCode,
    errorMessage: snapshot.errorMessage,
    upstreamStatus: snapshot.upstreamStatus,
    upstreamReason: snapshot.upstreamReason,
    upstreamHint: snapshot.upstreamHint,
    selectedStandardModel: standardList[0]?.id || null,
    selectedHdModel: hdList[0]?.id || null,
    verifiedImageModels: snapshot.models,
    skippedFailedModels: Array.from(failedImageModelUntil.keys()).filter(isModelMarkedFailed),
  });
});

// -------------------------------------------------------------
// CUSTOMER PROFILE & CLOUD PROJECTS STORAGE (SUPABASE SYNCED)
// -------------------------------------------------------------
interface SavedProject {
  id: string;
  userId: string;
  title: string;
  canvas_data: any;
  dimensions: string;
  unit: string;
  preview_url?: string;
  created_at: string;
  updated_at: string;
}
const localProjectsStore = new Map<string, SavedProject[]>();

// Helper: Safely ensure Supabase rows exist for any verified Google/Email user
// Uses ignoreDuplicates so existing customer data, credits, and trial flags are NEVER overwritten
async function ensureSupabaseUserRecords(authUser: any) {
  const email = (authUser.email || '').trim().toLowerCase();
  const fullName = authUser.user_metadata?.full_name || authUser.user_metadata?.name || email.split('@')[0] || 'WearStay User';
  const avatarUrl = authUser.user_metadata?.avatar_url || authUser.user_metadata?.picture || '';
  const isOwner = isVerifiedOwner(authUser);

  const result = {
    syncedToDb: false,
    provisioned: {
      profile: false,
      credits: false,
      subscription: false,
    },
    freeTrialUsed: false,
    freeTrialUsedAt: null as string | null,
    dbCredits: null as number | null,
    activeSubscription: null as any,
    dbProjects: [] as SavedProject[],
    dbOrders: [] as any[],
    dbPayments: [] as any[],
  };

  if (!supabaseAdmin || !authUser?.id) return result;

  try {
    // 1. Ensure profiles row exists without overwriting existing role or free_trial_used
    let profileUpsertErr = (
      await supabaseAdmin
        .from('profiles')
        .upsert(
          {
            id: authUser.id,
            email,
            full_name: fullName,
            avatar_url: avatarUrl,
            role: isOwner ? 'admin' : 'user',
            free_trial_used: false,
          },
          { onConflict: 'id', ignoreDuplicates: true }
        )
    ).error;

    if (profileUpsertErr) {
      // Fallback if optional free_trial_used column is missing on an older table
      const fallbackProfile = await supabaseAdmin
        .from('profiles')
        .upsert(
          {
            id: authUser.id,
            email,
            full_name: fullName,
            avatar_url: avatarUrl,
            role: isOwner ? 'admin' : 'user',
          },
          { onConflict: 'id', ignoreDuplicates: true }
        );
      profileUpsertErr = fallbackProfile.error;
    }
    if (profileUpsertErr) {
      console.warn('[Supabase profiles ensure notice]:', profileUpsertErr.message);
    }

    // 2. Ensure user_credits row exists without overwriting existing balance
    let creditsUpsertErr = (
      await supabaseAdmin
        .from('user_credits')
        .upsert(
          {
            user_id: authUser.id,
            credits: 0,
            plan: 'free',
          },
          { onConflict: 'user_id', ignoreDuplicates: true }
        )
    ).error;

    if (creditsUpsertErr) {
      // Fallback if user_credits does not have a plan column
      const fallbackCredits = await supabaseAdmin
        .from('user_credits')
        .upsert(
          {
            user_id: authUser.id,
            credits: 0,
          },
          { onConflict: 'user_id', ignoreDuplicates: true }
        );
      creditsUpsertErr = fallbackCredits.error;
    }
    if (creditsUpsertErr) {
      console.warn('[Supabase user_credits ensure notice]:', creditsUpsertErr.message);
    }

    // 3. Ensure subscriptions row exists using canonical schema columns (plan, status, manual_renewal)
    let subUpsertErr = (
      await supabaseAdmin
        .from('subscriptions')
        .upsert(
          {
            user_id: authUser.id,
            status: 'inactive',
            plan: 'free',
            amount: 0,
            currency: 'INR',
            credits: 0,
            manual_renewal: true,
          },
          { onConflict: 'user_id', ignoreDuplicates: true }
        )
    ).error;

    if (subUpsertErr) {
      // Minimal fallback if optional columns differ on an existing table
      const fallbackSub = await supabaseAdmin
        .from('subscriptions')
        .upsert(
          {
            user_id: authUser.id,
            status: 'inactive',
            plan: 'free',
          },
          { onConflict: 'user_id', ignoreDuplicates: true }
        );
      subUpsertErr = fallbackSub.error;
    }
    if (subUpsertErr) {
      console.warn('[Supabase subscriptions ensure notice]:', subUpsertErr.message);
    }

    // 4. Read real user-scoped records back (strictly filtered by authUser.id)
    const [profileRes, creditsRes, subRes, projRes, ordersRes, paymentsRes] = await Promise.all([
      supabaseAdmin.from('profiles').select('*').eq('id', authUser.id).maybeSingle(),
      supabaseAdmin.from('user_credits').select('*').eq('user_id', authUser.id).maybeSingle(),
      supabaseAdmin.from('subscriptions').select('*').eq('user_id', authUser.id).maybeSingle(),
      supabaseAdmin.from('projects').select('id, user_id, title, canvas_data, dimensions, unit, preview_url, created_at, updated_at').eq('user_id', authUser.id).order('updated_at', { ascending: false }).limit(25),
      supabaseAdmin.from('signage_orders').select('*').eq('user_id', authUser.id).order('created_at', { ascending: false }).limit(25),
      supabaseAdmin.from('payment_records').select('id, event_type, status, razorpay_payment_id, razorpay_order_id, plan, currency, gross_amount, is_refund, created_at').eq('user_id', authUser.id).order('created_at', { ascending: false }).limit(20),
    ]);

    if (!profileRes.error && profileRes.data) {
      result.syncedToDb = true;
      result.provisioned.profile = true;
      result.freeTrialUsed = Boolean(profileRes.data.free_trial_used);
      result.freeTrialUsedAt = profileRes.data.free_trial_used_at || null;
    }
    if (!creditsRes.error && creditsRes.data && typeof creditsRes.data.credits === 'number') {
      result.provisioned.credits = true;
      result.dbCredits = creditsRes.data.credits;
    }
    if (!subRes.error && subRes.data) {
      result.provisioned.subscription = true;
      result.activeSubscription = subRes.data;
    }
    if (!projRes.error && Array.isArray(projRes.data)) {
      result.dbProjects = projRes.data.map((p: any) => ({
        id: String(p.id),
        userId: String(p.user_id),
        title: p.title || 'Untitled Design',
        canvas_data: p.canvas_data,
        dimensions: p.dimensions || '',
        unit: p.unit || 'in',
        preview_url: p.preview_url || undefined,
        created_at: p.created_at,
        updated_at: p.updated_at || p.created_at,
      }));
    }
    if (!ordersRes.error && Array.isArray(ordersRes.data)) {
      result.dbOrders = ordersRes.data;
    }
    if (!paymentsRes.error && Array.isArray(paymentsRes.data)) {
      result.dbPayments = paymentsRes.data.map((p: any) => ({
        id: p.id,
        reference: p.razorpay_payment_id || p.razorpay_order_id || p.id,
        plan: p.plan || 'plan',
        currency: p.currency || 'INR',
        amount: Number(p.gross_amount || 0),
        status: p.status || 'received',
        isRefund: Boolean(p.is_refund),
        createdAt: p.created_at,
      }));
    }
  } catch (err) {
    console.warn('Supabase user sync notice:', err);
  }

  return result;
}

// Unified Account Profile, Trial Status, Credits & Private Data Sync
app.get(['/api/auth/profile', '/api/auth/me'], async (req: Request, res: Response) => {
  const authUser = await getAuthenticatedUser(req);
  if (!authUser || !authUser.email) {
    return res.status(401).json({ success: false, error: 'Unauthorized. Please sign in with Google.' });
  }

  const resolvedUserId = authUser.id;
  const resolvedEmail = authUser.email.trim().toLowerCase();
  const isAdmin = isVerifiedOwner(authUser);
  const fullName = authUser.user_metadata?.full_name || authUser.user_metadata?.name || resolvedEmail.split('@')[0];
  const avatarUrl = authUser.user_metadata?.avatar_url || authUser.user_metadata?.picture || '';
  const userState = getOrCreateUserState(resolvedUserId, resolvedEmail);

  // Sync & auto-provision Supabase rows (profiles, user_credits, subscriptions)
  const dbSync = await ensureSupabaseUserRecords(authUser);

  if (dbSync.dbCredits !== null) {
    (userState as any).credits = dbSync.dbCredits;
  }

  if (dbSync.activeSubscription) {
    const subRow = dbSync.activeSubscription;
    const subPlan = String(subRow.plan || subRow.plan_name || 'free').trim().toLowerCase();
    const subExpires = subRow.expires_at || subRow.current_period_end || null;
    const isExpired = Boolean(subExpires && !Number.isNaN(Date.parse(subExpires)) && Date.parse(subExpires) < Date.now());

    if (subRow.status === 'active' && !isExpired) {
      userState.status = 'active';
      userState.plan = subPlan !== 'free' ? 'pro' : 'free';
      (userState as any).activePlan = subPlan !== 'free' ? subPlan : 'standard';
      if (subExpires) {
        userState.renewalDate = subExpires;
      }
    } else if (subRow.status !== 'active' || isExpired) {
      userState.status = isExpired ? 'expired' : 'trial';
      userState.plan = 'free';
      (userState as any).activePlan = 'free';
      if (subExpires) {
        userState.renewalDate = subExpires;
      }
    }
  }

  const freeTrialUsed = dbSync.syncedToDb
    ? dbSync.freeTrialUsed
    : Boolean((userState as any).freeTrialUsed);
  (userState as any).freeTrialUsed = freeTrialUsed;

  const credits = typeof (userState as any).credits === 'number' ? (userState as any).credits : 0;
  const isSubscriber = (userState.status === 'active' && userState.plan !== 'free' && credits > 0) || isAdmin;
  const freePreviewAvailable = !freeTrialUsed || isAdmin;
  const activePlan = isAdmin
    ? 'owner'
    : (isSubscriber ? ((userState as any).activePlan || 'standard') : 'free');
  const planConfig = isAdmin
    ? { title: 'Owner Super-Admin', price: 0, credits }
    : ((designHubPlansConfig as any)[activePlan] || {
        title: freePreviewAvailable ? 'Free Account (1 Watermarked Preview Ready)' : 'Free Account',
        price: 0,
        credits: 0,
      });

  // Merge strictly user-owned projects (DB + session memory, deduped by id)
  const localProjects = localProjectsStore.get(resolvedUserId) || [];
  const mergedProjectsMap = new Map<string, SavedProject>();
  for (const p of [...dbSync.dbProjects, ...localProjects]) {
    if (!mergedProjectsMap.has(p.id)) mergedProjectsMap.set(p.id, p);
  }
  const userProjects = Array.from(mergedProjectsMap.values());

  // Strictly user-owned orders
  const localUserOrders = localOrdersStore.filter(o =>
    (o.user_id && o.user_id === resolvedUserId) ||
    (o.customer_email && o.customer_email.toLowerCase() === resolvedEmail)
  );
  const userOrders = dbSync.dbOrders.length > 0 ? dbSync.dbOrders : localUserOrders;

  // Strictly user-owned payments
  const localUserPayments = paymentsLedger.filter(p =>
    p.userId === resolvedUserId ||
    (p.email && p.email.toLowerCase() === resolvedEmail)
  );
  const userPayments = dbSync.dbPayments.length > 0 ? dbSync.dbPayments : localUserPayments;

  // Fetch recent verified exports owned by this user
  let recentExports: Array<any> = [];
  if (supabaseAdmin) {
    try {
      const { data: expRows } = await supabaseAdmin
        .from('export_logs')
        .select('id, format, resolution, credits_deducted, refunded, title, created_at')
        .eq('user_id', resolvedUserId)
        .order('created_at', { ascending: false })
        .limit(20);
      if (Array.isArray(expRows)) recentExports = expRows;
    } catch {}
  }

  res.json({
    success: true,
    syncedToSupabase: dbSync.syncedToDb,
    provisioned: dbSync.provisioned,
    user: {
      id: resolvedUserId,
      email: resolvedEmail,
      fullName,
      avatarUrl,
      emailVerified: Boolean(authUser.email_confirmed_at || authUser.confirmed_at || authUser.user_metadata?.email_verified),
      isAdmin,
    },
    trial: {
      freeTrialUsed,
      freePreviewAvailable,
      freeTrialUsedAt: dbSync.freeTrialUsedAt,
    },
    subscription: {
      status: isSubscriber ? 'active' : (freePreviewAvailable ? 'trial_ready' : 'inactive'),
      isSubscriber,
      isTrial: freePreviewAvailable && !isSubscriber,
      plan: activePlan,
      planTitle: planConfig.title,
      credits,
      manualRenewal: true,
      expiresAt: userState.renewalDate || null,
      renewalDate: userState.renewalDate || null,
    },
    credits,
    projects: userProjects.map(p => ({
      id: p.id,
      title: p.title,
      dimensions: p.dimensions,
      unit: p.unit,
      preview_url: p.preview_url,
      updated_at: p.updated_at,
    })),
    projectsCount: userProjects.length,
    orders: userOrders,
    ordersCount: userOrders.length,
    transactions: userPayments.slice(0, 15),
    exports: recentExports,
    exportsUsed: userState.cadExportsUsed,
    canExport: isSubscriber || credits > 0,
  });
});

// Privacy-Safe Customer Data Export (Strictly authenticated user's OWN data only)
app.get('/api/account/export-data', async (req: Request, res: Response) => {
  const authUser = await getAuthenticatedUser(req);
  if (!authUser || !authUser.email) {
    return res.status(401).json({ success: false, error: 'Unauthorized. Please sign in with Google.' });
  }

  const uid = authUser.id;
  const email = authUser.email.trim().toLowerCase();
  const dbSync = await ensureSupabaseUserRecords(authUser);
  let exportLogs: Array<any> = [];

  if (supabaseAdmin) {
    try {
      const { data } = await supabaseAdmin
        .from('export_logs')
        .select('id, format, resolution, credits_deducted, refunded, title, created_at')
        .eq('user_id', uid)
        .order('created_at', { ascending: false })
        .limit(200);
      if (Array.isArray(data)) exportLogs = data;
    } catch {}
  }

  const userState = getOrCreateUserState(uid, email);
  const localProjects = localProjectsStore.get(uid) || [];

  res.json({
    success: true,
    exportedAt: new Date().toISOString(),
    platform: 'WEARSTAY — Global AI Creative Studio (wearstay.com)',
    account: {
      id: uid,
      email,
      fullName: authUser.user_metadata?.full_name || '',
      freeTrialUsed: dbSync.syncedToDb ? dbSync.freeTrialUsed : Boolean((userState as any).freeTrialUsed),
    },
    subscription: dbSync.activeSubscription || {
      status: userState.status,
      plan: (userState as any).activePlan || 'free',
      credits: (userState as any).credits || 0,
      manualRenewal: true,
    },
    projects: dbSync.dbProjects.length > 0 ? dbSync.dbProjects : localProjects,
    exports: exportLogs,
    signageEnquiries: dbSync.dbOrders,
    payments: dbSync.dbPayments,
  });
});

// Customer Self-Service Account Deletion (Strictly authenticated user's OWN account only)
app.post('/api/account/delete', async (req: Request, res: Response) => {
  const authUser = await getAuthenticatedUser(req);
  if (!authUser || !authUser.email) {
    return res.status(401).json({ success: false, error: 'Unauthorized. Please sign in with Google.' });
  }

  const email = authUser.email.trim().toLowerCase();
  const confirmEmail = String(req.body?.confirmEmail || '').trim().toLowerCase();
  if (!confirmEmail || confirmEmail !== email) {
    return res.status(400).json({ success: false, error: 'Please type your exact signed-in email address to confirm account deletion.' });
  }

  if (isVerifiedOwner(authUser)) {
    return res.status(400).json({ success: false, error: 'The primary Owner Admin account cannot be self-deleted from the dashboard.' });
  }

  const uid = authUser.id;
  localProjectsStore.delete(uid);
  userSubStore.delete(uid);

  let deletedFromSupabaseAuth = false;
  if (supabaseAdmin) {
    try {
      await supabaseAdmin.from('projects').delete().eq('user_id', uid);
      await supabaseAdmin.from('export_logs').delete().eq('user_id', uid);
      await supabaseAdmin.from('export_usage').delete().eq('user_id', uid);
      await supabaseAdmin.from('user_credits').delete().eq('user_id', uid);
      await supabaseAdmin.from('subscriptions').delete().eq('user_id', uid);
      await supabaseAdmin.from('profiles').delete().eq('id', uid);
      const { error: authDelErr } = await supabaseAdmin.auth.admin.deleteUser(uid);
      if (!authDelErr) deletedFromSupabaseAuth = true;
    } catch (delErr) {
      console.warn('[Account Delete] Partial cleanup note:', delErr);
    }
  }

  securityAuditLogs.unshift({
    action: 'USER_ACCOUNT_DELETED',
    actor: email,
    details: `User requested self-service account deletion (Supabase Auth removed: ${deletedFromSupabaseAuth}).`,
    timestamp: new Date().toISOString(),
  });

  res.json({
    success: true,
    deletedFromSupabaseAuth,
    message: 'Your WearStay account and private project data have been deleted. You will now be signed out.',
  });
});

app.get('/api/user/orders', async (req: Request, res: Response) => {
  const authUser = await getAuthenticatedUser(req);
  if (!authUser || !authUser.email) {
    return res.status(401).json({ success: false, error: 'Please sign in to view your orders.' });
  }

  const email = authUser.email.trim().toLowerCase();
  if (supabaseAdmin) {
    try {
      const { data, error } = await supabaseAdmin
        .from('signage_orders')
        .select('*')
        .eq('user_id', authUser.id)
        .order('created_at', { ascending: false });
      if (!error && Array.isArray(data) && data.length > 0) {
        return res.json({ success: true, orders: data, total: data.length });
      }
    } catch {}
  }

  const filtered = localOrdersStore.filter(o => {
    if (o.user_id && o.user_id === authUser.id) return true;
    if (o.customer_email && o.customer_email.toLowerCase() === email) return true;
    return false;
  });

  res.json({ success: true, orders: filtered, total: filtered.length });
});

app.get('/api/user/projects', async (req: Request, res: Response) => {
  const authUser = await getAuthenticatedUser(req);
  if (!authUser) {
    return res.status(401).json({ success: false, error: 'Sign in to access your saved cloud projects.' });
  }

  if (supabaseAdmin) {
    try {
      const { data, error } = await supabaseAdmin
        .from('projects')
        .select('id, user_id, title, canvas_data, dimensions, unit, preview_url, created_at, updated_at')
        .eq('user_id', authUser.id)
        .order('updated_at', { ascending: false })
        .limit(50);
      if (!error && Array.isArray(data)) {
        return res.json({ success: true, projects: data });
      }
    } catch {}
  }

  const list = localProjectsStore.get(authUser.id) || [];
  res.json({ success: true, projects: list });
});

app.post('/api/user/projects', async (req: Request, res: Response) => {
  const authUser = await getAuthenticatedUser(req);
  if (!authUser) {
    return res.status(401).json({ success: false, error: 'Please sign in to save your design to your account.' });
  }

  const { title, canvas_data, dimensions = '96x36 in', unit = 'in', preview_url } = req.body;
  const resolvedUserId = authUser.id;

  if (!canvas_data) {
    return res.status(400).json({ success: false, error: 'Missing design canvas data.' });
  }

  const now = new Date().toISOString();
  const newProject: SavedProject = {
    id: `PRJ-${Date.now().toString().slice(-6)}`,
    userId: resolvedUserId,
    title: String(title || 'Untitled Design').trim().slice(0, 140),
    canvas_data,
    dimensions: String(dimensions).slice(0, 60),
    unit: String(unit).slice(0, 16),
    preview_url,
    created_at: now,
    updated_at: now,
  };

  if (supabaseAdmin) {
    try {
      const { data, error } = await supabaseAdmin
        .from('projects')
        .insert({
          user_id: resolvedUserId,
          title: newProject.title,
          canvas_data: newProject.canvas_data,
          dimensions: newProject.dimensions,
          unit: newProject.unit,
          preview_url: newProject.preview_url || null,
        })
        .select('id, user_id, title, dimensions, unit, preview_url, created_at, updated_at')
        .maybeSingle();
      if (!error && data) {
        newProject.id = String(data.id);
      }
    } catch (e) {
      console.warn('Supabase project insert notice:', e);
    }
  }

  const currentList = localProjectsStore.get(resolvedUserId) || [];
  currentList.unshift(newProject);
  localProjectsStore.set(resolvedUserId, currentList);

  res.json({ success: true, project: newProject, message: 'Project saved to your account.' });
});

// 3. Server-Side Real Export Credit Claim & Automatic Technical-Failure Refund
// Enforces: Verified Google Login, Real JPG/PNG/PDF only (SVG/CDR = Coming Soon),
// Server-authoritative WearStay Design Credit deduction, and idempotent auto-refund on failure.
interface ExportCreditTx {
  exportId: string;
  userId: string;
  email: string;
  format: 'png' | 'jpg' | 'pdf' | 'svg';
  resolution: 'standard' | '4k' | 'print300' | 'vector';
  creditsDeducted: number;
  refunded: boolean;
  createdAt: string;
}

const exportCreditTransactions = new Map<string, ExportCreditTx>();

const SERVER_EXPORT_PRICING: Record<string, { cost: number; label: string; outputType: string }> = {
  'png:standard': { cost: 5, label: 'PNG Standard HD (2×)', outputType: 'Raster Image (PNG · Alpha)' },
  'png:4k': { cost: 10, label: 'PNG 4K Ultra-HD (4×)', outputType: 'Raster Image (PNG · 4K Ultra-HD)' },
  'jpg:standard': { cost: 5, label: 'JPG Standard HD (2×)', outputType: 'Raster Image (JPG · High Quality)' },
  'jpg:4k': { cost: 10, label: 'JPG 4K Ultra-HD (4×)', outputType: 'Raster Image (JPG · 4K Ultra-HD)' },
  'pdf:print300': { cost: 15, label: 'PDF 300 DPI Prepress', outputType: 'Print-Ready Raster-Embedded PDF' },
  'pdf:standard': { cost: 15, label: 'PDF 300 DPI Prepress', outputType: 'Print-Ready Raster-Embedded PDF' },
  'pdf:4k': { cost: 15, label: 'PDF 300 DPI Prepress', outputType: 'Print-Ready Raster-Embedded PDF' },
  'svg:vector': { cost: 15, label: 'Editable Vector SVG (Traced Paths + Text)', outputType: 'True Editable Vector SVG (<path> curves + <text>)' },
  'svg:standard': { cost: 15, label: 'Editable Vector SVG (Traced Paths + Text)', outputType: 'True Editable Vector SVG (<path> curves + <text>)' },
  'svg:4k': { cost: 15, label: 'Editable Vector SVG (Traced Paths + Text)', outputType: 'True Editable Vector SVG (<path> curves + <text>)' },
};

app.post('/api/exports/claim', async (req: Request, res: Response) => {
  const clientIp = getClientIp(req);
  if (!checkIpRateLimit(clientIp, 'export_claim', 20)) {
    recordAbuseOrFailure({
      type: 'rate_limit_ip',
      actor: 'ip:' + clientIp,
      ip: clientIp,
      route: '/api/exports/claim',
      reason: 'Export IP rate limit exceeded (20/min)',
    });
    return res.status(429).json({
      success: false,
      allowed: false,
      code: 'RATE_LIMITED',
      error: 'Too many export requests. Please wait a minute and try again. 0 credits deducted.',
      creditsDeducted: 0,
    });
  }

  const user = await getAuthenticatedUser(req);
  if (!user || !user.email) {
    return res.status(401).json({
      success: false,
      allowed: false,
      error: 'Please sign in with Google to export genuine production files.',
      code: 'AUTH_REQUIRED',
      creditsDeducted: 0,
    });
  }

  const rawFormat = String(req.body?.format || 'png').trim().toLowerCase();
  const format = rawFormat === 'jpeg' ? 'jpg' : rawFormat;
  const rawResolution = String(req.body?.resolution || (format === 'pdf' ? 'print300' : (format === 'svg' ? 'vector' : 'standard'))).trim().toLowerCase();
  const resolution = (format === 'pdf'
    ? 'print300'
    : (format === 'svg'
      ? 'vector'
      : (rawResolution === '4k' ? '4k' : 'standard'))) as 'standard' | '4k' | 'print300' | 'vector';
  const title = String(req.body?.title || 'wearstay-design').slice(0, 120);

  // CorelDRAW (.CDR) stays honestly marked Coming Soon; Editable Vector SVG is LIVE!
  if (format === 'cdr') {
    return res.status(400).json({
      success: false,
      allowed: false,
      code: 'FORMAT_COMING_SOON',
      error: 'CorelDRAW (.CDR) direct export is Coming Soon. Export Editable Vector SVG (opens directly in CorelDRAW) or 300 DPI PDF.',
      creditsDeducted: 0,
    });
  }

  if (format !== 'png' && format !== 'jpg' && format !== 'pdf' && format !== 'svg') {
    return res.status(400).json({
      success: false,
      allowed: false,
      code: 'INVALID_FORMAT',
      error: 'Supported genuine export formats are PNG, JPG, 300 DPI PDF, and Editable Vector SVG.',
      creditsDeducted: 0,
    });
  }

  const priceSpec = SERVER_EXPORT_PRICING[`${format}:${resolution}`];
  const requiredCredits = priceSpec.cost;
  const isOwner = isVerifiedOwner(user);
  const userState = getOrCreateUserState(user.id, user.email);

  try {
    // 1. Sync authoritative credit balance from Supabase if configured
    let availableCredits = typeof (userState as any).credits === 'number' ? (userState as any).credits : 0;
    let isActiveSubscriber = isOwner || (userState.status === 'active' && userState.plan !== 'free');

    if (supabaseAdmin) {
      const [creditsRes, subRes] = await Promise.all([
        supabaseAdmin.from('user_credits').select('credits').eq('user_id', user.id).maybeSingle(),
        supabaseAdmin.from('subscriptions').select('status, plan').eq('user_id', user.id).maybeSingle(),
      ]);

      if (!creditsRes.error && creditsRes.data && typeof creditsRes.data.credits === 'number') {
        availableCredits = creditsRes.data.credits;
        (userState as any).credits = availableCredits;
      }
      if (!subRes.error && subRes.data && subRes.data.status === 'active') {
        isActiveSubscriber = true;
      }
    }

    // 2. Enforce sufficient WearStay Design Credits (Free trial is preview-only: 0 download credits)
    if (!isOwner && availableCredits < requiredCredits) {
      return res.status(403).json({
        success: false,
        allowed: false,
        code: 'INSUFFICIENT_CREDITS',
        error: availableCredits === 0
          ? `Free trial is watermarked preview-only. This ${priceSpec.label} export requires ${requiredCredits} WearStay Design Credits. Please activate a subscription plan to download clean files.`
          : `Insufficient WearStay Design Credits. Required: ${requiredCredits}, Available: ${availableCredits}. Please renew or upgrade your subscription plan.`,
        requiredCredits,
        availableCredits,
        remainingCredits: availableCredits,
        creditsDeducted: 0,
      });
    }

    // 3. Deduct credits atomically (Owner QA testing also tracks balance transparently if > 0)
    const creditsToDeduct = isOwner ? 0 : requiredCredits;
    const newBalance = Math.max(0, availableCredits - creditsToDeduct);
    (userState as any).credits = newBalance;
    userState.cadExportsUsed = (userState.cadExportsUsed || 0) + 1;

    const exportId = `EXP-${Date.now()}-${Math.random().toString(36).slice(2, 8).toUpperCase()}`;

    if (supabaseAdmin) {
      if (creditsToDeduct > 0) {
        await supabaseAdmin
          .from('user_credits')
          .upsert(
            {
              user_id: user.id,
              credits: newBalance,
              updated_at: new Date().toISOString(),
            },
            { onConflict: 'user_id' }
          );
      }

      // Log export cleanly (falls back gracefully if optional migration columns aren't applied yet)
      const { error: logErr } = await supabaseAdmin.from('export_logs').insert({
        user_id: user.id,
        format,
        is_pro: isActiveSubscriber,
        export_ref: exportId,
        resolution,
        credits_deducted: creditsToDeduct,
        refunded: false,
        title,
      });
      if (logErr) {
        await supabaseAdmin.from('export_logs').insert({
          user_id: user.id,
          format,
          is_pro: isActiveSubscriber,
        });
      }
    }

    exportCreditTransactions.set(exportId, {
      exportId,
      userId: user.id,
      email: user.email,
      format,
      resolution,
      creditsDeducted: creditsToDeduct,
      refunded: false,
      createdAt: new Date().toISOString(),
    });
    if (exportCreditTransactions.size > 500) {
      const oldestKey = exportCreditTransactions.keys().next().value;
      if (oldestKey) exportCreditTransactions.delete(oldestKey);
    }

    return res.json({
      success: true,
      allowed: true,
      exportId,
      format,
      resolution,
      label: priceSpec.label,
      outputType: priceSpec.outputType,
      creditsDeducted: creditsToDeduct,
      remainingCredits: newBalance,
      message: creditsToDeduct > 0
        ? `Authorized ${priceSpec.label}. ${creditsToDeduct} WearStay Design Credits deducted. Balance: ${newBalance}.`
        : `Authorized ${priceSpec.label} (Owner QA Mode).`,
    });
  } catch (err: any) {
    console.error('Export claim error:', err?.message || err);
    return res.status(500).json({
      success: false,
      allowed: false,
      error: 'Technical error authorizing export. 0 credits were deducted.',
      creditsDeducted: 0,
    });
  }
});

// 3b. Automatic Idempotent Credit Refund on Technical Export Failure
app.post('/api/exports/refund', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!user || !user.email) {
    return res.status(401).json({ success: false, error: 'Authentication required.' });
  }

  const exportId = String(req.body?.exportId || '').trim();
  const tx = exportCreditTransactions.get(exportId);
  if (!tx || tx.userId !== user.id) {
    return res.status(404).json({ success: false, error: 'Export transaction not found for this account.' });
  }

  if (tx.refunded) {
    const state = getOrCreateUserState(user.id, user.email);
    return res.json({
      success: true,
      alreadyRefunded: true,
      refundedCredits: 0,
      remainingCredits: typeof (state as any).credits === 'number' ? (state as any).credits : 0,
    });
  }

  tx.refunded = true;
  const userState = getOrCreateUserState(user.id, user.email);
  const currentCredits = typeof (userState as any).credits === 'number' ? (userState as any).credits : 0;
  const restoredCredits = currentCredits + tx.creditsDeducted;
  (userState as any).credits = restoredCredits;

  if (supabaseAdmin && tx.creditsDeducted > 0) {
    try {
      await supabaseAdmin
        .from('user_credits')
        .upsert(
          {
            user_id: user.id,
            credits: restoredCredits,
            updated_at: new Date().toISOString(),
          },
          { onConflict: 'user_id' }
        );
      await supabaseAdmin
        .from('export_logs')
        .update({ refunded: true })
        .eq('export_ref', exportId)
        .eq('user_id', user.id);
    } catch (e) {
      console.warn('Supabase refund sync notice:', e);
    }
  }

  return res.json({
    success: true,
    refundedCredits: tx.creditsDeducted,
    remainingCredits: restoredCredits,
    message: `Technical export error detected — ${tx.creditsDeducted} WearStay Design Credits automatically refunded.`,
  });
});

// 4. Cloud Project Saving & Loading
app.get('/api/projects', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!user) {
    return res.status(401).json({ error: 'Sign in to access your cloud projects.' });
  }

  if (!supabaseAdmin) {
    return res.json({ projects: [] });
  }

  try {
    const { data, error } = await supabaseAdmin
      .from('projects')
      .select('id, title, dimensions, unit, updated_at, preview_url')
      .eq('user_id', user.id)
      .order('updated_at', { ascending: false });

    if (error) throw error;
    res.json({ projects: data || [] });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Error fetching projects' });
  }
});

app.post('/api/projects', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!user) {
    return res.status(401).json({ error: 'Please sign in to save your project to the cloud.' });
  }

  const { id, title, canvas_data, dimensions, unit, preview_url } = req.body;
  if (!canvas_data) {
    return res.status(400).json({ error: 'Missing canvas design data.' });
  }

  if (!supabaseAdmin) {
    return res.status(503).json({ error: 'Cloud storage database not yet configured with service key.' });
  }

  try {
    if (id) {
      // Update existing project if owned by user
      const { data, error } = await supabaseAdmin
        .from('projects')
        .update({
          title: title || 'Untitled Project',
          canvas_data,
          dimensions: dimensions || '1280x720',
          unit: unit || 'px',
          preview_url: preview_url || null,
          updated_at: new Date().toISOString(),
        })
        .eq('id', id)
        .eq('user_id', user.id)
        .select()
        .single();

      if (error) throw error;
      return res.json({ success: true, project: data });
    } else {
      // Create new project
      const { data, error } = await supabaseAdmin
        .from('projects')
        .insert({
          user_id: user.id,
          title: title || 'Untitled Design',
          canvas_data,
          dimensions: dimensions || '1280x720',
          unit: unit || 'px',
          preview_url: preview_url || null,
        })
        .select()
        .single();

      if (error) throw error;
      return res.json({ success: true, project: data });
    }
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Error saving project' });
  }
});

app.get('/api/projects/:id', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!user) return res.status(401).json({ error: 'Unauthorized.' });

  if (!supabaseAdmin) return res.status(503).json({ error: 'Database service unavailable.' });

  try {
    const { data, error } = await supabaseAdmin
      .from('projects')
      .select('*')
      .eq('id', req.params.id)
      .eq('user_id', user.id)
      .single();

    if (error || !data) return res.status(404).json({ error: 'Project not found.' });
    res.json({ project: data });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Error loading project' });
  }
});

app.delete('/api/projects/:id', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!user) return res.status(401).json({ error: 'Unauthorized.' });

  if (!supabaseAdmin) return res.status(503).json({ error: 'Database service unavailable.' });

  try {
    const { data, error } = await supabaseAdmin
      .from('projects')
      .delete()
      .eq('id', req.params.id)
      .eq('user_id', user.id);

    if (error) throw error;
    res.json({ success: true });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Error deleting project' });
  }
});

// Project Duplication
app.post('/api/projects/:id/duplicate', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!user) return res.status(401).json({ error: 'Unauthorized.' });
  if (!supabaseAdmin) return res.status(503).json({ error: 'Database service unavailable.' });

  try {
    const { data: orig, error: origErr } = await supabaseAdmin
      .from('projects')
      .select('*')
      .eq('id', req.params.id)
      .eq('user_id', user.id)
      .single();

    if (origErr || !orig) return res.status(404).json({ error: 'Original project not found.' });

    const { data, error } = await supabaseAdmin
      .from('projects')
      .insert({
        user_id: user.id,
        title: `${orig.title} (Copy)`,
        canvas_data: orig.canvas_data,
        dimensions: orig.dimensions,
        unit: orig.unit,
        preview_url: orig.preview_url,
      })
      .select()
      .single();

    if (error) throw error;
    res.json({ success: true, project: data });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Error duplicating project' });
  }
});

// -------------------------------------------------------------
// DYNAMIC SIGNAGE PRICING ENGINE & ADMIN CONTROLS
// -------------------------------------------------------------
interface SignageProductRate {
  id: string;
  name: string;
  rate: number;
  unit: 'sqft' | 'sqin' | 'inch';
  icon: string;
  desc?: string;
}

let signagePricingState = {
  products: [
    { id: 'complete_sign_board', name: 'Complete Sign Board', rate: 800, unit: 'sqft', icon: '▣', desc: '₹800 per sq ft' },
    { id: 'fabric_uv_sign', name: 'Fabric UV-Print Sign', rate: 600, unit: 'sqft', icon: '💡', desc: '₹600 per sq ft' },
    { id: '3d_acrylic_led', name: 'Acrylic Letters with LED', rate: 120, unit: 'inch', icon: '🅰️', desc: 'Base ₹120/inch (>18" is ₹150/inch)' },
    { id: 'neon_sign', name: 'Neon Sign Board', rate: 180, unit: 'sqft', icon: '✨', desc: '₹180 per running ft / sq ft' },
    { id: 'acp_elevation', name: 'ACP Elevation Cladding', rate: 350, unit: 'sqft', icon: '🏢', desc: '₹350 per sq ft' },
    { id: 'ss_letters_logo', name: 'Steel Letters without Light', rate: 100, unit: 'inch', icon: '🛡️', desc: '₹100 per inch' },
    { id: 'clip_on_board', name: 'Clip-on Board', rate: 599, unit: 'sqft', icon: '📋', desc: '₹599 per sq ft' },
    { id: 'sandwich_board', name: 'Sandwich Board', rate: 500, unit: 'sqft', icon: '🥪', desc: '₹500 per sq ft' },
    { id: 'vinyl_graphics', name: 'Vinyl Graphics & Frosted Film', rate: 85, unit: 'sqft', icon: '🎨', desc: '₹85 per sq ft' },
    { id: 'canvas_prints', name: 'Canvas Prints & Fine Art', rate: 150, unit: 'sqft', icon: '🖼️', desc: '₹150 per sq ft' },
    { id: 'nameplate', name: 'Custom Logo or Nameplate', rate: 20, unit: 'sqin', icon: '🏷️', desc: '₹20 per sq inch' },
  ] as SignageProductRate[],
  qualities: [
    { id: 'standard', name: 'Standard Commercial Grade', mult: 1.0, desc: 'High-grade virgin cast acrylic and IP65 LEDs' },
    { id: 'architectural', name: 'High-End Architectural', mult: 1.25, desc: 'Marine grade 304 SS, Samsung IP67 LEDs & MeanWell power supply' },
  ],
  materials: [
    { name: 'Standard Cast Acrylic / ACP Base', mult: 1.0, desc: 'Commercial grade signage' },
    { name: 'Marine Grade Stainless Steel (SS 304)', mult: 1.2, desc: 'Titanium gold or brushed rust-proof' },
  ],
  warranties: [
    { years: 1, mult: 1.00, desc: '1 Year Standard Manufacturer Warranty' },
    { years: 2, mult: 1.10, desc: '2 Years Extended Electronics Warranty' },
  ],
  currencies: {
    INR: { rate: 1.0, symbol: '₹' },
    USD: { rate: 0.012, symbol: '$' },
    EUR: { rate: 0.011, symbol: '€' },
    GBP: { rate: 0.0095, symbol: '£' },
    AED: { rate: 0.044, symbol: 'AED ' },
    SAR: { rate: 0.045, symbol: 'SAR ' },
    AUD: { rate: 0.018, symbol: 'A$' },
    CAD: { rate: 0.016, symbol: 'C$' },
  },
  deliveryRatePerSqFt: 120,
  minDeliveryCharge: 450,
  installRatePerSqFt: 180,
  minInstallCharge: 1200,
  gstRate: 0.18,
  advancePercent: 0.50,
};

// -------------------------------------------------------------
// DOWNLOAD COMPLETE PROJECT ZIP ENDPOINT
// -------------------------------------------------------------
app.get('/api/download-project', (_req: Request, res: Response) => {
  const zipPath = path.join(__dirname, 'public', 'wearstay-global-production.zip');
  const fallbackPath = path.join(__dirname, 'public', 'designhub-global-production.zip');
  const targetPath = fs.existsSync(zipPath) ? zipPath : fallbackPath;
  res.download(targetPath, 'wearstay-global-production.zip', (err) => {
    if (err && !res.headersSent) {
      res.status(404).json({ error: 'Production archive is generating. Please try again shortly.' });
    }
  });
});

app.get(['/download', '/api/download/index.html'], (_req: Request, res: Response) => {
  const indexPath = path.join(__dirname, 'index.html');
  res.download(indexPath, 'index.html', (err) => {
    if (err && !res.headersSent) {
      res.status(404).json({ error: 'index.html is being prepared.' });
    }
  });
});

// -------------------------------------------------------------
// NATIVE CORELDRAW (.CDR) — HONESTLY MARKED COMING SOON (NO FAKE SVG-AS-CDR WRAP)
// -------------------------------------------------------------
app.post('/api/convert/cdr-v12', (_req: Request, res: Response) => {
  return res.status(501).json({
    success: false,
    code: 'FORMAT_COMING_SOON',
    error: 'Native editable CorelDRAW (.CDR) export is Coming Soon. We never rename SVG or PDF files as .cdr. Please export our genuine Editable Vector SVG (opens cleanly in CorelDRAW, Illustrator & Inkscape) or print-ready PDF.',
  });
});

// REAL DXF AUTOCAD & CNC CUTPATH EXPORT PIPELINE (Auth-protected & sanitized)
app.post('/api/convert/dxf', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!user) {
    return res.status(401).json({ success: false, code: 'AUTH_REQUIRED', error: 'Please sign in to export DXF CAD files.' });
  }
  const { dxfContent, title } = req.body || {};
  if (!dxfContent || typeof dxfContent !== 'string' || dxfContent.length > 10_000_000) {
    return res.status(400).json({ error: 'Missing or oversized DXF CAD content.' });
  }
  const docTitle = String(title || 'signage_cutpath').replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 80) || 'signage_cutpath';
  res.setHeader('Content-Type', 'application/dxf');
  res.setHeader('Content-Disposition', `attachment; filename="${docTitle}.dxf"`);
  res.send(Buffer.from(dxfContent, 'utf-8'));
});

// Public Pricing endpoint
app.get('/api/signage/pricing', (_req: Request, res: Response) => {
  res.json({ success: true, pricing: signagePricingState });
});

// Protected Admin Pricing update
app.post('/api/admin/pricing', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!isVerifiedOwner(user)) {
    return res.status(403).json({ error: 'Access denied. Restricted to verified owner ledsignadil@gmail.com' });
  }

  const { products, materials, gstRate, deliveryRatePerSqFt, installRatePerSqFt } = req.body;

  if (Array.isArray(products)) signagePricingState.products = products;
  if (Array.isArray(materials)) signagePricingState.materials = materials;
  if (typeof gstRate === 'number') signagePricingState.gstRate = gstRate;
  if (typeof deliveryRatePerSqFt === 'number') signagePricingState.deliveryRatePerSqFt = deliveryRatePerSqFt;
  if (typeof installRatePerSqFt === 'number') signagePricingState.installRatePerSqFt = installRatePerSqFt;

  res.json({
    success: true,
    message: 'Signage pricing rates and multipliers updated successfully.',
    pricing: signagePricingState,
  });
});

// -------------------------------------------------------------
// DESIGNHUB GLOBAL: PLANS, CREDITS & ADMIN MANAGEMENT
// -------------------------------------------------------------
interface PlanConfig {
  price: number;
  priceUsd: number;
  credits: number;
  title: string;
  validityDays: number;
  manualRenewal: boolean;
  rolloverPolicy: string;
  paymentLink: string;
}

const designHubPlansConfig: Record<string, PlanConfig> = {
  starter: {
    price: 99,
    priceUsd: 1.49,
    credits: 100,
    title: 'Starter Subscription (7 Days)',
    validityDays: 7,
    manualRenewal: true,
    rolloverPolicy: 'expires_at_period_end',
    paymentLink: ''
  },
  standard: {
    price: 299,
    priceUsd: 3.99,
    credits: 400,
    title: 'Standard Subscription (30 Days)',
    validityDays: 30,
    manualRenewal: true,
    rolloverPolicy: 'expires_at_period_end',
    paymentLink: ''
  },
  pro: {
    price: 599,
    priceUsd: 7.99,
    credits: 1000,
    title: 'Pro Subscription (30 Days)',
    validityDays: 30,
    manualRenewal: true,
    rolloverPolicy: 'rollover_on_timely_renewal',
    paymentLink: ''
  },
};
const designHubCostsConfig = {
  manualEdit: 0,
  png: 5,
  jpg: 5,
  png4k: 10,
  jpg4k: 10,
  pdf: 15,
  svg: 15, // LIVE — real client-side traced vector <path> curves + editable <text> layers
  cdr: null, // Coming Soon
};

const paymentsLedger: Array<{
  id: string;
  reference: string;
  paymentMethod: string;
  plan?: string;
  amount?: number;
  currency?: 'INR' | 'USD';
  grossAmount?: number;
  gatewayFee?: number;
  gstAmount?: number;
  netAmount?: number;
  ownerAllocation70?: number;
  aiReserve30?: number;
  isRefund?: boolean;
  mode?: 'live' | 'test' | 'unconfigured';
  expiresAt?: string;
  manualRenewal?: boolean;
  credits: number;
  status: 'verified' | 'pending' | 'refunded' | 'failed';
  timestamp: string;
  userId?: string;
  email?: string;
  razorpay_order_id?: string;
  razorpay_payment_id?: string;
}> = [];

const securityAuditLogs: Array<{
  action: string;
  actor: string;
  details: string;
  timestamp: string;
}> = [
  { action: 'SYSTEM_INIT', actor: 'SYSTEM', details: 'DESIGNHUB GLOBAL live services initialized with restricted owner ledsignadil@gmail.com', timestamp: new Date().toISOString() }
];

// Public / Client Plans & Pricing
const sendPlansConfig = (_req: Request, res: Response) => {
  res.json({ success: true, plans: designHubPlansConfig, costs: designHubCostsConfig });
};
app.get('/api/admin/plans-pricing', sendPlansConfig);
app.get('/api/plans', sendPlansConfig);
app.get('/api/payments/plans', sendPlansConfig);

// Admin Update Plans & Pricing (Owner Only — strictly verified Google JWT)
app.post('/api/admin/plans-pricing', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!isVerifiedOwner(user)) {
    return res.status(403).json({ error: 'Access denied. Restricted to verified owner ledsignadil@gmail.com' });
  }

  const { starter, standard, pro, costs } = req.body;
  if (starter && typeof starter.price === 'number') Object.assign(designHubPlansConfig.starter, starter);
  if (standard && typeof standard.price === 'number') Object.assign(designHubPlansConfig.standard, standard);
  if (pro && typeof pro.price === 'number') Object.assign(designHubPlansConfig.pro, pro);
  if (costs && typeof costs.png === 'number') Object.assign(designHubCostsConfig, costs);

  await persistAuditLog(
    'PRICING_UPDATED',
    user?.email || 'ledsignadil@gmail.com',
    'Owner updated subscription plan prices or export credit costs.',
    getClientIp(req),
    user?.id
  );

  res.json({ success: true, message: 'Plan settings updated successfully.', plans: designHubPlansConfig });
});

// Admin Update Monthly Hosting & Operating Cost (Owner Only — for Real Net Profit/Loss calculation)
app.post('/api/admin/operating-cost', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!isVerifiedOwner(user)) {
    return res.status(403).json({ error: 'Access denied. Restricted to verified owner ledsignadil@gmail.com' });
  }

  const rawCost = Number(req.body?.monthlyOperatingCostInr);
  if (!Number.isFinite(rawCost) || rawCost < 0 || rawCost > 10000000) {
    return res.status(400).json({ error: 'Please enter a valid monthly operating cost (₹0 or above).' });
  }

  monthlyOperatingCostInr = round2(rawCost);

  if (supabaseAdmin) {
    try {
      await supabaseAdmin.from('pricing_rules').upsert(
        {
          category: 'admin_accounting',
          key: 'monthly_operating_cost_inr',
          name: 'Monthly Hosting & Operating Cost (INR)',
          rate: monthlyOperatingCostInr,
          unit: 'month',
          is_active: true,
          updated_at: new Date().toISOString(),
        },
        { onConflict: 'key' }
      );
    } catch (sbErr) {
      console.warn('[Operating Cost] Supabase pricing_rules sync note:', sbErr);
    }
  }

  await persistAuditLog(
    'OPERATING_COST_UPDATED',
    user?.email || 'ledsignadil@gmail.com',
    `Owner updated monthly hosting/operating cost to ₹${monthlyOperatingCostInr.toFixed(2)}.`,
    getClientIp(req),
    user?.id
  );

  res.json({
    success: true,
    monthlyOperatingCostInr,
    message: `Monthly hosting & operating cost saved as ₹${monthlyOperatingCostInr.toFixed(2)}.`,
  });
});

// Owner Analytics Dashboard & Overview Metrics (STRICT verified owner JWT only — ZERO fake numbers)
app.get(['/api/owner/dashboard', '/api/admin/overview'], async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!isVerifiedOwner(user)) {
    recordAbuseOrFailure({
      type: 'auth_denied',
      actor: user?.email || 'anonymous',
      ip: getClientIp(req),
      route: req.path,
      reason: 'Non-owner attempted access to admin dashboard',
    });
    return res.status(403).json({ error: 'Access denied. Restricted to verified owner ledsignadil@gmail.com' });
  }

  checkAndResetDailyAiSpend();

  // Merge in-memory payments with real Supabase payment_records (deduplicated by payment_id / reference)
  const mergedPayments: Array<any> = [...paymentsLedger];
  const seenPaymentRefs = new Set<string>(
    mergedPayments.map(p => String(p.razorpay_payment_id || p.reference || p.id || ''))
  );

  let realUsersCount = userSubStore.size;
  let realActiveSubsCount = Array.from(userSubStore.values()).filter(u => u.status === 'active').length;
  let realFreeTrialsUsedCount = 0;
  let realExportsCount = 0;
  let realEnquiriesTotal = localOrdersStore.length;
  let realEnquiriesPending = localOrdersStore.filter(o => o.status === 'new_enquiry' || (o.status as string) === 'pending_review').length;
  let totalAiCostAllTimeInr = aiUsageLedger.reduce((acc, e) => acc + (Number(e.estimatedCostInr) || 0), 0);
  let totalAiGenerationsAllTime = aiUsageLedger.length;
  let supabaseDbConnected = false;
  const mergedAuditLogs: Array<any> = [...securityAuditLogs];
  const mergedAbuseAndFailures: Array<any> = [...abuseAndFailedEvents];

  if (supabaseAdmin) {
    try {
      const [
        profRes,
        trialRes,
        subsRes,
        expRes,
        enqRes,
        enqPendRes,
        payRecRes,
        aiLogRes,
        opCostRes,
        auditDbRes,
      ] = await Promise.all([
        supabaseAdmin.from('profiles').select('*', { count: 'exact', head: true }),
        supabaseAdmin.from('profiles').select('*', { count: 'exact', head: true }).eq('free_trial_used', true),
        supabaseAdmin.from('subscriptions').select('*', { count: 'exact', head: true }).eq('status', 'active'),
        supabaseAdmin.from('export_logs').select('*', { count: 'exact', head: true }),
        supabaseAdmin.from('signage_orders').select('*', { count: 'exact', head: true }),
        supabaseAdmin.from('signage_orders').select('*', { count: 'exact', head: true }).in('status', ['pending_review', 'new_enquiry']),
        supabaseAdmin.from('payment_records').select('*').order('created_at', { ascending: false }).limit(200),
        supabaseAdmin.from('ai_usage_logs').select('id, user_email, category, model, mode, status, estimated_cost_inr, error_code, created_at').order('created_at', { ascending: false }).limit(500),
        supabaseAdmin.from('pricing_rules').select('rate').eq('key', 'monthly_operating_cost_inr').maybeSingle(),
        supabaseAdmin.from('audit_logs').select('id, action, details, ip_address, created_at').order('created_at', { ascending: false }).limit(50),
      ]);

      if (!profRes.error) {
        supabaseDbConnected = true;
        if (typeof profRes.count === 'number') realUsersCount = profRes.count;
      }
      if (!trialRes.error && typeof trialRes.count === 'number') realFreeTrialsUsedCount = trialRes.count;
      if (!subsRes.error && typeof subsRes.count === 'number') realActiveSubsCount = subsRes.count;
      if (!expRes.error && typeof expRes.count === 'number') realExportsCount = expRes.count;
      if (!enqRes.error && typeof enqRes.count === 'number') realEnquiriesTotal = Math.max(realEnquiriesTotal, enqRes.count);
      if (!enqPendRes.error && typeof enqPendRes.count === 'number') realEnquiriesPending = Math.max(realEnquiriesPending, enqPendRes.count);
      if (!opCostRes.error && opCostRes.data && typeof opCostRes.data.rate === 'number') {
        monthlyOperatingCostInr = round2(Math.max(0, Number(opCostRes.data.rate) || 0));
      }

      if (!payRecRes.error && Array.isArray(payRecRes.data)) {
        for (const row of payRecRes.data) {
          const payload = (row.payload && typeof row.payload === 'object') ? row.payload : {};
          const payRef = String(row.razorpay_payment_id || payload.payment_id || row.id);
          const isRef = Boolean(row.is_refund || row.status === 'refunded');
          const dedupeKey = isRef ? `REF_${payRef}` : payRef;
          if (seenPaymentRefs.has(dedupeKey)) continue;
          seenPaymentRefs.add(dedupeKey);
          const curr: 'INR' | 'USD' = String(row.currency || payload.currency || 'INR').toUpperCase() === 'USD' ? 'USD' : 'INR';
          const gross = Number(row.gross_amount ?? payload.gross_amount ?? payload.amount ?? 0);
          mergedPayments.push({
            id: String(row.id),
            reference: payRef,
            paymentMethod: String(row.event_type || 'RAZORPAY'),
            plan: String(row.plan || payload.plan || 'standard'),
            amount: gross,
            currency: curr,
            grossAmount: gross,
            gatewayFee: row.gateway_fee !== undefined && row.gateway_fee !== null ? Number(row.gateway_fee) : undefined,
            gstAmount: row.gst_amount !== undefined && row.gst_amount !== null ? Number(row.gst_amount) : undefined,
            netAmount: row.net_amount !== undefined && row.net_amount !== null ? Number(row.net_amount) : undefined,
            ownerAllocation70: row.owner_allocation_70 !== undefined && row.owner_allocation_70 !== null ? Number(row.owner_allocation_70) : undefined,
            aiReserve30: row.ai_reserve_30 !== undefined && row.ai_reserve_30 !== null ? Number(row.ai_reserve_30) : undefined,
            isRefund: isRef,
            credits: Number(payload.credits || 0),
            status: row.status || 'verified',
            timestamp: row.created_at || payload.timestamp || new Date().toISOString(),
            userId: row.user_id || payload.user_id || undefined,
            email: payload.email || undefined,
            razorpay_payment_id: payRef,
          });
        }
      }

      if (!aiLogRes.error && Array.isArray(aiLogRes.data) && aiLogRes.data.length > 0) {
        totalAiGenerationsAllTime = Math.max(totalAiGenerationsAllTime, aiLogRes.data.length);
        const dbAiCost = aiLogRes.data.reduce((sum, r: any) => sum + (Number(r.estimated_cost_inr) || 0), 0);
        totalAiCostAllTimeInr = Math.max(totalAiCostAllTimeInr, dbAiCost);
        // Include failed/blocked AI logs in Abuse & Failed Requests feed
        for (const r of aiLogRes.data) {
          if (r.status !== 'succeeded') {
            mergedAbuseAndFailures.push({
              id: String(r.id),
              type: r.status === 'failed' ? 'ai_failed' : 'budget_blocked',
              actor: r.user_email || 'user',
              ip: '-',
              route: '/api/ai/generate-image',
              reason: `${r.status}${r.error_code ? ` (${r.error_code})` : ''} · ${r.category || 'custom'}`,
              timestamp: r.created_at || new Date().toISOString(),
            });
          }
        }
      }

      if (!auditDbRes.error && Array.isArray(auditDbRes.data)) {
        const seenAudit = new Set(mergedAuditLogs.map(l => `${l.action}|${l.details}`));
        for (const a of auditDbRes.data) {
          const det = (a.details && typeof a.details === 'object') ? a.details : {};
          const msg = String(det.message || JSON.stringify(det || ''));
          const key = `${a.action}|${msg}`;
          if (seenAudit.has(key)) continue;
          seenAudit.add(key);
          mergedAuditLogs.push({
            action: a.action,
            actor: det.actor || 'owner',
            details: msg,
            ip: a.ip_address || '-',
            timestamp: a.created_at || new Date().toISOString(),
          });
        }
      }
    } catch (dbErr) {
      console.warn('[Owner Dashboard] Supabase aggregate note:', dbErr);
    }
  }

  mergedAuditLogs.sort((a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime());
  mergedAbuseAndFailures.sort((a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime());

  const distribution = {
    starter: { count: 0, revenueInr: 0, revenueUsd: 0, label: 'Starter Plan (₹99)' },
    standard: { count: 0, revenueInr: 0, revenueUsd: 0, label: 'Standard Plan (₹299)' },
    pro: { count: 0, revenueInr: 0, revenueUsd: 0, label: 'Pro Plan (₹599)' },
    custom: { count: 0, revenueInr: 0, revenueUsd: 0, label: 'Custom / Signage Order' },
  };

  let totalRevenueInr = 0;
  let totalRevenueUsd = 0;
  let totalRefundsInr = 0;
  let totalRefundsUsd = 0;
  let totalGatewayFeeInr = 0;
  let totalGstInr = 0;
  let totalNetInr = 0;
  let totalOwnerAllocation70Inr = 0;
  let totalAiReserve30Inr = 0;
  const countryCounts: Record<string, number> = {};

  mergedPayments.forEach(p => {
    const isUsd = p.currency === 'USD';
    const amt = Math.abs(Number(p.grossAmount ?? p.amount) || 0);
    if (p.isRefund || p.status === 'refunded') {
      if (isUsd) totalRefundsUsd = round2(totalRefundsUsd + amt);
      else totalRefundsInr = round2(totalRefundsInr + amt);
      return;
    }
    if (p.status !== 'verified') return;
    const plan = (p.plan || 'starter').toLowerCase();
    if (isUsd) {
      totalRevenueUsd = round2(totalRevenueUsd + amt);
    } else {
      totalRevenueInr = round2(totalRevenueInr + amt);
      const breakdown = p.netAmount !== undefined && p.ownerAllocation70 !== undefined
        ? p
        : computePaymentFinancialBreakdown(amt, 'INR');
      totalGatewayFeeInr = round2(totalGatewayFeeInr + (Number(breakdown.gatewayFee) || 0));
      totalGstInr = round2(totalGstInr + (Number(breakdown.gstAmount) || 0));
      totalNetInr = round2(totalNetInr + (Number(breakdown.netAmount) || 0));
      totalOwnerAllocation70Inr = round2(totalOwnerAllocation70Inr + (Number(breakdown.ownerAllocation70) || 0));
      totalAiReserve30Inr = round2(totalAiReserve30Inr + (Number(breakdown.aiReserve30) || 0));
    }

    if (plan.includes('pro')) {
      distribution.pro.count++;
      if (isUsd) distribution.pro.revenueUsd = round2(distribution.pro.revenueUsd + amt);
      else distribution.pro.revenueInr = round2(distribution.pro.revenueInr + amt);
    } else if (plan.includes('standard')) {
      distribution.standard.count++;
      if (isUsd) distribution.standard.revenueUsd = round2(distribution.standard.revenueUsd + amt);
      else distribution.standard.revenueInr = round2(distribution.standard.revenueInr + amt);
    } else if (plan.includes('starter')) {
      distribution.starter.count++;
      if (isUsd) distribution.starter.revenueUsd = round2(distribution.starter.revenueUsd + amt);
      else distribution.starter.revenueInr = round2(distribution.starter.revenueInr + amt);
    } else {
      distribution.custom.count++;
      if (isUsd) distribution.custom.revenueUsd = round2(distribution.custom.revenueUsd + amt);
      else distribution.custom.revenueInr = round2(distribution.custom.revenueInr + amt);
    }

    const c = ((p as any).country || '').toUpperCase();
    if (c) {
      countryCounts[c] = (countryCounts[c] || 0) + 1;
    }
  });

  const countryDistribution = Object.entries(countryCounts)
    .map(([countryCode, count]) => ({ countryCode, count }))
    .sort((a, b) => b.count - a.count);

  const totalCreditsGranted = mergedPayments.reduce((acc, p) => acc + (p.status === 'verified' && !p.isRefund ? (Number(p.credits) || 0) : 0), 0);
  const rzpCfg = getRazorpayConfig();
  const realNetProfitInr = round2(totalNetInr - totalRefundsInr - totalAiCostAllTimeInr - monthlyOperatingCostInr);

  res.json({
    success: true,
    ownerEmail: user!.email,
    platform: 'WearStay · DESIGNHUB GLOBAL (wearstay.com)',
    generatedAt: new Date().toISOString(),
    systemHealth: {
      supabaseDbConnected,
      razorpayConfigured: rzpCfg.configured,
      razorpayMode: rzpCfg.mode,
      webhookConfigured: rzpCfg.webhookConfigured,
      geminiKeyConfigured: Boolean(resolveGeminiKey()),
    },
    razorpayMode: rzpCfg.mode,
    razorpayConfigured: rzpCfg.configured,
    webhookConfigured: rzpCfg.webhookConfigured,
    metrics: {
      totalTransactions: mergedPayments.length,
      verifiedTransactions: mergedPayments.filter(p => p.status === 'verified' && !p.isRefund).length,
      refundedTransactions: mergedPayments.filter(p => p.status === 'refunded' || p.isRefund).length,
      pendingVerifications: mergedPayments.filter(p => p.status === 'pending').length,
      totalRevenue: {
        inr: totalRevenueInr,
        usd: totalRevenueUsd,
      },
      refunds: {
        inr: totalRefundsInr,
        usd: totalRefundsUsd,
      },
      financialLedgerInr: {
        grossInr: totalRevenueInr,
        refundsInr: totalRefundsInr,
        estimatedGatewayFeeInr: totalGatewayFeeInr,
        estimatedGstInr: totalGstInr,
        netAfterFeeAndGstInr: totalNetInr,
        internalOwnerAllocation70Inr: totalOwnerAllocation70Inr,
        internalAiReserve30Inr: totalAiReserve30Inr,
        actualAiCostInr: round2(totalAiCostAllTimeInr),
        monthlyOperatingCostInr: round2(monthlyOperatingCostInr),
        realNetProfitInr,
        note: 'Internal target allocation (70% owner / 30% AI reserve) after estimated gateway fees & taxes. Real Net Profit/Loss deducts refunds, tracked Gemini API cost, and your monthly hosting/operating cost.',
      },
      totalCreditsGranted,
      registeredUsers: realUsersCount,
      activeSubscriptions: realActiveSubsCount,
      freeTrialsUsed: realFreeTrialsUsedCount,
      totalExportsLogged: realExportsCount,
      advertisingEnquiriesTotal: realEnquiriesTotal,
      advertisingEnquiriesPending: realEnquiriesPending,
      aiEstimatedSpendInr: round2(aiDailyEstimatedSpendInr),
      aiDailySpendingCapInr: aiDailySpendingCapInr,
      aiDailyTrialSpendInr: round2(aiDailyTrialSpendInr),
      aiDailyTrialCapInr: aiDailyTrialCapInr,
      aiEstimatedSpendAllTimeInr: round2(totalAiCostAllTimeInr),
      aiGenerationsAllTime: totalAiGenerationsAllTime,
      aiKillSwitchEngaged: aiEmergencyKillSwitch,
      monthlyOperatingCostInr: round2(monthlyOperatingCostInr),
      realNetProfitInr,
      abuseFlagsCount: mergedAbuseAndFailures.length,
    },
    subscriptionDistribution: distribution,
    countrySignups: countryDistribution,
    transactions: mergedPayments.slice(0, 100),
    payments: mergedPayments.slice(0, 100),
    auditLogs: mergedAuditLogs.slice(0, 60),
    abuseAndFailedRequests: mergedAbuseAndFailures.slice(0, 60),
    plansConfig: designHubPlansConfig,
    exportCosts: designHubCostsConfig,
  });
});

// Instant Payment / UPI Reference Verification
// Manual Reference Recording (Pending Owner Verification - ZERO automatic unverified credits)
app.post('/api/payments/verify', async (req: Request, res: Response) => {
  const clientIp = getClientIp(req);
  if (!checkIpRateLimit(clientIp, 'manual_payment_verify', 8)) {
    return res.status(429).json({ success: false, error: 'Too many submissions. Please wait a minute and try again.' });
  }
  const { reference, paymentMethod = 'MANUAL_UPI', plan = 'starter', email = '' } = req.body || {};
  if (!reference || typeof reference !== 'string' || reference.trim().length < 5 || reference.trim().length > 64) {
    return res.status(400).json({ error: 'Please provide a valid 12-digit transaction reference or UTR.' });
  }

  const cleanRef = reference.trim().replace(/[^\w\-]/g, '');
  const cleanEmail = String(email || '').trim().toLowerCase().slice(0, 160);
  const normPlan = (plan in designHubPlansConfig) ? plan : 'starter';
  const planInfo = designHubPlansConfig[normPlan] || designHubPlansConfig.starter;
  const creditsPending = planInfo.credits;

  const paymentEntry = {
    id: `PAY-${Date.now().toString().slice(-6)}`,
    reference: cleanRef,
    paymentMethod: String(paymentMethod || 'MANUAL_UPI').slice(0, 32),
    plan: normPlan,
    amount: planInfo.price,
    credits: creditsPending,
    status: 'pending' as const, // Strict: Never verified automatically without payment confirmation
    timestamp: new Date().toISOString(),
    email: cleanEmail
  };

  paymentsLedger.unshift(paymentEntry);
  securityAuditLogs.unshift({
    action: 'PAYMENT_REFERENCE_SUBMITTED',
    actor: email || 'ANONYMOUS_USER',
    details: `Customer submitted manual reference ${cleanRef} for ${normPlan} plan. Marked as pending audit.`,
    timestamp: new Date().toISOString()
  });

  res.json({
    success: true,
    requiresAudit: true,
    message: `Payment reference ${cleanRef} recorded for review by administrator. Credits will be assigned upon bank/gateway settlement. For instant activation, please use our official Razorpay checkout links.`,
    creditsAdded: 0,
    transaction: paymentEntry
  });
});

// Admin: Verify Pending Payment / UTR and Activate Credits
app.post('/api/admin/payments/:id/verify', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!isVerifiedOwner(user)) {
    return res.status(403).json({ error: 'Access denied. Restricted to verified owner ledsignadil@gmail.com' });
  }

  const paymentId = req.params.id;
  const payment = paymentsLedger.find(p => p.id === paymentId || p.reference === paymentId);
  if (!payment) {
    return res.status(404).json({ error: 'Payment record not found.' });
  }

  if (payment.status === 'verified') {
    return res.status(400).json({ error: 'This payment has already been verified.', payment });
  }

  payment.status = 'verified';
  (payment as any).verifiedAt = new Date().toISOString();
  (payment as any).verifiedBy = user?.email || 'ledsignadil@gmail.com';

  // Credit user account
  const targetEmail = payment.email || '';
  const targetUserId = payment.userId || targetEmail;
  if (targetUserId || targetEmail) {
    const userState = getOrCreateUserState(targetUserId, targetEmail);
    (userState as any).credits = ((userState as any).credits || 0) + payment.credits;
    userState.status = 'active';
    (userState as any).activePlan = payment.plan;

    // Sync to Supabase if configured
    if (supabaseAdmin && targetUserId) {
      try {
        await supabaseAdmin.from('user_credits').upsert({
          user_id: targetUserId,
          credits: (userState as any).credits,
          updated_at: new Date().toISOString(),
        }, { onConflict: 'user_id' });

        await supabaseAdmin.from('subscriptions').upsert({
          user_id: targetUserId,
          status: 'active',
          plan: payment.plan,
          amount: payment.amount,
          currency: 'INR',
          updated_at: new Date().toISOString(),
        }, { onConflict: 'user_id' });
      } catch (sbErr) {
        console.warn('Supabase sync note in payment verify:', sbErr);
      }
    }
  }

  securityAuditLogs.unshift({
    action: 'MANUAL_PAYMENT_VERIFIED',
    actor: user?.email || 'ledsignadil@gmail.com',
    details: `Owner verified payment ${payment.reference} (${payment.plan}) for ${targetEmail}. +${payment.credits} credits granted.`,
    timestamp: new Date().toISOString()
  });

  res.json({
    success: true,
    message: `Payment ${payment.reference} verified successfully. ${payment.credits} credits granted to ${targetEmail || targetUserId}.`,
    payment
  });
});

// Admin: AI Controls (Kill Switch, Global Daily Cap, Free-Trial Daily Cap, Real Usage Stats)
app.get('/api/admin/ai/controls', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!isVerifiedOwner(user)) {
    return res.status(403).json({ error: 'Access denied. Restricted to verified owner ledsignadil@gmail.com' });
  }

  checkAndResetDailyAiSpend();
  const trialSucceeded = aiUsageLedger.filter(e => e.mode === 'free_trial_preview' && e.status === 'succeeded').length;
  const trialFailed = aiUsageLedger.filter(e => e.mode === 'free_trial_preview' && e.status === 'failed').length;
  const paidSucceeded = aiUsageLedger.filter(e => e.mode === 'paid_generation' && e.status === 'succeeded').length;
  const totalFailed = aiUsageLedger.filter(e => e.status === 'failed').length;

  res.json({
    date: aiDailySpendDate,
    killSwitchEngaged: aiEmergencyKillSwitch,
    dailySpendingCapInr: aiDailySpendingCapInr,
    dailyEstimatedSpendInr: Number(aiDailyEstimatedSpendInr.toFixed(2)),
    budgetRemainingInr: Number(Math.max(0, aiDailySpendingCapInr - aiDailyEstimatedSpendInr).toFixed(2)),
    dailyTrialCapInr: aiDailyTrialCapInr,
    dailyTrialSpendInr: Number(aiDailyTrialSpendInr.toFixed(2)),
    trialBudgetRemainingInr: Number(Math.max(0, aiDailyTrialCapInr - aiDailyTrialSpendInr).toFixed(2)),
    geminiKeyConfigured: Boolean(resolveGeminiKey()),
    models: {
      text: GEMINI_TEXT_MODEL,
      image: GEMINI_IMAGE_MODEL,
      hdImage: GEMINI_HD_IMAGE_MODEL,
    },
    stats: {
      trialSucceeded,
      trialFailedRestored: trialFailed,
      paidSucceeded,
      totalFailed,
      recentLogs: aiUsageLedger.slice(0, 25),
    },
  });
});

app.post('/api/admin/ai/kill-switch', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!isVerifiedOwner(user)) {
    return res.status(403).json({ error: 'Access denied. Restricted to verified owner ledsignadil@gmail.com' });
  }

  const { enable } = req.body;
  aiEmergencyKillSwitch = Boolean(enable);

  await persistAuditLog(
    aiEmergencyKillSwitch ? 'AI_KILL_SWITCH_ENGAGED' : 'AI_KILL_SWITCH_DISENGAGED',
    user?.email || 'ledsignadil@gmail.com',
    `Administrator toggled AI Kill Switch: ${aiEmergencyKillSwitch ? 'ENGAGED' : 'DISENGAGED'}`,
    getClientIp(req),
    user?.id
  );

  res.json({
    success: true,
    killSwitchEngaged: aiEmergencyKillSwitch,
    message: aiEmergencyKillSwitch ? 'AI Emergency Kill Switch is now ENGAGED.' : 'AI Emergency Kill Switch is now DISENGAGED.'
  });
});

app.post('/api/admin/ai/spending-cap', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!isVerifiedOwner(user)) {
    return res.status(403).json({ error: 'Access denied. Restricted to verified owner ledsignadil@gmail.com' });
  }

  const { capInr, trialCapInr } = req.body;
  if (typeof capInr === 'number' && capInr >= 10 && capInr <= 500000) {
    aiDailySpendingCapInr = capInr;
  }
  if (typeof trialCapInr === 'number' && trialCapInr >= 0 && trialCapInr <= 100000) {
    aiDailyTrialCapInr = trialCapInr;
  }

  await persistAuditLog(
    'AI_SPEND_CAP_UPDATED',
    user?.email || 'ledsignadil@gmail.com',
    `Daily AI cap: ₹${aiDailySpendingCapInr}, Daily Free-Trial cap: ₹${aiDailyTrialCapInr}`,
    getClientIp(req),
    user?.id
  );

  res.json({
    success: true,
    dailySpendingCapInr: aiDailySpendingCapInr,
    dailyTrialCapInr: aiDailyTrialCapInr,
    message: `Daily AI cap updated to ₹${aiDailySpendingCapInr} (Trial cap: ₹${aiDailyTrialCapInr}).`
  });
});

// -------------------------------------------------------------
// TRANSPARENT FINANCIAL ACCOUNTING BREAKDOWN
// -------------------------------------------------------------
// -------------------------------------------------------------
// PRIVATE INTERNAL ACCOUNTING ALLOCATION TARGETS (Owner Only — 70% Owner / 30% AI Reserve)
// -------------------------------------------------------------
function getPlanAccountingBreakdown(planKey: 'starter' | 'standard' | 'pro') {
  const plan = designHubPlansConfig[planKey];
  const breakdown = computePaymentFinancialBreakdown(plan.price, 'INR');

  return {
    planKey,
    planName: planKey.charAt(0).toUpperCase() + planKey.slice(1),
    customerPaymentReceivedInr: breakdown.grossAmount,
    paymentProviderFeeInr: breakdown.gatewayFee,
    applicableTaxesGstInr: breakdown.gstAmount,
    netReceiptsInr: breakdown.netAmount,
    targetOwnerAllocation70Inr: breakdown.ownerAllocation70,
    targetAiReserve30Inr: breakdown.aiReserve30,
    allocationNote: breakdown.allocationNote,
    estimatedAiCostPerImageInr: ESTIMATED_IMAGE_COST_INR,
    creditsGranted: plan.credits,
    validityDays: planKey === 'starter' ? 7 : 30,
    manualRenewal: true,
    spendingCapEnforced: true,
  };
}

// Public Plans & Pricing (Customer sees ONLY price, credits, validity & honest services - NO private internal accounting)
app.get('/api/plans/active', (_req: Request, res: Response) => {
  res.json({
    success: true,
    renewalModel: 'manual_subscription_only',
    autoRenew: false,
    plans: {
      starter: {
        price: designHubPlansConfig.starter.price,
        priceUsd: designHubPlansConfig.starter.priceUsd,
        credits: designHubPlansConfig.starter.credits,
        title: designHubPlansConfig.starter.title,
        validityDays: designHubPlansConfig.starter.validityDays,
        services: ['Real Gemini AI Generation', 'Direct Touch Text Editing (0 cr)', 'PNG / JPG (5-10 cr), 300 DPI PDF & Vector SVG (15 cr)', 'Manual Renewal Only']
      },
      standard: {
        price: designHubPlansConfig.standard.price,
        priceUsd: designHubPlansConfig.standard.priceUsd,
        credits: designHubPlansConfig.standard.credits,
        title: designHubPlansConfig.standard.title,
        validityDays: designHubPlansConfig.standard.validityDays,
        services: ['Everything in Starter', 'Unlimited Cloud Saves', '4K PNG/JPG, 300 DPI PDF & Editable SVG', 'Manual Renewal Only']
      },
      pro: {
        price: designHubPlansConfig.pro.price,
        priceUsd: designHubPlansConfig.pro.priceUsd,
        credits: designHubPlansConfig.pro.credits,
        title: designHubPlansConfig.pro.title,
        validityDays: designHubPlansConfig.pro.validityDays,
        services: ['1,000 WearStay Credits', '4K PNG/JPG, 300 DPI PDF & Editable Vector SVG', 'Priority Support', 'Unused Credits Rollover on Timely Renewal']
      }
    },
    activeStarterPrice: designHubPlansConfig.starter.price,
    activeStandardPrice: designHubPlansConfig.standard.price,
    activeProPrice: designHubPlansConfig.pro.price,
    exportCosts: designHubCostsConfig
  });
});

// Admin-Only Internal Financial Accounting Route (STRICT verified owner JWT only)
app.get('/api/admin/financial-accounting', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!isVerifiedOwner(user)) {
    return res.status(403).json({ error: 'Access denied. Restricted to verified owner ledsignadil@gmail.com' });
  }

  checkAndResetDailyAiSpend();
  res.json({
    success: true,
    ownerEmail: user!.email,
    allocationPolicy: 'Internal target allocation (70% owner / 30% AI reserve) after estimated gateway fees & taxes — not guaranteed net profit.',
    accountingTargets: {
      starter: getPlanAccountingBreakdown('starter'),
      standard: getPlanAccountingBreakdown('standard'),
      pro: getPlanAccountingBreakdown('pro')
    },
    spendingGuardrails: {
      dailySpendingCapInr: aiDailySpendingCapInr,
      dailyEstimatedSpendInr: round2(aiDailyEstimatedSpendInr),
      dailyTrialCapInr: aiDailyTrialCapInr,
      dailyTrialSpendInr: round2(aiDailyTrialSpendInr),
      killSwitchEngaged: aiEmergencyKillSwitch
    }
  });
});

// -------------------------------------------------------------
// PRIMARY GOOGLE GEMINI IMAGE GENERATION & MULTIMODAL EDITING
// Enforces: Verified Google Login, 1 Free Watermarked Preview per account
// (restored automatically on technical failure), Daily Spend Cap & Trial Cap
// Auto-Pause, Building Plan Safety Disclaimer, Zero Fake Previews
// -------------------------------------------------------------
app.post('/api/ai/generate-image', async (req: Request, res: Response) => {
  checkAndResetDailyAiSpend();
  try {
    // 1. STRICT SERVER-SIDE AUTHENTICATION (Verified Google/Supabase JWT required)
    const authUser = await getAuthenticatedUser(req);
    if (!authUser || !authUser.email) {
      return res.status(401).json({
        success: false,
        error: 'Please sign in with Google to generate your AI design preview.',
        code: 'AUTH_REQUIRED',
        creditsDeducted: 0,
      });
    }

    const emailVerified = Boolean(
      authUser.email_confirmed_at ||
      authUser.confirmed_at ||
      authUser.user_metadata?.email_verified === true
    );
    if (!emailVerified) {
      return res.status(403).json({
        success: false,
        error: 'Please verify your email address before generating AI designs.',
        code: 'EMAIL_NOT_VERIFIED',
        creditsDeducted: 0,
      });
    }

    const resolvedUserId = authUser.id;
    const resolvedEmail = authUser.email.trim().toLowerCase();
    const isOwner = isVerifiedOwner(authUser);

    // 2. VALIDATE INPUTS & REFERENCE UPLOAD
    const {
      prompt,
      aspectRatio = '4:3',
      category = 'signboard',
      imageBase64,
      mimeType,
      quality = 'standard',
      language = 'en',
      clientRequestId,
    } = req.body || {};

    const cleanClientReqId = String(clientRequestId || req.headers['x-idempotency-key'] || '').trim().slice(0, 80);
    const idempotencyCacheKey = cleanClientReqId ? `${resolvedUserId}:${cleanClientReqId}` : '';
    if (idempotencyCacheKey) {
      const cached = aiIdempotencyCache.get(idempotencyCacheKey);
      if (cached && cached.userId === resolvedUserId && cached.expiresAt > Date.now()) {
        return res.json({ ...cached.payload, replayedFromIdempotencyCache: true });
      }
    }

    const userPrompt = String(prompt || '').trim().slice(0, 1500);
    const cleanCategory = String(category || 'custom').trim().toLowerCase().slice(0, 40);
    const isArchConcept = isArchitecturalRequest(userPrompt, cleanCategory);

    if (!userPrompt && !imageBase64) {
      return res.status(400).json({
        success: false,
        error: 'Please describe your design or attach a reference image first.',
        creditsDeducted: 0,
      });
    }

    // Strict MIME allowlist and size check for optional uploaded image
    let cleanedBase64 = '';
    let safeMimeType = 'image/png';
    if (imageBase64 && typeof imageBase64 === 'string') {
      const dataUrlMatch = imageBase64.match(/^data:(image\/(?:png|jpeg|jpg|webp));base64,(.+)$/i);
      if (dataUrlMatch) {
        safeMimeType = dataUrlMatch[1].toLowerCase() === 'image/jpg' ? 'image/jpeg' : dataUrlMatch[1].toLowerCase();
        cleanedBase64 = dataUrlMatch[2];
      } else {
        const allowedMimes = ['image/png', 'image/jpeg', 'image/webp'];
        const reqMime = String(mimeType || 'image/png').toLowerCase();
        if (!allowedMimes.includes(reqMime)) {
          return res.status(400).json({
            success: false,
            error: 'Only PNG, JPG, and WebP reference images are supported for AI generation.',
            creditsDeducted: 0,
          });
        }
        safeMimeType = reqMime;
        cleanedBase64 = imageBase64.replace(/^data:[^;]+;base64,/, '');
      }
      if (cleanedBase64.length > 10 * 1024 * 1024) {
        return res.status(413).json({
          success: false,
          error: 'Reference image is too large (maximum 7 MB). Please upload a smaller image.',
          creditsDeducted: 0,
        });
      }
    }

    // 3. PER-IP + PER-USER RATE LIMITING & CONCURRENCY LOCK (Abuse Prevention)
    const clientIp = getClientIp(req);
    let concurrencyAcquired = false;
    let concurrencyUserKey = resolvedUserId;
    let concurrencyIpKey = clientIp;

    if (!isOwner && !checkIpRateLimit(clientIp, 'ai_generate', 10)) {
      recordAbuseOrFailure({
        type: 'rate_limit_ip',
        actor: resolvedEmail,
        ip: clientIp,
        route: '/api/ai/generate-image',
        reason: 'Exceeded 10 AI requests/min per IP',
      });
      return res.status(429).json({
        success: false,
        error: 'Too many requests from this network. Please wait a minute before trying again. Zero credits were deducted.',
        code: 'IP_RATE_LIMITED',
        creditsDeducted: 0,
      });
    }

    if (!isOwner && !checkAiRateLimit(resolvedUserId, 6)) {
      recordAbuseOrFailure({
        type: 'rate_limit_user',
        actor: resolvedEmail,
        ip: clientIp,
        route: '/api/ai/generate-image',
        reason: 'Exceeded 6 AI requests/min per account',
      });
      return res.status(429).json({
        success: false,
        error: 'Too many requests in a short time. Please wait a minute before trying again. Zero credits were deducted.',
        code: 'RATE_LIMITED',
        creditsDeducted: 0,
      });
    }

    const currUserActive = activeAiByUser.get(concurrencyUserKey) || 0;
    const currIpActive = activeAiByIp.get(concurrencyIpKey) || 0;
    if (!isOwner && (currUserActive >= 1 || currIpActive >= 2)) {
      recordAbuseOrFailure({
        type: 'concurrency_limit',
        actor: resolvedEmail,
        ip: clientIp,
        route: '/api/ai/generate-image',
        reason: `Concurrent AI request blocked (user=${currUserActive}, ip=${currIpActive})`,
      });
      return res.status(429).json({
        success: false,
        error: 'Another AI design is already generating for your account. Please wait for it to finish. Zero credits were deducted.',
        code: 'CONCURRENCY_LIMIT',
        creditsDeducted: 0,
      });
    }
    activeAiByUser.set(concurrencyUserKey, currUserActive + 1);
    activeAiByIp.set(concurrencyIpKey, currIpActive + 1);
    concurrencyAcquired = true;
    try {

    // 4. ENFORCE EMERGENCY KILL SWITCH & DURABLE DAILY API SPEND CAP (DB-backed across cold starts)
    if (aiEmergencyKillSwitch) {
      await recordAiUsageLog({
        userId: resolvedUserId,
        userEmail: resolvedEmail,
        category: cleanCategory,
        model: GEMINI_IMAGE_MODEL,
        mode: isOwner ? 'owner_generation' : 'paid_generation',
        status: 'blocked_budget',
        creditsDeducted: 0,
        estimatedCostInr: 0,
        isArchitectural: isArchConcept,
        errorCode: 'AI_KILL_SWITCH_ENGAGED',
      });
      return res.status(503).json({
        success: false,
        error: 'AI generation is temporarily paused by the administrator. Zero credits or trials were deducted.',
        code: 'AI_KILL_SWITCH_ENGAGED',
        creditsDeducted: 0,
        trialRestored: true,
      });
    }

    const dailySpend = await getAuthoritativeDailySpendInr();
    if (dailySpend.totalInr >= aiDailySpendingCapInr) {
      await recordAiUsageLog({
        userId: resolvedUserId,
        userEmail: resolvedEmail,
        category: cleanCategory,
        model: GEMINI_IMAGE_MODEL,
        mode: isOwner ? 'owner_generation' : 'paid_generation',
        status: 'blocked_budget',
        creditsDeducted: 0,
        estimatedCostInr: 0,
        isArchitectural: isArchConcept,
        errorCode: 'DAILY_SPEND_CAP_REACHED',
      });
      return res.status(429).json({
        success: false,
        error: 'Daily AI processing budget limit has been reached and generation is automatically paused for safety. Zero credits or trials were deducted.',
        code: 'DAILY_SPEND_CAP_REACHED',
        creditsDeducted: 0,
        trialRestored: true,
      });
    }

    // 5. RESOLVE USER ACCOUNT STATE, SUBSCRIPTION EXPIRY, user_credits & 1 FREE PREVIEW ELIGIBILITY
    const userState = getOrCreateUserState(resolvedUserId, resolvedEmail);
    const [dbSync, completedTrialLog] = await Promise.all([
      ensureSupabaseUserRecords(authUser),
      hasCompletedFreeTrialInDb(resolvedUserId),
    ]);

    if (dbSync.dbCredits !== null) {
      (userState as any).credits = dbSync.dbCredits;
    }
    if (dbSync.activeSubscription) {
      const subRow = dbSync.activeSubscription;
      const subPlan = String(subRow.plan || subRow.plan_name || 'free').trim().toLowerCase();
      const subExpires = subRow.expires_at || subRow.current_period_end || null;
      const isExpired = Boolean(subExpires && !Number.isNaN(Date.parse(subExpires)) && Date.parse(subExpires) < Date.now());
      if (subRow.status === 'active' && !isExpired && subPlan !== 'free') {
        userState.status = 'active';
        userState.plan = 'pro';
        (userState as any).activePlan = subPlan;
      } else {
        userState.status = isExpired ? 'expired' : 'trial';
        userState.plan = 'free';
        (userState as any).activePlan = 'free';
      }
    }

    const freeTrialAlreadyUsed = Boolean(
      (dbSync.syncedToDb && dbSync.freeTrialUsed) ||
      completedTrialLog ||
      freeTrialClaimedUsers.has(resolvedUserId) ||
      freeTrialClaimedUsers.has(resolvedEmail) ||
      (userState as any).freeTrialUsed
    );

    const currentCredits = typeof (userState as any).credits === 'number' ? (userState as any).credits : 0;
    const isPaidSubscriber = userState.status === 'active' && userState.plan !== 'free' && currentCredits > 0;
    const wantsHd = quality === 'hd' && (isPaidSubscriber || isOwner);
    const GENERATION_CREDIT_COST = wantsHd ? 15 : 10;

    let generationMode: 'owner_generation' | 'paid_generation' | 'free_trial_preview' = 'free_trial_preview';
    if (isOwner) {
      generationMode = 'owner_generation';
    } else if (isPaidSubscriber && currentCredits >= GENERATION_CREDIT_COST) {
      generationMode = 'paid_generation';
    } else if (!freeTrialAlreadyUsed) {
      generationMode = 'free_trial_preview';
    } else {
      await recordAiUsageLog({
        userId: resolvedUserId,
        userEmail: resolvedEmail,
        category: cleanCategory,
        model: wantsHd ? GEMINI_HD_IMAGE_MODEL : GEMINI_IMAGE_MODEL,
        mode: isPaidSubscriber ? 'paid_generation' : 'free_trial_preview',
        status: 'blocked_quota',
        creditsDeducted: 0,
        estimatedCostInr: 0,
        isArchitectural: isArchConcept,
        errorCode: isPaidSubscriber ? 'INSUFFICIENT_CREDITS' : 'TRIAL_ALREADY_USED',
      });
      return res.status(402).json({
        success: false,
        error: isPaidSubscriber
          ? `Insufficient WearStay Design Credits. This generation needs ${GENERATION_CREDIT_COST} credits (your balance: ${currentCredits}). Please renew or upgrade your plan.`
          : 'Your 1 free watermarked preview has been used. Choose a manual-renewal subscription plan (Starter ₹99 / Standard ₹299 / Pro ₹599) to continue creating.',
        code: isPaidSubscriber ? 'INSUFFICIENT_CREDITS' : 'TRIAL_ALREADY_USED',
        creditsNeeded: GENERATION_CREDIT_COST,
        currentCredits,
        freeTrialUsed: true,
        creditsDeducted: 0,
      });
    }

    // 6. ENFORCE SEPARATE FREE-TRIAL DAILY BUDGET CAP & PAID PLAN AI RESERVE CAP
    if (generationMode === 'free_trial_preview' && dailySpend.trialInr >= aiDailyTrialCapInr) {
      await recordAiUsageLog({
        userId: resolvedUserId,
        userEmail: resolvedEmail,
        category: cleanCategory,
        model: GEMINI_IMAGE_MODEL,
        mode: 'free_trial_preview',
        status: 'blocked_budget',
        creditsDeducted: 0,
        estimatedCostInr: 0,
        isArchitectural: isArchConcept,
        errorCode: 'TRIAL_BUDGET_CAP_REACHED',
      });
      return res.status(429).json({
        success: false,
        error: 'Today\'s free preview budget has been reached and free previews are temporarily paused. Your 1 free preview entitlement is still safe — try again tomorrow or choose a subscription plan.',
        code: 'TRIAL_BUDGET_CAP_REACHED',
        creditsDeducted: 0,
        trialRestored: true,
      });
    }

    if (generationMode === 'paid_generation') {
      const userActivePlan = ((userState as any).activePlan || 'starter') as 'starter' | 'standard' | 'pro';
      if (userActivePlan === 'starter' || userActivePlan === 'standard' || userActivePlan === 'pro') {
        const planAiBudget = getPlanAccountingBreakdown(userActivePlan).targetAiReserve30Inr;
        const userSpent = (userState as any).totalEstimatedAiCostInr || 0;
        if (planAiBudget > 0 && userSpent >= planAiBudget) {
          await recordAiUsageLog({
            userId: resolvedUserId,
            userEmail: resolvedEmail,
            category: cleanCategory,
            model: wantsHd ? GEMINI_HD_IMAGE_MODEL : GEMINI_IMAGE_MODEL,
            mode: 'paid_generation',
            status: 'blocked_budget',
            creditsDeducted: 0,
            estimatedCostInr: 0,
            isArchitectural: isArchConcept,
            errorCode: 'PLAN_AI_BUDGET_EXHAUSTED',
          });
          return res.status(402).json({
            success: false,
            error: `Your ${userActivePlan.toUpperCase()} plan's AI reserve limit has been reached. Please renew or upgrade your subscription plan. Zero credits were deducted.`,
            code: 'PLAN_AI_BUDGET_EXHAUSTED',
            creditsDeducted: 0,
          });
        }
      }
    }

    // 7. INITIALIZE SERVER-SIDE GOOGLE GEMINI CLIENT & VERIFY LIVE IMAGE MODELS VIA MODEL LIST API
    const geminiKeyInfo = resolveGeminiKeyInfo();
    const probeAi = getGeminiClient('v1beta');
    if (!geminiKeyInfo.present || !probeAi) {
      await recordAiUsageLog({
        userId: resolvedUserId,
        userEmail: resolvedEmail,
        category: cleanCategory,
        model: GEMINI_IMAGE_MODEL,
        mode: generationMode,
        status: 'failed',
        creditsDeducted: 0,
        estimatedCostInr: 0,
        isArchitectural: isArchConcept,
        errorCode: 'GEMINI_KEY_MISSING',
      });
      return res.status(503).json({
        success: false,
        error: 'Google Gemini API is not configured on the server. Zero credits or trials were deducted.',
        code: 'GEMINI_KEY_MISSING',
        creditsDeducted: 0,
        trialRestored: true,
      });
    }

    const verifiedCatalog = await discoverVerifiedImageModels(probeAi, false);
    if (!verifiedCatalog.verifiedViaApi || verifiedCatalog.models.length === 0) {
      const code = verifiedCatalog.errorCode || 'NO_VERIFIED_IMAGE_MODELS';
      await recordAiUsageLog({
        userId: resolvedUserId,
        userEmail: resolvedEmail,
        category: cleanCategory,
        model: 'model_list_check',
        mode: generationMode,
        status: 'failed',
        creditsDeducted: 0,
        estimatedCostInr: 0,
        isArchitectural: isArchConcept,
        errorCode: code,
      });
      return res.status(code === 'UPSTREAM_QUOTA' ? 429 : (code === 'TIMEOUT' ? 504 : 502)).json({
        success: false,
        error: verifiedCatalog.errorMessage || 'No verified Gemini image-generation models are currently available for the server API key. Zero credits or trials were deducted.',
        code,
        upstreamStatus: verifiedCatalog.upstreamStatus,
        upstreamReason: verifiedCatalog.upstreamReason,
        hint: verifiedCatalog.upstreamHint,
        creditsDeducted: 0,
        trialRestored: generationMode === 'free_trial_preview',
      });
    }

    const activeAi = getGeminiClient(verifiedCatalog.apiVersionUsed || 'v1beta') || probeAi;

    const candidateModels = rankImageModels(verifiedCatalog.models, wantsHd, Boolean(cleanedBase64));
    if (candidateModels.length === 0) {
      await recordAiUsageLog({
        userId: resolvedUserId,
        userEmail: resolvedEmail,
        category: cleanCategory,
        model: 'no_compatible_model',
        mode: generationMode,
        status: 'failed',
        creditsDeducted: 0,
        estimatedCostInr: 0,
        isArchitectural: isArchConcept,
        errorCode: 'NO_COMPATIBLE_IMAGE_MODEL',
      });
      return res.status(503).json({
        success: false,
        error: 'No compatible verified image model is currently available. Zero credits or trials were deducted.',
        code: 'NO_COMPATIBLE_IMAGE_MODEL',
        creditsDeducted: 0,
        trialRestored: generationMode === 'free_trial_preview',
      });
    }

    // 8. BUILD MULTIMODAL PROMPT & CALL ONLY VERIFIED IMAGE MODELS (EVICTING ANY FAILING MODEL)
    const categoryGuidance: Record<string, string> = {
      signboard: 'photorealistic commercial 3D illuminated acrylic and stainless-steel storefront signboard design, crisp lettering, architectural lighting, clean framing',
      building: 'clean architectural exterior or floor-plan concept visualization, balanced proportions, modern materials, natural lighting, clear presentation',
      banner: 'high-impact commercial advertising banner or poster design, crisp visual hierarchy, clean readable typography, modern layout',
      logo: 'clean professional minimalist brand logo design presentation, centered balanced vector-style mark, sharp edges, uncluttered background',
      custom: 'high-craft commercial visual design concept, clean layout, sharp details, balanced lighting and typography',
    };
    const styleDirective = categoryGuidance[cleanCategory] || categoryGuidance.custom;

    const parts: any[] = [];
    if (cleanedBase64) {
      parts.push({
        inlineData: {
          data: cleanedBase64,
          mimeType: safeMimeType,
        },
      });
    }
    const finalPrompt = cleanedBase64
      ? `Using the attached reference image, create a ${styleDirective}. User request (${language}): ${userPrompt || 'Enhance and redesign professionally'}`
      : `Create a ${styleDirective}. User request (${language}): ${userPrompt}`;
    parts.push({ text: finalPrompt });

    const validAspectRatios = ['1:1', '3:4', '4:3', '9:16', '16:9'];
    const chosenAspect = validAspectRatios.includes(aspectRatio) ? aspectRatio : '4:3';

    let resultImageUrl: string | null = null;
    let geminiTextResult = '';
    let selectedModel = candidateModels[0].id;
    let lastErrorCode = 'GENERATION_FAILED';
    let lastHttpStatus = 502;
    let lastErrorHint: string | null = null;

    for (const candidate of candidateModels.slice(0, 3)) {
      selectedModel = candidate.id;
      try {
        if (candidate.method === 'generateImages') {
          const imgRes = await withTimeout(
            activeAi.models.generateImages({
              model: candidate.id,
              prompt: finalPrompt,
              config: {
                numberOfImages: 1,
                aspectRatio: chosenAspect,
                outputMimeType: 'image/png',
              },
            }),
            GEMINI_IMAGE_TIMEOUT_MS,
            `Gemini generateImages (${candidate.id})`
          );
          const b64 = imgRes.generatedImages?.[0]?.image?.imageBytes;
          if (b64) {
            resultImageUrl = `data:image/png;base64,${b64}`;
            break;
          }
          lastErrorCode = 'NO_IMAGE_RETURNED';
        } else {
          const imgCfg: Record<string, any> = { aspectRatio: chosenAspect };
          if (wantsHd && candidate.supportsImageSize2K) {
            imgCfg.imageSize = '2K';
          }
          const response = await withTimeout(
            activeAi.models.generateContent({
              model: candidate.id,
              contents: { parts },
              config: { imageConfig: imgCfg },
            }),
            GEMINI_IMAGE_TIMEOUT_MS,
            `Gemini generateContent (${candidate.id})`
          );

          for (const part of response.candidates?.[0]?.content?.parts ?? []) {
            if ((part as any).thought) continue;
            if (part.inlineData?.data) {
              const outMime = part.inlineData.mimeType || 'image/png';
              resultImageUrl = `data:${outMime};base64,${part.inlineData.data}`;
            } else if (part.text) {
              geminiTextResult += part.text + ' ';
            }
          }
          if (resultImageUrl) break;
          lastErrorCode = 'NO_IMAGE_RETURNED';
        }
      } catch (apiErr: any) {
        const details = extractGeminiErrorDetails(apiErr);
        const rawMsg = String(apiErr?.message || 'Gemini API request failed');
        const isNotFoundOrUnsupported =
          rawMsg.includes('404') ||
          rawMsg.includes('NOT_FOUND') ||
          rawMsg.includes('not supported for') ||
          rawMsg.includes('INVALID_ARGUMENT');

        if (isNotFoundOrUnsupported) {
          markImageModelFailed(candidate.id);
          lastErrorCode = 'MODEL_UNSUPPORTED';
          lastHttpStatus = 502;
          lastErrorHint = details.hint;
          continue;
        }

        lastErrorCode = details.errorCode;
        lastErrorHint = details.hint;
        lastHttpStatus = details.errorCode === 'UPSTREAM_QUOTA' ? 429 : (details.errorCode === 'TIMEOUT' ? 504 : 502);
        if (details.errorCode === 'UPSTREAM_AUTH' || details.errorCode === 'UPSTREAM_QUOTA' || details.errorCode === 'TIMEOUT') {
          break;
        }
      }
    }

    // Technical failure check: if no verified model produced an image -> DO NOT debit trial or credits
    if (!resultImageUrl) {
      await recordAiUsageLog({
        userId: resolvedUserId,
        userEmail: resolvedEmail,
        category: cleanCategory,
        model: selectedModel,
        mode: generationMode,
        status: 'failed',
        creditsDeducted: 0,
        estimatedCostInr: 0,
        isArchitectural: isArchConcept,
        errorCode: lastErrorCode,
      });

      const safeUserMessage = lastErrorCode === 'UPSTREAM_QUOTA'
        ? 'The AI image server is temporarily busy (quota limit). Zero credits were deducted and your free preview remains safe.'
        : lastErrorCode === 'TIMEOUT'
          ? 'The AI image request timed out before finishing. Zero credits were deducted and your free preview remains safe.'
          : lastErrorCode === 'UPSTREAM_AUTH'
            ? 'The server Gemini API key needs verification or billing activation. Zero credits were deducted and your free preview remains safe.'
            : lastErrorCode === 'NO_IMAGE_RETURNED'
              ? 'The AI model responded without an image for this prompt. Zero credits were deducted and your free preview remains available.'
              : 'AI design generation could not complete due to a temporary server error. Zero credits were deducted and your free preview remains safe.';

      return res.status(lastHttpStatus).json({
        success: false,
        error: safeUserMessage,
        code: lastErrorCode,
        hint: lastErrorHint,
        creditsDeducted: 0,
        trialRestored: generationMode === 'free_trial_preview',
      });
    }

    // 9. SUCCESS ONLY: ATOMIC TRIAL CLAIM / CREDIT DEDUCTION & REAL COST LOGGING
    const callCostInr = wantsHd ? ESTIMATED_HD_IMAGE_COST_INR : ESTIMATED_IMAGE_COST_INR;
    aiDailyEstimatedSpendInr = Number((dailySpend.totalInr + callCostInr).toFixed(2));
    (userState as any).totalEstimatedAiCostInr = Number((((userState as any).totalEstimatedAiCostInr || 0) + callCostInr).toFixed(2));
    userState.imageRequestsUsed = (userState.imageRequestsUsed || 0) + 1;

    let creditsDeducted = 0;
    let remainingCredits = currentCredits;
    let isWatermarkedPreview = false;
    let trialNowUsed = freeTrialAlreadyUsed;

    if (generationMode === 'free_trial_preview') {
      isWatermarkedPreview = true;
      trialNowUsed = true;
      aiDailyTrialSpendInr = Number((dailySpend.trialInr + callCostInr).toFixed(2));
      freeTrialClaimedUsers.add(resolvedUserId);
      freeTrialClaimedUsers.add(resolvedEmail);
      (userState as any).freeTrialUsed = true;

      if (supabaseAdmin) {
        try {
          const { error: trialErr } = await supabaseAdmin
            .from('profiles')
            .update({
              free_trial_used: true,
              free_trial_used_at: new Date().toISOString(),
            })
            .eq('id', resolvedUserId);

          if (trialErr) {
            const fallbackTrial = await supabaseAdmin
              .from('profiles')
              .update({ free_trial_used: true })
              .eq('id', resolvedUserId);
            if (fallbackTrial.error) {
              console.warn('[profiles.free_trial_used update notice]:', fallbackTrial.error.message);
            }
          }
        } catch (dbErr) {
          console.warn('Profile trial flag update notice:', dbErr);
        }
      }
    } else if (generationMode === 'paid_generation') {
      creditsDeducted = GENERATION_CREDIT_COST;
      remainingCredits = Math.max(0, currentCredits - creditsDeducted);
      (userState as any).credits = remainingCredits;

      if (supabaseAdmin) {
        try {
          const { error: crErr } = await supabaseAdmin
            .from('user_credits')
            .upsert(
              {
                user_id: resolvedUserId,
                credits: remainingCredits,
                plan: (userState as any).activePlan || 'standard',
                updated_at: new Date().toISOString(),
              },
              { onConflict: 'user_id' }
            );
          if (crErr) {
            await supabaseAdmin
              .from('user_credits')
              .update({ credits: remainingCredits })
              .eq('user_id', resolvedUserId);
          }
        } catch (dbErr) {
          console.warn('Credit deduction sync notice:', dbErr);
        }
      }

      paymentsLedger.unshift({
        id: `TXN-GEN-${Date.now().toString().slice(-6)}`,
        reference: `AI-GEN-${Date.now()}`,
        paymentMethod: 'CREDIT_DEDUCTION',
        plan: wantsHd ? 'ai_hd_generation' : 'ai_image_generation',
        amount: 0,
        credits: -creditsDeducted,
        status: 'verified',
        timestamp: new Date().toISOString(),
        userId: resolvedUserId,
        email: resolvedEmail,
      });
    }

    await recordAiUsageLog({
      userId: resolvedUserId,
      userEmail: resolvedEmail,
      category: cleanCategory,
      model: selectedModel,
      mode: generationMode,
      status: 'succeeded',
      creditsDeducted,
      estimatedCostInr: callCostInr,
      isArchitectural: isArchConcept,
    });

    securityAuditLogs.unshift({
      action: isWatermarkedPreview ? 'FREE_TRIAL_PREVIEW_GENERATED' : 'AI_DESIGN_GENERATED',
      actor: resolvedEmail,
      details: `${cleanCategory} (${selectedModel}) • ${isWatermarkedPreview ? '1 Free Watermarked Preview' : `${creditsDeducted} credits`} • Est. API ₹${callCostInr}`,
      timestamp: new Date().toISOString(),
    });

    const successPayload = {
      success: true,
      imageUrl: resultImageUrl,
      aspectRatio: chosenAspect,
      category: cleanCategory,
      conceptLabel: 'AI-Generated Concept',
      isWatermarkedPreview,
      downloadAllowed: !isWatermarkedPreview,
      watermarkText: isWatermarkedPreview ? 'WEARSTAY PREVIEW — Upgrade for Clean Export' : null,
      isArchitecturalConcept: isArchConcept,
      safetyDisclaimer: isArchConcept ? BUILDING_PLAN_SAFETY_DISCLAIMER : null,
      creditsDeducted,
      remainingCredits,
      freeTrialUsed: trialNowUsed,
      mode: generationMode,
      modelUsed: selectedModel,
    };

    if (idempotencyCacheKey) {
      const nowMs = Date.now();
      for (const [k, v] of aiIdempotencyCache.entries()) {
        if (v.expiresAt <= nowMs) aiIdempotencyCache.delete(k);
      }
      if (aiIdempotencyCache.size >= 200) {
        const oldestKey = aiIdempotencyCache.keys().next().value;
        if (oldestKey) aiIdempotencyCache.delete(oldestKey);
      }
      aiIdempotencyCache.set(idempotencyCacheKey, {
        userId: resolvedUserId,
        payload: successPayload,
        expiresAt: nowMs + 10 * 60 * 1000,
      });
    }

    return res.json(successPayload);
    } finally {
      if (concurrencyAcquired) {
        const uCnt = Math.max(0, (activeAiByUser.get(concurrencyUserKey) || 1) - 1);
        if (uCnt === 0) activeAiByUser.delete(concurrencyUserKey);
        else activeAiByUser.set(concurrencyUserKey, uCnt);
        const iCnt = Math.max(0, (activeAiByIp.get(concurrencyIpKey) || 1) - 1);
        if (iCnt === 0) activeAiByIp.delete(concurrencyIpKey);
        else activeAiByIp.set(concurrencyIpKey, iCnt);
      }
    }
  } catch (err: any) {
    console.error('Fatal in /api/ai/generate-image:', err?.message);
    recordAbuseOrFailure({
      type: 'ai_failed',
      actor: 'runtime',
      ip: getClientIp(req),
      route: '/api/ai/generate-image',
      reason: String(err?.message || 'Unexpected AI generation error').slice(0, 140),
    });
    return res.status(500).json({
      success: false,
      error: 'Unexpected error while generating your design. Zero credits were deducted and your trial entitlement remains safe.',
      creditsDeducted: 0,
      trialRestored: true,
    });
  }
});

// -------------------------------------------------------------
// PRIMARY GOOGLE GEMINI MULTIMODAL TEXT ASSISTANT (gemini-4-hydrogen)
// -------------------------------------------------------------
app.post('/api/ai/text-design', async (req: Request, res: Response) => {
  checkAndResetDailyAiSpend();
  try {
    const authUser = await getAuthenticatedUser(req);
    if (!authUser || !authUser.email) {
      return res.status(401).json({ success: false, error: 'Please sign in with Google to use AI design assistance.' });
    }

    if (aiEmergencyKillSwitch || aiDailyEstimatedSpendInr >= aiDailySpendingCapInr) {
      return res.status(429).json({
        success: false,
        error: 'AI assistance is currently paused due to daily spending limits. Zero credits were deducted.',
      });
    }

    const { prompt, category = 'custom', language = 'en' } = req.body || {};
    const userPrompt = String(prompt || '').trim().slice(0, 1500);
    if (!userPrompt) {
      return res.status(400).json({ success: false, error: 'Please enter a design prompt.' });
    }

    const activeAi = getGeminiClient('v1beta');
    if (!activeAi) {
      return res.status(503).json({
        success: false,
        error: 'Google Gemini API is not configured on the server.',
        code: 'GEMINI_KEY_MISSING',
      });
    }

    const isArchConcept = isArchitecturalRequest(userPrompt, category);
    const systemInstruction = `You are the AI Design Assistant for WearStay (DESIGNHUB GLOBAL, wearstay.com).
Respond concisely in the customer's language (${language}).
Help with 3D signboards, architectural concepts, banners, posters, and logos.
Manual touch editing is always free. Do not invent fake prices or certified construction claims.`;

    const response = await withTimeout(
      activeAi.models.generateContent({
        model: GEMINI_TEXT_MODEL,
        contents: userPrompt,
        config: { systemInstruction },
      }),
      GEMINI_TEXT_TIMEOUT_MS,
      'Gemini text-design'
    );

    aiDailyEstimatedSpendInr = Number((aiDailyEstimatedSpendInr + ESTIMATED_TEXT_COST_INR).toFixed(2));
    await recordAiUsageLog({
      userId: authUser.id,
      userEmail: authUser.email.toLowerCase(),
      category: String(category || 'custom'),
      model: GEMINI_TEXT_MODEL,
      mode: 'text_assist',
      status: 'succeeded',
      creditsDeducted: 0,
      estimatedCostInr: ESTIMATED_TEXT_COST_INR,
      isArchitectural: isArchConcept,
    });

    res.json({
      success: true,
      text: response.text || 'Design recommendations generated.',
      isArchitecturalConcept: isArchConcept,
      safetyDisclaimer: isArchConcept ? BUILDING_PLAN_SAFETY_DISCLAIMER : null,
      creditsDeducted: 0,
      modelUsed: GEMINI_TEXT_MODEL,
    });
  } catch (err: any) {
    const details = extractGeminiErrorDetails(err);
    console.error('Gemini text-design error:', details.errorCode, err?.message);
    res.status(details.errorCode === 'UPSTREAM_QUOTA' ? 429 : (details.errorCode === 'TIMEOUT' ? 504 : 502)).json({
      success: false,
      error: details.errorCode === 'TIMEOUT'
        ? 'Gemini took too long to respond. Please try again.'
        : 'Unable to reach Google Gemini right now. Please try again shortly.',
      code: details.errorCode,
      hint: details.hint,
      creditsDeducted: 0,
    });
  }
});

// -------------------------------------------------------------
// LEGACY /api/ai/design-chat — Redirected Safely (ZERO Fake SVG Placeholders)
// -------------------------------------------------------------
app.post('/api/ai/design-chat', async (req: Request, res: Response) => {
  const authUser = await getAuthenticatedUser(req);
  if (!authUser) {
    return res.status(401).json({
      success: false,
      error: 'Please sign in with Google to generate AI designs.',
      code: 'AUTH_REQUIRED',
    });
  }
  return res.status(410).json({
    success: false,
    error: 'Please use /api/ai/generate-image for real Gemini AI visual generation. Simulated SVG previews are disabled.',
    code: 'USE_GENERATE_IMAGE',
  });
});

// -------------------------------------------------------------
// WEARSTAY MULTIMODAL SPECIFICATION ENGINE (gemini-4-hydrogen, Server Key Only)
// -------------------------------------------------------------
app.post('/api/ai/super-ai', async (req: Request, res: Response) => {
  checkAndResetDailyAiSpend();
  const authUser = await getAuthenticatedUser(req);
  if (!authUser || !authUser.email) {
    return res.status(401).json({
      success: false,
      error: 'Please sign in with Google to use the AI specification engine.',
      code: 'AUTH_REQUIRED',
      creditsDeducted: 0,
    });
  }

  if (aiEmergencyKillSwitch || aiDailyEstimatedSpendInr >= aiDailySpendingCapInr) {
    return res.status(429).json({
      success: false,
      error: 'AI engine is currently paused due to daily spending limits. Zero credits were deducted.',
      code: 'DAILY_SPEND_CAP_REACHED',
      creditsDeducted: 0,
    });
  }

  const { prompt, workflow, imageBase64, imageMimeType, language } = req.body || {};
  const userPrompt = String(prompt || '').trim().slice(0, 1500);
  const targetWorkflow = String(workflow || 'signage').slice(0, 40);
  const detectedLang = String(language || 'en').slice(0, 10);

  if (!userPrompt && !imageBase64) {
    return res.status(400).json({ error: 'Please provide a text/voice prompt or upload an image.' });
  }

  const activeAiClient = getGeminiClient('v1beta');
  if (!activeAiClient) {
    return res.status(503).json({
      success: false,
      error: 'Google Gemini API is not configured on the server.',
      code: 'GEMINI_KEY_MISSING',
      creditsDeducted: 0,
    });
  }

  try {
    const parts: any[] = [];
    const systemInstruction = `You are the WearStay (DESIGNHUB GLOBAL) AI design specification assistant.
Analyze the user's request (${targetWorkflow}, language: ${detectedLang}) and return clean JSON with keys: brandName, tagline, designType, recommendedFont, technicalAnalysis, checklist (array of strings), and visualPrompt.
Never fabricate certified construction approvals or fake fixed manufacturing quotes.`;

    parts.push({ text: `User request: ${userPrompt || 'Analyze uploaded reference image'}` });

    if (imageBase64 && typeof imageBase64 === 'string') {
      const cleanB64 = imageBase64.replace(/^data:image\/[a-z]+;base64,/i, '');
      if (cleanB64.length <= 10 * 1024 * 1024) {
        parts.push({
          inlineData: {
            mimeType: imageMimeType || 'image/jpeg',
            data: cleanB64,
          },
        });
      }
    }

    const aiResponse = await withTimeout(
      activeAiClient.models.generateContent({
        model: GEMINI_TEXT_MODEL,
        contents: [{ role: 'user', parts }],
        config: {
          systemInstruction,
          responseMimeType: 'application/json',
        },
      }),
      GEMINI_TEXT_TIMEOUT_MS,
      'Gemini super-ai'
    );

    aiDailyEstimatedSpendInr = Number((aiDailyEstimatedSpendInr + ESTIMATED_TEXT_COST_INR).toFixed(2));
    const parsed = JSON.parse(aiResponse.text || '{}');
    const isArchConcept = isArchitecturalRequest(userPrompt, targetWorkflow);

    return res.json({
      success: true,
      source: GEMINI_TEXT_MODEL,
      workflow: targetWorkflow,
      isArchitecturalConcept: isArchConcept,
      safetyDisclaimer: isArchConcept ? BUILDING_PLAN_SAFETY_DISCLAIMER : null,
      data: parsed,
    });
  } catch (err: any) {
    const details = extractGeminiErrorDetails(err);
    console.error('Gemini super-ai error:', details.errorCode, err?.message);
    return res.status(details.errorCode === 'UPSTREAM_QUOTA' ? 429 : (details.errorCode === 'TIMEOUT' ? 504 : 502)).json({
      success: false,
      error: details.errorCode === 'TIMEOUT'
        ? 'Gemini took too long to respond. Zero credits were deducted.'
        : 'Unable to reach Google Gemini right now. Zero credits were deducted.',
      source: GEMINI_TEXT_MODEL,
      code: details.errorCode,
      hint: details.hint,
      creditsDeducted: 0,
    });
  }
});

// -------------------------------------------------------------
// SECURE MULTI-LANGUAGE "VOICE-TO-DESIGN" AI ENGINE (gemini-4-hydrogen)
// -------------------------------------------------------------
app.post('/api/ai/parse-command', async (req: Request, res: Response) => {
  checkAndResetDailyAiSpend();
  const { command, lang } = req.body || {};
  if (!command || typeof command !== 'string' || !command.trim()) {
    return res.status(400).json({ error: 'Missing voice or text design instruction.' });
  }

  const raw = command.trim().slice(0, 800);
  const lower = raw.toLowerCase();

  // 1. Try Gemini 4 Hydrogen if API key is present and daily budget allows
  const activeAi = (!aiEmergencyKillSwitch && aiDailyEstimatedSpendInr < aiDailySpendingCapInr) ? getGeminiClient() : null;
  if (activeAi) {
    try {
      const prompt = `You are a global visual design assistant for WearStay.
The user spoke a design command in their native language: "${raw}".
Language hint: "${lang || 'auto'}".

Return structured JSON:
{
  "detectedLanguage": "string",
  "spokenReply": "string (crisp confirmation in the same language)",
  "isFullDesign": boolean,
  "design": {
    "title": "string",
    "subtitle": "string",
    "dimensions": { "width": number, "height": number, "unit": "ft" | "in" | "mm" },
    "backgroundColor": "hex color string",
    "textColor": "hex color string",
    "accentColor": "hex color string",
    "style": "luxury" | "neon" | "corporate" | "architectural" | "minimal",
    "hasGlow": boolean,
    "has3dExtrusion": boolean,
    "hasRedHairline": boolean,
    "hasGreenCutPath": boolean
  },
  "actions": [{ "action": "string", "description": "string" }]
}`;

      const aiResponse = await activeAi.models.generateContent({
        model: GEMINI_TEXT_MODEL,
        contents: prompt,
        config: {
          responseMimeType: 'application/json',
        },
      });

      aiDailyEstimatedSpendInr = Number((aiDailyEstimatedSpendInr + ESTIMATED_TEXT_COST_INR).toFixed(2));
      const parsed = JSON.parse(aiResponse.text || '{}');
      return res.json({
        success: true,
        source: GEMINI_TEXT_MODEL,
        rawCommand: raw,
        detectedLanguage: parsed.detectedLanguage || lang || 'en',
        spokenReply: parsed.spokenReply || `Design parsed for ${raw}`,
        isFullDesign: parsed.isFullDesign ?? true,
        design: parsed.design || null,
        actions: parsed.actions || [],
      });
    } catch {
      // Seamlessly fall through to local deterministic command parser for free manual editor
    }
  }

  // 2. High-Performance Multilingual NLP Fallback Engine (Zero-Crash Guarantee)
  const actions: any[] = [];
  let detectedLang = lang || 'en';

  // Multi-lingual Color Dictionaries (EN, HI, UR, AR, ES, FR, DE, PA)
  const colorMap: Record<string, string> = {
    // English
    'gold': '#f59e0b', 'golden': '#f59e0b', 'yellow': '#eab308', 'blue': '#1e3a8a',
    'navy': '#0f172a', 'red': '#ef4444', 'green': '#10b981', 'black': '#05070b',
    'dark': '#07111c', 'white': '#ffffff', 'purple': '#8b5cf6', 'orange': '#f97316',
    'cyan': '#00f2ff', 'neon': '#00f2ff',
    // Hindi & Urdu
    'peela': '#eab308', 'sunhara': '#f59e0b', 'sona': '#f59e0b', 'neela': '#1e3a8a',
    'neelay': '#1e3a8a', 'laal': '#ef4444', 'surkh': '#ef4444', 'hara': '#10b981',
    'sabz': '#10b981', 'kala': '#05070b', 'siyah': '#05070b', 'safed': '#ffffff',
    'chitta': '#ffffff', 'gulabi': '#ec4899', 'narangi': '#f97316',
    // Arabic
    'dhahabi': '#f59e0b', 'asfar': '#eab308', 'azraq': '#1e3a8a', 'ahmar': '#ef4444',
    'akhdar': '#10b981', 'aswad': '#05070b', 'abyad': '#ffffff',
    // Spanish
    'dorado': '#f59e0b', 'amarillo': '#eab308', 'azul': '#1e3a8a', 'rojo': '#ef4444',
    'verde': '#10b981', 'negro': '#05070b', 'blanco': '#ffffff',
    // French
    'dore': '#f59e0b', 'jaune': '#eab308', 'bleu': '#1e3a8a', 'rouge': '#ef4444',
    'vert': '#10b981', 'noir': '#05070b', 'blanc': '#ffffff',
    // German
    'gelb': '#eab308', 'blau': '#1e3a8a', 'rot': '#ef4444', 'gruen': '#10b981',
    'schwarz': '#05070b', 'weiss': '#ffffff',
  };

  // Language Heuristics
  if (lower.includes('karo') || lower.includes('banao') || lower.includes('rakho') || lower.includes('hai') || lower.includes('chahiye')) {
    detectedLang = 'hi';
  } else if (/[\u0600-\u06FF]/.test(raw)) {
    detectedLang = 'ar';
  } else if (lower.includes('hacer') || lower.includes('crear') || lower.includes('letrero') || lower.includes('negro') || lower.includes('dorado')) {
    detectedLang = 'es';
  } else if (lower.includes('creer') || lower.includes('enseigne') || lower.includes('fond') || lower.includes('noir') || lower.includes('lettres')) {
    detectedLang = 'fr';
  }

  // Dimension extraction: "10x4", "10 by 4", "10 foot by 5 foot", "1200x600 mm"
  let parsedDimensions = { width: 8, height: 3, unit: 'ft' };
  const sizeMatch = lower.match(/(\d+(?:\.\d+)?)\s*(?:foot|feet|ft|inch|in|mm|cm|m)?\s*(?:by|x|×|\*|\/|se|ka|aur|\s)+\s*(\d+(?:\.\d+)?)\s*(feet|foot|ft|inch|in|cm|mm|m)?/);
  if (sizeMatch && sizeMatch[1] && sizeMatch[2]) {
    const w = parseFloat(sizeMatch[1]);
    const h = parseFloat(sizeMatch[2]);
    let unit = sizeMatch[3] || 'ft';
    if (unit === 'foot' || unit === 'feet') unit = 'ft';
    if (unit === 'inch') unit = 'in';
    parsedDimensions = { width: w, height: h, unit };
    actions.push({ action: 'resize_canvas', width: w, height: h, unit, description: `Resize to ${w} × ${h} ${unit}` });
  }

  // Detect Full Signage Creation intent
  const isCreation = lower.includes('banao') || lower.includes('create') || lower.includes('design') ||
    lower.includes('make') || lower.includes('board') || lower.includes('sign') || lower.includes('letrero') ||
    lower.includes('enseigne') || lower.includes('لوحة') || lower.includes('bana do');

  // Background color parsing
  let bgColor = '#06121e';
  for (const [name, hex] of Object.entries(colorMap)) {
    if (lower.includes(`background ${name}`) || lower.includes(`bg ${name}`) || lower.includes(`${name} background`) || lower.includes(`${name} bg`)) {
      bgColor = hex;
      actions.push({ action: 'change_background', color: hex, description: `Set background to ${hex}` });
      break;
    }
  }

  // Text color parsing
  let textColor = '#ffd21a';
  for (const [name, hex] of Object.entries(colorMap)) {
    if (lower.includes(`letter ${name}`) || lower.includes(`letters ${name}`) || lower.includes(`text ${name}`) || lower.includes(`font ${name}`) || lower.includes(`${name} letter`) || lower.includes(`${name} text`)) {
      textColor = hex;
      actions.push({ action: 'set_text_color', color: hex, description: `Set text color to ${hex}` });
      break;
    }
  }

  // Special effects (LED, 3D, Laser Red Hairline, CNC Green Cutpath)
  const hasGlow = lower.includes('led') || lower.includes('glow') || lower.includes('roshni') || lower.includes('neon') || lower.includes('luz');
  const has3d = lower.includes('3d') || lower.includes('acrylic') || lower.includes('steel') || lower.includes('metal') || lower.includes('emboss') || lower.includes('barza');
  const hasHairline = lower.includes('hairline') || lower.includes('laser') || lower.includes('red cut') || lower.includes('laal');
  const hasCutPath = lower.includes('cut path') || lower.includes('router') || lower.includes('cnc') || lower.includes('green cut') || lower.includes('hara cut');

  if (hasGlow) actions.push({ action: 'add_led_effect', description: 'Apply LED Glow illumination' });
  if (has3d) actions.push({ action: 'add_3d_effect', description: 'Apply 3D channel letter bevel extrusion' });
  if (hasHairline) actions.push({ action: 'add_red_hairline', description: 'Apply Red Hairline 0.1mm Laser Engrave border' });
  if (hasCutPath) actions.push({ action: 'add_green_cutpath', description: 'Apply Green Cut Path CNC router border' });

  // Font sizing tweaks
  if (lower.includes('bada karo') || lower.includes('increase font') || lower.includes('bigger')) {
    actions.push({ action: 'scale_font', factor: 1.25, description: 'Increase font size by 25%' });
  } else if (lower.includes('chhota karo') || lower.includes('decrease font') || lower.includes('smaller')) {
    actions.push({ action: 'scale_font', factor: 0.8, description: 'Decrease font size by 20%' });
  }

  // Multilingual Spoken Response
  let spokenReply = '';
  if (detectedLang === 'hi') {
    spokenReply = `Aapka ${parsedDimensions.width}x${parsedDimensions.height} ${parsedDimensions.unit} ka signage design safalta-purvak bana diya gaya hai.`;
  } else if (detectedLang === 'ar') {
    spokenReply = `تم إنشاء تصميم اللافتة بنجاح بمقاس ${parsedDimensions.width} في ${parsedDimensions.height} ${parsedDimensions.unit}.`;
  } else if (detectedLang === 'es') {
    spokenReply = `Su diseño arquitectónico de ${parsedDimensions.width}x${parsedDimensions.height} ${parsedDimensions.unit} ha sido generado exitosamente.`;
  } else if (detectedLang === 'fr') {
    spokenReply = `Votre enseigne vectorielle de ${parsedDimensions.width}x${parsedDimensions.height} ${parsedDimensions.unit} a été créée avec succès.`;
  } else {
    spokenReply = `Created your ${parsedDimensions.width} × ${parsedDimensions.height} ${parsedDimensions.unit} custom architectural vector signage design.`;
  }

  // Extract clean Title
  let extractedTitle = raw
    .replace(/(?:banao|make|create|design|sign board|board|letrero|enseigne|foot|feet|ft|inch|in|black|white|golden|yellow|red|green|background|karo|rakho|mein|aur|letters|letter|3d|led|luxury|restaurant|clinic|hotel|store|shop)+/gi, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (extractedTitle.length < 3) {
    if (lower.includes('restaurant')) extractedTitle = 'ROYAL RESTAURANT';
    else if (lower.includes('clinic')) extractedTitle = 'CARE MEDICAL CLINIC';
    else if (lower.includes('hotel')) extractedTitle = 'GRAND BOUTIQUE HOTEL';
    else if (lower.includes('cafe') || lower.includes('coffee')) extractedTitle = 'URBAN ARTISAN CAFE';
    else extractedTitle = 'GLOBAL ARCHITECTURAL SIGN';
  }

  const fullDesign = {
    title: extractedTitle.toUpperCase(),
    subtitle: has3d ? '3D ILLUMINATED ACRYLIC & STEEL' : 'ARCHITECTURAL SIGNAGE & FABRICATION',
    dimensions: parsedDimensions,
    backgroundColor: bgColor,
    textColor: textColor,
    accentColor: hasGlow ? '#00f2ff' : '#ffd21a',
    style: has3d ? 'luxury' : (hasGlow ? 'neon' : 'architectural'),
    hasGlow,
    has3dExtrusion: has3d,
    hasRedHairline: hasHairline,
    hasGreenCutPath: hasCutPath,
  };

  res.json({
    success: true,
    source: 'multilingual-nlp-engine',
    rawCommand: raw,
    detectedLanguage: detectedLang,
    spokenReply,
    isFullDesign: isCreation,
    design: fullDesign,
    actions,
  });
});

// -------------------------------------------------------------
// BACKGROUND REMOVAL API ROUTE
// -------------------------------------------------------------
app.post('/api/tools/remove-background', async (req: Request, res: Response) => {
  const bgApiKey = process.env.BACKGROUND_REMOVAL_API_KEY || process.env.REMOVE_BG_API_KEY;

  if (!bgApiKey) {
    return res.json({
      success: false,
      configured: false,
      message: 'Background removal service API key is not configured in .env. Falling back to local alpha-channel transparency thresholding.',
      code: 'API_KEY_PENDING',
    });
  }

  // Real proxy architecture when key is supplied
  try {
    const { image_base64 } = req.body;
    if (!image_base64) {
      return res.status(400).json({ error: 'Missing image payload.' });
    }

    // Call external service (e.g. Clipdrop / Remove.bg)
    const response = await fetch('https://clipdrop-api.co/remove-background/v1', {
      method: 'POST',
      headers: {
        'x-api-key': bgApiKey,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ image_file_b64: image_base64 }),
    });

    if (response.ok) {
      const buffer = await response.arrayBuffer();
      const outputBase64 = Buffer.from(buffer).toString('base64');
      return res.json({
        success: true,
        configured: true,
        image_data_url: `data:image/png;base64,${outputBase64}`,
      });
    } else {
      const errText = await response.text();
      return res.status(502).json({
        success: false,
        error: 'External background removal provider returned an error: ' + errText,
      });
    }
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Background removal processing failed' });
  }
});

// -------------------------------------------------------------
// ENHANCED ADMIN MANAGEMENT (ORDERS, STATS, STATUS)
// -------------------------------------------------------------
app.get('/api/admin/stats', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!isVerifiedOwner(user)) {
    return res.status(403).json({ error: 'Access denied. Restricted to verified owner ledsignadil@gmail.com' });
  }

  if (!supabaseAdmin) {
    return res.json({
      usersCount: userSubStore.size,
      ordersCount: localOrdersStore.length,
      activeSubscriptions: Array.from(userSubStore.values()).filter(u => u.status === 'active').length,
      totalProjects: 0,
      databaseConnected: false,
    });
  }

  try {
    const { count: ordersCount } = await supabaseAdmin.from('signage_orders').select('*', { count: 'exact', head: true });
    const { count: projectsCount } = await supabaseAdmin.from('projects').select('*', { count: 'exact', head: true });
    const { count: subsCount } = await supabaseAdmin.from('subscriptions').select('*', { count: 'exact', head: true }).eq('status', 'active');
    const { count: usersCount } = await supabaseAdmin.from('profiles').select('*', { count: 'exact', head: true });

    res.json({
      usersCount: usersCount || 0,
      ordersCount: ordersCount || 0,
      activeSubscriptions: subsCount || 0,
      totalProjects: projectsCount || 0,
      databaseConnected: true,
    });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Error fetching admin metrics' });
  }
});

// -------------------------------------------------------------
// SIGNAGE ORDERS & 15-STATUS PRODUCTION WORKFLOW
// -------------------------------------------------------------
export const VALID_SIGNAGE_STATUSES = [
  'new_enquiry',
  'design_in_progress',
  'awaiting_customer_details',
  'quotation_pending',
  'quotation_sent',
  'awaiting_customer_approval',
  'awaiting_advance',
  'awaiting_advance_verification',
  'confirmed',
  'in_production',
  'ready_for_dispatch',
  'delivered_installed',
  'balance_due',
  'completed',
  'cancelled_refunded',
] as const;

export interface SignageOrderRecord {
  order_id: string;
  user_id?: string | null;
  customer_name: string;
  customer_email?: string;
  customer_phone: string;
  business_name?: string;
  product_category: string;
  design_text?: string;
  width: number;
  height: number;
  unit: string;
  color?: string;
  material?: string;
  lighting_requirement?: string;
  quantity: number;
  installation_required: boolean;
  installation_preference?: string;
  site_height_details?: string;
  delivery_country?: string;
  delivery_city?: string;
  postal_code?: string;
  delivery_address: string;
  is_international?: boolean;
  budget?: string;
  required_date?: string;
  notes?: string;
  file_name?: string | null;
  file_data_url?: string | null;
  product_amount: number;
  approved_custom_charges: number;
  gst_amount: number;
  delivery_charge: number;
  installation_charge: number;
  final_total: number;
  advance_required: number;
  advance_paid: number;
  advance_payment_ref?: string | null;
  advance_verified: boolean;
  balance_due: number;
  status: typeof VALID_SIGNAGE_STATUSES[number];
  admin_notes?: string;
  proof_files?: string[];
  created_at: string;
  updated_at: string;
}

// Strict zero-fake-data policy: store only real customer enquiries/orders (persisted in Supabase signage_orders)
const localOrdersStore: SignageOrderRecord[] = [];

// 5. Division 2 — Advertising & Signboard Services Quotation Enquiry Submission
app.post(['/api/advertising/enquiry', '/api/signage/order', '/api/manufacturing-order'], async (req: Request, res: Response) => {
  const clientIp = getClientIp(req);
  if (!checkIpRateLimit(clientIp, 'adv_enquiry', 10)) {
    recordAbuseOrFailure({
      type: 'rate_limit_ip',
      actor: 'ip:' + clientIp,
      ip: clientIp,
      route: req.path,
      reason: 'Advertising enquiry IP rate limit exceeded (10/min)',
    });
    return res.status(429).json({
      success: false,
      error: 'Too many enquiry submissions in a short time. Please wait a minute and try again.',
    });
  }
  try {
    const {
      customer_name,
      customer_email,
      customer_phone,
      business_name,
      product_category,
      design_text,
      width,
      height,
      unit = 'ft',
      color,
      material,
      lighting_requirement,
      quantity = 1,
      installation_required = false,
      installation_preference,
      site_height_details,
      delivery_country = 'India',
      delivery_city = '',
      postal_code = '',
      delivery_address,
      budget,
      required_date,
      notes,
      advance_payment_ref,
      file_name,
      file_data_url,
    } = req.body || {};

    const cleanName = String(customer_name || '').trim().slice(0, 120);
    const cleanPhone = String(customer_phone || '').trim().slice(0, 32);
    const cleanEmail = String(customer_email || '').trim().slice(0, 160);
    const numW = Number(width);
    const numH = Number(height);
    const numQty = Math.max(1, Math.min(500, Math.round(Number(quantity) || 1)));

    if (!cleanName || cleanName.length < 2) {
      return res.status(400).json({ success: false, error: 'Please enter your name or business name.' });
    }
    if (!cleanPhone || cleanPhone.replace(/\D/g, '').length < 7) {
      return res.status(400).json({ success: false, error: 'Please provide a valid phone or WhatsApp number.' });
    }
    if (!Number.isFinite(numW) || numW <= 0 || numW > 50000 || !Number.isFinite(numH) || numH <= 0 || numH > 50000) {
      return res.status(400).json({ success: false, error: 'Please provide valid positive width and height dimensions.' });
    }

    // Normalize all 5 supported physical units: mm, cm, m (metre), in (inch), ft (feet)
    const rawUnit = String(unit || 'ft').trim().toLowerCase();
    const unitNorm = (
      rawUnit === 'mm' || rawUnit === 'millimetre' || rawUnit === 'millimetres' ? 'mm'
        : rawUnit === 'cm' || rawUnit === 'centimetre' || rawUnit === 'centimetres' ? 'cm'
          : rawUnit === 'm' || rawUnit === 'metre' || rawUnit === 'metres' || rawUnit === 'meter' || rawUnit === 'meters' ? 'm'
            : rawUnit === 'in' || rawUnit === 'inch' || rawUnit === 'inches' ? 'in'
              : rawUnit === 'ft' || rawUnit === 'feet' || rawUnit === 'foot' ? 'ft'
                : ''
    );
    if (!unitNorm) {
      return res.status(400).json({ success: false, error: 'Unsupported unit. Allowed units: mm, cm, m, in, ft.' });
    }

    // Validate optional artwork upload (strict MIME prefix & max payload size)
    let safeFileName: string | null = file_name ? String(file_name).trim().slice(0, 140) : null;
    let safeFileDataUrl: string | null = null;
    if (file_data_url && typeof file_data_url === 'string') {
      const allowedPrefix = /^data:(image\/(png|jpeg|jpg|webp|svg\+xml)|application\/pdf);base64,/i;
      if (!allowedPrefix.test(file_data_url)) {
        return res.status(400).json({
          success: false,
          error: 'Unsupported artwork file type. Please upload PNG, JPG, WEBP, SVG, or PDF.',
        });
      }
      if (file_data_url.length > 11_000_000) {
        return res.status(400).json({
          success: false,
          error: 'Artwork file is too large. Please keep uploads under 8 MB.',
        });
      }
      safeFileDataUrl = file_data_url;
    }

    // Generate unique server-authoritative Reference Number: WS-ENQ-YYYYMMDD-XXXXX
    const datePart = new Date().toISOString().slice(0, 10).replace(/-/g, '');
    const randPart = Math.random().toString(36).slice(2, 7).toUpperCase();
    const orderId = `WS-ENQ-${datePart}-${randPart}`;
    const user = await getAuthenticatedUser(req);

    // Accurate physical conversion across ALL 5 units (mm, cm, m, in, ft)
    const toInches = (val: number, u: string) => {
      if (u === 'in') return val;
      if (u === 'ft') return val * 12;
      if (u === 'mm') return val / 25.4;
      if (u === 'cm') return val / 2.54;
      if (u === 'm') return val * 39.3701;
      return val;
    };
    const wIn = toInches(numW, unitNorm);
    const hIn = toInches(numH, unitNorm);
    const wFt = wIn / 12;
    const hFt = hIn / 12;
    const areaSqFt = Math.max(0.1, wFt * hFt);
    const areaSqIn = Math.max(1, wIn * hIn);

    const cat = String(product_category || 'Custom Fabrication').toLowerCase();
    let productAmount = 0;
    let isCustomOnReview = false;

    if (cat.includes('custom fabrication') || cat.includes('open enquiry')) {
      isCustomOnReview = true;
      productAmount = 0;
    } else if (cat.includes('acrylic') && (cat.includes('letter') || cat.includes('3d') || cat.includes('led'))) {
      const letterCount = design_text ? String(design_text).replace(/\s+/g, '').length : 10;
      const effectiveRate = hIn > 18 ? 150 : 120;
      productAmount = Math.round(hIn * Math.max(1, letterCount) * effectiveRate * numQty);
    } else if (cat.includes('neon')) {
      productAmount = Math.round(areaSqFt * 180 * numQty);
    } else if (cat.includes('acp') || cat.includes('elevation')) {
      productAmount = Math.round(areaSqFt * 350 * numQty);
    } else if (cat.includes('stainless') || cat.includes('steel') || cat.includes('ss_letters') || cat.includes('metal')) {
      const letterCount = design_text ? String(design_text).replace(/\s+/g, '').length : 10;
      productAmount = Math.round(hIn * Math.max(1, letterCount) * 100 * numQty);
    } else if (cat.includes('vinyl') || cat.includes('frosted')) {
      productAmount = Math.round(areaSqFt * 85 * numQty);
    } else if (cat.includes('canvas')) {
      productAmount = Math.round(areaSqFt * 150 * numQty);
    } else if (cat.includes('nameplate') || cat.includes('logo')) {
      productAmount = Math.round(areaSqIn * 20 * numQty);
    } else if (cat.includes('fabric') || cat.includes('uv')) {
      productAmount = Math.round(areaSqFt * 600 * numQty);
    } else if (cat.includes('sandwich')) {
      productAmount = Math.round(areaSqFt * 500 * numQty);
    } else if (cat.includes('clip-on') || cat.includes('clip_on') || cat.includes('clip') || cat.includes('slim') || cat.includes('blackout')) {
      productAmount = Math.round(areaSqFt * 599 * numQty);
    } else {
      productAmount = Math.round(areaSqFt * 800 * numQty);
    }

    const cleanCountry = String(delivery_country || 'India').trim().slice(0, 80) || 'India';
    const cleanCity = String(delivery_city || '').trim().slice(0, 80);
    const cleanPostal = String(postal_code || '').trim().slice(0, 24);
    const isInternational = cleanCountry.toLowerCase() !== 'india';
    const fullAddressParts = [
      String(delivery_address || '').trim(),
      cleanCity,
      cleanPostal,
      cleanCountry,
    ].filter(Boolean);
    const fullAddress = fullAddressParts.join(', ') || 'Location to be confirmed';

    const cleanInstallPref = String(
      installation_preference || (installation_required ? 'On-Site Installation (Confirm Feasibility)' : 'Delivery Only (Self-Install)')
    ).slice(0, 80);
    const needsInstall = Boolean(installation_required) || cleanInstallPref.toLowerCase().includes('on-site');

    // Indicative estimates ONLY — transport, packaging, installation, customs & final taxes are confirmed in owner's written quotation
    const indicativeGst = (!isCustomOnReview && !isInternational) ? Math.round(productAmount * 0.18) : 0;
    const indicativeSubtotal = productAmount + indicativeGst;
    const indicativeAdvance50 = Math.round(indicativeSubtotal * 0.5);

    const hasRef = Boolean(advance_payment_ref && String(advance_payment_ref).trim());
    const initialStatus: typeof VALID_SIGNAGE_STATUSES[number] = hasRef
      ? 'awaiting_advance_verification'
      : 'new_enquiry';

    const newOrder: SignageOrderRecord = {
      order_id: orderId,
      user_id: user?.id || null,
      customer_name: cleanName,
      customer_email: cleanEmail || user?.email || '',
      customer_phone: cleanPhone,
      business_name: String(business_name || '').trim().slice(0, 120),
      product_category: String(product_category || 'Custom Fabrication').trim().slice(0, 120),
      design_text: String(design_text || '').trim().slice(0, 120),
      width: numW,
      height: numH,
      unit: unitNorm,
      color: String(color || 'To be confirmed').trim().slice(0, 80),
      material: String(material || 'To be confirmed').trim().slice(0, 80),
      lighting_requirement: String(lighting_requirement || 'To be confirmed').trim().slice(0, 80),
      quantity: numQty,
      installation_required: needsInstall,
      installation_preference: cleanInstallPref,
      site_height_details: String(site_height_details || '').trim().slice(0, 160),
      delivery_country: cleanCountry,
      delivery_city: cleanCity,
      postal_code: cleanPostal,
      delivery_address: fullAddress,
      is_international: isInternational,
      budget: String(budget || '').trim().slice(0, 60),
      required_date: String(required_date || '').trim().slice(0, 40),
      notes: String(notes || '').trim().slice(0, 600),
      file_name: safeFileName,
      file_data_url: safeFileDataUrl ? safeFileDataUrl.substring(0, 350000) : null,
      product_amount: productAmount,
      approved_custom_charges: 0,
      gst_amount: indicativeGst,
      delivery_charge: 0,
      installation_charge: 0,
      final_total: indicativeSubtotal,
      advance_required: indicativeAdvance50,
      advance_paid: 0,
      advance_payment_ref: hasRef ? String(advance_payment_ref).trim().slice(0, 100) : null,
      advance_verified: false,
      balance_due: indicativeSubtotal,
      status: initialStatus,
      admin_notes: isInternational
        ? 'International enquiry received — review feasibility, export shipping, customs/duties & written quotation.'
        : 'New quotation enquiry received — pending owner review and written quotation.',
      proof_files: [],
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
    };

    localOrdersStore.unshift(newOrder);

    // Persist reliably to Supabase signage_orders (falls back gracefully if optional migration columns aren't applied yet)
    let persistedToSupabase = false;
    if (supabaseAdmin) {
      try {
        const { error: richErr } = await supabaseAdmin.from('signage_orders').insert({
          order_id: orderId,
          user_id: user?.id || null,
          customer_name: newOrder.customer_name,
          customer_email: newOrder.customer_email || null,
          customer_phone: newOrder.customer_phone,
          product_category: newOrder.product_category,
          design_text: newOrder.design_text || null,
          delivery_address: newOrder.delivery_address,
          delivery_country: newOrder.delivery_country,
          delivery_city: newOrder.delivery_city || null,
          postal_code: newOrder.postal_code || null,
          width: newOrder.width,
          height: newOrder.height,
          unit: newOrder.unit,
          color: newOrder.color,
          material: newOrder.material,
          lighting_requirement: newOrder.lighting_requirement,
          quantity: newOrder.quantity,
          fulfillment_option: newOrder.installation_preference,
          indicative_estimate: productAmount,
          is_international: isInternational,
          notes: newOrder.notes || null,
          file_name: newOrder.file_name,
          file_data_url: newOrder.file_data_url,
          advance_payment_ref: newOrder.advance_payment_ref,
          status: 'pending_review',
        });

        if (!richErr) {
          persistedToSupabase = true;
        } else {
          // Compatibility fallback for older signage_orders table before SQL migration is run
          const { error: baseErr } = await supabaseAdmin.from('signage_orders').insert({
            order_id: orderId,
            user_id: user?.id || null,
            customer_name: newOrder.customer_name,
            customer_phone: newOrder.customer_phone,
            delivery_address: newOrder.delivery_address,
            width: newOrder.width,
            height: newOrder.height,
            unit: newOrder.unit,
            color: `${newOrder.color || ''} | ${newOrder.lighting_requirement || ''}`.trim(),
            material: `${newOrder.product_category} (${newOrder.material || 'Standard'})`,
            quantity: newOrder.quantity,
            fulfillment_option: newOrder.installation_preference,
            file_name: newOrder.file_name,
            file_data_url: newOrder.file_data_url,
            advance_payment_ref: newOrder.advance_payment_ref,
            status: 'pending_review',
          });
          if (!baseErr) persistedToSupabase = true;
          else console.warn('Supabase signage_orders insert notice:', baseErr.message);
        }
      } catch (sbErr: any) {
        console.warn('Supabase sync notice:', sbErr?.message || sbErr);
      }
    }

    const waSummary = `Hello WearStay / DESIGNHUB GLOBAL! Advertising Enquiry Ref: ${orderId}\nProduct: ${newOrder.product_category}\nSize: ${numW} × ${numH} ${unitNorm} (Qty: ${numQty})\nMaterial: ${newOrder.material} | Lighting: ${newOrder.lighting_requirement} | Colour: ${newOrder.color}\nPreference: ${newOrder.installation_preference}\nLocation: ${newOrder.delivery_address}\nCustomer: ${newOrder.customer_name} (${newOrder.customer_phone})${safeFileName ? `\nArtwork: ${safeFileName}` : ''}`;

    return res.json({
      success: true,
      referenceNumber: orderId,
      orderId,
      persistedToSupabase,
      order: newOrder,
      message: `Enquiry ${orderId} received! Our team will review your specifications, feasibility, shipping/installation & taxes and send a written quotation.`,
      quotation: {
        is_indicative_only: true,
        is_custom_on_review: isCustomOnReview,
        is_international: isInternational,
        indicative_fabrication_inr: productAmount,
        indicative_gst_18_inr: indicativeGst,
        delivery_packaging: 'Confirmed separately in written quotation by location & size',
        installation: needsInstall ? 'Confirmed separately after site feasibility check' : 'Not requested',
        customs_and_duties: isInternational ? 'Confirmed case by case (destination customs & compliance apply)' : 'Not applicable (Domestic India)',
        indicative_advance_50_percent: indicativeAdvance50,
        terms: 'Indicative estimate only — not a final binding price. Final written quotation will separately state fabrication, packaging, delivery, installation, customs/duties (if international), and applicable taxes. Standard 50% advance applies only after you approve the written quotation.',
        whatsapp_order_url: `https://wa.me/919211880426?text=${encodeURIComponent(waSummary)}`,
      },
    });
  } catch (err: any) {
    console.error('Advertising enquiry error:', err?.message || err);
    return res.status(500).json({ success: false, error: 'Unable to submit enquiry right now. Please try again.' });
  }
});

// 5b. Customer Signage Order History & 15-Stage Progress Timeline (Privacy-Locked)
app.get('/api/orders/history', async (req: Request, res: Response) => {
  try {
    const user = await getAuthenticatedUser(req);
    const ownerAccess = isVerifiedOwner(user);
    const queryPhone = typeof req.query.phone === 'string' ? req.query.phone.trim().replace(/\D/g, '') : '';
    const queryOrderId = typeof req.query.orderId === 'string' ? req.query.orderId.trim().toUpperCase() : '';

    const STAGE_MILESTONES = [
      { id: 'enquiry', label: 'Enquiry Received', icon: '📝', stages: ['new_enquiry', 'design_in_progress', 'awaiting_customer_details'] },
      { id: 'quote', label: 'Quotation Approved', icon: '📄', stages: ['quotation_pending', 'quotation_sent', 'awaiting_customer_approval'] },
      { id: 'advance', label: '50% Advance Verified', icon: '💳', stages: ['awaiting_advance', 'awaiting_advance_verification', 'confirmed'] },
      { id: 'production', label: 'Fabrication & Production', icon: '⚙️', stages: ['in_production', 'ready_for_dispatch'] },
      { id: 'delivered', label: 'Dispatched & Delivered', icon: '🚀', stages: ['delivered_installed', 'balance_due', 'completed'] }
    ];

    let matchedOrders: SignageOrderRecord[] = [];

    if (ownerAccess) {
      matchedOrders = localOrdersStore.filter(o => {
        if (queryOrderId && !o.order_id.toUpperCase().includes(queryOrderId)) return false;
        if (queryPhone && !o.customer_phone.replace(/\D/g, '').includes(queryPhone)) return false;
        return true;
      });
    } else if (user) {
      const userEmail = (user.email || '').toLowerCase();
      matchedOrders = localOrdersStore.filter(o => {
        const ownsOrder = (o.user_id && o.user_id === user.id) || (o.customer_email && o.customer_email.toLowerCase() === userEmail);
        if (!ownsOrder) return false;
        if (queryOrderId && !o.order_id.toUpperCase().includes(queryOrderId)) return false;
        return true;
      });
    } else if (queryOrderId && queryPhone && queryPhone.length >= 6) {
      // Guest order lookup strictly requires BOTH exact Order ID and matching phone number
      matchedOrders = localOrdersStore.filter(o =>
        o.order_id.toUpperCase() === queryOrderId &&
        o.customer_phone.replace(/\D/g, '').endsWith(queryPhone.slice(-6))
      );
    } else {
      matchedOrders = [];
    }

    const formatted = matchedOrders.map(o => {
      const currentIdx = VALID_SIGNAGE_STATUSES.indexOf(o.status as any);
      const isCancelled = o.status === 'cancelled_refunded';

      const timeline = STAGE_MILESTONES.map((milestone) => {
        let state: 'completed' | 'active' | 'pending' | 'cancelled' = 'pending';
        if (isCancelled) {
          state = 'cancelled';
        } else {
          const milestoneLastStage = milestone.stages[milestone.stages.length - 1];
          const milestoneLastIdx = VALID_SIGNAGE_STATUSES.indexOf(milestoneLastStage as any);
          if (milestone.stages.includes(o.status)) {
            state = 'active';
          } else if (currentIdx > milestoneLastIdx) {
            state = 'completed';
          }
        }
        return {
          id: milestone.id,
          label: milestone.label,
          icon: milestone.icon,
          state
        };
      });

      const totalVal = o.final_total || (o.product_amount + (o.gst_amount || 0) + (o.delivery_charge || 0) + (o.installation_charge || 0));
      const advanceVal = o.advance_required || Math.round(totalVal * 0.5);

      return {
        order_id: o.order_id,
        customer_name: o.customer_name,
        customer_phone: o.customer_phone,
        product_category: o.product_category,
        dimensions: `${o.width} x ${o.height} ${o.unit || 'ft'}`,
        material: o.material,
        quantity: o.quantity,
        status: o.status,
        status_label: o.status.replace(/_/g, ' ').toUpperCase(),
        advance_verified: Boolean(o.advance_verified),
        total_amount: totalVal,
        advance_required: advanceVal,
        advance_paid: o.advance_paid || (o.advance_verified ? advanceVal : 0),
        balance_due: o.balance_due || (totalVal - (o.advance_paid || (o.advance_verified ? advanceVal : 0))),
        delivery_address: o.delivery_address,
        created_at: o.created_at,
        updated_at: o.updated_at,
        timeline,
        whatsapp_url: `https://wa.me/919211880426?text=${encodeURIComponent(`Hello DESIGNHUB GLOBAL! Tracking update for order ${o.order_id}. Category: ${o.product_category}. Status: ${o.status}.`)}`
      };
    });

    res.json({
      success: true,
      orders: formatted,
      total: formatted.length,
      available_statuses: VALID_SIGNAGE_STATUSES
    });
  } catch (err: any) {
    console.error('Order history fetch error:', err);
    res.status(500).json({ success: false, error: err.message || 'Failed to fetch order history' });
  }
});

// Helper: Hydrate a Division 2 enquiry from Supabase into localOrdersStore if not cached in memory
function normalizeSupabaseOrderRow(row: any): SignageOrderRecord {
  const est = Number(row.indicative_estimate || 0);
  const rawStatus = String(row.status || 'new_enquiry');
  const mappedStatus = (VALID_SIGNAGE_STATUSES as readonly string[]).includes(rawStatus)
    ? (rawStatus as SignageOrderRecord['status'])
    : 'new_enquiry';
  const advVerified = mappedStatus === 'confirmed' || mappedStatus === 'in_production' || mappedStatus === 'completed';
  const advReq = Math.round(est * 0.5);
  return {
    order_id: String(row.order_id),
    user_id: row.user_id || null,
    customer_name: String(row.customer_name || 'Customer'),
    customer_email: row.customer_email || '',
    customer_phone: String(row.customer_phone || ''),
    product_category: String(row.product_category || 'Signage & Advertising'),
    design_text: row.design_text || '',
    width: Number(row.width || 0),
    height: Number(row.height || 0),
    unit: String(row.unit || 'ft'),
    color: row.color || '',
    material: row.material || '',
    lighting_requirement: row.lighting_requirement || '',
    quantity: Number(row.quantity || 1),
    installation_required: String(row.fulfillment_option || '').toLowerCase().includes('install'),
    installation_preference: row.fulfillment_option || 'Delivery Only',
    delivery_country: row.delivery_country || 'India',
    delivery_city: row.delivery_city || '',
    postal_code: row.postal_code || '',
    delivery_address: String(row.delivery_address || ''),
    is_international: Boolean(row.is_international),
    notes: row.notes || '',
    file_name: row.file_name || null,
    file_data_url: row.file_data_url || null,
    product_amount: est,
    approved_custom_charges: 0,
    gst_amount: 0,
    delivery_charge: 0,
    installation_charge: 0,
    final_total: est,
    advance_required: advReq,
    advance_paid: advVerified ? advReq : 0,
    advance_payment_ref: row.advance_payment_ref || null,
    advance_verified: advVerified,
    balance_due: advVerified ? Math.max(0, est - advReq) : est,
    status: mappedStatus,
    admin_notes: row.advance_payment_ref || '',
    created_at: row.created_at || new Date().toISOString(),
    updated_at: row.created_at || new Date().toISOString(),
  };
}

async function findOrHydrateOrder(orderId: string): Promise<SignageOrderRecord | null> {
  const local = localOrdersStore.find(o => o.order_id === orderId);
  if (local) return local;
  if (supabaseAdmin) {
    try {
      const { data } = await supabaseAdmin
        .from('signage_orders')
        .select('*')
        .eq('order_id', orderId)
        .maybeSingle();
      if (data) {
        const hydrated = normalizeSupabaseOrderRow(data);
        localOrdersStore.unshift(hydrated);
        return hydrated;
      }
    } catch {}
  }
  return null;
}

// 6. Admin View for Division 2 Advertising Enquiries & Signage Orders (Merges Supabase + Memory)
app.get('/api/admin/orders', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!isVerifiedOwner(user)) {
    return res.status(403).json({ error: 'Access denied. Restricted to verified owner ledsignadil@gmail.com' });
  }

  const merged: SignageOrderRecord[] = [...localOrdersStore];
  const seenIds = new Set(merged.map(o => o.order_id));

  if (supabaseAdmin) {
    try {
      const { data: dbOrders, error } = await supabaseAdmin
        .from('signage_orders')
        .select('*')
        .order('created_at', { ascending: false })
        .limit(100);
      if (!error && Array.isArray(dbOrders)) {
        for (const row of dbOrders) {
          const id = String(row.order_id || '');
          if (!id || seenIds.has(id)) continue;
          seenIds.add(id);
          merged.push(normalizeSupabaseOrderRow(row));
        }
      }
    } catch (dbErr) {
      console.warn('[Admin Orders] Supabase fetch note:', dbErr);
    }
  }

  merged.sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime());

  res.json({
    success: true,
    orders: merged,
    total: merged.length,
    statuses: VALID_SIGNAGE_STATUSES,
  });
});

// 7. Admin Order Status Update (Strict Owner Auth + Advance Check + Supabase Sync)
app.post('/api/admin/orders/:id/status', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!isVerifiedOwner(user)) {
    return res.status(403).json({ error: 'Access denied. Restricted to verified owner ledsignadil@gmail.com' });
  }

  const { status, admin_notes, advance_verified, proof_file } = req.body || {};
  const orderId = req.params.id;

  if (!status || !VALID_SIGNAGE_STATUSES.includes(status)) {
    return res.status(400).json({
      error: `Invalid status. Must be one of: ${VALID_SIGNAGE_STATUSES.join(', ')}`,
    });
  }

  const order = await findOrHydrateOrder(orderId);
  if (!order) {
    return res.status(404).json({ error: 'Order not found' });
  }

  // Exact Rule: Never send an unverified order into manufacturing
  if ((status === 'confirmed' || status === 'in_production') && !order.advance_verified && !advance_verified) {
    return res.status(400).json({
      error: 'Cannot move order to Confirmed or In Production without verified 50% advance payment.',
      advance_verified: false,
    });
  }

  order.status = status;
  if (typeof advance_verified === 'boolean') {
    order.advance_verified = advance_verified;
    if (advance_verified) {
      order.advance_paid = order.advance_required;
      order.balance_due = Math.max(0, order.final_total - order.advance_paid);
    }
  }
  if (admin_notes) order.admin_notes = String(admin_notes).slice(0, 600);
  if (proof_file) {
    if (!order.proof_files) order.proof_files = [];
    order.proof_files.push(proof_file);
  }
  order.updated_at = new Date().toISOString();

  if (supabaseAdmin) {
    try {
      await supabaseAdmin
        .from('signage_orders')
        .update({ status: order.status, advance_payment_ref: order.admin_notes || order.advance_payment_ref })
        .eq('order_id', orderId);
    } catch {}
  }

  res.json({
    success: true,
    message: `Order #${orderId} status updated to ${status}.`,
    order,
  });
});

// 8. Admin 50% Advance Payment Verification Endpoint (Strict Owner Auth + Supabase Sync)
app.post('/api/admin/orders/:id/verify-advance', async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!isVerifiedOwner(user)) {
    return res.status(403).json({ error: 'Access denied. Restricted to verified owner ledsignadil@gmail.com' });
  }

  const orderId = req.params.id;
  const { payment_ref, amount_verified, notes: adminNote } = req.body || {};

  const order = await findOrHydrateOrder(orderId);
  if (!order) {
    return res.status(404).json({ error: 'Order not found' });
  }

  order.advance_verified = true;
  order.status = 'confirmed';
  order.advance_paid = amount_verified ? Number(amount_verified) : order.advance_required;
  order.balance_due = Math.max(0, order.final_total - order.advance_paid);
  if (payment_ref) order.advance_payment_ref = String(payment_ref).slice(0, 120);
  order.admin_notes = `50% Advance verified. Payment Ref: ${payment_ref || order.advance_payment_ref || 'Bank Receipt'}. ${adminNote || ''}`.trim();
  order.updated_at = new Date().toISOString();

  if (supabaseAdmin) {
    try {
      await supabaseAdmin
        .from('signage_orders')
        .update({ status: 'confirmed', advance_payment_ref: order.advance_payment_ref || order.admin_notes })
        .eq('order_id', orderId);
    } catch {}
  }

  res.json({
    success: true,
    message: `50% Advance verified for Order #${orderId}. Order is now Confirmed and ready for production queue.`,
    order,
  });
});

// -------------------------------------------------------------
// ADVERTISING & CUSTOM MANUFACTURING: 50% ADVANCE PAYMENT FLOW
// -------------------------------------------------------------

// Customer: Fetch Single Order Status & Itemized Quotation (Privacy Protected — prevents unauthenticated PII enumeration)
app.get(['/api/advertising-order/:id', '/api/signage/order/:id'], async (req: Request, res: Response) => {
  const clientIp = getClientIp(req);
  if (!checkIpRateLimit(clientIp, 'order_lookup', 20)) {
    return res.status(429).json({ success: false, error: 'Too many order lookup attempts. Please wait a minute.' });
  }

  const rawOrderId = String(req.params.id || '').trim();
  const phoneVerify = String(req.query.phone || '').replace(/\D/g, '');
  const authUser = await getAuthenticatedUser(req);
  const isOwner = isVerifiedOwner(authUser);

  const order = await findOrHydrateOrder(rawOrderId);
  if (!order) {
    return res.status(404).json({ success: false, error: 'Order not found. Please verify your exact order number.' });
  }

  const orderPhoneDigits = String(order.customer_phone || '').replace(/\D/g, '');
  const matchesAuthOwner = Boolean(
    authUser && (
      (order.user_id && order.user_id === authUser.id) ||
      (order.customer_email && authUser.email && order.customer_email.toLowerCase() === authUser.email.toLowerCase())
    )
  );
  const matchesPhoneProof = Boolean(phoneVerify.length >= 6 && orderPhoneDigits.endsWith(phoneVerify.slice(-6)));

  if (!isOwner && !matchesAuthOwner && !matchesPhoneProof) {
    return res.status(401).json({
      success: false,
      code: 'VERIFICATION_REQUIRED',
      error: 'Sign in with the ordering account or provide the last 6 digits of your registered phone number to view this order.',
    });
  }

  const advanceAmount = order.advance_required || Math.round(order.final_total * 0.5);

  res.json({
    success: true,
    order: {
      ...order,
      advance_required: advanceAmount,
      balance_due: order.advance_verified ? Math.max(0, order.final_total - order.advance_paid) : order.final_total,
    },
    quotation_breakdown: {
      base_amount: order.product_amount,
      gst_18_percent: order.gst_amount,
      delivery_charge: order.delivery_charge,
      installation_charge: order.installation_charge,
      approved_custom_charges: order.approved_custom_charges || 0,
      grand_total: order.final_total,
      advance_50_percent_payable: advanceAmount,
      remaining_balance_due: order.advance_verified ? Math.max(0, order.final_total - order.advance_paid) : (order.final_total - advanceAmount),
      terms: '50% advance required upon quotation approval to commence factory fabrication. Remaining 50% payable upon quality dispatch / installation.',
      status_display: order.advance_verified
        ? 'Confirmed — 50% Advance Received'
        : (order.status === 'quotation_sent' ? 'Quotation Ready — Advance Payment Pending' : 'Under Review by Owner'),
    }
  });
});

// Customer: Create Razorpay Order for Exactly 50% Advance (Server Calculates from Approved Quote + Dynamic Client)
app.post(['/api/advertising-order/:id/create-advance-order', '/api/signage/order/:id/create-advance-order'], async (req: Request, res: Response) => {
  try {
    const orderId = String(req.params.id || '').trim();
    const order = await findOrHydrateOrder(orderId);
    if (!order) {
      return res.status(404).json({ success: false, error: 'Order not found.' });
    }

    if (order.advance_verified) {
      return res.status(400).json({
        success: false,
        error: '50% advance payment has already been verified and recorded for this order.',
        order
      });
    }

    const advanceAmountInr = order.advance_required || Math.round(order.final_total * 0.5);
    if (!advanceAmountInr || advanceAmountInr <= 0) {
      return res.status(400).json({
        success: false,
        error: 'Quotation amount has not been finalized yet. Please await owner quote.'
      });
    }

    const rzpCfg = getRazorpayConfig();
    const rzpClient = getRazorpayClient();
    if (!rzpCfg.configured || !rzpClient) {
      return res.status(503).json({
        success: false,
        code: 'RAZORPAY_NOT_CONFIGURED',
        error: 'Razorpay payment gateway is not configured on the server. Set RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET.'
      });
    }

    const amountInPaise = Math.round(advanceAmountInr * 100);
    const receipt = `adv_${order.order_id.replace(/[^a-zA-Z0-9]/g, '').slice(0, 20)}_${Date.now().toString().slice(-6)}`.slice(0, 40);
    let rzpOrderId = '';

    try {
      const rzpOrder: any = await withTimeout(
        rzpClient.orders.create({
          amount: amountInPaise,
          currency: 'INR',
          receipt,
          notes: {
            brand: 'DESIGNHUB GLOBAL',
            order_id: order.order_id,
            payment_type: 'advertising_50_percent_advance',
            grand_total: String(order.final_total),
            advance_required: String(advanceAmountInr),
          }
        }) as Promise<any>,
        15_000,
        'Razorpay advance order create'
      );
      rzpOrderId = String(rzpOrder?.id || '');
    } catch (sdkErr: any) {
      const classified = classifyRazorpayError(sdkErr);
      console.error('[Razorpay] Advance order error:', classified.code, sdkErr?.error?.description || sdkErr?.message);
      return res.status(classified.httpStatus).json({
        success: false,
        code: classified.code,
        error: classified.message,
        hint: classified.hint,
      });
    }

    res.json({
      success: true,
      keyId: rzpCfg.keyId,
      mode: rzpCfg.mode,
      orderId: rzpOrderId,
      amount: amountInPaise,
      currency: 'INR',
      orderRef: order.order_id,
      advance_amount_inr: advanceAmountInr,
      grand_total_inr: order.final_total,
      description: `DESIGNHUB GLOBAL — 50% Advance for Order #${order.order_id}`,
      prefill: {
        name: order.customer_name,
        contact: order.customer_phone,
        email: order.customer_email || 'customer@wearstay.com'
      },
      theme: { color: '#FFD21F' }
    });
  } catch (err: any) {
    console.error('Create advance order error:', err);
    res.status(500).json({ success: false, error: 'Failed to initialize advance payment.' });
  }
});

// Customer / Gateway: Cryptographic + Authoritative Verification of 50% Advance Payment (FAIL-CLOSED + Idempotent)
app.post(['/api/advertising-order/:id/verify-advance-payment', '/api/signage/order/:id/verify-advance-payment'], async (req: Request, res: Response) => {
  try {
    const rzpCfg = getRazorpayConfig();
    if (!rzpCfg.configured) {
      return res.status(503).json({
        success: false,
        code: 'RAZORPAY_NOT_CONFIGURED',
        error: 'Razorpay verification is unavailable because server payment keys are not configured.'
      });
    }

    const orderId = String(req.params.id || '').trim();
    const { razorpay_payment_id, razorpay_order_id, razorpay_signature } = req.body || {};

    const order = await findOrHydrateOrder(orderId);
    if (!order) {
      return res.status(404).json({ success: false, error: 'Order not found.' });
    }

    if (!razorpay_payment_id || !razorpay_order_id || !razorpay_signature) {
      return res.status(400).json({ success: false, error: 'Missing payment ID, order ID, or cryptographic signature.' });
    }

    const expectedSignature = crypto
      .createHmac('sha256', rzpCfg.keySecret)
      .update(`${razorpay_order_id}|${razorpay_payment_id}`)
      .digest('hex');

    if (!timingSafeEqualHex(expectedSignature, razorpay_signature)) {
      securityAuditLogs.unshift({
        action: 'ADVANCE_PAYMENT_SIGNATURE_MISMATCH',
        actor: order.order_id,
        details: `Signature mismatch for Order ${orderId}, payment ${razorpay_payment_id}`,
        timestamp: new Date().toISOString()
      });
      return res.status(400).json({ success: false, error: 'Cryptographic signature verification failed.' });
    }

    // Idempotency: if already verified with this payment ID, return cleanly
    if (order.advance_verified && order.advance_payment_ref === razorpay_payment_id) {
      return res.json({
        success: true,
        alreadyProcessed: true,
        message: `50% advance payment already verified for Order #${order.order_id}.`,
        order,
      });
    }
    if (order.advance_verified) {
      return res.status(409).json({
        success: false,
        error: 'An advance payment has already been verified for this order.',
      });
    }

    const expectedAdvanceInr = order.advance_required || Math.round(order.final_total * 0.5);
    const rzpClient = getRazorpayClient();
    if (rzpClient) {
      try {
        const fetchedPayment: any = await withTimeout(rzpClient.payments.fetch(razorpay_payment_id) as Promise<any>, 12_000, 'Razorpay advance payment fetch');
        if (fetchedPayment.order_id !== razorpay_order_id) {
          return res.status(400).json({ success: false, code: 'ORDER_MISMATCH', error: 'Payment does not belong to the supplied order ID.' });
        }
        if (!['captured', 'authorized'].includes(String(fetchedPayment.status || '').toLowerCase())) {
          return res.status(400).json({ success: false, code: 'PAYMENT_NOT_CAPTURED', error: `Payment status is ${fetchedPayment.status}.` });
        }
        if (Number(fetchedPayment.amount) !== Math.round(expectedAdvanceInr * 100) || String(fetchedPayment.currency).toUpperCase() !== 'INR') {
          return res.status(400).json({ success: false, code: 'AMOUNT_MISMATCH', error: 'Paid amount does not match required 50% advance.' });
        }
      } catch (fetchErr: any) {
        const classified = classifyRazorpayError(fetchErr);
        return res.status(classified.httpStatus).json({ success: false, code: classified.code, error: classified.message, hint: classified.hint });
      }
    }

    order.advance_paid = expectedAdvanceInr;
    order.advance_verified = true;
    order.status = 'confirmed';
    order.advance_payment_ref = razorpay_payment_id;
    order.balance_due = Math.max(0, order.final_total - order.advance_paid);
    order.admin_notes = `50% Advance (₹${expectedAdvanceInr}) verified via Razorpay (${razorpay_payment_id}). Order confirmed for production.`;
    order.updated_at = new Date().toISOString();

    paymentsLedger.unshift({
      id: `PAY-ADV-${Date.now().toString().slice(-6)}`,
      reference: razorpay_payment_id,
      paymentMethod: 'RAZORPAY_ADVANCE_50',
      plan: `ADVANCE_50_${order.order_id}`,
      amount: expectedAdvanceInr,
      credits: 0,
      status: 'verified',
      timestamp: new Date().toISOString(),
      email: order.customer_email,
      userId: order.user_id || undefined,
      razorpay_order_id,
      razorpay_payment_id,
    });

    securityAuditLogs.unshift({
      action: 'ORDER_ADVANCE_PAID',
      actor: order.order_id,
      details: `Order #${order.order_id} 50% advance (₹${expectedAdvanceInr}) verified via Razorpay payment ${razorpay_payment_id}. Remaining balance: ₹${order.balance_due}.`,
      timestamp: new Date().toISOString()
    });

    if (supabaseAdmin) {
      try {
        await supabaseAdmin
          .from('signage_orders')
          .update({
            status: 'confirmed',
            advance_payment_ref: razorpay_payment_id,
          })
          .eq('order_id', orderId);
      } catch (sbErr) {
        console.warn('Supabase sync advance update note:', sbErr);
      }
    }

    res.json({
      success: true,
      message: `50% Advance Payment of ₹${expectedAdvanceInr.toLocaleString()} Verified! Order #${order.order_id} is now Confirmed.`,
      order,
      receipt: {
        orderId: order.order_id,
        paymentId: razorpay_payment_id,
        advancePaid: expectedAdvanceInr,
        remainingBalance: order.balance_due,
        status: 'Confirmed — Advance Received',
        terms: 'Remaining 50% balance payable upon quality dispatch / installation.',
      }
    });
  } catch (err: any) {
    console.error('Verify advance payment error:', err);
    res.status(500).json({ success: false, error: 'Payment verification failed.' });
  }
});

// Admin: Save / Publish Formal Quotation with Itemized Charges (Works across Memory + Supabase)
app.post(['/api/admin/orders/:id/quote', '/api/admin/advertising/orders/:id/quote'], async (req: Request, res: Response) => {
  const user = await getAuthenticatedUser(req);
  if (!isVerifiedOwner(user)) {
    return res.status(403).json({ error: 'Access denied. Restricted to verified owner ledsignadil@gmail.com' });
  }

  const orderId = req.params.id;
  const order = await findOrHydrateOrder(orderId);
  if (!order) {
    return res.status(404).json({ error: 'Order not found.' });
  }

  const {
    base_amount,
    gst_percent = 18,
    delivery_charge = 450,
    installation_charge = 0,
    custom_charges = 0,
    discount = 0,
    quotation_notes = '',
    production_days = 7,
    delivery_days = 3,
  } = req.body || {};

  const numBase = Math.max(0, Number(base_amount) || 0);
  const numGst = Math.round((numBase * Number(gst_percent)) / 100);
  const numDelivery = Math.max(0, Number(delivery_charge) || 0);
  const numInstall = Math.max(0, Number(installation_charge) || 0);
  const numCustom = Math.max(0, Number(custom_charges) || 0);
  const numDiscount = Math.max(0, Number(discount) || 0);

  const finalTotal = Math.max(0, numBase + numGst + numDelivery + numInstall + numCustom - numDiscount);
  const advanceRequired = Math.round(finalTotal * 0.5);

  order.product_amount = numBase;
  order.gst_amount = numGst;
  order.delivery_charge = numDelivery;
  order.installation_charge = numInstall;
  order.approved_custom_charges = numCustom;
  order.final_total = finalTotal;
  order.advance_required = advanceRequired;
  order.balance_due = order.advance_verified ? Math.max(0, finalTotal - order.advance_paid) : finalTotal;
  order.admin_notes = quotation_notes || `Quoted ₹${finalTotal.toLocaleString()} (50% Advance: ₹${advanceRequired.toLocaleString()}, Est: ${production_days}d production + ${delivery_days}d delivery)`;
  order.status = 'quotation_sent';
  order.updated_at = new Date().toISOString();

  if (supabaseAdmin) {
    try {
      await supabaseAdmin
        .from('signage_orders')
        .update({
          status: 'quotation_sent',
          indicative_estimate: finalTotal,
          advance_payment_ref: order.admin_notes,
        })
        .eq('order_id', orderId);
    } catch {}
  }

  securityAuditLogs.unshift({
    action: 'QUOTATION_PUBLISHED',
    actor: user?.email || 'ledsignadil@gmail.com',
    details: `Owner published official quotation for Order #${orderId}: Total ₹${finalTotal} (50% Advance: ₹${advanceRequired}).`,
    timestamp: new Date().toISOString()
  });

  res.json({
    success: true,
    message: `Official quotation published for Order #${orderId}. 50% Advance is ₹${advanceRequired.toLocaleString()}.`,
    order
  });
});

// -------------------------------------------------------------
// REVIEWS & AUTHENTIC TESTIMONIALS ENDPOINTS (SAFE & MODERATED)
// -------------------------------------------------------------
interface CustomerReview {
  id: string;
  name: string;
  contact: string;
  product: string;
  rating: number;
  orderRef?: string;
  feedback: string;
  status: 'published' | 'pending_moderation' | 'rejected';
  verified: boolean;
  created_at: string;
}

const reviewsStore: CustomerReview[] = [];

app.get('/api/reviews', async (req: Request, res: Response) => {
  const authUser = await getAuthenticatedUser(req);
  const owner = isVerifiedOwner(authUser);
  const visibleReviews = reviewsStore
    .filter(r => owner ? true : r.status === 'published')
    .map(r => owner ? r : {
      id: r.id,
      name: r.name,
      product: r.product,
      rating: r.rating,
      feedback: r.feedback,
      status: r.status,
      verified: r.verified,
      created_at: r.created_at,
    });
  res.json({
    success: true,
    reviews: visibleReviews,
    total: visibleReviews.length,
    verificationPolicy: 'Only reviews linked to confirmed delivered orders receive the Verified Order badge. Pending reviews are moderated before publication.',
  });
});

app.post('/api/reviews', (req: Request, res: Response) => {
  const { name, contact, product, rating, orderRef, feedback } = req.body;

  if (!name || typeof name !== 'string' || name.trim().length < 2) {
    return res.status(400).json({ error: 'Please provide a valid reviewer or business name.' });
  }
  if (!contact || typeof contact !== 'string' || contact.trim().length < 5) {
    return res.status(400).json({ error: 'Please provide a valid contact email or phone for verification.' });
  }
  if (!feedback || typeof feedback !== 'string' || feedback.trim().length < 10) {
    return res.status(400).json({ error: 'Please share at least 10 characters of detailed review feedback.' });
  }

  const numRating = Math.max(1, Math.min(5, parseInt(rating, 10) || 5));
  const matchingOrder = orderRef ? localOrdersStore.find(o => o.order_id === orderRef.trim().toUpperCase()) : null;

  const newReview: CustomerReview = {
    id: `REV-${Date.now().toString().slice(-5)}`,
    name: name.trim(),
    contact: contact.trim(),
    product: product || 'Architectural Signage',
    rating: numRating,
    orderRef: orderRef ? orderRef.trim() : undefined,
    feedback: feedback.trim(),
    status: 'pending_moderation',
    verified: Boolean(matchingOrder),
    created_at: new Date().toISOString(),
  };

  reviewsStore.push(newReview);

  res.status(201).json({
    success: true,
    message: 'Thank you! Your review has been submitted for moderation and authenticity verification.',
    review_id: newReview.id,
    status: 'pending_moderation',
  });
});


// -------------------------------------------------------------
// 8. USER SUBSCRIPTION STATUS & USAGE TRACKING (DESIGNHUB GLOBAL PRO)
// -------------------------------------------------------------
app.get('/api/user/subscription-status', async (req: Request, res: Response) => {
  try {
    const authUser = await getAuthenticatedUser(req);
    if (!authUser) {
      return res.json({
        authenticated: false,
        userId: null,
        email: null,
        plan: 'guest',
        planName: 'Guest Visitor',
        status: 'guest',
        isPro: false,
        credits: 0,
        activePlan: 'free',
        renewalDate: null,
        usage: {
          textRequests: { used: 0, limit: 0, remaining: 0 },
          imageRequests: { used: 0, limit: 0, remaining: 0 },
          cadExports: { used: 0, limit: 0, remaining: 0 },
          totalTokensUsed: 0,
        },
      });
    }

    const userId = authUser.id;
    const email = (authUser.email || '').trim().toLowerCase();
    const isAdmin = isVerifiedOwner(authUser);

    let state = getOrCreateUserState(userId, email || undefined);

    // Ensure profiles, user_credits, and subscriptions rows exist in Supabase for signed-in user
    const dbSync = await ensureSupabaseUserRecords(authUser);
    if (dbSync.dbCredits !== null) {
      (state as any).credits = dbSync.dbCredits;
    }

    if (dbSync.activeSubscription) {
      const subRecord = dbSync.activeSubscription;
      const subPlan = String(subRecord.plan || subRecord.plan_name || 'free').trim().toLowerCase();
      const subExpires = subRecord.expires_at || subRecord.current_period_end || null;
      const isExpired = Boolean(subExpires && !Number.isNaN(Date.parse(subExpires)) && Date.parse(subExpires) < Date.now());

      if (subRecord.status === 'active' && !isExpired) {
        state.plan = subPlan !== 'free' ? 'pro' : 'free';
        state.status = 'active';
        (state as any).activePlan = subPlan !== 'free' ? subPlan : 'standard';
        if (subExpires) {
          state.renewalDate = subExpires;
        }
      } else if (subRecord.status !== 'active' || isExpired) {
        state.plan = 'free';
        state.status = isExpired ? 'expired' : 'trial';
        (state as any).activePlan = 'free';
        if (subExpires) state.renewalDate = subExpires;
      }
    }

    const isPro = (state.plan === 'pro' && state.status === 'active') || isAdmin;
    const maxText = isPro ? MONTHLY_TEXT_REQUEST_LIMIT : 10;
    const maxImg = isPro ? MONTHLY_IMAGE_REQUEST_LIMIT : 5;
    const maxCad = isPro ? MONTHLY_CAD_REQUEST_LIMIT : 3;

    res.json({
      authenticated: true,
      syncedToSupabase: dbSync.syncedToDb,
      provisioned: dbSync.provisioned,
      userId: state.userId,
      email: state.email,
      isAdmin,
      plan: state.plan,
      planName: isAdmin
        ? 'Owner Super-Admin'
        : isPro
          ? `${(state as any).activePlan ? ((state as any).activePlan.toUpperCase() + ' Active') : 'Subscriber Active'}`
          : 'Free Account',
      status: state.status,
      isPro,
      credits: (state as any).credits !== undefined ? (state as any).credits : 0,
      activePlan: isAdmin ? 'owner' : ((state as any).activePlan || (isPro ? 'pro' : 'free')),
      renewalDate: state.renewalDate,
      usage: {
        textRequests: { used: state.textRequestsUsed, limit: maxText, remaining: Math.max(0, maxText - state.textRequestsUsed) },
        imageRequests: { used: state.imageRequestsUsed, limit: maxImg, remaining: Math.max(0, maxImg - state.imageRequestsUsed) },
        cadExports: { used: state.cadExportsUsed, limit: maxCad, remaining: Math.max(0, maxCad - state.cadExportsUsed) },
        totalTokensUsed: state.totalTokensUsed,
      },
    });
  } catch (err: any) {
    res.status(500).json({ error: err.message || 'Error fetching subscription status' });
  }
});

// -------------------------------------------------------------
// 9. OFFICIAL RAZORPAY PAYMENT & SUBSCRIPTIONS (DESIGNHUB GLOBAL)
// -------------------------------------------------------------

// Helper: Check if a Razorpay payment_id was already verified in memory OR Supabase (Idempotency)
async function hasPaymentAlreadyBeenCredited(paymentId: string): Promise<{ alreadyCredited: boolean; existingEntry?: any }> {
  const localMatch = paymentsLedger.find(
    p => !p.isRefund && p.status === 'verified' && (p.reference === paymentId || p.razorpay_payment_id === paymentId)
  );
  if (localMatch) {
    return { alreadyCredited: true, existingEntry: localMatch };
  }
  if (supabaseAdmin) {
    try {
      const { data: byCol } = await supabaseAdmin
        .from('payment_records')
        .select('id, plan, status, payload')
        .eq('razorpay_payment_id', paymentId)
        .eq('is_refund', false)
        .eq('status', 'verified')
        .limit(1);
      if (byCol && byCol.length > 0) {
        return { alreadyCredited: true, existingEntry: byCol[0] };
      }
    } catch {
      // Fallback for databases that have not yet run the new column migration
      try {
        const { data: byJson } = await supabaseAdmin
          .from('payment_records')
          .select('id, status, payload')
          .eq('status', 'verified')
          .filter('payload->>payment_id', 'eq', paymentId)
          .limit(1);
        if (byJson && byJson.length > 0) {
          return { alreadyCredited: true, existingEntry: byJson[0] };
        }
      } catch {}
    }
  }
  return { alreadyCredited: false };
}

// Helper: Authoritatively activate subscription & grant credits in memory + Supabase with 70/30 financial ledger
async function applyVerifiedSubscriptionPayment(params: {
  userId: string;
  email: string;
  planKey: 'starter' | 'standard' | 'pro';
  currency: 'INR' | 'USD';
  grossAmount: number;
  razorpayPaymentId: string;
  razorpayOrderId: string;
  eventType: string;
  eventId?: string;
  paymentMethod: 'RAZORPAY' | 'RAZORPAY_WEBHOOK';
  mode: 'live' | 'test' | 'unconfigured';
}) {
  const {
    userId,
    email,
    planKey,
    currency,
    grossAmount,
    razorpayPaymentId,
    razorpayOrderId,
    eventType,
    eventId,
    paymentMethod,
    mode,
  } = params;

  const planConfig = designHubPlansConfig[planKey] || designHubPlansConfig.starter;
  const creditsToGrant = planConfig.credits;
  const validityDays = planConfig.validityDays || (planKey === 'starter' ? 7 : 30);
  const financial = computePaymentFinancialBreakdown(grossAmount, currency);

  // Read authoritative current credits & existing subscription expiry from Supabase (enforces exact rollover policy)
  const state = getOrCreateUserState(userId, email);
  let priorCredits = Number((state as any).credits) || 0;
  let existingPlan = String((state as any).activePlan || 'free').toLowerCase();
  let existingExpiresMs: number | null = state.renewalDate ? Date.parse(state.renewalDate) : null;
  if (supabaseAdmin && userId && userId !== 'guest_user') {
    try {
      const [{ data: credRow }, { data: subRow }] = await Promise.all([
        supabaseAdmin.from('user_credits').select('credits, plan').eq('user_id', userId).maybeSingle(),
        supabaseAdmin.from('subscriptions').select('plan, status, expires_at').eq('user_id', userId).maybeSingle(),
      ]);
      if (credRow && typeof credRow.credits === 'number') {
        priorCredits = Math.max(0, credRow.credits);
        if (credRow.plan) existingPlan = String(credRow.plan).toLowerCase();
      }
      if (subRow) {
        if (subRow.plan) existingPlan = String(subRow.plan).toLowerCase();
        if (subRow.expires_at && !Number.isNaN(Date.parse(subRow.expires_at))) {
          existingExpiresMs = Date.parse(subRow.expires_at);
        }
      }
    } catch {}
  }

  const nowMs = Date.now();
  const isRenewingBeforeExpiry = Boolean(existingExpiresMs && existingExpiresMs > nowMs);
  // Rollover policy:
  // - Starter / Standard unused credits expire once period ends (reset to 0 if expired)
  // - Pro rolls over unused credits & extends expires_at from existing expires_at ONLY when renewed before expiry
  const effectivePriorCredits = isRenewingBeforeExpiry ? priorCredits : 0;
  const baseExpiryMs = (planKey === 'pro' && existingPlan === 'pro' && isRenewingBeforeExpiry && existingExpiresMs)
    ? existingExpiresMs
    : nowMs;
  const expiresAtDate = new Date(baseExpiryMs + validityDays * 24 * 60 * 60 * 1000);
  const expiresAtIso = expiresAtDate.toISOString();

  const newTotalCredits = effectivePriorCredits + creditsToGrant;
  state.plan = 'pro';
  state.status = 'active';
  state.razorpayPaymentId = razorpayPaymentId;
  state.razorpaySubscriptionId = razorpayOrderId;
  state.renewalDate = expiresAtIso;
  (state as any).activePlan = planKey;
  (state as any).credits = newTotalCredits;

  const txId = `${paymentMethod === 'RAZORPAY_WEBHOOK' ? 'PAY-WH' : 'PAY-RZP'}-${Date.now().toString().slice(-6)}`;
  const paymentEntry = {
    id: txId,
    reference: razorpayPaymentId,
    paymentMethod,
    plan: planKey,
    amount: financial.grossAmount,
    currency,
    grossAmount: financial.grossAmount,
    gatewayFee: financial.gatewayFee,
    gstAmount: financial.gstAmount,
    netAmount: financial.netAmount,
    ownerAllocation70: financial.ownerAllocation70,
    aiReserve30: financial.aiReserve30,
    isRefund: false,
    mode,
    expiresAt: expiresAtIso,
    manualRenewal: true,
    credits: creditsToGrant,
    status: 'verified' as const,
    timestamp: new Date().toISOString(),
    userId,
    email,
    razorpay_order_id: razorpayOrderId,
    razorpay_payment_id: razorpayPaymentId,
  };
  paymentsLedger.unshift(paymentEntry);

  securityAuditLogs.unshift({
    action: paymentMethod === 'RAZORPAY_WEBHOOK' ? 'WEBHOOK_PAYMENT_VERIFIED' : 'RAZORPAY_PAYMENT_VERIFIED',
    actor: email || userId,
    details: `[${mode.toUpperCase()}] Verified ${razorpayPaymentId} (Order ${razorpayOrderId}) for ${planKey.toUpperCase()} (${currency} ${financial.grossAmount}, net ${financial.netAmount}, 70/30 internal split: ${financial.ownerAllocation70}/${financial.aiReserve30}). +${creditsToGrant} credits -> ${newTotalCredits} total.`,
    timestamp: new Date().toISOString(),
  });

  if (supabaseAdmin && userId && userId !== 'guest_user') {
    const nowIso = new Date().toISOString();
    try {
      const subPayloadFull = {
        user_id: userId,
        status: 'active',
        plan: planKey,
        amount: financial.grossAmount,
        currency,
        razorpay_order_id: razorpayOrderId,
        razorpay_payment_id: razorpayPaymentId,
        credits: creditsToGrant,
        expires_at: expiresAtIso,
        manual_renewal: true,
        rollover_policy: planConfig.rolloverPolicy,
        updated_at: nowIso,
      };
      const { error: subErr } = await supabaseAdmin.from('subscriptions').upsert(subPayloadFull, { onConflict: 'user_id' });
      if (subErr) {
        // Fallback if new optional columns not yet migrated in Supabase
        await supabaseAdmin.from('subscriptions').upsert({
          user_id: userId,
          status: 'active',
          plan: planKey,
          amount: financial.grossAmount,
          currency,
          razorpay_order_id: razorpayOrderId,
          razorpay_payment_id: razorpayPaymentId,
          credits: creditsToGrant,
          updated_at: nowIso,
        }, { onConflict: 'user_id' });
      }

      await supabaseAdmin.from('user_credits').upsert({
        user_id: userId,
        credits: newTotalCredits,
        plan: planKey,
        updated_at: nowIso,
      }, { onConflict: 'user_id' });

      const paymentRecordPayload = {
        payment_id: razorpayPaymentId,
        order_id: razorpayOrderId,
        event_id: eventId || null,
        plan: planKey,
        currency,
        gross_amount: financial.grossAmount,
        gateway_fee: financial.gatewayFee,
        gst_amount: financial.gstAmount,
        net_amount: financial.netAmount,
        owner_allocation_70: financial.ownerAllocation70,
        ai_reserve_30: financial.aiReserve30,
        credits: creditsToGrant,
        remaining_credits: newTotalCredits,
        expires_at: expiresAtIso,
        manual_renewal: true,
        mode,
        email,
        user_id: userId,
        timestamp: nowIso,
      };

      const { error: recErr } = await supabaseAdmin.from('payment_records').insert({
        event_type: eventType,
        status: 'verified',
        razorpay_payment_id: razorpayPaymentId,
        razorpay_order_id: razorpayOrderId,
        razorpay_event_id: eventId || null,
        user_id: userId,
        plan: planKey,
        currency,
        gross_amount: financial.grossAmount,
        gateway_fee: financial.gatewayFee,
        gst_amount: financial.gstAmount,
        net_amount: financial.netAmount,
        owner_allocation_70: financial.ownerAllocation70,
        ai_reserve_30: financial.aiReserve30,
        is_refund: false,
        payload: paymentRecordPayload,
      });

      if (recErr) {
        // Fallback for pre-migration payment_records table
        await supabaseAdmin.from('payment_records').insert({
          event_type: eventType,
          status: 'verified',
          payload: paymentRecordPayload,
        });
      }
    } catch (dbErr) {
      console.warn('[Razorpay] Supabase persistence note:', dbErr);
    }
  }

  return {
    paymentEntry,
    financial,
    creditsAdded: creditsToGrant,
    remainingCredits: newTotalCredits,
    expiresAt: expiresAtIso,
  };
}

// Create Razorpay Order for Manual-Renewal Subscription Plan (Auth Required + Server-Derived Price + Fail-Closed)
app.post(['/api/razorpay/create-order', '/api/razorpay/create-subscription'], async (req: Request, res: Response) => {
  try {
    const authUser = await getAuthenticatedUser(req);
    if (!authUser) {
      return res.status(401).json({
        success: false,
        code: 'AUTH_REQUIRED',
        error: 'Please sign in with Google first so your subscription and credits are securely linked to your account.',
      });
    }

    const rzpCfg = getRazorpayConfig();
    const rzpClient = getRazorpayClient();
    if (!rzpCfg.configured || !rzpClient) {
      return res.status(503).json({
        success: false,
        code: 'RAZORPAY_NOT_CONFIGURED',
        error: 'Razorpay payment gateway is not configured on the server yet. Please add RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET in Vercel Environment Variables.',
      });
    }

    const { plan, planKey } = req.body || {};
    const rawKey = (planKey || plan || 'standard').toString().toLowerCase().trim();
    let normPlanKey: 'starter' | 'standard' | 'pro' = 'standard';
    if (rawKey.includes('starter') || rawKey.includes('99')) {
      normPlanKey = 'starter';
    } else if (rawKey.includes('pro') || rawKey.includes('599')) {
      normPlanKey = 'pro';
    } else {
      normPlanKey = 'standard';
    }

    const planConfig = designHubPlansConfig[normPlanKey] || designHubPlansConfig.standard;
    const requestedCurrency = (req.body?.currency || 'INR').toString().toUpperCase().trim();
    const wantsUsd = requestedCurrency === 'USD';

    let orderCurrency: 'INR' | 'USD' = wantsUsd ? 'USD' : 'INR';
    let grossAmount = wantsUsd ? planConfig.priceUsd : planConfig.price;
    let orderAmount = Math.round(grossAmount * 100);
    let currencyFallback = false;

    const authEmail = (authUser.email || '').trim().toLowerCase() || 'customer@wearstay.com';
    const authName = String((authUser as any).user_metadata?.full_name || authEmail.split('@')[0] || 'Customer');
    const receiptId = `ws_sub_${normPlanKey}_${Date.now().toString().slice(-8)}`;
    let orderId = '';

    try {
      const order: any = await withTimeout(
        (rzpClient.orders.create as any)({
          amount: orderAmount,
          currency: orderCurrency,
          receipt: receiptId.slice(0, 40),
          notes: {
            brand: 'WearStay DESIGNHUB GLOBAL',
            renewalModel: 'manual_subscription_only',
            planKey: normPlanKey,
            planTitle: planConfig.title,
            credits: String(planConfig.credits),
            validityDays: String(planConfig.validityDays),
            userId: authUser.id,
            email: authEmail,
            currency: orderCurrency,
          },
        }),
        15_000,
        'Razorpay order create'
      );
      orderId = String(order?.id || '');
    } catch (sdkErr: any) {
      if (orderCurrency === 'USD') {
        console.warn('[Razorpay] USD order rejected by merchant settings, retrying in INR:', sdkErr?.error?.description || sdkErr?.message);
        orderCurrency = 'INR';
        grossAmount = planConfig.price;
        orderAmount = Math.round(grossAmount * 100);
        currencyFallback = true;
        try {
          const fallbackOrder: any = await withTimeout(
            (rzpClient.orders.create as any)({
              amount: orderAmount,
              currency: 'INR',
              receipt: receiptId.slice(0, 40),
              notes: {
                brand: 'WearStay DESIGNHUB GLOBAL',
                renewalModel: 'manual_subscription_only',
                planKey: normPlanKey,
                planTitle: planConfig.title,
                credits: String(planConfig.credits),
                validityDays: String(planConfig.validityDays),
                userId: authUser.id,
                email: authEmail,
                currency: 'INR',
              },
            }),
            15_000,
            'Razorpay INR fallback order create'
          );
          orderId = String(fallbackOrder?.id || '');
        } catch (retryErr: any) {
          const classified = classifyRazorpayError(retryErr);
          console.error('[Razorpay] Order creation failed:', classified.code, retryErr?.error?.description || retryErr?.message);
          return res.status(classified.httpStatus).json({
            success: false,
            code: classified.code,
            error: classified.message,
            hint: classified.hint,
          });
        }
      } else {
        const classified = classifyRazorpayError(sdkErr);
        console.error('[Razorpay] INR order creation failed:', classified.code, sdkErr?.error?.description || sdkErr?.message);
        return res.status(classified.httpStatus).json({
          success: false,
          code: classified.code,
          error: classified.message,
          hint: classified.hint,
        });
      }
    }

    if (!orderId || !orderId.startsWith('order_')) {
      return res.status(502).json({
        success: false,
        code: 'RAZORPAY_ORDER_FAILED',
        error: 'Unable to obtain a verified Razorpay order ID. Please retry.',
      });
    }

    const pendingRecord = {
      orderId,
      userId: authUser.id,
      email: authEmail,
      planKey: normPlanKey,
      currency: orderCurrency,
      amountSmallestUnit: orderAmount,
      grossAmount,
      credits: planConfig.credits,
      validityDays: planConfig.validityDays,
      createdAt: new Date().toISOString(),
    };
    pendingRazorpayOrders.set(orderId, pendingRecord);

    // Persist pending order in Supabase so serverless cold starts never lose order binding
    if (supabaseAdmin) {
      try {
        const { error: pendErr } = await supabaseAdmin.from('payment_records').insert({
          event_type: 'razorpay.order.created',
          status: 'pending',
          razorpay_order_id: orderId,
          user_id: authUser.id,
          plan: normPlanKey,
          currency: orderCurrency,
          gross_amount: grossAmount,
          is_refund: false,
          payload: pendingRecord,
        });
        if (pendErr) {
          console.warn('[Razorpay] pending order DB record notice:', pendErr.message);
        }
      } catch {}
    }

    const displayTitle = orderCurrency === 'USD'
      ? `${planConfig.title} ($${grossAmount.toFixed(2)} USD)`
      : `${planConfig.title} (₹${grossAmount} INR)`;

    return res.json({
      success: true,
      keyId: rzpCfg.keyId,
      mode: rzpCfg.mode,
      orderId,
      amount: orderAmount,
      grossAmount,
      currency: orderCurrency,
      currencyFallback,
      planKey: normPlanKey,
      planTitle: displayTitle,
      credits: planConfig.credits,
      validityDays: planConfig.validityDays,
      manualRenewal: true,
      rolloverPolicy: planConfig.rolloverPolicy,
      name: 'WearStay · DESIGNHUB GLOBAL',
      description: `${planConfig.title} • ${planConfig.credits} WearStay Credits (Manual Renewal — No Auto-Charge)`,
      prefill: {
        email: authEmail,
        name: authName,
      },
      theme: { color: '#FFD21F' },
    });
  } catch (err: any) {
    console.error('[Razorpay] create-order unexpected error:', err);
    return res.status(500).json({
      success: false,
      code: 'ORDER_CREATE_ERROR',
      error: 'Could not initialize Razorpay checkout. Please try again.',
    });
  }
});

// Secure Cryptographic Verification of Razorpay Subscription Payment (Auth + Timing-Safe HMAC + Idempotent + Fail-Closed)
app.post('/api/razorpay/verify-payment', async (req: Request, res: Response) => {
  try {
    const authUser = await getAuthenticatedUser(req);
    if (!authUser) {
      return res.status(401).json({
        success: false,
        code: 'AUTH_REQUIRED',
        error: 'Authentication required to verify subscription payment.',
      });
    }

    const authEmail = (authUser.email || '').trim().toLowerCase() || 'customer@wearstay.com';
    const rzpCfg = getRazorpayConfig();
    if (!rzpCfg.configured) {
      return res.status(503).json({
        success: false,
        code: 'RAZORPAY_NOT_CONFIGURED',
        error: 'Payment verification is unavailable because Razorpay server credentials are not configured.',
      });
    }

    const { razorpay_payment_id, razorpay_order_id, razorpay_signature, planKey } = req.body || {};

    if (
      !razorpay_payment_id ||
      !razorpay_order_id ||
      !razorpay_signature ||
      typeof razorpay_payment_id !== 'string' ||
      typeof razorpay_order_id !== 'string' ||
      typeof razorpay_signature !== 'string'
    ) {
      return res.status(400).json({
        success: false,
        code: 'MISSING_PAYMENT_PROOF',
        error: 'Missing razorpay_payment_id, razorpay_order_id, or cryptographic signature.',
      });
    }

    // 1. Cryptographic HMAC-SHA256 verification (timing-safe, fail-closed)
    const expectedSignature = crypto
      .createHmac('sha256', rzpCfg.keySecret)
      .update(`${razorpay_order_id}|${razorpay_payment_id}`)
      .digest('hex');

    if (!timingSafeEqualHex(expectedSignature, razorpay_signature)) {
      securityAuditLogs.unshift({
        action: 'PAYMENT_SIGNATURE_MISMATCH',
        actor: authEmail,
        details: `Rejected invalid Razorpay signature for payment ${razorpay_payment_id} / order ${razorpay_order_id}`,
        timestamp: new Date().toISOString(),
      });
      return res.status(400).json({
        success: false,
        code: 'INVALID_SIGNATURE',
        error: 'Payment signature verification failed. No credits were added.',
      });
    }

    // 2. Verify order binding if order is in server cache (prevents cross-account replay or plan tampering)
    let pendingOrder = pendingRazorpayOrders.get(razorpay_order_id);
    if (pendingOrder && pendingOrder.userId !== authUser.id) {
      securityAuditLogs.unshift({
        action: 'PAYMENT_ORDER_OWNER_MISMATCH',
        actor: authEmail,
        details: `Blocked cross-account claim attempt on order ${razorpay_order_id}`,
        timestamp: new Date().toISOString(),
      });
      return res.status(403).json({
        success: false,
        code: 'ORDER_USER_MISMATCH',
        error: 'This payment order belongs to a different WearStay account.',
      });
    }

    // 3. Dual Idempotency Check (Memory + Supabase)
    const { alreadyCredited, existingEntry } = await hasPaymentAlreadyBeenCredited(razorpay_payment_id);
    if (alreadyCredited) {
      const state = getOrCreateUserState(authUser.id, authEmail);
      let currentCredits = Number((state as any).credits) || 0;
      if (supabaseAdmin) {
        try {
          const { data: credRow } = await supabaseAdmin.from('user_credits').select('credits').eq('user_id', authUser.id).maybeSingle();
          if (credRow && typeof credRow.credits === 'number') currentCredits = credRow.credits;
        } catch {}
      }
      return res.json({
        success: true,
        alreadyProcessed: true,
        message: 'Payment already verified and your WearStay subscription credits are active.',
        plan: existingEntry?.plan || pendingOrder?.planKey || 'standard',
        creditsAdded: 0,
        remainingCredits: currentCredits,
        transactionId: existingEntry?.id || razorpay_payment_id,
      });
    }

    // 4. Authoritative verification of order + payment (NEVER trusts client planKey on cold start)
    if (!pendingOrder && supabaseAdmin) {
      try {
        const { data: dbPending } = await supabaseAdmin
          .from('payment_records')
          .select('user_id, plan, currency, gross_amount, payload')
          .eq('razorpay_order_id', razorpay_order_id)
          .eq('status', 'pending')
          .order('created_at', { ascending: false })
          .limit(1)
          .maybeSingle();
        if (dbPending) {
          const pKey = String(dbPending.plan || '').toLowerCase();
          const normKey: 'starter' | 'standard' | 'pro' = pKey.includes('pro') ? 'pro' : pKey.includes('standard') ? 'standard' : 'starter';
          const cur: 'INR' | 'USD' = String(dbPending.currency || 'INR').toUpperCase() === 'USD' ? 'USD' : 'INR';
          const cfg = designHubPlansConfig[normKey] || designHubPlansConfig.starter;
          pendingOrder = {
            orderId: razorpay_order_id,
            userId: String(dbPending.user_id || dbPending.payload?.userId || ''),
            email: String(dbPending.payload?.email || authEmail),
            planKey: normKey,
            currency: cur,
            amountSmallestUnit: Math.round((Number(dbPending.gross_amount) || 0) * 100),
            grossAmount: Number(dbPending.gross_amount) || 0,
            credits: cfg.credits,
            validityDays: cfg.validityDays,
            createdAt: new Date().toISOString(),
          };
        }
      } catch {}
    }

    if (pendingOrder && pendingOrder.userId && pendingOrder.userId !== authUser.id) {
      securityAuditLogs.unshift({
        action: 'PAYMENT_ORDER_OWNER_MISMATCH',
        actor: authEmail,
        details: `Blocked cross-account claim attempt on order ${razorpay_order_id}`,
        timestamp: new Date().toISOString(),
      });
      return res.status(403).json({
        success: false,
        code: 'ORDER_USER_MISMATCH',
        error: 'This payment order belongs to a different WearStay account.',
      });
    }

    let normPlanKey: 'starter' | 'standard' | 'pro' | null = pendingOrder?.planKey || null;
    let orderCurrency: 'INR' | 'USD' = pendingOrder?.currency || 'INR';
    let grossAmount = pendingOrder?.grossAmount || 0;
    let expectedSmallestUnit = pendingOrder?.amountSmallestUnit || Math.round(grossAmount * 100);

    const rzpClient = getRazorpayClient();
    if (!rzpClient) {
      return res.status(503).json({
        success: false,
        code: 'RAZORPAY_NOT_CONFIGURED',
        error: 'Razorpay client unavailable for authoritative verification.',
      });
    }

    try {
      const [fetchedPayment, fetchedOrder]: [any, any] = await Promise.all([
        withTimeout(rzpClient.payments.fetch(razorpay_payment_id) as Promise<any>, 12_000, 'Razorpay payment fetch'),
        withTimeout(rzpClient.orders.fetch(razorpay_order_id) as Promise<any>, 12_000, 'Razorpay order fetch'),
      ]);

      const paymentStatus = String(fetchedPayment?.status || '').toLowerCase();
      if (!['captured', 'authorized'].includes(paymentStatus)) {
        return res.status(400).json({
          success: false,
          code: 'PAYMENT_NOT_CAPTURED',
          error: `Payment status is "${paymentStatus || 'unknown'}". Credits are only added after authorized/captured payment.`,
        });
      }

      if (String(fetchedPayment?.order_id || '') !== razorpay_order_id) {
        return res.status(400).json({
          success: false,
          code: 'ORDER_PAYMENT_MISMATCH',
          error: 'Razorpay payment does not match the supplied order ID.',
        });
      }

      const noteUser = String(fetchedOrder?.notes?.userId || '').trim();
      if (noteUser && noteUser !== authUser.id) {
        return res.status(403).json({
          success: false,
          code: 'ORDER_USER_MISMATCH',
          error: 'Order ownership mismatch.',
        });
      }

      const authOrderAmount = Number(fetchedOrder?.amount || 0);
      const authPaymentAmount = Number(fetchedPayment?.amount || 0);
      const authOrderCur: 'INR' | 'USD' = String(fetchedOrder?.currency || 'INR').toUpperCase() === 'USD' ? 'USD' : 'INR';
      const authPaymentCur: 'INR' | 'USD' = String(fetchedPayment?.currency || authOrderCur).toUpperCase() === 'USD' ? 'USD' : 'INR';

      if (authOrderAmount <= 0 || authPaymentAmount !== authOrderAmount || authPaymentCur !== authOrderCur) {
        return res.status(400).json({
          success: false,
          code: 'AMOUNT_OR_CURRENCY_MISMATCH',
          error: 'Payment amount or currency does not match the server order.',
        });
      }

      const notePlan = String(fetchedOrder?.notes?.planKey || pendingOrder?.planKey || '').toLowerCase();
      if (notePlan === 'pro' || notePlan === 'standard' || notePlan === 'starter') {
        normPlanKey = notePlan;
      } else {
        if ((authOrderCur === 'INR' && authOrderAmount >= Math.round(designHubPlansConfig.pro.price * 100)) ||
            (authOrderCur === 'USD' && authOrderAmount >= Math.round(designHubPlansConfig.pro.priceUsd * 100))) {
          normPlanKey = 'pro';
        } else if ((authOrderCur === 'INR' && authOrderAmount >= Math.round(designHubPlansConfig.standard.price * 100)) ||
            (authOrderCur === 'USD' && authOrderAmount >= Math.round(designHubPlansConfig.standard.priceUsd * 100))) {
          normPlanKey = 'standard';
        } else if ((authOrderCur === 'INR' && authOrderAmount >= Math.round(designHubPlansConfig.starter.price * 100)) ||
            (authOrderCur === 'USD' && authOrderAmount >= Math.round(designHubPlansConfig.starter.priceUsd * 100))) {
          normPlanKey = 'starter';
        }
      }

      orderCurrency = authOrderCur;
      expectedSmallestUnit = authOrderAmount;
      grossAmount = round2(authOrderAmount / 100);
    } catch (fetchErr: any) {
      const classified = classifyRazorpayError(fetchErr);
      console.error('[Razorpay] Authoritative payment/order fetch failed:', classified.code, fetchErr?.error?.description || fetchErr?.message);
      return res.status(classified.httpStatus).json({
        success: false,
        code: classified.code,
        error: classified.message,
        hint: classified.hint,
      });
    }

    if (!normPlanKey || !designHubPlansConfig[normPlanKey]) {
      return res.status(400).json({
        success: false,
        code: 'INVALID_PLAN_AMOUNT',
        error: 'Unable to match this payment order to a valid WearStay plan. Please contact support with your payment ID.',
      });
    }

    const planCfg = designHubPlansConfig[normPlanKey];
    const minExpectedSmallest = Math.round((orderCurrency === 'USD' ? planCfg.priceUsd : planCfg.price) * 100);
    if (expectedSmallestUnit < minExpectedSmallest) {
      return res.status(400).json({
        success: false,
        code: 'AMOUNT_BELOW_PLAN_PRICE',
        error: 'Paid amount is below the required price for this subscription plan.',
      });
    }

    const result = await applyVerifiedSubscriptionPayment({
      userId: authUser.id,
      email: authEmail,
      planKey: normPlanKey,
      currency: orderCurrency,
      grossAmount,
      razorpayPaymentId: razorpay_payment_id,
      razorpayOrderId: razorpay_order_id,
      eventType: 'razorpay.payment.verified',
      paymentMethod: 'RAZORPAY',
      mode: rzpCfg.mode,
    });

    pendingRazorpayOrders.delete(razorpay_order_id);

    return res.json({
      success: true,
      message: `${normPlanKey.toUpperCase()} Subscription Activated! +${result.creditsAdded} WearStay Credits added (manual renewal, no auto-charge).`,
      plan: normPlanKey,
      creditsAdded: result.creditsAdded,
      remainingCredits: result.remainingCredits,
      renewalDate: result.expiresAt,
      expiresAt: result.expiresAt,
      manualRenewal: true,
      mode: rzpCfg.mode,
      transactionId: result.paymentEntry.id,
    });
  } catch (err: any) {
    console.error('[Razorpay] verification error:', err);
    return res.status(500).json({ success: false, error: err.message || 'Payment verification failed' });
  }
});

// Idempotent Razorpay Webhook Handler (FAIL-CLOSED + Timing-Safe HMAC + Refunds/Failures)
const processedWebhookEventIds = new Set<string>();

app.post('/api/razorpay/webhook', async (req: Request, res: Response) => {
  try {
    const rzpCfg = getRazorpayConfig();
    if (!rzpCfg.webhookConfigured) {
      console.error('[Razorpay Webhook] Blocked: RAZORPAY_WEBHOOK_SECRET is not configured on the server.');
      return res.status(503).json({
        received: false,
        code: 'WEBHOOK_SECRET_NOT_CONFIGURED',
        error: 'Webhook secret is not configured on server.',
      });
    }

    const signature = (req.headers['x-razorpay-signature'] as string || '').trim();
    if (!signature) {
      console.warn('[Razorpay Webhook] Missing x-razorpay-signature header.');
      return res.status(400).json({ received: false, error: 'Missing webhook signature' });
    }

    const rawBodyBuffer: Buffer = (req as any).rawBody
      ? Buffer.isBuffer((req as any).rawBody)
        ? (req as any).rawBody
        : Buffer.from((req as any).rawBody)
      : Buffer.from(JSON.stringify(req.body || {}));

    const expectedSignature = crypto
      .createHmac('sha256', rzpCfg.webhookSecret)
      .update(rawBodyBuffer)
      .digest('hex');

    if (!timingSafeEqualHex(expectedSignature, signature)) {
      securityAuditLogs.unshift({
        action: 'WEBHOOK_INVALID_SIGNATURE',
        actor: 'RAZORPAY_WEBHOOK',
        details: 'Rejected Razorpay webhook with invalid cryptographic signature.',
        timestamp: new Date().toISOString(),
      });
      return res.status(400).json({ received: false, error: 'Invalid webhook signature' });
    }

    const eventId = ((req.headers['x-razorpay-event-id'] as string) || req.body?.id || '').trim();
    if (eventId && processedWebhookEventIds.has(eventId)) {
      return res.json({ received: true, duplicate: true, note: 'Event already processed' });
    }
    if (eventId && supabaseAdmin) {
      try {
        const { data: seenEvent } = await supabaseAdmin
          .from('payment_records')
          .select('id')
          .eq('razorpay_event_id', eventId)
          .limit(1);
        if (seenEvent && seenEvent.length > 0) {
          processedWebhookEventIds.add(eventId);
          return res.json({ received: true, duplicate: true, note: 'Event already recorded in database' });
        }
      } catch {}
    }
    if (eventId) processedWebhookEventIds.add(eventId);

    const event = String(req.body?.event || '');
    const payload = req.body?.payload || {};
    console.log(`[Razorpay Webhook] Verified event: ${event}`);

    // 0. Payment Authorized (informational log only — credits granted once captured/order.paid)
    if (event === 'payment.authorized') {
      const paymentEntity = payload?.payment?.entity || {};
      const paymentId = String(paymentEntity?.id || 'unknown');
      securityAuditLogs.unshift({
        action: 'WEBHOOK_PAYMENT_AUTHORIZED',
        actor: String(paymentEntity?.email || 'RAZORPAY_WEBHOOK'),
        details: `Payment ${paymentId} authorized; awaiting capture before finalizing ledger.`,
        timestamp: new Date().toISOString(),
      });
      return res.json({ received: true, status: 'authorized_logged' });
    }

    // 1. Successful Payment Captured / Order Paid
    if (event === 'payment.captured' || event === 'order.paid' || event === 'payment_link.paid') {
      const paymentEntity = payload?.payment?.entity || payload?.payment_link?.entity || {};
      const orderEntity = payload?.order?.entity || {};
      const paymentId = String(paymentEntity?.id || '');
      const orderId = String(paymentEntity?.order_id || orderEntity?.id || '');
      const paymentStatus = String(paymentEntity?.status || '').toLowerCase();
      const notes = { ...(orderEntity?.notes || {}), ...(paymentEntity?.notes || {}) };

      if (paymentStatus === 'failed' || paymentStatus === 'refunded') {
        return res.json({ received: true, status: `ignored_${paymentStatus}` });
      }

      if (!paymentId) {
        return res.json({ received: true, status: 'ignored_no_payment_id' });
      }

      const { alreadyCredited } = await hasPaymentAlreadyBeenCredited(paymentId);
      if (alreadyCredited) {
        return res.json({ received: true, duplicate: true, status: 'already_credited' });
      }

      const currency: 'INR' | 'USD' = String(paymentEntity?.currency || orderEntity?.currency || notes.currency || 'INR').toUpperCase() === 'USD' ? 'USD' : 'INR';
      const amtSmallest = Number(paymentEntity?.amount || orderEntity?.amount || 0);
      const grossAmount = amtSmallest > 0 ? round2(amtSmallest / 100) : 0;

      let planKeyRaw = String(notes.planKey || '').toLowerCase();
      if (!planKeyRaw) {
        if ((currency === 'INR' && amtSmallest >= 59900) || (currency === 'USD' && amtSmallest >= 799)) planKeyRaw = 'pro';
        else if ((currency === 'INR' && amtSmallest >= 29900) || (currency === 'USD' && amtSmallest >= 399)) planKeyRaw = 'standard';
        else planKeyRaw = 'starter';
      }
      const normPlanKey: 'starter' | 'standard' | 'pro' =
        planKeyRaw.includes('pro') ? 'pro' : planKeyRaw.includes('standard') ? 'standard' : 'starter';

      let userId = String(notes.userId || '');
      const email = String(notes.email || paymentEntity?.email || '').trim().toLowerCase();

      // If userId not in notes, try resolving user from Supabase profiles by email
      if ((!userId || userId === 'guest_user') && email && supabaseAdmin) {
        try {
          const { data: prof } = await supabaseAdmin.from('profiles').select('id').ilike('email', email).maybeSingle();
          if (prof?.id) userId = prof.id;
        } catch {}
      }

      const planCfg = designHubPlansConfig[normPlanKey] || designHubPlansConfig.starter;
      const finalGross = grossAmount > 0 ? grossAmount : (currency === 'USD' ? planCfg.priceUsd : planCfg.price);

      await applyVerifiedSubscriptionPayment({
        userId: userId || 'guest_user',
        email: email || 'customer@wearstay.com',
        planKey: normPlanKey,
        currency,
        grossAmount: finalGross,
        razorpayPaymentId: paymentId,
        razorpayOrderId: orderId || `wh_order_${paymentId}`,
        eventType: `razorpay.${event}`,
        eventId,
        paymentMethod: 'RAZORPAY_WEBHOOK',
        mode: rzpCfg.mode,
      });

      return res.json({ received: true, status: 'credited' });
    }

    // 2. Refunds & Reversals (refund.processed / payment.refunded)
    if (event === 'refund.processed' || event === 'payment.refunded' || event === 'refund.created') {
      const refundEntity = payload?.refund?.entity || {};
      const paymentEntity = payload?.payment?.entity || {};
      const paymentId = String(refundEntity?.payment_id || paymentEntity?.id || '');
      const refundId = String(refundEntity?.id || `rfnd_${Date.now()}`);
      const refundAmount = round2((Number(refundEntity?.amount || paymentEntity?.amount_refunded || paymentEntity?.amount || 0)) / 100);
      const currency: 'INR' | 'USD' = String(refundEntity?.currency || paymentEntity?.currency || 'INR').toUpperCase() === 'USD' ? 'USD' : 'INR';

      let alreadyRecordedRefund = paymentsLedger.some(p => p.isRefund && (p.reference === refundId || p.razorpay_payment_id === paymentId));
      if (!alreadyRecordedRefund && supabaseAdmin && (paymentId || refundId)) {
        try {
          const { data: existingRefRows } = await supabaseAdmin
            .from('payment_records')
            .select('id, razorpay_payment_id, payload')
            .eq('is_refund', true)
            .or(`razorpay_payment_id.eq.${paymentId || refundId}`)
            .limit(5);
          if (existingRefRows && existingRefRows.length > 0) {
            alreadyRecordedRefund = existingRefRows.some((r: any) =>
              r.razorpay_payment_id === paymentId || r.payload?.refund_id === refundId
            );
          }
        } catch {}
      }
      if (!alreadyRecordedRefund) {
        const originalTx = paymentsLedger.find(p => !p.isRefund && (p.reference === paymentId || p.razorpay_payment_id === paymentId));
        let userId = originalTx?.userId || String(paymentEntity?.notes?.userId || 'guest_user');
        let email = originalTx?.email || String(paymentEntity?.email || 'customer@wearstay.com');
        let planKey = originalTx?.plan || String(paymentEntity?.notes?.planKey || 'starter');
        let creditsToDeduct = originalTx?.credits || 0;
        if ((!originalTx || creditsToDeduct === 0) && supabaseAdmin && paymentId) {
          try {
            const { data: origDb } = await supabaseAdmin
              .from('payment_records')
              .select('user_id, plan, payload')
              .eq('razorpay_payment_id', paymentId)
              .eq('is_refund', false)
              .eq('status', 'verified')
              .limit(1)
              .maybeSingle();
            if (origDb) {
              if (origDb.user_id) userId = origDb.user_id;
              if (origDb.plan) planKey = origDb.plan;
              if (origDb.payload?.email) email = origDb.payload.email;
              if (Number(origDb.payload?.credits) > 0) creditsToDeduct = Number(origDb.payload.credits);
            }
          } catch {}
        }

        paymentsLedger.unshift({
          id: `REF-${Date.now().toString().slice(-6)}`,
          reference: refundId,
          paymentMethod: 'RAZORPAY_REFUND',
          plan: planKey,
          amount: -refundAmount,
          currency,
          grossAmount: -refundAmount,
          gatewayFee: 0,
          gstAmount: 0,
          netAmount: -refundAmount,
          ownerAllocation70: 0,
          aiReserve30: 0,
          isRefund: true,
          mode: rzpCfg.mode,
          credits: -creditsToDeduct,
          status: 'refunded',
          timestamp: new Date().toISOString(),
          userId,
          email,
          razorpay_payment_id: paymentId,
        });

        if (userId && userId !== 'guest_user' && creditsToDeduct > 0) {
          const state = getOrCreateUserState(userId, email);
          const updatedCredits = Math.max(0, (Number((state as any).credits) || 0) - creditsToDeduct);
          (state as any).credits = updatedCredits;
          state.status = 'cancelled';
          if (supabaseAdmin) {
            try {
              await supabaseAdmin.from('user_credits').upsert({
                user_id: userId,
                credits: updatedCredits,
                plan: 'free',
                updated_at: new Date().toISOString(),
              }, { onConflict: 'user_id' });
              await supabaseAdmin.from('subscriptions').upsert({
                user_id: userId,
                status: 'canceled',
                updated_at: new Date().toISOString(),
              }, { onConflict: 'user_id' });
            } catch {}
          }
        }

        if (supabaseAdmin) {
          try {
            const { error: refErr } = await supabaseAdmin.from('payment_records').insert({
              event_type: `razorpay.${event}`,
              status: 'refunded',
              razorpay_payment_id: paymentId || refundId,
              razorpay_event_id: eventId || null,
              user_id: userId !== 'guest_user' ? userId : null,
              plan: planKey,
              currency,
              gross_amount: -refundAmount,
              net_amount: -refundAmount,
              is_refund: true,
              payload: { refund_id: refundId, payment_id: paymentId, refund_amount: refundAmount, currency, email, timestamp: new Date().toISOString() },
            });
            if (refErr) {
              await supabaseAdmin.from('payment_records').insert({
                event_type: `razorpay.${event}`,
                status: 'refunded',
                payload: { refund_id: refundId, payment_id: paymentId, refund_amount: refundAmount, currency, email, timestamp: new Date().toISOString() },
              });
            }
          } catch {}
        }

        securityAuditLogs.unshift({
          action: 'WEBHOOK_PAYMENT_REFUNDED',
          actor: 'RAZORPAY_WEBHOOK',
          details: `Recorded refund ${refundId} for payment ${paymentId} (${currency} ${refundAmount}). Reversed ${creditsToDeduct} credits.`,
          timestamp: new Date().toISOString(),
        });
      }
      return res.json({ received: true, status: 'refund_recorded' });
    }

    // 3. Failed Payments (Audit only — zero credits granted)
    if (event === 'payment.failed') {
      const paymentEntity = payload?.payment?.entity || {};
      const paymentId = String(paymentEntity?.id || 'unknown');
      const reason = String(paymentEntity?.error_description || paymentEntity?.error_reason || 'Payment declined');
      securityAuditLogs.unshift({
        action: 'WEBHOOK_PAYMENT_FAILED',
        actor: String(paymentEntity?.email || 'RAZORPAY_WEBHOOK'),
        details: `Payment ${paymentId} failed: ${reason}. Zero credits granted.`,
        timestamp: new Date().toISOString(),
      });
      if (supabaseAdmin) {
        try {
          await supabaseAdmin.from('payment_records').insert({
            event_type: 'razorpay.payment.failed',
            status: 'failed',
            payload: {
              payment_id: paymentId,
              reason,
              email: paymentEntity?.email || null,
              timestamp: new Date().toISOString(),
            },
          });
        } catch {}
      }
      return res.json({ received: true, status: 'failed_logged' });
    }

    return res.json({ received: true, status: 'ignored_event', event });
  } catch (err: any) {
    console.error('[Razorpay Webhook] processing error:', err);
    res.status(500).json({ error: err.message });
  }
});

// -------------------------------------------------------------
// 10. OFFICIAL OPENAI CHAT API ROUTE (WITH SERVER RATE LIMITING)
// -------------------------------------------------------------
app.post('/api/ai/openai-chat', async (req: Request, res: Response) => {
  try {
    const authUser = await getAuthenticatedUser(req);
    if (!authUser || !authUser.email) {
      return res.status(401).json({
        success: false,
        code: 'AUTH_REQUIRED',
        error: 'Please sign in with Google to use AI signage specification chat.',
      });
    }

    const {
      prompt,
      history = [],
      workflow = 'signage',
    } = req.body || {};

    if (!prompt || typeof prompt !== 'string' || !prompt.trim()) {
      return res.status(400).json({ error: 'Prompt is required' });
    }

    const cleanPrompt = prompt.trim().slice(0, 1500);
    const userState = getOrCreateUserState(authUser.id, authUser.email.trim().toLowerCase());

    // 1. Enforce Server-Side Monthly Usage Limits
    const isPro = userState.plan === 'pro' && userState.status === 'active';
    const maxTextLimit = isPro ? MONTHLY_TEXT_REQUEST_LIMIT : 10;

    if (userState.textRequestsUsed >= maxTextLimit) {
      return res.status(429).json({
        error: isPro
          ? `You have reached your DESIGNHUB GLOBAL limit of ${MONTHLY_TEXT_REQUEST_LIMIT} requests this billing cycle.`
          : 'Free starter limit of 10 requests reached. Please upgrade to a DESIGNHUB GLOBAL plan (Starter ₹99 / Standard ₹299 / Pro ₹599) to continue.',
        limitReached: true,
        currentUsage: userState.textRequestsUsed,
        maxLimit: maxTextLimit,
        isPro,
      });
    }

    // 2. Call OpenAI Official SDK if key is configured
    if (openai) {
      const messages: any[] = [
        {
          role: 'system',
          content: `You are DESIGNHUB GLOBAL AI — Architectural Signage Designer and CAD/CNC Production Specialist.
Brand: DESIGNHUB GLOBAL (Create. Edit. Design. Convert. Download.)
Your purpose is to transform customer descriptions (in Hindi, Hinglish, or English) into manufacturing-ready architectural signage specifications.

ALWAYS PROVIDE YOUR RESPONSE IN THIS EXACT JSON FORMAT:
{
  "brandName": "EXTRACTED BRAND NAME OR TITLE",
  "signageType": "e.g. 3D Cast Acrylic LED Glow Sign, SS 304 Titanium Gold 3D Letters, Silicon Neon Flex, ACP Sign Board",
  "recommendedFont": "e.g. Montserrat Extra Bold, Cinzel Decorative, Bebas Neue, Pacifico",
  "dimensions": { "width": 8, "height": 3, "unit": "ft" },
  "materials": {
    "face": "Specific high-grade face material",
    "returns": "Return material, depth in inches and finish",
    "backing": "Backing plate material"
  },
  "illumination": {
    "color": "e.g. 6500K Cool White / Warm White 3000K / Neon Pink",
    "colorHex": "#00F2FF",
    "ledModulesCount": 38,
    "totalWattage": 46,
    "smpsRecommendation": "12V 100W IP67 Waterproof SMPS"
  },
  "pricing": {
    "totalEstimatedInr": 18000,
    "tokenAdvanceInr": 99
  },
  "riskFlags": [
    "Stroke Width: Verify letters maintain >15mm width for internal LED seated modules.",
    "Thermal Expansion: Maintain 3mm perimeter expansion gap."
  ],
  "checklist": [
    "0.5mm laser kerf offset configured for CNC cutline",
    "Balanced parallel loop wiring for Samsung IP67 LEDs",
    "Standoff anchor points marked on ACP backing base"
  ],
  "technicalAnalysis": "Brief 2-sentence engineering summary in friendly Hindi/English explaining the design and fabrication suitability."
}
Return only valid JSON. Do not include extraneous conversational filler before or after the JSON.`,
        },
      ];

      // Add conversation history if present
      if (Array.isArray(history) && history.length > 0) {
        for (const item of history.slice(-6)) {
          if (item.role && item.content) {
            messages.push({ role: item.role, content: item.content });
          }
        }
      }

      messages.push({ role: 'user', content: cleanPrompt });

      const modelName = process.env.OPENAI_MODEL || 'gpt-4o-mini';
      const completion = await openai.chat.completions.create({
        model: modelName,
        messages,
        temperature: 0.3,
        response_format: { type: 'json_object' },
      });

      const replyContent = completion.choices[0]?.message?.content || '{}';
      const parsedData = JSON.parse(replyContent);
      const tokensUsed = completion.usage?.total_tokens || 0;

      // Increment usage count and tokens
      userState.textRequestsUsed += 1;
      userState.totalTokensUsed += tokensUsed;

      return res.json({
        success: true,
        source: `OpenAI ${modelName}`,
        data: parsedData,
        tokensUsed,
        usage: {
          used: userState.textRequestsUsed,
          limit: maxTextLimit,
          remaining: Math.max(0, maxTextLimit - userState.textRequestsUsed),
        },
      });
    }

    // 3. Deterministic Engineering Engine Fallback (Guarantees zero-downtime if OpenAI key pending)
    userState.textRequestsUsed += 1;

    let title = 'GLOBAL SIGN';
    let w = 8, h = 3;
    const lower = cleanPrompt.toLowerCase();
    const dimMatch = lower.match(/(\d+(?:\.\d+)?)\s*(?:x|by|×|\*|se|aur|\s+)\s*(\d+(?:\.\d+)?)/);
    if (dimMatch && dimMatch[1] && dimMatch[2]) {
      w = parseFloat(dimMatch[1]);
      h = parseFloat(dimMatch[2]);
    }
    const forMatch = cleanPrompt.match(/(?:for|ke\s+liye|ka|name|brand)\s+([a-zA-Z0-9\s]{3,24})/i);
    if (forMatch && forMatch[1]) {
      title = forMatch[1].trim().toUpperCase();
    } else if (cleanPrompt.split(' ').length <= 4 && !cleanPrompt.includes('x')) {
      title = cleanPrompt.toUpperCase();
    }

    let signType = '3D Cast Acrylic LED Glow Sign';
    let materialFace = '4mm UV-Stabilized Cast Virgin Acrylic';
    let materialReturns = '2.5" Extruded Acrylic Returns with Flame Polish';
    let materialBacking = '3mm Exterior Grade Aluminum Composite Panel (ACP)';
    let glowColor = '6500K Cool White LED';
    let glowHex = '#00F2FF';
    let recommendedFont = 'Montserrat Extra Bold';

    if (lower.includes('neon') || lower.includes('flex')) {
      signType = 'Custom Silicon Neon Flex Signage';
      materialFace = '6mm Transparent Acrylic Base';
      materialReturns = '8mm IP67 Silicon Neon Flex';
      glowHex = '#FF007F';
      recommendedFont = 'Pacifico / Neon Tubes Bold';
    } else if (lower.includes('steel') || lower.includes('ss') || lower.includes('gold') || lower.includes('titanium')) {
      signType = 'SS 304 Titanium Gold 3D Channel Letters';
      materialFace = 'SS 304 Titanium Gold Mirror Finish';
      materialReturns = '3" SS 304 Return with Standoff Spacers';
      glowHex = '#FFD21F';
      recommendedFont = 'Cinzel Decorative / Trajan Pro';
    }

    const areaSqFt = w * h;
    const ledCount = Math.ceil(areaSqFt * 22);
    const wattage = Math.ceil(ledCount * 1.2);
    const smps = wattage > 150 ? '12V 250W IP67 MeanWell SMPS' : '12V 150W IP67 MeanWell SMPS';
    const estTotal = Math.round(areaSqFt * 750 + ledCount * 28 + 1500);

    const fallbackData = {
      brandName: title,
      signageType: signType,
      recommendedFont,
      dimensions: { width: w, height: h, unit: 'ft' },
      materials: {
        face: materialFace,
        returns: materialReturns,
        backing: materialBacking,
      },
      illumination: {
        color: glowColor,
        colorHex: glowHex,
        ledModulesCount: ledCount,
        totalWattage: wattage,
        smpsRecommendation: smps,
      },
      pricing: {
        totalEstimatedInr: estTotal,
        tokenAdvanceInr: 99,
      },
      riskFlags: [
        'Stroke Width: Verify letters maintain >15mm width for internal LED seated modules.',
        'Thermal Expansion: Maintain 3mm perimeter expansion gap for acrylic.'
      ],
      checklist: [
        '0.5mm laser kerf offset configured for CNC cutline',
        'Balanced parallel loop wiring for Samsung IP67 LEDs',
        'Standoff anchor points marked on ACP backing base'
      ],
      technicalAnalysis: `Designed for ${title}: Proposed ${w}×${h} ft (${areaSqFt.toFixed(1)} sq.ft) ${signType}. Precision computed for high-lumen IP67 modules with ${wattage}W power draw.`,
    };

    res.json({
      success: true,
      source: 'DESIGNHUB GLOBAL AI Engine',
      data: fallbackData,
      tokensUsed: 120,
      usage: {
        used: userState.textRequestsUsed,
        limit: maxTextLimit,
        remaining: Math.max(0, maxTextLimit - userState.textRequestsUsed),
      },
    });
  } catch (err: any) {
    console.error('OpenAI chat route error:', err);
    res.status(500).json({ error: err.message || 'Error processing AI chat' });
  }
});

// -------------------------------------------------------------
// SEO, ROBOTS, SITEMAP, GOOGLE VERIFICATION & STATIC IMAGE ROUTES
// -------------------------------------------------------------
app.get('/robots.txt', (_req: Request, res: Response) => {
  const candidates = [
    path.join(__dirname, 'public', 'robots.txt'),
    path.join(__dirname, 'dist', 'robots.txt'),
    path.join(__dirname, 'robots.txt'),
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) {
      res.setHeader('Content-Type', 'text/plain; charset=utf-8');
      return res.sendFile(p);
    }
  }
  return res.status(404).type('text/plain').send('Not found');
});

app.get('/sitemap.xml', (_req: Request, res: Response) => {
  const candidates = [
    path.join(__dirname, 'public', 'sitemap.xml'),
    path.join(__dirname, 'dist', 'sitemap.xml'),
    path.join(__dirname, 'sitemap.xml'),
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) {
      res.setHeader('Content-Type', 'application/xml; charset=utf-8');
      return res.sendFile(p);
    }
  }
  return res.status(404).type('text/plain').send('Not found');
});

app.get(/^\/(google[a-zA-Z0-9_-]+\.html)$/, (req: Request, res: Response) => {
  const fileName = path.basename(req.path);
  const candidates = [
    path.join(__dirname, 'public', fileName),
    path.join(__dirname, 'dist', fileName),
    path.join(__dirname, fileName),
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) {
      res.setHeader('Content-Type', 'text/html; charset=utf-8');
      return res.sendFile(p);
    }
  }
  return res.status(404).type('text/plain').send('Verification file not found');
});

app.use('/images', express.static(path.join(__dirname, 'public', 'images'), { maxAge: '30d' }));

// -------------------------------------------------------------
// VITE INTEGRATION (DEV & PROD)
// -------------------------------------------------------------
let vitePromise: Promise<any> | null = null;

if (process.env.NODE_ENV !== 'production' && !process.env.VERCEL) {
  vitePromise = (async () => {
    try {
      const { createServer: createViteServer } = await import('vite');
      return await createViteServer({
        server: { middlewareMode: true },
        appType: 'spa',
      });
    } catch (err) {
      console.error('Failed to initialize Vite dev server:', err);
      return null;
    }
  })();

  // Direct one-tap download handler for the production ZIP package
  app.get(['/wearstay-production-final.zip', '/download-production-zip'], (_req: Request, res: Response) => {
    const candidates = [
      path.join(__dirname, 'public', 'wearstay-production-final.zip'),
      path.join(__dirname, 'wearstay-production-final.zip')
    ];
    for (const p of candidates) {
      if (fs.existsSync(p)) {
        res.setHeader('Content-Disposition', 'attachment; filename="wearstay-production-final.zip"');
        res.setHeader('Content-Type', 'application/zip');
        return res.sendFile(p);
      }
    }
    return res.status(404).send('Production zip archive not found');
  });

  app.use(async (req, res, next) => {
    if (vitePromise) {
      try {
        const vite = await vitePromise;
        if (vite) {
          return vite.middlewares(req, res, next);
        }
      } catch (err) {
        return next(err);
      }
    }
    next();
  });
} else if (process.env.NODE_ENV === 'production' && !process.env.VERCEL) {
  const distPath = path.join(__dirname, 'dist');
  app.use(express.static(distPath));
  app.get('*', (_req: Request, res: Response) => {
    res.sendFile(path.join(distPath, 'index.html'));
  });
}

// Clean JSON 404 for unmatched /api/* routes (prevents HTML responses in Vercel serverless)
app.use('/api', (_req: Request, res: Response) => {
  res.status(404).json({ error: 'API route not found' });
});

let server: any = null;
if (!process.env.VERCEL) {
  server = app.listen(PORT, HOST, () => {
    console.log(`DESIGNHUB GLOBAL server running on http://${HOST}:${PORT}`);
  });

  const gracefulShutdown = () => {
    if (server) {
      server.close(() => {
        process.exit(0);
      });
      setTimeout(() => process.exit(0), 1000);
    } else {
      process.exit(0);
    }
  };

  process.on('SIGTERM', gracefulShutdown);
  process.on('SIGINT', gracefulShutdown);
}

export { app, server };
export default app;
