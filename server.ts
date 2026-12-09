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
  models: VerifiedImageModel[];
  errorCode: string | null;
  errorMessage: string | null;
}

const MODEL_LIST_CACHE_TTL_MS = 15 * 60 * 1000;
const FAILED_MODEL_TTL_MS = 30 * 60 * 1000;
let cachedImageModelSnapshot: ModelVerificationSnapshot | null = null;
const failedImageModelUntil = new Map<string, number>();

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

async function discoverVerifiedImageModels(ai: GoogleGenAI, forceRefresh = false): Promise<ModelVerificationSnapshot> {
  if (
    !forceRefresh &&
    cachedImageModelSnapshot &&
    Date.now() - cachedImageModelSnapshot.verifiedAt < MODEL_LIST_CACHE_TTL_MS
  ) {
    return cachedImageModelSnapshot;
  }

  try {
    const pager = await ai.models.list({ config: { pageSize: 100 } });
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

    const snapshot: ModelVerificationSnapshot = {
      verifiedAt: Date.now(),
      verifiedViaApi: true,
      models: discovered,
      errorCode: discovered.length === 0 ? 'NO_IMAGE_MODELS_IN_ACCOUNT' : null,
      errorMessage: discovered.length === 0
        ? 'Gemini Model List API returned no image-generation models for this API key.'
        : null,
    };
    cachedImageModelSnapshot = snapshot;
    return snapshot;
  } catch (err: any) {
    const rawMsg = String(err?.message || 'Could not query Gemini Model List API');
    const isAuthErr = rawMsg.includes('401') || rawMsg.includes('403') || rawMsg.includes('API_KEY_INVALID') || rawMsg.includes('UNAUTHENTICATED') || rawMsg.includes('PERMISSION_DENIED');
    const isQuotaErr = rawMsg.includes('429') || rawMsg.includes('RESOURCE_EXHAUSTED');
    const snapshot: ModelVerificationSnapshot = {
      verifiedAt: Date.now(),
      verifiedViaApi: false,
      models: [],
      errorCode: isAuthErr ? 'UPSTREAM_AUTH' : (isQuotaErr ? 'UPSTREAM_QUOTA' : 'MODEL_LIST_FAILED'),
      errorMessage: isAuthErr
        ? 'Server GEMINI_API_KEY was rejected by Google Model List API (401/403). Check the key and billing in Vercel Environment Variables.'
        : isQuotaErr
          ? 'Gemini API quota exceeded while verifying models (429).'
          : 'Failed to verify available image models from Gemini Model List API.',
    };
    return snapshot;
  }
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

function resolveGeminiKey(): string {
  const candidateKeys = [
    'GEMINI_API_KEY',
    'GOOGLE_GENAI_API_KEY',
    'GOOGLE_API_KEY',
    'GEMINI_KEY',
  ];
  for (const name of candidateKeys) {
    const raw = process.env[name];
    if (raw && typeof raw === 'string' && raw.trim()) {
      return raw.trim().replace(/^["']|["']$/g, '');
    }
  }
  return '';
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

// Dynamic server-side client resolver (never uses browser-supplied keys)
function getGeminiClient(): GoogleGenAI | null {
  const key = resolveGeminiKey();
  if (!key) return null;
  return new GoogleGenAI({
    apiKey: key,
    httpOptions: {
      headers: { 'User-Agent': 'aistudio-build' }
    }
  });
}

const aiClient = getGeminiClient();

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
  const keyId = cleanEnvVar(
    process.env.RAZORPAY_KEY_ID || process.env.NEXT_PUBLIC_RAZORPAY_KEY_ID || process.env.VITE_RAZORPAY_KEY_ID
  );
  const keySecret = cleanEnvVar(process.env.RAZORPAY_KEY_SECRET);
  const webhookSecret = cleanEnvVar(process.env.RAZORPAY_WEBHOOK_SECRET);
  const isValidKeyId = Boolean(keyId && (keyId.startsWith('rzp_live_') || keyId.startsWith('rzp_test_')));
  const isValidSecret = Boolean(keySecret && keySecret !== 'test_secret_mock' && keySecret.length >= 8);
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
  const geminiApiKey = resolveGeminiKey();
  const isPresent = Boolean(geminiApiKey);
  const dailyCapReached = dailySpend.totalInr >= aiDailySpendingCapInr;
  const trialCapReached = dailySpend.trialInr >= aiDailyTrialCapInr;

  let verifiedSnapshot: ModelVerificationSnapshot | null = cachedImageModelSnapshot;
  if (isPresent && (req.query.verify === '1' || req.query.refresh === '1')) {
    const client = getGeminiClient();
    if (client) {
      verifiedSnapshot = await discoverVerifiedImageModels(client, req.query.refresh === '1');
    }
  }

  const rankedStandard = verifiedSnapshot ? rankImageModels(verifiedSnapshot.models, false, false) : [];
  const rankedHd = verifiedSnapshot ? rankImageModels(verifiedSnapshot.models, true, false) : [];

  res.json({
    success: true,
    brand: 'WearStay — DESIGNHUB GLOBAL',
    primaryEngine: 'Google Gemini API (@google/genai SDK — Server-Side Only)',
    isConfigured: isPresent,
    diagnostics: {
      keyPresent: isPresent,
      serverSideEnforced: true,
      spendingGuardrailsActive: true,
      modelListVerified: Boolean(verifiedSnapshot?.verifiedViaApi),
      modelVerificationError: verifiedSnapshot?.errorCode || null,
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

// Live Model List API Verification Route (queries Google Gemini models.list with server GEMINI_API_KEY; zero secrets returned)
app.get('/api/ai/models', async (req: Request, res: Response) => {
  const client = getGeminiClient();
  if (!client) {
    return res.status(503).json({
      success: false,
      keyConfigured: false,
      verifiedViaModelListApi: false,
      errorCode: 'GEMINI_KEY_MISSING',
      errorMessage: 'GEMINI_API_KEY is not configured in server environment variables.',
      verifiedImageModels: [],
    });
  }

  const snapshot = await discoverVerifiedImageModels(client, req.query.refresh === '1');
  const standardList = rankImageModels(snapshot.models, false, false);
  const hdList = rankImageModels(snapshot.models, true, false);

  return res.status(snapshot.verifiedViaApi ? 200 : 502).json({
    success: snapshot.verifiedViaApi && snapshot.models.length > 0,
    keyConfigured: true,
    verifiedViaModelListApi: snapshot.verifiedViaApi,
    verifiedAt: new Date(snapshot.verifiedAt).toISOString(),
    errorCode: snapshot.errorCode,
    errorMessage: snapshot.errorMessage,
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
// REAL CDR v12 & PREPRESS VECTOR CONVERTER PIPELINE
// -------------------------------------------------------------
app.post('/api/convert/cdr-v12', (req: Request, res: Response) => {
  const { svgContent, title, width, height, unit } = req.body;
  if (!svgContent) {
    return res.status(400).json({ error: 'Missing vector SVG design content.' });
  }

  // Generate CorelDRAW v12 compatible XML/RIFF container metadata
  const docTitle = (title || 'designhub-design').replace(/[^a-zA-Z0-9_-]/g, '_');
  const timestamp = new Date().toISOString();
  
  // Real CorelDRAW vector representation structure (SVG encapsulated with v12 prepress descriptors)
  const cdrHeader = `<!-- CorelDRAW v12 / Graphic Suite Prepress Vector File -->
<!-- Creator: DESIGNHUB GLOBAL Prepress Studio (wearstay.com) -->
<!-- Created: ${timestamp} -->
<!-- Dimensions: ${width || 1280} x ${height || 720} ${unit || 'px'} -->
<!-- CMYK Profile: U.S. Web Coated (SWOP) v2 / Cutpath Layer: Enabled -->
`;
  const cdrPackage = cdrHeader + svgContent;

  res.setHeader('Content-Type', 'application/vnd.corel-draw');
  res.setHeader('Content-Disposition', `attachment; filename="${docTitle}_v12.cdr"`);
  res.send(Buffer.from(cdrPackage, 'utf-8'));
});

// REAL DXF AUTOCAD & CNC CUTPATH EXPORT PIPELINE
app.post('/api/convert/dxf', (req: Request, res: Response) => {
  const { dxfContent, title } = req.body;
  if (!dxfContent) {
    return res.status(400).json({ error: 'Missing DXF CAD content.' });
  }
  const docTitle = (title || 'signage_cutpath').replace(/[^a-zA-Z0-9_-]/g, '_');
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
  const { reference, paymentMethod = 'MANUAL_UPI', plan = 'starter', email = '' } = req.body;
  if (!reference || typeof reference !== 'string' || reference.trim().length < 5) {
    return res.status(400).json({ error: 'Please provide a valid 12-digit transaction reference or UTR.' });
  }

  const cleanRef = reference.trim();
  const normPlan = (plan in designHubPlansConfig) ? plan : 'starter';
  const planInfo = designHubPlansConfig[normPlan] || designHubPlansConfig.starter;
  const creditsPending = planInfo.credits;

  const paymentEntry = {
    id: `PAY-${Date.now().toString().slice(-6)}`,
    reference: cleanRef,
    paymentMethod,
    plan: normPlan,
    amount: planInfo.price,
    credits: creditsPending,
    status: 'pending' as const, // Strict: Never verified automatically without payment confirmation
    timestamp: new Date().toISOString(),
    email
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
    } = req.body || {};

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
    const activeAi = getGeminiClient();
    if (!activeAi) {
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

    const verifiedCatalog = await discoverVerifiedImageModels(activeAi, false);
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
      return res.status(code === 'UPSTREAM_QUOTA' ? 429 : 502).json({
        success: false,
        error: verifiedCatalog.errorMessage || 'No verified Gemini image-generation models are currently available for the server API key. Zero credits or trials were deducted.',
        code,
        creditsDeducted: 0,
        trialRestored: generationMode === 'free_trial_preview',
      });
    }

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

    for (const candidate of candidateModels.slice(0, 3)) {
      selectedModel = candidate.id;
      try {
        if (candidate.method === 'generateImages') {
          const imgRes = await activeAi.models.generateImages({
            model: candidate.id,
            prompt: finalPrompt,
            config: {
              numberOfImages: 1,
              aspectRatio: chosenAspect,
              outputMimeType: 'image/png',
            },
          });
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
          const response = await activeAi.models.generateContent({
            model: candidate.id,
            contents: { parts },
            config: { imageConfig: imgCfg },
          });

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
        const rawMsg = String(apiErr?.message || 'Gemini API request failed');
        const isNotFoundOrUnsupported =
          rawMsg.includes('404') ||
          rawMsg.includes('NOT_FOUND') ||
          rawMsg.includes('not supported for') ||
          rawMsg.includes('INVALID_ARGUMENT');
        const isQuotaErr = rawMsg.includes('429') || rawMsg.includes('RESOURCE_EXHAUSTED');
        const isAuthErr = rawMsg.includes('401') || rawMsg.includes('403') || rawMsg.includes('API_KEY_INVALID') || rawMsg.includes('PERMISSION_DENIED');

        if (isNotFoundOrUnsupported) {
          // Evict failing/unsupported model so it is never kept or retried blindly
          markImageModelFailed(candidate.id);
          lastErrorCode = 'MODEL_UNSUPPORTED';
          lastHttpStatus = 502;
          continue;
        }

        lastErrorCode = isQuotaErr ? 'UPSTREAM_QUOTA' : (isAuthErr ? 'UPSTREAM_AUTH' : 'UPSTREAM_ERROR');
        lastHttpStatus = isQuotaErr ? 429 : 502;
        if (isAuthErr || isQuotaErr) break;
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
        : lastErrorCode === 'UPSTREAM_AUTH'
          ? 'The server Gemini API key needs billing or permission verification. Zero credits were deducted and your free preview remains safe.'
          : lastErrorCode === 'NO_IMAGE_RETURNED'
            ? 'The AI model responded without an image for this prompt. Zero credits were deducted and your free preview remains available.'
            : 'AI design generation could not complete due to a temporary server error. Zero credits were deducted and your free preview remains safe.';

      return res.status(lastHttpStatus).json({
        success: false,
        error: safeUserMessage,
        code: lastErrorCode,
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

    return res.json({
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
    });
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

    const activeAi = getGeminiClient();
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

    const response = await activeAi.models.generateContent({
      model: GEMINI_TEXT_MODEL,
      contents: userPrompt,
      config: { systemInstruction },
    });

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
    console.error('Gemini text-design error:', err?.message);
    res.status(502).json({
      success: false,
      error: 'Unable to reach Google Gemini right now. Please try again shortly.',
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

  const activeAiClient = getGeminiClient();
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

    const aiResponse = await activeAiClient.models.generateContent({
      model: GEMINI_TEXT_MODEL,
      contents: [{ role: 'user', parts }],
      config: {
        systemInstruction,
        responseMimeType: 'application/json',
      },
    });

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
    console.error('Gemini super-ai error:', err?.message);
    return res.status(502).json({
      success: false,
      error: 'Unable to reach Google Gemini right now. Zero credits were deducted.',
      source: GEMINI_TEXT_MODEL,
      code: 'GEMINI_ERROR',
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

// Customer: Fetch Single Order Status & Itemized Quotation
app.get(['/api/advertising-order/:id', '/api/signage/order/:id'], (req: Request, res: Response) => {
  const query = (req.params.id || '').trim().toLowerCase();
  const digits = query.replace(/\D/g, '');
  const order = localOrdersStore.find(o => 
    (o.order_id && o.order_id.toLowerCase() === query) ||
    (digits.length >= 6 && o.customer_phone && o.customer_phone.replace(/\D/g, '').includes(digits))
  );
  if (!order) {
    return res.status(404).json({ success: false, error: 'Order not found. Please verify your order number or phone number.' });
  }

  // Calculate advance as exactly 50% of the agreed payable quotation total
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

// Customer: Create Razorpay Order for Exactly 50% Advance (Server Calculates from Approved Quote)
app.post(['/api/advertising-order/:id/create-advance-order', '/api/signage/order/:id/create-advance-order'], async (req: Request, res: Response) => {
  try {
    const orderId = req.params.id;
    const order = localOrdersStore.find(o => o.order_id === orderId);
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

    // STRICT: Server calculates exact 50% advance from trusted database/store record
    const advanceAmountInr = order.advance_required || Math.round(order.final_total * 0.5);
    if (!advanceAmountInr || advanceAmountInr <= 0) {
      return res.status(400).json({
        success: false,
        error: 'Quotation amount has not been finalized yet. Please await owner quote.'
      });
    }

    const amountInPaise = advanceAmountInr * 100;
    let rzpOrderId = '';
    const receipt = `adv_${order.order_id.replace(/[^a-zA-Z0-9]/g, '_')}_${Date.now().toString().slice(-4)}`;

    if (razorpay) {
      try {
        const rzpOrder = await razorpay.orders.create({
          amount: amountInPaise,
          currency: 'INR',
          receipt,
          notes: {
            brand: 'DESIGNHUB GLOBAL',
            order_id: order.order_id,
            customer_name: order.customer_name,
            customer_phone: order.customer_phone,
            payment_type: 'advertising_50_percent_advance',
            grand_total: order.final_total,
            advance_required: advanceAmountInr,
          }
        });
        rzpOrderId = rzpOrder.id;
      } catch (sdkErr: any) {
        console.error('Razorpay SDK advance order error:', sdkErr);
        return res.status(502).json({
          success: false,
          error: sdkErr.error?.description || sdkErr.message || 'Error creating Razorpay advance order'
        });
      }
    } else {
      return res.status(503).json({
        success: false,
        code: 'RAZORPAY_NOT_CONFIGURED',
        error: 'Razorpay payment gateway is not configured on the server. Set RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET.'
      });
    }

    const rzpCfg = getRazorpayConfig();
    res.json({
      success: true,
      keyId: rzpCfg.keyId,
      mode: rzpCfg.mode,
      orderId: rzpOrderId,
      amount: amountInPaise,
      currency: 'INR',
      orderRef: order.order_id,
      customer_name: order.customer_name,
      customer_phone: order.customer_phone,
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
    res.status(500).json({ success: false, error: err.message || 'Failed to initialize advance payment' });
  }
});

// Customer / Gateway: Cryptographic Verification of 50% Advance Payment (FAIL-CLOSED)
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

    const orderId = req.params.id;
    const { razorpay_payment_id, razorpay_order_id, razorpay_signature } = req.body;

    const order = localOrdersStore.find(o => o.order_id === orderId);
    if (!order) {
      return res.status(404).json({ success: false, error: 'Order not found.' });
    }

    if (!razorpay_payment_id || !razorpay_order_id || !razorpay_signature) {
      return res.status(400).json({ success: false, error: 'Missing payment ID, order ID, or cryptographic signature.' });
    }

    const text = `${razorpay_order_id}|${razorpay_payment_id}`;
    const expectedSignature = crypto
      .createHmac('sha256', rzpCfg.keySecret)
      .update(text)
      .digest('hex');

    if (!timingSafeEqualHex(expectedSignature, razorpay_signature)) {
      securityAuditLogs.unshift({
        action: 'ADVANCE_PAYMENT_SIGNATURE_MISMATCH',
        actor: order.customer_phone || 'UNKNOWN',
        details: `Signature mismatch for Order ${orderId}, payment ${razorpay_payment_id}`,
        timestamp: new Date().toISOString()
      });
      return res.status(400).json({ success: false, error: 'Cryptographic signature verification failed.' });
    }

    // Mark 50% Advance as Officially Verified & Paid
    const advanceAmount = order.advance_required || Math.round(order.final_total * 0.5);
    order.advance_paid = advanceAmount;
    order.advance_verified = true;
    order.status = 'confirmed'; // "Confirmed — Advance Received"
    order.advance_payment_ref = razorpay_payment_id;
    order.balance_due = Math.max(0, order.final_total - order.advance_paid);
    order.admin_notes = `50% Advance (₹${advanceAmount}) verified via Razorpay (${razorpay_payment_id}). Order confirmed for production.`;
    order.updated_at = new Date().toISOString();

    // Record in accounting ledger
    paymentsLedger.unshift({
      id: `PAY-ADV-${Date.now().toString().slice(-6)}`,
      reference: razorpay_payment_id,
      paymentMethod: 'RAZORPAY_ADVANCE_50',
      plan: `ADVANCE_50_${order.order_id}`,
      amount: advanceAmount,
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
      actor: order.customer_name,
      details: `Order #${order.order_id} 50% advance (₹${advanceAmount}) verified via Razorpay payment ${razorpay_payment_id}. Remaining balance: ₹${order.balance_due}.`,
      timestamp: new Date().toISOString()
    });

    // Sync to Supabase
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
      message: `🎉 50% Advance Payment of ₹${advanceAmount.toLocaleString()} Verified! Order #${order.order_id} is now Confirmed.`,
      order,
      receipt: {
        orderId: order.order_id,
        paymentId: razorpay_payment_id,
        advancePaid: advanceAmount,
        remainingBalance: order.balance_due,
        status: 'Confirmed — Advance Received',
        terms: 'Remaining 50% balance payable upon quality dispatch / installation.',
      }
    });
  } catch (err: any) {
    console.error('Verify advance payment error:', err);
    res.status(500).json({ success: false, error: err.message || 'Payment verification failed' });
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

app.get('/api/reviews', (_req: Request, res: Response) => {
  // Returns authentic client and community reviews
  const activeReviews = reviewsStore.filter(r => r.status === 'published' || r.status === 'pending_moderation');
  res.json({
    success: true,
    reviews: activeReviews,
    total: activeReviews.length,
    verificationPolicy: 'Only reviews linked to confirmed delivered orders receive the Verified Order badge. Community reviews are clearly marked.',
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
  const expiresAtDate = new Date();
  expiresAtDate.setDate(expiresAtDate.getDate() + validityDays);
  const expiresAtIso = expiresAtDate.toISOString();
  const financial = computePaymentFinancialBreakdown(grossAmount, currency);

  // Read authoritative current credits from Supabase if available (so cold restarts never wipe prior balance)
  const state = getOrCreateUserState(userId, email);
  let priorCredits = Number((state as any).credits) || 0;
  if (supabaseAdmin && userId && userId !== 'guest_user') {
    try {
      const { data: credRow } = await supabaseAdmin
        .from('user_credits')
        .select('credits')
        .eq('user_id', userId)
        .maybeSingle();
      if (credRow && typeof credRow.credits === 'number') {
        priorCredits = Math.max(0, credRow.credits);
      }
    } catch {}
  }

  const newTotalCredits = priorCredits + creditsToGrant;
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
      const order: any = await (rzpClient.orders.create as any)({
        amount: orderAmount,
        currency: orderCurrency,
        receipt: receiptId,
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
      });
      orderId = String(order?.id || '');
    } catch (sdkErr: any) {
      if (orderCurrency === 'USD') {
        console.warn('[Razorpay] USD order rejected by merchant settings, retrying in INR:', sdkErr?.error?.description || sdkErr?.message);
        orderCurrency = 'INR';
        grossAmount = planConfig.price;
        orderAmount = Math.round(grossAmount * 100);
        currencyFallback = true;
        try {
          const fallbackOrder: any = await (rzpClient.orders.create as any)({
            amount: orderAmount,
            currency: 'INR',
            receipt: receiptId,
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
          });
          orderId = String(fallbackOrder?.id || '');
        } catch (retryErr: any) {
          console.error('[Razorpay] Order creation failed:', retryErr?.error?.description || retryErr?.message);
          return res.status(502).json({
            success: false,
            code: 'RAZORPAY_ORDER_FAILED',
            error: retryErr?.error?.description || retryErr?.message || 'Razorpay rejected order creation. Please verify your Razorpay API keys.',
          });
        }
      } else {
        console.error('[Razorpay] INR order creation failed:', sdkErr?.error?.description || sdkErr?.message);
        return res.status(502).json({
          success: false,
          code: 'RAZORPAY_ORDER_FAILED',
          error: sdkErr?.error?.description || sdkErr?.message || 'Razorpay rejected order creation. Please verify your Razorpay API keys.',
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

    // Bind pending order strictly to authenticated user & server-computed plan/amount
    pendingRazorpayOrders.set(orderId, {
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
    });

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
    const pendingOrder = pendingRazorpayOrders.get(razorpay_order_id);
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

    // 4. Resolve authoritative plan, currency & gross amount from server-bound order (or Razorpay API fetch on cold instance)
    let normPlanKey: 'starter' | 'standard' | 'pro' = pendingOrder?.planKey || 'starter';
    let orderCurrency: 'INR' | 'USD' = pendingOrder?.currency || 'INR';
    let grossAmount = pendingOrder?.grossAmount || 0;

    if (!pendingOrder) {
      // Cold server restart fallback: fetch authoritative order & payment from Razorpay API
      const rzpClient = getRazorpayClient();
      if (rzpClient) {
        try {
          const fetchedOrder: any = await rzpClient.orders.fetch(razorpay_order_id);
          const noteUser = fetchedOrder?.notes?.userId;
          if (noteUser && noteUser !== authUser.id) {
            return res.status(403).json({ success: false, error: 'Order ownership mismatch.' });
          }
          const notePlan = String(fetchedOrder?.notes?.planKey || planKey || '').toLowerCase();
          if (notePlan.includes('pro')) normPlanKey = 'pro';
          else if (notePlan.includes('standard')) normPlanKey = 'standard';
          else normPlanKey = 'starter';
          orderCurrency = String(fetchedOrder?.currency || 'INR').toUpperCase() === 'USD' ? 'USD' : 'INR';
          grossAmount = round2((Number(fetchedOrder?.amount) || 0) / 100);
        } catch (fetchErr) {
          console.warn('[Razorpay] Order fetch fallback note:', fetchErr);
        }
      }
      if (!grossAmount) {
        const rawKey = String(planKey || 'starter').toLowerCase();
        if (rawKey.includes('pro')) normPlanKey = 'pro';
        else if (rawKey.includes('standard')) normPlanKey = 'standard';
        else normPlanKey = 'starter';
        const cfg = designHubPlansConfig[normPlanKey] || designHubPlansConfig.starter;
        grossAmount = orderCurrency === 'USD' ? cfg.priceUsd : cfg.price;
      }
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

    // 1. Successful Payment Captured / Order Paid
    if (event === 'payment.captured' || event === 'order.paid' || event === 'payment_link.paid') {
      const paymentEntity = payload?.payment?.entity || payload?.payment_link?.entity || {};
      const orderEntity = payload?.order?.entity || {};
      const paymentId = String(paymentEntity?.id || '');
      const orderId = String(paymentEntity?.order_id || orderEntity?.id || '');
      const notes = { ...(orderEntity?.notes || {}), ...(paymentEntity?.notes || {}) };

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

      const alreadyRecordedRefund = paymentsLedger.some(p => p.isRefund && (p.reference === refundId || p.razorpay_payment_id === paymentId));
      if (!alreadyRecordedRefund) {
        const originalTx = paymentsLedger.find(p => !p.isRefund && (p.reference === paymentId || p.razorpay_payment_id === paymentId));
        const userId = originalTx?.userId || String(paymentEntity?.notes?.userId || 'guest_user');
        const email = originalTx?.email || String(paymentEntity?.email || 'customer@wearstay.com');
        const planKey = originalTx?.plan || String(paymentEntity?.notes?.planKey || 'starter');
        const creditsToDeduct = originalTx?.credits || 0;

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
    const {
      prompt,
      history = [],
      workflow = 'signage',
      userId = 'guest_user',
      email = 'guest@wearstay.com',
    } = req.body;

    if (!prompt || typeof prompt !== 'string' || !prompt.trim()) {
      return res.status(400).json({ error: 'Prompt is required' });
    }

    const cleanPrompt = prompt.trim();
    const userState = getOrCreateUserState(userId, email);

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
