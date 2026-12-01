import { createClient, SupabaseClient, User, Session } from '@supabase/supabase-js';

// ============================================================================
// DYNAMIC SUPABASE CLIENT FOR WEARSTAY (DESIGNHUB GLOBAL)
// Reads strictly from Vercel / Vite environment variables (zero hardcoded URLs)
// ============================================================================

// 1. Resolve Supabase URL from runtime/bundle environment
export const getResolvedSupabaseUrl = (): string => {
  // Vite environment variables (import.meta.env)
  if (typeof import.meta !== 'undefined' && import.meta.env) {
    const viteUrl = (import.meta.env.VITE_SUPABASE_URL || import.meta.env.NEXT_PUBLIC_SUPABASE_URL || import.meta.env.SUPABASE_URL) as string | undefined;
    if (viteUrl && viteUrl.startsWith('http') && !viteUrl.includes('pmfxyexwxwshbucjkgtwj')) {
      return viteUrl.trim();
    }
  }

  // Browser window bridge
  if (typeof window !== 'undefined') {
    const win = window as any;
    const winUrl = win.VITE_SUPABASE_URL || win.SUPABASE_URL || win.NEXT_PUBLIC_SUPABASE_URL;
    if (winUrl && typeof winUrl === 'string' && winUrl.startsWith('http') && !winUrl.includes('pmfxyexwxwshbucjkgtwj')) {
      return winUrl.trim();
    }

    // LocalStorage override if set by owner
    try {
      const stored = localStorage.getItem('wearstay_supabase_url');
      if (stored && stored.startsWith('http') && !stored.includes('pmfxyexwxwshbucjkgtwj')) {
        return stored.trim();
      }
    } catch {}
  }

  // Node / Server environment
  if (typeof process !== 'undefined' && process.env) {
    const procUrl = process.env.VITE_SUPABASE_URL || process.env.NEXT_PUBLIC_SUPABASE_URL || process.env.SUPABASE_URL;
    if (procUrl && procUrl.startsWith('http') && !procUrl.includes('pmfxyexwxwshbucjkgtwj')) {
      return procUrl.trim();
    }
  }

  return '';
};

// 2. Resolve Supabase Anon / Publishable Key from runtime/bundle environment
export const getResolvedSupabaseAnonKey = (): string => {
  if (typeof import.meta !== 'undefined' && import.meta.env) {
    const viteKey = (import.meta.env.VITE_SUPABASE_ANON_KEY || import.meta.env.NEXT_PUBLIC_SUPABASE_ANON_KEY || import.meta.env.SUPABASE_ANON_KEY || import.meta.env.VITE_SUPABASE_PUBLISHABLE_KEY) as string | undefined;
    if (viteKey && viteKey.trim() && !viteKey.includes('placeholder')) {
      return viteKey.trim();
    }
  }

  if (typeof window !== 'undefined') {
    const win = window as any;
    const winKey = win.VITE_SUPABASE_ANON_KEY || win.SUPABASE_ANON_KEY || win.NEXT_PUBLIC_SUPABASE_ANON_KEY;
    if (winKey && typeof winKey === 'string' && winKey.trim() && !winKey.includes('placeholder')) {
      return winKey.trim();
    }
  }

  if (typeof process !== 'undefined' && process.env) {
    const procKey = process.env.VITE_SUPABASE_ANON_KEY || process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY || process.env.SUPABASE_ANON_KEY;
    if (procKey && procKey.trim() && !procKey.includes('placeholder')) {
      return procKey.trim();
    }
  }

  return '';
};

export const supabaseUrl = getResolvedSupabaseUrl();
export const supabaseAnonKey = getResolvedSupabaseAnonKey();

// Initialize client instance safely
export const supabase: SupabaseClient = createClient(
  supabaseUrl || 'https://placeholder.supabase.co',
  supabaseAnonKey || 'placeholder-anon-key',
  {
    auth: {
      flowType: 'pkce',
      persistSession: true,
      autoRefreshToken: true,
      detectSessionInUrl: true,
      storage: typeof window !== 'undefined' ? window.localStorage : undefined,
    },
  }
);

// Fallback dynamic async initializer (fetches /api/config if client was loaded before env was available)
export async function getLiveSupabaseClient(): Promise<SupabaseClient> {
  const currentUrl = getResolvedSupabaseUrl();
  const currentKey = getResolvedSupabaseAnonKey();

  if (currentUrl && currentKey && !currentUrl.includes('placeholder')) {
    return supabase;
  }

  if (typeof window !== 'undefined') {
    try {
      const res = await fetch('/api/config', { cache: 'no-store' });
      if (res.ok) {
        const cfg = await res.json();
        if (cfg.supabaseUrl && cfg.supabaseAnonKey && cfg.supabaseUrl.startsWith('http')) {
          return createClient(cfg.supabaseUrl, cfg.supabaseAnonKey, {
            auth: {
              flowType: 'pkce',
              persistSession: true,
              autoRefreshToken: true,
              detectSessionInUrl: true,
              storage: window.localStorage,
            },
          });
        }
      }
    } catch (err) {
      console.warn('Failed to fetch /api/config for Supabase client:', err);
    }
  }

  return supabase;
}

// ----------------------------------------------------------------------------
// GOOGLE OAUTH & AUTHENTICATION ACTIONS
// ----------------------------------------------------------------------------

export async function signInWithGoogle(redirectTo?: string) {
  const client = await getLiveSupabaseClient();
  const redirectOrigin = redirectTo || (typeof window !== 'undefined' ? `${window.location.origin}/` : 'https://www.wearstay.com/');

  const { data, error } = await client.auth.signInWithOAuth({
    provider: 'google',
    options: {
      redirectTo: redirectOrigin,
      queryParams: {
        prompt: 'select_account',
      },
    },
  });

  if (error) {
    console.error('Google Sign-In Error:', error.message);
    throw error;
  }

  return data;
}

export async function signOut() {
  const client = await getLiveSupabaseClient();
  const { error } = await client.auth.signOut({ scope: 'local' });
  if (error) throw error;
  if (typeof window !== 'undefined') {
    localStorage.removeItem('dh_user_email');
    localStorage.removeItem('dh_user_credits');
    localStorage.removeItem('dh_has_subscription');
    localStorage.removeItem('dh_user_plan');
    localStorage.removeItem('dh_payment_pending');
    try { sessionStorage.removeItem('wearstay_pending_action'); } catch {}
  }
}

export async function getCurrentUser(): Promise<User | null> {
  const client = await getLiveSupabaseClient();
  const { data: { user }, error } = await client.auth.getUser();
  if (error || !user) return null;
  return user;
}

export async function getCurrentSession(): Promise<Session | null> {
  const client = await getLiveSupabaseClient();
  const { data: { session }, error } = await client.auth.getSession();
  if (error || !session) return null;
  return session;
}

export function onAuthStateChange(callback: (user: User | null, session: Session | null) => void) {
  return supabase.auth.onAuthStateChange((_event, session) => {
    callback(session?.user || null, session || null);
  });
}

export default supabase;
