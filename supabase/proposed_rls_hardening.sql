-- ====================================================================
-- WEARSTAY / DESIGNHUB GLOBAL (wearstay.com)
-- PROPOSED LEAST-PRIVILEGE SUPABASE RLS HARDENING (FOR OWNER REVIEW ONLY)
-- ====================================================================
-- STATUS: PROPOSAL ONLY — DO NOT RUN AUTOMATICALLY.
-- Review this file carefully in Supabase Dashboard -> SQL Editor BEFORE
-- applying to your live production database.
--
-- ZERO DROP TABLE / ZERO DELETE / ZERO TRUNCATE commands are included.
-- Every change targets policy least-privilege hardening and additive indexes.
-- ====================================================================

-- --------------------------------------------------------------------
-- AUDIT SUMMARY OF EXISTING SQL FILES
-- --------------------------------------------------------------------
-- 1. supabase/schema.sql (Canonical schema):
--    [FINDING A - HIGH] public.profiles "Users can update own profile":
--      Locks `role`, but does NOT lock `free_trial_used` or
--      `free_trial_used_at`. A malicious authenticated client calling
--      Supabase REST directly could reset free_trial_used = false to
--      bypass the 1-free-preview limit.
--    [FINDING B - MEDIUM] public.payment_records:
--      Has no explicit index on razorpay_order_id for cold-start pending
--      order recovery during /api/razorpay/verify-payment.
--    [FINDING C - INFO] public.payment_records:
--      Unique index `idx_payment_records_unique_captured_payment` already
--      enforces DB-level payment idempotency (good).
--
-- 2. supabase/clean_schema_users_services_orders.sql (LEGACY / CONFLICTING):
--    [WARNING - CRITICAL] Do NOT run this legacy file on the live DB!
--    If any tables from this legacy file exist in production:
--      a) "Users can update own profile" on `public.users` has NO WITH CHECK
--         constraint — any user could self-update role='admin', credits=99999,
--         or plan='pro' directly via the anon key + their own JWT.
--      b) "Customers can insert orders" on `public.orders` uses WITH CHECK (true)
--         allowing unauthenticated spam inserts with spoofed payment_status.
--      c) `public.profiles` is replaced with a VIEW over `public.users`,
--         which conflicts with `supabase/schema.sql`.
-- --------------------------------------------------------------------

-- ====================================================================
-- PART 1: HARDEN public.profiles (Lock free_trial_used & free_trial_used_at)
-- ====================================================================
-- Only run after confirming `public.profiles` is a TABLE (not a view).
DO $$
BEGIN
  IF EXISTS (
    SELECT 1 FROM information_schema.tables
    WHERE table_schema = 'public' AND table_name = 'profiles' AND table_type = 'BASE TABLE'
  ) THEN
    DROP POLICY IF EXISTS "Users can update own profile" ON public.profiles;
    CREATE POLICY "Users can update own profile"
      ON public.profiles FOR UPDATE
      USING (auth.uid() = id)
      WITH CHECK (
        auth.uid() = id
        AND role = (SELECT p.role FROM public.profiles p WHERE p.id = auth.uid())
        AND free_trial_used = (SELECT p.free_trial_used FROM public.profiles p WHERE p.id = auth.uid())
        AND free_trial_used_at IS NOT DISTINCT FROM (SELECT p.free_trial_used_at FROM public.profiles p WHERE p.id = auth.uid())
      );
  END IF;
END $$;

-- ====================================================================
-- PART 2: ADDITIVE INDEX FOR COLD-START ORDER VERIFICATION & DAILY REPORTS
-- ====================================================================
DO $$
BEGIN
  IF EXISTS (
    SELECT 1 FROM information_schema.tables
    WHERE table_schema = 'public' AND table_name = 'payment_records' AND table_type = 'BASE TABLE'
  ) THEN
    CREATE INDEX IF NOT EXISTS idx_payment_records_order_id
      ON public.payment_records (razorpay_order_id);
    CREATE INDEX IF NOT EXISTS idx_payment_records_created_at
      ON public.payment_records (created_at DESC);
    CREATE INDEX IF NOT EXISTS idx_payment_records_is_refund
      ON public.payment_records (is_refund, razorpay_payment_id);
  END IF;
END $$;

-- ====================================================================
-- PART 3: OPTIONAL — HARDEN LEGACY TABLES ONLY IF THEY EXIST IN LIVE DB
-- ====================================================================
-- Locks public.users role/credits/plan against client self-escalation
-- and restricts public.orders INSERT to pending/pending_review rows only.
DO $$
BEGIN
  IF EXISTS (
    SELECT 1 FROM information_schema.tables
    WHERE table_schema = 'public' AND table_name = 'users' AND table_type = 'BASE TABLE'
  ) THEN
    DROP POLICY IF EXISTS "Users can update own profile" ON public.users;
    CREATE POLICY "Users can update own profile"
      ON public.users FOR UPDATE
      USING (auth.uid() = id)
      WITH CHECK (
        auth.uid() = id
        AND role = (SELECT u.role FROM public.users u WHERE u.id = auth.uid())
        AND credits = (SELECT u.credits FROM public.users u WHERE u.id = auth.uid())
        AND plan = (SELECT u.plan FROM public.users u WHERE u.id = auth.uid())
      );
  END IF;

  IF EXISTS (
    SELECT 1 FROM information_schema.tables
    WHERE table_schema = 'public' AND table_name = 'orders' AND table_type = 'BASE TABLE'
  ) THEN
    DROP POLICY IF EXISTS "Customers can insert orders" ON public.orders;
    CREATE POLICY "Customers can insert orders"
      ON public.orders FOR INSERT
      WITH CHECK (
        payment_status = 'pending'
        AND production_status = 'pending_review'
        AND (user_id IS NULL OR user_id = auth.uid())
      );
  END IF;
END $$;

-- ====================================================================
-- PART 4: READ-ONLY VERIFICATION QUERIES (RUN AFTER OWNER APPROVAL)
-- ====================================================================
-- Check which tables exist and whether RLS is enabled:
-- SELECT schemaname, tablename, rowsecurity
-- FROM pg_tables
-- WHERE schemaname = 'public'
-- ORDER BY tablename;
--
-- Inspect active policies:
-- SELECT tablename, policyname, cmd, roles, qual, with_check
-- FROM pg_policies
-- WHERE schemaname = 'public'
-- ORDER BY tablename, policyname;
