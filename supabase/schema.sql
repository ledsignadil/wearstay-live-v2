-- ====================================================================
-- WEARSTAY / DESIGNHUB GLOBAL (wearstay.com)
-- 100% SAFE & ADDITIVE SUPABASE PRODUCTION DATABASE SCHEMA
-- ====================================================================
-- SAFETY GUARANTEE:
--   - ZERO DROP commands
--   - ZERO DELETE commands
--   - ZERO TRUNCATE commands
--   - Safe to run once or multiple times on your existing LIVE Supabase
--     database without touching or losing any existing customer data.
-- ====================================================================

-- 1. Enable UUID Extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- 2. Profiles Table (Extends auth.users)
CREATE TABLE IF NOT EXISTS public.profiles (
  id UUID REFERENCES auth.users(id) PRIMARY KEY,
  email TEXT UNIQUE,
  full_name TEXT,
  avatar_url TEXT,
  role TEXT DEFAULT 'user' CHECK (role IN ('user', 'admin')),
  free_trial_used BOOLEAN DEFAULT false NOT NULL,
  free_trial_used_at TIMESTAMP WITH TIME ZONE,
  created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL,
  updated_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

ALTER TABLE public.profiles ADD COLUMN IF NOT EXISTS free_trial_used BOOLEAN DEFAULT false NOT NULL;
ALTER TABLE public.profiles ADD COLUMN IF NOT EXISTS free_trial_used_at TIMESTAMP WITH TIME ZONE;
ALTER TABLE public.profiles ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'profiles' AND policyname = 'Public profiles are viewable by owner'
  ) THEN
    CREATE POLICY "Public profiles are viewable by owner"
      ON public.profiles FOR SELECT
      USING (auth.uid() = id);
  END IF;

  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'profiles' AND policyname = 'Users can update own profile'
  ) THEN
    CREATE POLICY "Users can update own profile"
      ON public.profiles FOR UPDATE
      USING (auth.uid() = id)
      WITH CHECK (
        auth.uid() = id
        AND role = (SELECT p.role FROM public.profiles p WHERE p.id = auth.uid())
      );
  END IF;
END $$;

-- 3. Export Usage Table
CREATE TABLE IF NOT EXISTS public.export_usage (
  user_id UUID REFERENCES auth.users(id) PRIMARY KEY,
  exports_count INTEGER DEFAULT 0 NOT NULL,
  last_exported_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

ALTER TABLE public.export_usage ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'export_usage' AND policyname = 'Users can view their own export usage'
  ) THEN
    CREATE POLICY "Users can view their own export usage"
      ON public.export_usage FOR SELECT
      USING (auth.uid() = user_id);
  END IF;
END $$;

-- 4. Export Logs Table (Audit trail of real exports & auto-refunds)
CREATE TABLE IF NOT EXISTS public.export_logs (
  id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
  user_id UUID REFERENCES auth.users(id) NOT NULL,
  format TEXT NOT NULL,
  is_pro BOOLEAN DEFAULT false,
  export_ref TEXT,
  resolution TEXT DEFAULT 'standard',
  credits_deducted INTEGER DEFAULT 0,
  refunded BOOLEAN DEFAULT false,
  title TEXT,
  created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

ALTER TABLE public.export_logs ADD COLUMN IF NOT EXISTS export_ref TEXT;
ALTER TABLE public.export_logs ADD COLUMN IF NOT EXISTS resolution TEXT DEFAULT 'standard';
ALTER TABLE public.export_logs ADD COLUMN IF NOT EXISTS credits_deducted INTEGER DEFAULT 0;
ALTER TABLE public.export_logs ADD COLUMN IF NOT EXISTS refunded BOOLEAN DEFAULT false;
ALTER TABLE public.export_logs ADD COLUMN IF NOT EXISTS title TEXT;
ALTER TABLE public.export_logs ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'export_logs' AND policyname = 'Users can view own export logs'
  ) THEN
    CREATE POLICY "Users can view own export logs"
      ON public.export_logs FOR SELECT
      USING (auth.uid() = user_id);
  END IF;
END $$;

-- 5. Subscriptions Table (Manual-Renewal Razorpay Plans: Starter ₹99, Standard ₹299, Pro ₹599)
CREATE TABLE IF NOT EXISTS public.subscriptions (
  id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
  user_id UUID REFERENCES auth.users(id) UNIQUE NOT NULL,
  status TEXT DEFAULT 'inactive' CHECK (status IN ('active', 'inactive', 'canceled', 'past_due')),
  plan TEXT DEFAULT 'free',
  amount NUMERIC(10, 2) DEFAULT 0.00,
  currency TEXT DEFAULT 'INR',
  credits INTEGER DEFAULT 0,
  razorpay_payment_id TEXT,
  razorpay_order_id TEXT,
  expires_at TIMESTAMP WITH TIME ZONE,
  manual_renewal BOOLEAN DEFAULT true NOT NULL,
  rollover_policy TEXT DEFAULT 'expires_at_period_end',
  created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL,
  updated_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

ALTER TABLE public.subscriptions ADD COLUMN IF NOT EXISTS expires_at TIMESTAMP WITH TIME ZONE;
ALTER TABLE public.subscriptions ADD COLUMN IF NOT EXISTS manual_renewal BOOLEAN DEFAULT true NOT NULL;
ALTER TABLE public.subscriptions ADD COLUMN IF NOT EXISTS rollover_policy TEXT DEFAULT 'expires_at_period_end';
ALTER TABLE public.subscriptions ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'subscriptions' AND policyname = 'Users can view own subscription'
  ) THEN
    CREATE POLICY "Users can view own subscription"
      ON public.subscriptions FOR SELECT
      USING (auth.uid() = user_id);
  END IF;
END $$;

-- 5b. User Credits Ledger Table (Persistent WearStay Design Credits)
CREATE TABLE IF NOT EXISTS public.user_credits (
  user_id UUID REFERENCES auth.users(id) PRIMARY KEY,
  credits INTEGER DEFAULT 0 NOT NULL,
  plan TEXT DEFAULT 'free',
  updated_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

ALTER TABLE public.user_credits ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'user_credits' AND policyname = 'Users can view own credits'
  ) THEN
    CREATE POLICY "Users can view own credits"
      ON public.user_credits FOR SELECT
      USING (auth.uid() = user_id);
  END IF;
END $$;

-- 6. Cloud Projects Table (Private User Design Files)
CREATE TABLE IF NOT EXISTS public.projects (
  id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
  user_id UUID REFERENCES auth.users(id) NOT NULL,
  title TEXT NOT NULL DEFAULT 'Untitled Design',
  canvas_data JSONB NOT NULL,
  dimensions TEXT NOT NULL DEFAULT '1280x720',
  unit TEXT NOT NULL DEFAULT 'px',
  preview_url TEXT,
  created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL,
  updated_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

ALTER TABLE public.projects ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'projects' AND policyname = 'Users can manage own projects'
  ) THEN
    CREATE POLICY "Users can manage own projects"
      ON public.projects FOR ALL
      USING (auth.uid() = user_id)
      WITH CHECK (auth.uid() = user_id);
  END IF;
END $$;

-- 7. Signage Orders & Advertising Quotation Enquiries Table (Division B)
CREATE TABLE IF NOT EXISTS public.signage_orders (
  id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
  order_id TEXT UNIQUE NOT NULL,
  user_id UUID REFERENCES auth.users(id),
  customer_name TEXT NOT NULL,
  customer_email TEXT,
  customer_phone TEXT NOT NULL,
  product_category TEXT,
  design_text TEXT,
  delivery_address TEXT NOT NULL,
  delivery_country TEXT DEFAULT 'India',
  delivery_city TEXT,
  postal_code TEXT,
  width NUMERIC(10, 2) NOT NULL,
  height NUMERIC(10, 2) NOT NULL,
  unit TEXT NOT NULL DEFAULT 'ft',
  color TEXT,
  material TEXT,
  lighting_requirement TEXT,
  quantity INTEGER DEFAULT 1,
  fulfillment_option TEXT DEFAULT 'Delivery Only',
  indicative_estimate NUMERIC(12, 2) DEFAULT 0,
  is_international BOOLEAN DEFAULT false,
  notes TEXT,
  advance_payment_ref TEXT,
  file_name TEXT,
  file_data_url TEXT,
  status TEXT DEFAULT 'pending_review',
  created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

ALTER TABLE public.signage_orders ADD COLUMN IF NOT EXISTS customer_email TEXT;
ALTER TABLE public.signage_orders ADD COLUMN IF NOT EXISTS product_category TEXT;
ALTER TABLE public.signage_orders ADD COLUMN IF NOT EXISTS design_text TEXT;
ALTER TABLE public.signage_orders ADD COLUMN IF NOT EXISTS delivery_country TEXT DEFAULT 'India';
ALTER TABLE public.signage_orders ADD COLUMN IF NOT EXISTS delivery_city TEXT;
ALTER TABLE public.signage_orders ADD COLUMN IF NOT EXISTS postal_code TEXT;
ALTER TABLE public.signage_orders ADD COLUMN IF NOT EXISTS lighting_requirement TEXT;
ALTER TABLE public.signage_orders ADD COLUMN IF NOT EXISTS indicative_estimate NUMERIC(12, 2) DEFAULT 0;
ALTER TABLE public.signage_orders ADD COLUMN IF NOT EXISTS is_international BOOLEAN DEFAULT false;
ALTER TABLE public.signage_orders ADD COLUMN IF NOT EXISTS notes TEXT;
ALTER TABLE public.signage_orders ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'signage_orders' AND policyname = 'Users can view own signage orders'
  ) THEN
    CREATE POLICY "Users can view own signage orders"
      ON public.signage_orders FOR SELECT
      USING (auth.uid() = user_id);
  END IF;

  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'signage_orders' AND policyname = 'Admins can view all signage orders'
  ) THEN
    CREATE POLICY "Admins can view all signage orders"
      ON public.signage_orders FOR ALL
      USING (
        EXISTS (
          SELECT 1 FROM public.profiles
          WHERE profiles.id = auth.uid() AND profiles.role = 'admin'
        )
      );
  END IF;
END $$;

-- 8. Payment Records Table (Idempotent Razorpay Webhooks, Refunds & 70%/30% Financial Ledger)
CREATE TABLE IF NOT EXISTS public.payment_records (
  id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
  event_type TEXT NOT NULL,
  payload JSONB NOT NULL,
  status TEXT DEFAULT 'received',
  razorpay_payment_id TEXT,
  razorpay_order_id TEXT,
  razorpay_event_id TEXT,
  user_id UUID REFERENCES auth.users(id),
  plan TEXT,
  currency TEXT DEFAULT 'INR',
  gross_amount NUMERIC(12, 2) DEFAULT 0,
  gateway_fee NUMERIC(12, 2) DEFAULT 0,
  gst_amount NUMERIC(12, 2) DEFAULT 0,
  net_amount NUMERIC(12, 2) DEFAULT 0,
  owner_allocation_70 NUMERIC(12, 2) DEFAULT 0,
  ai_reserve_30 NUMERIC(12, 2) DEFAULT 0,
  is_refund BOOLEAN DEFAULT false,
  created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

ALTER TABLE public.payment_records ADD COLUMN IF NOT EXISTS razorpay_payment_id TEXT;
ALTER TABLE public.payment_records ADD COLUMN IF NOT EXISTS razorpay_order_id TEXT;
ALTER TABLE public.payment_records ADD COLUMN IF NOT EXISTS razorpay_event_id TEXT;
ALTER TABLE public.payment_records ADD COLUMN IF NOT EXISTS user_id UUID REFERENCES auth.users(id);
ALTER TABLE public.payment_records ADD COLUMN IF NOT EXISTS plan TEXT;
ALTER TABLE public.payment_records ADD COLUMN IF NOT EXISTS currency TEXT DEFAULT 'INR';
ALTER TABLE public.payment_records ADD COLUMN IF NOT EXISTS gross_amount NUMERIC(12, 2) DEFAULT 0;
ALTER TABLE public.payment_records ADD COLUMN IF NOT EXISTS gateway_fee NUMERIC(12, 2) DEFAULT 0;
ALTER TABLE public.payment_records ADD COLUMN IF NOT EXISTS gst_amount NUMERIC(12, 2) DEFAULT 0;
ALTER TABLE public.payment_records ADD COLUMN IF NOT EXISTS net_amount NUMERIC(12, 2) DEFAULT 0;
ALTER TABLE public.payment_records ADD COLUMN IF NOT EXISTS owner_allocation_70 NUMERIC(12, 2) DEFAULT 0;
ALTER TABLE public.payment_records ADD COLUMN IF NOT EXISTS ai_reserve_30 NUMERIC(12, 2) DEFAULT 0;
ALTER TABLE public.payment_records ADD COLUMN IF NOT EXISTS is_refund BOOLEAN DEFAULT false;

CREATE UNIQUE INDEX IF NOT EXISTS idx_payment_records_unique_captured_payment
  ON public.payment_records (razorpay_payment_id)
  WHERE razorpay_payment_id IS NOT NULL AND is_refund = false AND status = 'verified';

CREATE INDEX IF NOT EXISTS idx_payment_records_event_id ON public.payment_records (razorpay_event_id);
ALTER TABLE public.payment_records ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'payment_records' AND policyname = 'Service role only for payment records'
  ) THEN
    CREATE POLICY "Service role only for payment records"
      ON public.payment_records FOR ALL
      USING (auth.jwt() ->> 'role' = 'service_role');
  END IF;
END $$;

-- 9. Dynamic Pricing Rules & Materials Configuration Table
CREATE TABLE IF NOT EXISTS public.pricing_rules (
  id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
  category TEXT NOT NULL,
  key TEXT UNIQUE NOT NULL,
  name TEXT NOT NULL,
  rate NUMERIC(10, 2) NOT NULL,
  unit TEXT DEFAULT 'sqft',
  multiplier NUMERIC(5, 3) DEFAULT 1.0,
  is_active BOOLEAN DEFAULT true,
  updated_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

ALTER TABLE public.pricing_rules ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'pricing_rules' AND policyname = 'Anyone can view pricing rules'
  ) THEN
    CREATE POLICY "Anyone can view pricing rules"
      ON public.pricing_rules FOR SELECT
      USING (true);
  END IF;

  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'pricing_rules' AND policyname = 'Admins can update pricing rules'
  ) THEN
    CREATE POLICY "Admins can update pricing rules"
      ON public.pricing_rules FOR ALL
      USING (
        EXISTS (
          SELECT 1 FROM public.profiles
          WHERE profiles.id = auth.uid() AND profiles.role = 'admin'
        )
      );
  END IF;
END $$;

-- 10. Audit Logs Table (Owner-Only Visibility)
CREATE TABLE IF NOT EXISTS public.audit_logs (
  id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
  user_id UUID REFERENCES auth.users(id),
  action TEXT NOT NULL,
  details JSONB,
  ip_address TEXT,
  created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

ALTER TABLE public.audit_logs ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'audit_logs' AND policyname = 'Admins can view audit logs'
  ) THEN
    CREATE POLICY "Admins can view audit logs"
      ON public.audit_logs FOR SELECT
      USING (
        EXISTS (
          SELECT 1 FROM public.profiles
          WHERE profiles.id = auth.uid() AND profiles.role = 'admin'
        )
      );
  END IF;
END $$;

-- 11. AI Usage & Spend Ledger Table (Tracks Gemini calls, trials, failures & estimated API cost)
CREATE TABLE IF NOT EXISTS public.ai_usage_logs (
  id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
  user_id UUID REFERENCES auth.users(id),
  user_email TEXT,
  category TEXT DEFAULT 'custom',
  model TEXT NOT NULL,
  mode TEXT NOT NULL CHECK (mode IN ('free_trial_preview', 'paid_generation', 'owner_generation', 'text_assist')),
  status TEXT NOT NULL CHECK (status IN ('succeeded', 'failed', 'blocked_budget', 'blocked_quota')),
  credits_deducted INTEGER DEFAULT 0 NOT NULL,
  estimated_cost_inr NUMERIC(10, 4) DEFAULT 0 NOT NULL,
  is_architectural BOOLEAN DEFAULT false NOT NULL,
  error_code TEXT,
  created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

ALTER TABLE public.ai_usage_logs ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'ai_usage_logs' AND policyname = 'Users can view own AI usage logs'
  ) THEN
    CREATE POLICY "Users can view own AI usage logs"
      ON public.ai_usage_logs FOR SELECT
      USING (auth.uid() = user_id);
  END IF;

  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'public' AND tablename = 'ai_usage_logs' AND policyname = 'Admins can view all AI usage logs'
  ) THEN
    CREATE POLICY "Admins can view all AI usage logs"
      ON public.ai_usage_logs FOR SELECT
      USING (
        EXISTS (
          SELECT 1 FROM public.profiles
          WHERE profiles.id = auth.uid() AND profiles.role = 'admin'
        )
      );
  END IF;
END $$;

-- 12. Private Storage Buckets & Strict Per-User Storage RLS (Customer A cannot read Customer B)
INSERT INTO storage.buckets (id, name, public)
VALUES
  ('design-uploads', 'design-uploads', false),
  ('signage-artwork', 'signage-artwork', false)
ON CONFLICT (id) DO NOTHING;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'storage' AND tablename = 'objects' AND policyname = 'Users can manage own private design files'
  ) THEN
    CREATE POLICY "Users can manage own private design files"
      ON storage.objects FOR ALL
      USING (
        bucket_id IN ('design-uploads', 'signage-artwork')
        AND auth.uid()::text = (storage.foldername(name))[1]
      )
      WITH CHECK (
        bucket_id IN ('design-uploads', 'signage-artwork')
        AND auth.uid()::text = (storage.foldername(name))[1]
      );
  END IF;

  IF NOT EXISTS (
    SELECT 1 FROM pg_policies WHERE schemaname = 'storage' AND tablename = 'objects' AND policyname = 'Admins can view private signage artwork'
  ) THEN
    CREATE POLICY "Admins can view private signage artwork"
      ON storage.objects FOR SELECT
      USING (
        bucket_id IN ('design-uploads', 'signage-artwork')
        AND EXISTS (
          SELECT 1 FROM public.profiles
          WHERE profiles.id = auth.uid() AND profiles.role = 'admin'
        )
      );
  END IF;
END $$;

-- 13. Auth Signup Trigger Function (Idempotent & Safe for All Public Google Signups)
CREATE OR REPLACE FUNCTION public.handle_new_user()
RETURNS TRIGGER AS $$
BEGIN
  INSERT INTO public.profiles (id, email, full_name, avatar_url, role, free_trial_used)
  VALUES (
    new.id,
    new.email,
    COALESCE(new.raw_user_meta_data->>'full_name', split_part(new.email, '@', 1)),
    new.raw_user_meta_data->>'avatar_url',
    CASE WHEN lower(new.email) = 'ledsignadil@gmail.com' THEN 'admin' ELSE 'user' END,
    false
  )
  ON CONFLICT (id) DO UPDATE
  SET
    email = EXCLUDED.email,
    full_name = COALESCE(EXCLUDED.full_name, public.profiles.full_name),
    avatar_url = COALESCE(EXCLUDED.avatar_url, public.profiles.avatar_url),
    updated_at = timezone('utc'::text, now());

  INSERT INTO public.export_usage (user_id, exports_count)
  VALUES (new.id, 0)
  ON CONFLICT (user_id) DO NOTHING;

  INSERT INTO public.subscriptions (user_id, status, plan, amount, currency, credits, manual_renewal)
  VALUES (new.id, 'inactive', 'free', 0, 'INR', 0, true)
  ON CONFLICT (user_id) DO NOTHING;

  INSERT INTO public.user_credits (user_id, credits, plan)
  VALUES (new.id, 0, 'free')
  ON CONFLICT (user_id) DO NOTHING;

  RETURN new;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER SET search_path = public;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_trigger WHERE tgname = 'on_auth_user_created'
  ) THEN
    CREATE TRIGGER on_auth_user_created
      AFTER INSERT ON auth.users
      FOR EACH ROW EXECUTE PROCEDURE public.handle_new_user();
  END IF;
END $$;

-- 14. Performance Indexes
CREATE INDEX IF NOT EXISTS idx_projects_user_id ON public.projects(user_id);
CREATE INDEX IF NOT EXISTS idx_signage_orders_order_id ON public.signage_orders(order_id);
CREATE INDEX IF NOT EXISTS idx_signage_orders_user_id ON public.signage_orders(user_id);
CREATE INDEX IF NOT EXISTS idx_ai_usage_logs_user_id ON public.ai_usage_logs(user_id);
CREATE INDEX IF NOT EXISTS idx_ai_usage_logs_created_at ON public.ai_usage_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_export_logs_user_id ON public.export_logs(user_id);
