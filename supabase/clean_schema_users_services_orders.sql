-- ====================================================================
-- NEON POWER & DESIGNHUB GLOBAL (wearstay.com)
-- PRODUCTION SUPABASE SCHEMA: USERS, SERVICES & ORDERS
-- ====================================================================
-- Run this complete script in your Supabase SQL Editor (https://app.supabase.com)
-- Project: wearstay-site / DesignHub Global
-- Admin Email: ledsignadil@gmail.com
-- Contact WhatsApp: +91 9211880426
-- ====================================================================

-- 1. Enable Required Extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ====================================================================
-- 2. USERS TABLE (Extends Supabase auth.users)
-- ====================================================================
CREATE TABLE IF NOT EXISTS public.users (
  id UUID REFERENCES auth.users ON DELETE CASCADE PRIMARY KEY,
  email TEXT UNIQUE NOT NULL,
  full_name TEXT,
  phone TEXT,
  avatar_url TEXT,
  role TEXT DEFAULT 'user' CHECK (role IN ('user', 'admin')),
  credits INTEGER DEFAULT 10 NOT NULL,
  plan TEXT DEFAULT 'free' CHECK (plan IN ('free', 'starter', 'standard', 'pro')),
  created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL,
  updated_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

-- Backward compatibility view/alias for profiles
CREATE OR REPLACE VIEW public.profiles AS
  SELECT id, email, full_name, avatar_url, role, created_at, updated_at FROM public.users;

-- Enable RLS on users
ALTER TABLE public.users ENABLE ROW LEVEL SECURITY;

-- Users RLS Policies
DROP POLICY IF EXISTS "Users can view own profile" ON public.users;
CREATE POLICY "Users can view own profile"
  ON public.users FOR SELECT
  USING (auth.uid() = id);

DROP POLICY IF EXISTS "Users can update own profile" ON public.users;
CREATE POLICY "Users can update own profile"
  ON public.users FOR UPDATE
  USING (auth.uid() = id);

DROP POLICY IF EXISTS "Admins can view all users" ON public.users;
CREATE POLICY "Admins can view all users"
  ON public.users FOR ALL
  USING (
    EXISTS (
      SELECT 1 FROM public.users
      WHERE users.id = auth.uid() AND users.role = 'admin'
    )
  );

-- ====================================================================
-- 3. SERVICES TABLE (Commercial Signage & Advertising Products)
-- ====================================================================
CREATE TABLE IF NOT EXISTS public.services (
  id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
  code TEXT UNIQUE NOT NULL,
  title TEXT NOT NULL,
  category TEXT NOT NULL DEFAULT 'signage', -- 'signage', 'letters', 'printing', 'digital'
  description TEXT,
  unit TEXT NOT NULL DEFAULT 'sqft', -- 'sqft', 'inch', 'sqin', 'piece'
  base_rate NUMERIC(10, 2) NOT NULL,
  currency TEXT DEFAULT 'INR' NOT NULL,
  min_dimension_ft NUMERIC(5, 2) DEFAULT 1.0,
  lead_time_days INTEGER DEFAULT 7,
  icon TEXT,
  is_active BOOLEAN DEFAULT true NOT NULL,
  created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL,
  updated_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

-- Enable RLS on services (Public Read-Only, Admin Full-Access)
ALTER TABLE public.services ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "Anyone can view active services" ON public.services;
CREATE POLICY "Anyone can view active services"
  ON public.services FOR SELECT
  USING (is_active = true);

DROP POLICY IF EXISTS "Admins can manage services" ON public.services;
CREATE POLICY "Admins can manage services"
  ON public.services FOR ALL
  USING (
    EXISTS (
      SELECT 1 FROM public.users
      WHERE users.id = auth.uid() AND users.role = 'admin'
    )
  );

-- Seed Services Catalog (All 11+ Commercial Neon Power Products)
INSERT INTO public.services (code, title, category, description, unit, base_rate, currency, icon, is_active)
VALUES
  ('complete_sign_board', 'Complete Sign Board', 'signage', 'Architectural ACP box frame with internal LED modules and Samsung power supply', 'sqft', 800.00, 'INR', '▣', true),
  ('fabric_uv_sign', 'Fabric UV-Print Sign', 'signage', 'Seamless tension fabric lightbox with ultra-vivid back-lit UV printing', 'sqft', 600.00, 'INR', '💡', true),
  ('3d_acrylic_led', '3D Acrylic Letters with LED', 'letters', 'Precision CNC cut cast acrylic letters with waterproof IP67 LED halo or front glow', 'inch', 120.00, 'INR', '🅰️', true),
  ('neon_sign', 'Neon Sign Board', 'signage', 'Flexible silicone LED neon flex mounted on clear acrylic contour backing', 'sqft', 180.00, 'INR', '✨', true),
  ('acp_elevation', 'ACP Elevation Cladding', 'signage', 'Commercial exterior facade cladding with 3mm/4mm heavy duty aluminum composite panels', 'sqft', 350.00, 'INR', '🏢', true),
  ('ss_letters_logo', 'Steel Letters without Light', 'letters', 'Grade 304 Stainless Steel titanium gold or silver hairline finish 3D letters', 'inch', 100.00, 'INR', '🛡️', true),
  ('clip_on_board', 'Clip-on Board', 'signage', 'Slim aluminum snap-frame LED lightbox for interchangeable poster graphics', 'sqft', 599.00, 'INR', '📋', true),
  ('sandwich_board', 'Sandwich Board', 'signage', 'Dual acrylic sandwich display with high-grade stainless steel wall standoffs', 'sqft', 500.00, 'INR', '🥪', true),
  ('vinyl_graphics', 'Vinyl Graphics & Frosted Film', 'printing', 'Commercial outdoor vinyl printing, lamination, and privacy frosted glass film', 'sqft', 85.00, 'INR', '🎨', true),
  ('canvas_prints', 'Canvas Prints & Fine Art', 'printing', 'Museum-grade textured canvas prints with archival ink gallery wraps', 'sqft', 150.00, 'INR', '🖼️', true),
  ('nameplate', 'Custom Logo or Nameplate', 'letters', 'Laser-engraved brass, acrylic, or steel luxury doorstep and office nameplates', 'sqin', 20.00, 'INR', '🏷️', true)
ON CONFLICT (code) DO UPDATE
SET
  title = EXCLUDED.title,
  base_rate = EXCLUDED.base_rate,
  unit = EXCLUDED.unit,
  description = EXCLUDED.description,
  updated_at = timezone('utc'::text, now());

-- ====================================================================
-- 4. ORDERS TABLE (Global Order Dashboard & Payment Verification)
-- ====================================================================
CREATE TABLE IF NOT EXISTS public.orders (
  id UUID DEFAULT uuid_generate_v4() PRIMARY KEY,
  order_number TEXT UNIQUE NOT NULL,
  user_id UUID REFERENCES auth.users(id) ON DELETE SET NULL,
  service_id UUID REFERENCES public.services(id) ON DELETE SET NULL,
  service_title TEXT NOT NULL,
  
  -- Customer Details
  customer_name TEXT NOT NULL,
  customer_email TEXT NOT NULL,
  customer_phone TEXT NOT NULL,
  shipping_address TEXT NOT NULL,
  city TEXT,
  country TEXT DEFAULT 'India' NOT NULL,
  
  -- Manufacturing Specifications
  width NUMERIC(10, 2) NOT NULL,
  height NUMERIC(10, 2) NOT NULL,
  unit TEXT DEFAULT 'ft' NOT NULL,
  quantity INTEGER DEFAULT 1 NOT NULL,
  color_finish TEXT,
  material_grade TEXT,
  specifications JSONB DEFAULT '{}'::jsonb,
  artwork_url TEXT,
  
  -- Financials & Razorpay Integration
  total_amount NUMERIC(10, 2) NOT NULL,
  advance_amount NUMERIC(10, 2) NOT NULL,
  balance_amount NUMERIC(10, 2) NOT NULL,
  currency TEXT DEFAULT 'INR' NOT NULL,
  payment_status TEXT DEFAULT 'pending' CHECK (payment_status IN ('pending', 'advance_paid', 'fully_paid', 'failed', 'refunded')),
  razorpay_order_id TEXT,
  razorpay_payment_id TEXT,
  upi_reference TEXT,
  
  -- Production & Dispatch Status
  production_status TEXT DEFAULT 'pending_review' CHECK (
    production_status IN ('pending_review', 'artwork_approved', 'in_production', 'quality_check', 'dispatched', 'delivered', 'canceled')
  ),
  tracking_number TEXT,
  courier_partner TEXT,
  admin_notes TEXT,
  
  created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL,
  updated_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);

-- Enable RLS on orders
ALTER TABLE public.orders ENABLE ROW LEVEL SECURITY;

-- Customers can view their own orders (by auth.uid or email)
DROP POLICY IF EXISTS "Customers can view own orders" ON public.orders;
CREATE POLICY "Customers can view own orders"
  ON public.orders FOR SELECT
  USING (
    auth.uid() = user_id
    OR customer_email = (SELECT email FROM auth.users WHERE auth.users.id = auth.uid())
  );

-- Customers can create an order inquiry
DROP POLICY IF EXISTS "Customers can insert orders" ON public.orders;
CREATE POLICY "Customers can insert orders"
  ON public.orders FOR INSERT
  WITH CHECK (true);

-- Admins can view and update all orders
DROP POLICY IF EXISTS "Admins can manage all orders" ON public.orders;
CREATE POLICY "Admins can manage all orders"
  ON public.orders FOR ALL
  USING (
    EXISTS (
      SELECT 1 FROM public.users
      WHERE users.id = auth.uid() AND users.role = 'admin'
    )
  );

-- Backward compatibility view/alias for signage_orders
CREATE OR REPLACE VIEW public.signage_orders_view AS
  SELECT
    id,
    order_number as order_id,
    user_id,
    customer_name,
    customer_phone,
    shipping_address as delivery_address,
    width,
    height,
    unit,
    color_finish as color,
    material_grade as material,
    quantity,
    razorpay_payment_id as advance_payment_ref,
    production_status as status,
    created_at
  FROM public.orders;

-- ====================================================================
-- 5. AUTOMATIC PROFILE CREATION TRIGGER (auth.users -> public.users)
-- ====================================================================
CREATE OR REPLACE FUNCTION public.handle_new_auth_user()
RETURNS TRIGGER AS $$
BEGIN
  INSERT INTO public.users (id, email, full_name, avatar_url, role, credits, plan)
  VALUES (
    new.id,
    new.email,
    COALESCE(new.raw_user_meta_data->>'full_name', split_part(new.email, '@', 1)),
    new.raw_user_meta_data->>'avatar_url',
    CASE WHEN lower(new.email) = 'ledsignadil@gmail.com' THEN 'admin' ELSE 'user' END,
    CASE WHEN lower(new.email) = 'ledsignadil@gmail.com' THEN 1000 ELSE 10 END,
    CASE WHEN lower(new.email) = 'ledsignadil@gmail.com' THEN 'pro' ELSE 'free' END
  )
  ON CONFLICT (id) DO UPDATE
  SET
    email = EXCLUDED.email,
    role = CASE WHEN lower(EXCLUDED.email) = 'ledsignadil@gmail.com' THEN 'admin' ELSE public.users.role END,
    updated_at = timezone('utc'::text, now());

  RETURN new;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;

-- Re-create Trigger
DROP TRIGGER IF EXISTS on_auth_user_created_sync ON auth.users;
CREATE TRIGGER on_auth_user_created_sync
  AFTER INSERT ON auth.users
  FOR EACH ROW EXECUTE PROCEDURE public.handle_new_auth_user();

-- Performance Indexes
CREATE INDEX IF NOT EXISTS idx_users_email ON public.users(email);
CREATE INDEX IF NOT EXISTS idx_orders_order_number ON public.orders(order_number);
CREATE INDEX IF NOT EXISTS idx_orders_customer_phone ON public.orders(customer_phone);
CREATE INDEX IF NOT EXISTS idx_orders_user_id ON public.orders(user_id);
CREATE INDEX IF NOT EXISTS idx_orders_payment_status ON public.orders(payment_status);
CREATE INDEX IF NOT EXISTS idx_orders_production_status ON public.orders(production_status);
