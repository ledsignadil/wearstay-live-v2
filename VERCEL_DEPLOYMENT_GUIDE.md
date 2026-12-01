# 🚀 Vercel Deployment Guide — DESIGNHUB GLOBAL (wearstay.com)

This application is engineered for turnkey full-stack deployment on **Vercel** with zero build or bundler conflicts:
- **Frontend:** Fast Vite SPA compiled to `dist/` and served over Vercel's global Edge CDN.
- **Backend:** Express API running seamlessly on Vercel Serverless Functions (`/api/*` via `api/index.ts`).
- **Database & Auth:** Supabase PostgreSQL with Row Level Security (`supabase/schema.sql`).
- **Payments:** Razorpay Live Credit Packs (Starter ₹99, Standard ₹299, Pro ₹599) & Verified UPI Instant Flow.
- **Physical Signage:** Architectural Signboard & LED fabrication ordering engine.

---

## ⚡ Step-by-Step Vercel Deployment

### Step 1: Push Repository to GitHub
Make sure your latest code is pushed to:
`https://github.com/ledsignadil/Designhub-`

```bash
git remote set-url origin https://github.com/ledsignadil/Designhub-.git
git branch -M main
git add .
git commit -m "feat: DESIGNHUB GLOBAL production release"
git push -u origin main
```

---

### Step 2: Import into Vercel
1. Go to [vercel.com/new](https://vercel.com/new).
2. Select your repository: `ledsignadil/Designhub-`.
3. Vercel automatically detects `vercel.json` and the Vite build setup:
   - **Framework Preset:** Vite
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
   - **Install Command:** `npm install`

---

### Step 3: Add Environment Variables in Vercel
Open **Environment Variables** in the Vercel project configuration and enter the following keys:

| Variable Name | Value / Location |
|---|---|
| `NODE_ENV` | `production` |
| `PRODUCTION_DOMAIN` | `https://www.wearstay.com` |
| `APP_URL` | `https://www.wearstay.com` |
| `ADMIN_EMAILS` | `ledsignadil@gmail.com` |
| `GEMINI_API_KEY` | From [Google AI Studio](https://aistudio.google.com/apikey) (`AIzaSy...`) |
| `RAZORPAY_KEY_ID` | From Razorpay Dashboard -> Settings -> API Keys (`rzp_live_...`) |
| `RAZORPAY_KEY_SECRET` | From Razorpay Dashboard -> Settings -> API Keys |
| `RAZORPAY_WEBHOOK_SECRET` | Your custom webhook secret set in Razorpay Dashboard |
| `SUPABASE_URL` | From Supabase Project Settings -> API (`https://xxxx.supabase.co`) |
| `VITE_SUPABASE_URL` | Same as `SUPABASE_URL` |
| `SUPABASE_ANON_KEY` | From Supabase Project Settings -> API (`anon public`) |
| `VITE_SUPABASE_ANON_KEY` | Same as `SUPABASE_ANON_KEY` |
| `SUPABASE_SERVICE_ROLE_KEY` | From Supabase Project Settings -> API (`service_role` secret) |
| `VITE_BUSINESS_UPI` | `ledsignadil@oksbi` |
| `VITE_BUSINESS_PHONE` | `+919354944438` |
| `WHATSAPP_NUMBER` | `919211880426` |

---

### Step 4: Click "Deploy"
Vercel will compile the Vite client, bundle the Express serverless API routes, and deploy the live site.

---

### Step 5: Connect Custom Domain (`wearstay.com`)
1. In Vercel Project Dashboard, navigate to **Settings -> Domains**.
2. Add both `wearstay.com` and `www.wearstay.com`.
3. In your DNS provider (GoDaddy), set:
   - **A Record**: `@` points to `76.76.21.21`
   - **CNAME Record**: `www` points to `cname.vercel-dns.com`
4. Vercel automatically provisions free SSL/TLS certificates for HTTPS.
