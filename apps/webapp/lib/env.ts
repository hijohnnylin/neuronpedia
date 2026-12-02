import { z } from 'zod';

export const SITE_NAME_VERCEL_DEPLOY = process.env.NEXT_PUBLIC_SITE_NAME_VERCEL_DEPLOY;
export const IS_ONE_CLICK_VERCEL_DEPLOY = SITE_NAME_VERCEL_DEPLOY !== undefined;

// Domain of your main site
export const NEXT_PUBLIC_URL = process.env.NEXT_PUBLIC_URL || '';

// Auth will redirect to this domain
export const NEXTAUTH_URL = process.env.NEXTAUTH_URL || '';

// Secret for hashing auth tokens (Used by NextAuth, not our code directly)
// export const NEXTAUTH_SECRET = process.env.NEXTAUTH_SECRET || '';

// Database (Used by Prisma, not our code directly)
// export const POSTGRES_PRISMA_URL = process.env.POSTGRES_PRISMA_URL || '';
// export const POSTGRES_URL_NON_POOLING = process.env.POSTGRES_URL_NON_POOLING || '';

// Feature Flags
export const ENABLE_RATE_LIMITER = process.env.ENABLE_RATE_LIMITER === 'true';
export const ENABLE_VERCEL_ANALYTICS = process.env.ENABLE_VERCEL_ANALYTICS === 'true';
export const NEXT_PUBLIC_ENABLE_SIGNIN =
  process.env.NEXT_PUBLIC_ENABLE_SIGNIN === 'true' && !IS_ONE_CLICK_VERCEL_DEPLOY;

// Default Values
export const NEURONPEDIA_EMAIL_ADDRESS = 'johnny@neuronpedia.org';
export const CONTACT_EMAIL_ADDRESS = process.env.NEXT_PUBLIC_CONTACT_EMAIL_ADDRESS || NEURONPEDIA_EMAIL_ADDRESS;
export const DEFAULT_RELEASE_NAME = process.env.NEXT_PUBLIC_DEFAULT_RELEASE_NAME || '';
export const DEFAULT_MODELID = process.env.NEXT_PUBLIC_DEFAULT_MODELID || '';
export const DEFAULT_SOURCESET = process.env.NEXT_PUBLIC_DEFAULT_SOURCESET || '';
export const DEFAULT_SOURCE = process.env.NEXT_PUBLIC_DEFAULT_SOURCE || '';
export const DEFAULT_STEER_MODEL = process.env.NEXT_PUBLIC_DEFAULT_STEER_MODEL || '';
// Models whose inference servers load the J++ Lens (JPP_LENS=true). Comma-separated.
export const JPP_LENS_MODEL_IDS =
  process.env.NEXT_PUBLIC_JPP_LENS_MODEL_IDS?.split(',')
    .map((m) => m.trim())
    .filter((m) => m) || [];
export const STEER_FORCE_ALLOW_INSTRUCT_MODELS =
  process.env.NEXT_PUBLIC_STEER_FORCE_ALLOW_INSTRUCT_MODELS?.split(',').map((m) => m.trim()) || [];

// Default User IDs
// The fallback values are users in the seeded database.
export const DEFAULT_CREATOR_USER_ID = process.env.DEFAULT_CREATOR_USER_ID || 'clkht01d40000jv08hvalcvly';
export const INFERENCE_ACTIVATION_USER_ID_DO_NOT_INCLUDE_IN_PUBLIC_ACTIVATIONS =
  process.env.INFERENCE_ACTIVATION_USER_ID || 'cljgamm90000076zdchicy6zj';
export const PUBLIC_ACTIVATIONS_USER_IDS = process.env.PUBLIC_ACTIVATIONS_USER_IDS
  ? process.env.PUBLIC_ACTIVATIONS_USER_IDS.split(',').map((id) => id.trim())
  : ['cljj57d3c000076ei38vwnv35', 'clkht01d40000jv08hvalcvly'];

// Email
// For email sending providers, choose either AWS SES, Resend.com, or set custom SMTP server settings.
// Resend is easier to set up, but AWS is more reliable.
// If both are defined, AWS will be used.
// If you have access to a preexisting SMTP server, then setting custom settings will be easier.
// Note that SMTP authentication is not supported at the time.
const EmailProviderSchema = z.enum(['aws', 'resend', 'smtp']);
export const EMAIL_SENDING_PROVIDER = EmailProviderSchema.parse(process.env.EMAIL_SENDING_PROVIDER || 'aws');
// AWS
export const AWS_ACCESS_KEY_ID = process.env.AWS_ACCESS_KEY_ID || '';
export const AWS_SECRET_ACCESS_KEY = process.env.AWS_SECRET_ACCESS_KEY || '';
// Resend
export const RESEND_EMAIL_API_KEY = process.env.RESEND_EMAIL_API_KEY || '';
// Custom SMTP settings
export const SMTP_SERVER_HOST = process.env.SMTP_SERVER_HOST || '';
export const SMTP_SERVER_PORT = process.env.SMTP_SERVER_PORT || 25;

// External Services
// AI API Keys (Mostly for auto-interp for whitelisted accounts)
export const OPENAI_API_KEY = process.env.OPENAI_API_KEY || '';
// if (!process.env.OPENAI_API_KEY) {
//   console.warn(
//     'OPENAI_API_KEY is not set. Search Explanations will not work. Set the key in the file neuronpedia/apps/webapp/.env',
//   );
// }
export const GEMINI_API_KEY = process.env.GEMINI_API_KEY || '';
export const ANTHROPIC_API_KEY = process.env.ANTHROPIC_API_KEY || '';
export const OPENROUTER_API_KEY = process.env.OPENROUTER_API_KEY || '';
// TypeSafe (Jev) - explanation scoring. Server key only; there is no per-user key type for it.
export const TYPESAFE_API_KEY = process.env.TYPESAFE_API_KEY || '';
export const HF_TOKEN = process.env.HF_TOKEN || '';

// These keys are used to use OpenAI embedding via OpenAI, Azure, or OpenRouter. By default we use OpenAI directly and the AZURE fields can be kept blank.
export const AZURE_OPENAI_API_KEY = process.env.AZURE_OPENAI_API_KEY || '';
export const AZURE_OPENAI_ENDPOINT = process.env.AZURE_OPENAI_ENDPOINT || '';
const EmbeddingProviderSchema = z.enum(['openai', 'azure', 'openrouter']);
export const EMBEDDING_PROVIDER = EmbeddingProviderSchema.parse(process.env.EMBEDDING_PROVIDER || 'openai');

// Sentry (Crash Reporting - Used by Sentry, not by us directly)
// export const SENTRY_DSN = process.env.SENTRY_DSN || '';
// export const SENTRY_AUTH_TOKEN = process.env.SENTRY_AUTH_TOKEN || '';

// Rate Limiting - Redis (Used by Upstash, not by us directly)
// export const KV_URL = process.env.KV_URL || '';
// export const KV_REST_API_URL = process.env.KV_REST_API_URL || '';
// export const KV_REST_API_TOKEN = process.env.KV_REST_API_TOKEN || '';
// export const KV_REST_API_READ_ONLY_TOKEN = process.env.KV_REST_API_READ_ONLY_TOKEN || '';

// Support Servers
//
// Inference, graph and NLA hosts live in the ComputeHost table, not here --
// register a local one with `make host-add`, or in development use a
// USE_LOCALHOST_* flag below. Autointerp and sparsity are single-server env vars.

// Inference Server
// For local development: send all inference to one server and skip the ComputeHost table.
// Ignored when NODE_ENV is production.
export const USE_LOCALHOST_INFERENCE =
  process.env.USE_LOCALHOST_INFERENCE === 'true' && process.env.NODE_ENV !== 'production';
export const LOCALHOST_INFERENCE_HOST = process.env.LOCALHOST_INFERENCE_HOST_OVERRIDE || 'http://127.0.0.1:5002';
// Per-model inference hosts that replace the ComputeHost table, also in
// production: "modelId=https://host,modelId2=https://host2".
export const INFERENCE_HOST_OVERRIDES: Record<string, string> = Object.fromEntries(
  (process.env.INFERENCE_HOST_OVERRIDES || '')
    .split(',')
    .filter((entry) => entry.includes('='))
    .map((entry) => [entry.slice(0, entry.indexOf('=')).trim(), entry.slice(entry.indexOf('=') + 1).trim()])
    .filter(([modelId, url]) => modelId && url)
    .map(([modelId, url]) => [modelId, url.replace(/\/+$/, '')]),
);
export const INFERENCE_SERVER_SECRET = process.env.INFERENCE_SERVER_SECRET || '';

export const NEXT_PUBLIC_SEARCH_TOPK_MAX_CHAR_LENGTH = process.env.NEXT_PUBLIC_SEARCH_TOPK_MAX_CHAR_LENGTH
  ? parseInt(process.env.NEXT_PUBLIC_SEARCH_TOPK_MAX_CHAR_LENGTH, 10)
  : 1700;

// Autointerp Server
export const USE_LOCALHOST_AUTOINTERP = process.env.USE_LOCALHOST_AUTOINTERP === 'true';
export const AUTOINTERP_SERVER = process.env.AUTOINTERP_SERVER || '';
export const AUTOINTERP_SERVER_SECRET = process.env.AUTOINTERP_SERVER_SECRET || '';

// Graph Server
// Same as USE_LOCALHOST_INFERENCE, for graph. Ignored when NODE_ENV is production.
export const USE_LOCALHOST_GRAPH = process.env.USE_LOCALHOST_GRAPH === 'true' && process.env.NODE_ENV !== 'production';
export const LOCALHOST_GRAPH_HOST = process.env.LOCALHOST_GRAPH_HOST_OVERRIDE || 'http://127.0.0.1:5004';
export const GRAPH_SERVER_SECRET = process.env.GRAPH_SERVER_SECRET || '';

// Sparsity Server
export const USE_LOCALHOST_SPARSITY = process.env.USE_LOCALHOST_SPARSITY === 'true';
export const SPARSITY_SERVER = process.env.SPARSITY_SERVER || 'http://localhost:5005';
export const SPARSITY_SERVER_SECRET = process.env.SPARSITY_SERVER_SECRET || '';

// NLA Server
// Same as USE_LOCALHOST_INFERENCE, for NLA. Ignored when NODE_ENV is production.
export const USE_LOCALHOST_NLA = process.env.USE_LOCALHOST_NLA === 'true' && process.env.NODE_ENV !== 'production';
export const LOCALHOST_NLA_HOST = process.env.LOCALHOST_NLA_HOST_OVERRIDE || 'http://127.0.0.1:5009';
export const NLA_SERVER_SECRET = process.env.NLA_SERVER_SECRET || '';

// Authentication Methods
// Apple
export const APPLE_CLIENT_ID = process.env.APPLE_CLIENT_ID || '';
export const APPLE_CLIENT_SECRET = process.env.APPLE_CLIENT_SECRET || '';
// GitHub
export const GITHUB_ID = process.env.GITHUB_ID || '';
export const GITHUB_SECRET = process.env.GITHUB_SECRET || '';
// Google
export const GOOGLE_CLIENT_ID = process.env.GOOGLE_CLIENT_ID || '';
export const GOOGLE_CLIENT_SECRET = process.env.GOOGLE_CLIENT_SECRET || '';

// Cloudflare Turnstile - bot check on email sign-in. It is on only when both keys are set.
export const CLOUDFLARE_TURNSTILE_SITEKEY = process.env.CLOUDFLARE_TURNSTILE_SITEKEY || '';
export const CLOUDFLARE_TURNSTILE_SECRETKEY = process.env.CLOUDFLARE_TURNSTILE_SECRETKEY || '';
export const TURNSTILE_ENABLED = CLOUDFLARE_TURNSTILE_SITEKEY !== '' && CLOUDFLARE_TURNSTILE_SECRETKEY !== '';

// Maximum sign-in emails for the whole site in 24 hours. At the cap, email sign-in stops and admins get an alert.
const signInEmailsPerDay = parseInt(process.env.SIGN_IN_EMAILS_PER_DAY || '', 10);
export const SIGN_IN_EMAILS_PER_DAY = Number.isNaN(signInEmailsPerDay) ? 1000 : signInEmailsPerDay;

// Authentication Refresh - for updating the Apple Client Secret every 6 months (using ./node scripts/apple-gen-secret.js and .secret.apple.p8)
// export const APPLE_KEY_ID = process.env.APPLE_KEY_ID || '';
// export const APPLE_TEAM_ID = process.env.APPLE_TEAM_ID || '';

export const IS_LOCALHOST = process.env.NEXT_PUBLIC_URL === 'http://localhost:3000';
export const IS_ACTUALLY_NEURONPEDIA_ORG =
  process.env.NEXT_PUBLIC_URL === 'https://neuronpedia.org' ||
  process.env.NEXT_PUBLIC_URL === 'https://www.neuronpedia.org';

// Which deployment this webapp is. A registering compute host states which
// deployment it means to join, and registration fails if the two disagree, so
// a pod aimed at the wrong webapp cannot quietly start taking its traffic.
export const NEURONPEDIA_ENVIRONMENT = process.env.NEURONPEDIA_ENVIRONMENT || 'dev';

// Misc
export const NODE_ENV = process.env.NODE_ENV || '';
export const DEMO_MODE = process.env.NEXT_PUBLIC_DEMO_MODE === 'true' || IS_ONE_CLICK_VERCEL_DEPLOY;
export const ASSET_BASE_URL = 'https://neuronpedia.s3.us-east-1.amazonaws.com/site-assets';
export const GRAPH_ADMIN_BROWSE_KEY = process.env.GRAPH_ADMIN_BROWSE_KEY || '';

export const API_KEY_HEADER_NAME = 'x-api-key';
export const HIGHER_LIMIT_API_TOKENS = process.env.HIGHER_LIMIT_API_TOKENS
  ? process.env.HIGHER_LIMIT_API_TOKENS.split(',').map((t) => t.trim())
  : [];
