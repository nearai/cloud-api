-- Test databases need the `refresh_tokens` columns that record how a session was minted
-- (`client`, `credential_id`, `absolute_expires_at`, `last_uv_at`). Adds them when the pinned
-- schema does not already contain them.
ALTER TABLE refresh_tokens ADD COLUMN IF NOT EXISTS client TEXT;
ALTER TABLE refresh_tokens ADD COLUMN IF NOT EXISTS credential_id UUID;
ALTER TABLE refresh_tokens ADD COLUMN IF NOT EXISTS absolute_expires_at TIMESTAMPTZ;
ALTER TABLE refresh_tokens ADD COLUMN IF NOT EXISTS last_uv_at TIMESTAMPTZ;
