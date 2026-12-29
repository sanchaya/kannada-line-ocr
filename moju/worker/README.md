# Moju Sanchaya service

The games at moju.sanchaya.net: the pages in `docs/moju` (also on GitHub Pages at `/kannada-line-ocr/moju/`, where answers stay in the browser) and a small Cloudflare Worker that keeps the answers in a D1 database, behind Cloudflare Turnstile's check against bots. All of it fits Cloudflare's free tier.

Answers go to the word lists like this: the page sends each round to `/api/round`; the service checks Turnstile and the round's two check words and stores it; every day the word check workflow (`.github/workflows/wordcheck.yml`) reads the rounds from `/api/answers` and `wordcheck.py tally` turns the agreed words into `docs/words/checked.txt`, `misreads.tsv` and `word-tags.tsv`.

## Setting it up (not done yet)

From this folder, signed in to the Cloudflare account that has sanchaya.net:

1. `npx wrangler d1 create moju`, put the database id it prints in `wrangler.toml`, then `npx wrangler d1 execute moju --remote --file schema.sql`.
2. In Cloudflare's dashboard, make a Turnstile widget for `moju.sanchaya.net`; put its site key in `TURNSTILE_SITEKEY` in `wrangler.toml` and its secret in `npx wrangler secret put TURNSTILE_SECRET`.
3. Make a long random token, store it with `npx wrangler secret put EXPORT_TOKEN`, and add the same token to this repository's Actions secrets as `MOJU_TOKEN`.
4. `npx wrangler deploy`. The `custom_domain` route adds the moju.sanchaya.net record by itself.

`node test.mjs` tests the service's checks.
