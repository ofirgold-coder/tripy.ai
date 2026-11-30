

TravelGPT Elite - all source code in one file
================================================================================

כל הקוד של TravelGPT Elite בקובץ אחד.

איך משתמשים:
כל קובץ מופיע בין שורת כותרת "FILE" לשורת "END OF", והנתיב שלו כתוב בכותרת.
כדי ליצור קובץ ב-GitHub: Add file ← Create new file, כותבים את הנתיב בשדה השם
(התיקיות נוצרות אוטומטית כשכותבים סימן /), ומדביקים את התוכן שבין שתי השורות.

מה לא כלול כאן (הכול כלול ב-travelgpt.zip):
- הספריות marked ו-DOMPurify (התיקייה public/vendor), שהן קוד של צד שלישי
- הקובץ package-lock.json, שנוצר אוטומטית על ידי npm install

אם בונים מחדש רק מהקובץ הזה, שתי הספריות אפשר להשיג כך: בתיקייה זמנית מריצים
    npm install marked dompurify
ומעתיקים את שני הקבצים האלה אל התיקייה public/vendor:
    node_modules/marked/lib/marked.umd.js
    node_modules/dompurify/dist/purify.min.js

תוכן העניינים (26 קבצים):
   1. README.md  (94 lines)
   2. package.json  (22 lines)
   3. .env.example  (29 lines)
   4. .gitignore  (4 lines)
   5. server.js  (54 lines)
   6. src/config.js  (54 lines)
   7. src/prompt.js  (63 lines)
   8. src/validate.js  (56 lines)
   9. src/rateLimit.js  (41 lines)
  10. src/errors.js  (52 lines)
  11. src/chat.js  (50 lines)
  12. src/app.js  (137 lines)
  13. prompts/travelgpt.md  (198 lines)
  14. prompts/runtime-notes.md  (21 lines)
  15. public/index.html  (67 lines)
  16. public/styles.css  (413 lines)
  17. public/favicon.svg  (6 lines)
  18. public/js/api.js  (105 lines)
  19. public/js/markdown.js  (48 lines)
  20. public/js/app.js  (442 lines)
  21. dev/fake-anthropic.js  (159 lines)
  22. dev/demo.js  (31 lines)
  23. dev/check-api.js  (96 lines)
  24. dev/sample-recommendation.md  (94 lines)
  25. test/server.test.js  (388 lines)
  26. test/prompt.test.js  (86 lines)

================================================================================
FILE 1/26: README.md
================================================================================
# TravelGPT Elite — יועץ נסיעות אישי

הפרומפט שלך הפך לאפליקציית צ'אט עובדת: שרת Node קטן וממשק בעברית (מימין לשמאל) שמדברים עם Claude.
היועץ מראיין, חושב בשקט, ומציג המלצה מלאה בחמישה-עשר חלקים, בדיוק לפי הפרומפט.

## הרצה מהירה

צריך [Node.js](https://nodejs.org) גרסה 20.12 ומעלה (מומלץ 22), ומפתח API מ-[console.anthropic.com](https://console.anthropic.com) (סעיף API Keys).

```bash
npm install
cp .env.example .env
```

(ב-Windows, בשורת הפקודה, במקום `cp` כותבים `copy`.)

פותחים את הקובץ `.env`, ומדביקים את המפתח אחרי `ANTHROPIC_API_KEY=`. אחר כך:

```bash
npm run check
npm start
```

- `npm run check` מבצע שתי קריאות אמיתיות קצרות (עלות של כמה סנטים בודדים) ובודק שהמפתח, המודל וההגדרות עובדים. מומלץ להריץ אותו פעם אחת.
- `npm start` מפעיל את השרת. נכנסים ל-<http://localhost:3000>.

רוצים רק לראות איך הממשק נראה, בלי מפתח? `npm run demo` מפעיל מצב הדגמה עם תשובות לדוגמה מוכנות מראש (לא תשובות אמיתיות של Claude).

## איך הפרומפט שלך ממומש

| בפרומפט | בקוד |
|---|---|
| שלב 1: ראיון, שאלה אחת בכל פעם | הפרומפט עצמו, בקובץ `prompts/travelgpt.md` |
| "מקסימום 6 שאלות" | נאכף גם בקוד: אחרי 6 תשובות של היועץ, המערכת מורה לו להציג המלצה (`src/prompt.js`) |
| שלבים 2–4: ניתוח פסיכולוגי, מנוע התאמה ל-15–20 יעדים, בחירת היעד, ו"בדיקת איכות פנימית" | חשיבה פנימית של המודל (adaptive thinking). הטקסט שלה אינו מוחזר ואינו מוצג, ולכן רשימת היעדים והציונים לא דולפים למשתמש |
| שלב 5: 15 חלקי ההמלצה | הפרומפט. הממשק מציג Markdown בזמן אמת: כותרות, רשימות וטבלת התקציב |
| עונה, "למה עכשיו" | התאריך של היום מוזרק אוטומטית לכל בקשה |

## עריכת הפרומפט

- `prompts/travelgpt.md` — הפרומפט שלך. שינוי בו נכנס לתוקף בהודעה הבאה, בלי להפעיל מחדש את השרת. תיקנתי בו שגיאת הקלדה אחת בחוק הזהב: "לעולם אלמליץ" הפך ל"לעולם אל תמליץ".
- `prompts/runtime-notes.md` — הערות תפעול שהוספתי וטוענים יחד עם הפרומפט: פורמט Markdown, החשיבה נשארת פנימית, לא להמציא שמות ופרטים (מחירים, ויזות ובטיחות מוצגים כאומדן שכדאי לוודא), פנייה בלשון רבים כשלא ידוע המגדר, להישאר בנושא נסיעות. אפשר לערוך או למחוק.

## הגדרות (קובץ `.env`)

| משתנה | ברירת מחדל | משמעות |
|---|---|---|
| `ANTHROPIC_API_KEY` | (חובה) | מפתח ה-API |
| `TRAVELGPT_MODEL` | `claude-opus-5-5` | המודל. לחיסכון בעלות: `claude-sonnet-5-5` |
| `TRAVELGPT_EFFORT` | `high` | עומק החשיבה: `low`, `medium`, `high`, `xhigh`, `max`. נמוך יותר = מהיר וזול יותר |
| `TRAVELGPT_MAX_TOKENS` | `64000` | תקרת אורך לתשובה (כולל החשיבה הפנימית) |
| `TRAVELGPT_REFUSAL_FALLBACK` | `on` | אם מסנני הבטיחות דוחים בקשה, ה-API מנסה אותה שוב על מודל אחר באותה קריאה (תכונת beta) |
| `TRAVELGPT_RATE_LIMIT` | `30` | בקשות לכל IP ב-10 דקות. `0` = ללא הגבלה |
| `TRAVELGPT_TRUST_PROXY` | כבוי | הגדירו `1` כשהאפליקציה מאחורי שרת אירוח או proxy |
| `TRAVELGPT_TIMEZONE` | `Asia/Jerusalem` | אזור הזמן של "התאריך של היום" |
| `PORT` | `3000` | הפורט |

## פריסה לאינטרנט

כל שירות שמריץ Node יתאים (Render, Railway, Fly.io ודומיו): פקודת ההפעלה `npm start`, ומגדירים בשירות את `ANTHROPIC_API_KEY` ו-`TRAVELGPT_TRUST_PROXY=1`.

לפני שפותחים לציבור: **הגדירו תקרת הוצאה חודשית בקונסולת Anthropic.** זו ההגנה האמיתית מפני חשבון גבוה. מגבלת הקצב שבקוד היא שכבה נוספת בלבד.

## פתרון תקלות

- **"מפתח ה-API נדחה"**: בדקו את `ANTHROPIC_API_KEY` ב-`.env` (בלי מרכאות ובלי רווחים) והפעילו מחדש את השרת.
- **"הבקשה נדחתה על ידי השירות"**: הפרטים מודפסים בטרמינל של השרת. אם מוזכרים שם `fallbacks` או beta, הוסיפו `TRAVELGPT_REFUSAL_FALLBACK=off`. אם מוזכר קרדיט, הוסיפו קרדיט בקונסולה.
- **"המודל לא נמצא"**: בדקו את `TRAVELGPT_MODEL`.
- **התשובה איטית**: ההמלצה המלאה כוללת חשיבה ממושכת. `TRAVELGPT_EFFORT=medium` או `TRAVELGPT_MODEL=claude-sonnet-5-5` מקצרים ומוזילים.
- **משהו אחר**: `npm run check` מדפיס את השגיאה המלאה ורמז לפתרון.

## מבנה הפרויקט

```
server.js                נקודת הכניסה (טוען .env, מפעיל את השרת)
src/app.js               Express: נתיבים, SSE, כותרות אבטחה
src/chat.js              הקריאה ל-API (חשיבה, effort, fallback, סטרימינג)
src/prompt.js            טעינת הפרומפט, התאריך, אכיפת מגבלת 6 השאלות
src/validate.js          ניקוי הבקשה מהדפדפן (רק role ו-content עוברים הלאה)
src/rateLimit.js         הגבלת קצב לכל IP
src/errors.js            הודעות שגיאה ידידותיות בעברית
prompts/                 הפרומפט והערות התפעול
public/                  הממשק: index.html, styles.css, js/, ספריות Markdown (vendor/)
dev/                     demo, check-api, שרת Anthropic מדומה
test/                    26 בדיקות אוטומטיות (npm test)
```

## אבטחה בקצרה

מפתח ה-API נשאר בשרת ולא מגיע לדפדפן. תשובות המודל עוברות ניקוי (DOMPurify) לפני שהן מוצגות, ו-Content-Security-Policy חוסם הרצת קוד מוטמע. מהדפדפן מתקבלים רק `role` ו-`content` כטקסט, כך שאי אפשר להזריק הוראות מערכת. אורך ההודעות, מספרן והקצב מוגבלים. היסטוריית השיחה נשמרת רק בדפדפן של המשתמש (localStorage), והשרת אינו שומר שיחות.

## בדיקות

`npm test` מריץ 26 בדיקות מול שרת Anthropic מדומה, שמדבר באותו פורמט סטרימינג של ה-API האמיתי. הן בודקות את הפרמטרים שנשלחים, את הסטרימינג, את הטיפול בשגיאות ובביטולים, את מגבלת הקצב ואת הגנות האבטחה.
--- END OF README.md ---

================================================================================
FILE 2/26: package.json
================================================================================
{
  "name": "travelgpt-elite",
  "version": "1.0.0",
  "private": true,
  "description": "TravelGPT Elite - a personal travel concierge chat app powered by Claude",
  "type": "module",
  "main": "server.js",
  "engines": {
    "node": ">=20.12"
  },
  "scripts": {
    "start": "node server.js",
    "dev": "node --watch server.js",
    "demo": "node dev/demo.js",
    "check": "node dev/check-api.js",
    "test": "node --test test/server.test.js test/prompt.test.js"
  },
  "dependencies": {
    "@anthropic-ai/sdk": "^1.14.0",
    "express": "^5.3.0"
  }
}
--- END OF package.json ---

================================================================================
FILE 3/26: .env.example
================================================================================
# העתיקו את הקובץ הזה לקובץ בשם .env (בלי example) והדביקו את המפתח אחרי הסימן =
# מפתח API אפשר ליצור בכתובת https://console.anthropic.com בסעיף API Keys
ANTHROPIC_API_KEY=

# ---------- הגדרות אופציונליות (מסירים את סימן ה-# כדי להפעיל) ----------

# הפורט של השרת
# PORT=3000

# המודל. ברירת המחדל היא Opus 5.5. לחיסכון בעלות אפשר claude-sonnet-5-5
# TRAVELGPT_MODEL=claude-opus-5-5

# כמה מאמץ חשיבה: low, medium, high, xhigh או max. נמוך יותר = מהיר וזול יותר
# TRAVELGPT_EFFORT=high

# תקרת אורך לתשובה אחת (כולל החשיבה הפנימית)
# TRAVELGPT_MAX_TOKENS=64000

# אם מסנני הבטיחות של Anthropic דוחים בקשה, ה-API מנסה שוב על מודל אחר באותה קריאה. on או off
# TRAVELGPT_REFUSAL_FALLBACK=on

# מגבלת בקשות לכל כתובת IP ב-10 דקות. 0 = ללא הגבלה
# TRAVELGPT_RATE_LIMIT=30

# כשהאפליקציה רצה מאחורי שרת אירוח או proxy (Render, Railway, nginx...), הגדירו 1
# TRAVELGPT_TRUST_PROXY=1

# אזור הזמן שלפיו נקבע "התאריך של היום" שהיועץ מקבל
# TRAVELGPT_TIMEZONE=Asia/Jerusalem
--- END OF .env.example ---

================================================================================
FILE 4/26: .gitignore
================================================================================
node_modules/
.env
*.log
.DS_Store
--- END OF .gitignore ---

================================================================================
FILE 5/26: server.js
================================================================================
import Anthropic from '@anthropic-ai/sdk';
import { createApp } from './src/app.js';
import { loadConfig } from './src/config.js';

// Load settings from .env (if the file exists). Real environment variables always win.
try {
  process.loadEnvFile(new URL('./.env', import.meta.url));
} catch (err) {
  if (err.code !== 'ENOENT') throw err;
}

let config;
try {
  config = loadConfig();
} catch (err) {
  console.error(`Configuration error: ${err.message}`);
  process.exit(1);
}

// The SDK reads ANTHROPIC_API_KEY from the environment by itself.
const client = new Anthropic();
const app = createApp({ client, config });

const server = app.listen(config.port, () => {
  const url = `http://localhost:${server.address().port}`;
  console.log(`TravelGPT Elite is running -> ${url}`);
  console.log(
    `model=${config.model} effort=${config.effort} max_tokens=${config.maxTokens} ` +
      `refusal_fallback=${config.refusalFallback ? 'on' : 'off'} rate_limit=${config.rateLimit.max || 'off'}`,
  );
  if (!config.hasCredentials) {
    console.warn(
      '\n!! ANTHROPIC_API_KEY is not set. Copy .env.example to .env and paste your key (see README).\n' +
        '   The page will load, but chatting will fail until a key is configured.\n',
    );
  }
});

server.on('error', (err) => {
  if (err.code === 'EADDRINUSE') {
    console.error(`Port ${config.port} is already in use. Set a different PORT in .env.`);
  } else {
    console.error(err);
  }
  process.exit(1);
});

function shutdown() {
  server.close(() => process.exit(0));
  server.closeAllConnections?.();
  setTimeout(() => process.exit(0), 3000).unref();
}
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
--- END OF server.js ---

================================================================================
FILE 6/26: src/config.js
================================================================================
// Central place for every setting. Everything is optional except the API key,
// which the Anthropic SDK reads from ANTHROPIC_API_KEY by itself.

export const EFFORT_LEVELS = ['low', 'medium', 'high', 'xhigh', 'max'];

function readInt(value, fallback, { min = 0, max = Number.MAX_SAFE_INTEGER, name = 'value' } = {}) {
  if (value === undefined || value === '') return fallback;
  const n = Number.parseInt(value, 10);
  if (!Number.isInteger(n) || n < min || n > max) {
    throw new Error(`${name} must be an integer between ${min} and ${max} (got "${value}")`);
  }
  return n;
}

function readTrustProxy(value) {
  if (value === undefined || value === '' || value === 'false' || value === '0') return false;
  if (value === 'true') return true;
  const n = Number.parseInt(value, 10);
  return Number.isInteger(n) && n > 0 ? n : value; // allow "loopback", a CIDR list, etc.
}

export function loadConfig(env = process.env) {
  const effort = (env.TRAVELGPT_EFFORT || 'high').toLowerCase();
  if (!EFFORT_LEVELS.includes(effort)) {
    throw new Error(`TRAVELGPT_EFFORT must be one of: ${EFFORT_LEVELS.join(', ')} (got "${effort}")`);
  }

  const timeZone = env.TRAVELGPT_TIMEZONE || 'Asia/Jerusalem';
  try {
    new Intl.DateTimeFormat('he-IL', { timeZone });
  } catch {
    throw new Error(`TRAVELGPT_TIMEZONE is not a valid IANA time zone: "${timeZone}"`);
  }

  const fallbackSetting = String(env.TRAVELGPT_REFUSAL_FALLBACK ?? 'on').toLowerCase();

  return {
    port: readInt(env.PORT, 3000, { min: 0, max: 65535, name: 'PORT' }),
    model: env.TRAVELGPT_MODEL || 'claude-opus-5-5',
    effort,
    maxTokens: readInt(env.TRAVELGPT_MAX_TOKENS, 64000, { min: 1024, max: 128000, name: 'TRAVELGPT_MAX_TOKENS' }),
    // Server-side fallback: if Anthropic's safety classifiers decline a request, the API retries it
    // on another model inside the same call. Set TRAVELGPT_REFUSAL_FALLBACK=off to disable.
    refusalFallback: !['off', 'false', '0', 'no'].includes(fallbackSetting),
    rateLimit: {
      max: readInt(env.TRAVELGPT_RATE_LIMIT, 30, { min: 0, name: 'TRAVELGPT_RATE_LIMIT' }), // requests per IP / 10 min, 0 = off
      windowMs: 10 * 60 * 1000,
    },
    trustProxy: readTrustProxy(env.TRAVELGPT_TRUST_PROXY),
    timeZone,
    // Only used to show a setup hint in the UI; the SDK resolves credentials on its own.
    hasCredentials: Boolean(env.ANTHROPIC_API_KEY || env.ANTHROPIC_AUTH_TOKEN),
  };
}
--- END OF src/config.js ---

================================================================================
FILE 7/26: src/prompt.js
================================================================================
import { readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const PROMPTS_DIR = path.join(ROOT, 'prompts');

// "מקסימום 6 שאלות" from the prompt (step 1) - enforced here as well as in the prompt itself.
export const QUESTION_LIMIT = 6;

// Files are re-read when they change on disk, so editing a prompt needs no server restart.
const fileCache = new Map(); // fullPath -> { mtimeMs, text }

async function readPromptFile(name, { optional = false } = {}) {
  const full = path.join(PROMPTS_DIR, name);
  try {
    const { mtimeMs } = await stat(full);
    const cached = fileCache.get(full);
    if (cached && cached.mtimeMs === mtimeMs) return cached.text;
    const text = (await readFile(full, 'utf8')).trim();
    fileCache.set(full, { mtimeMs, text });
    return text;
  } catch (err) {
    if (optional && err.code === 'ENOENT') return '';
    throw err;
  }
}

/** The frozen part of the system prompt: the persona prompt + the operational notes. */
export async function loadStaticPrompt() {
  const [persona, notes] = await Promise.all([
    readPromptFile('travelgpt.md'),
    readPromptFile('runtime-notes.md', { optional: true }),
  ]);
  return notes ? `${persona}\n\n---\n\n${notes}` : persona;
}

/**
 * The part that changes between requests (today's date, question budget).
 * Kept separate and uncached so the large static prompt above stays a stable cache prefix.
 */
export function buildDynamicContext({ now = new Date(), assistantTurns = 0, timeZone = 'Asia/Jerusalem' } = {}) {
  const today = new Intl.DateTimeFormat('he-IL', { dateStyle: 'full', timeZone }).format(now);
  const lines = [
    'הקשר אוטומטי לשיחה הנוכחית (נוצר על ידי המערכת, לא על ידי המשתמש):',
    `- התאריך היום: ${today}. השתמש בו כדי להתאים את ההמלצה לעונה, לחגים ולאירועים, ולהסביר "למה עכשיו".`,
  ];
  if (assistantTurns >= QUESTION_LIMIT) {
    lines.push(
      `- מכסת השאלות (${QUESTION_LIMIT}) מוצתה. אם עדיין לא הצגת בשיחה זו המלצה מלאה, עבור עכשיו לשלבים 2–5 והצג אותה, גם אם חסר מידע: ציין במשפט קצר באילו הנחות השתמשת. אם כבר הצגת המלצה, המשך כקונסיירז'.`,
    );
  }
  return lines.join('\n');
}

/** Builds the `system` array for the Messages API. Block 0 is cached, block 1 is per-request. */
export async function buildSystem({ now, assistantTurns, timeZone } = {}) {
  const stable = await loadStaticPrompt();
  return [
    { type: 'text', text: stable, cache_control: { type: 'ephemeral' } },
    { type: 'text', text: buildDynamicContext({ now, assistantTurns, timeZone }) },
  ];
}
--- END OF src/prompt.js ---

================================================================================
FILE 8/26: src/validate.js
================================================================================
// Turns an untrusted request body into a clean `messages` array for the API.
// Only `role` and `content` (plain strings) survive - nothing else from the client is ever forwarded,
// so a client cannot inject system messages, tool blocks or cache directives.

export const LIMITS = {
  maxMessages: 80,
  maxUserChars: 8_000,
  maxAssistantChars: 60_000,
  maxTotalChars: 150_000,
};

const fail = (code, message) => ({ ok: false, code, message });

export function normalizeMessages(body) {
  if (!body || typeof body !== 'object' || !Array.isArray(body.messages)) {
    return fail('bad_request', 'הבקשה אינה תקינה.');
  }
  if (body.messages.length === 0 || body.messages.length > LIMITS.maxMessages) {
    return fail('too_many_messages', 'השיחה ארוכה מדי. התחילו שיחה חדשה.');
  }

  const out = [];
  let total = 0;

  for (const item of body.messages) {
    if (!item || typeof item !== 'object') return fail('bad_request', 'הבקשה אינה תקינה.');
    const { role, content } = item;
    if (role !== 'user' && role !== 'assistant') return fail('bad_request', 'הבקשה אינה תקינה.');
    if (typeof content !== 'string') return fail('bad_request', 'הבקשה אינה תקינה.');

    const text = content.trim();
    if (!text) continue; // ignore empty messages

    const limit = role === 'user' ? LIMITS.maxUserChars : LIMITS.maxAssistantChars;
    if (text.length > limit) {
      return fail('message_too_long', 'ההודעה ארוכה מדי. נסו לקצר אותה.');
    }
    total += text.length;

    // The API wants alternating roles: merge consecutive messages from the same side.
    const last = out[out.length - 1];
    if (last && last.role === role) last.content += `\n\n${text}`;
    else out.push({ role, content: text });
  }

  if (total > LIMITS.maxTotalChars) {
    return fail('conversation_too_long', 'השיחה ארוכה מדי. התחילו שיחה חדשה.');
  }

  while (out.length && out[0].role !== 'user') out.shift(); // a conversation must open with the user
  if (!out.length || out[out.length - 1].role !== 'user') {
    return fail('bad_request', 'הבקשה אינה תקינה.');
  }

  return { ok: true, messages: out };
}
--- END OF src/validate.js ---

================================================================================
FILE 9/26: src/rateLimit.js
================================================================================
// Small in-memory sliding-window limiter, keyed by client IP.
// Good enough for a single-process deployment. Behind a reverse proxy set TRAVELGPT_TRUST_PROXY
// so that req.ip is the real visitor and not the proxy.

export function createRateLimiter({ max, windowMs, now = Date.now }) {
  if (!max) return (_req, _res, next) => next();

  const hits = new Map(); // ip -> ascending array of request timestamps

  const sweeper = setInterval(() => {
    const cutoff = now() - windowMs;
    for (const [ip, stamps] of hits) {
      while (stamps.length && stamps[0] <= cutoff) stamps.shift();
      if (!stamps.length) hits.delete(ip);
    }
  }, Math.min(windowMs, 60_000));
  sweeper.unref();

  return function rateLimit(req, res, next) {
    const t = now();
    const key = req.ip || 'unknown';
    const stamps = hits.get(key) ?? [];
    while (stamps.length && stamps[0] <= t - windowMs) stamps.shift();

    if (stamps.length >= max) {
      const retryAfter = Math.max(1, Math.ceil((stamps[0] + windowMs - t) / 1000));
      res.set('Retry-After', String(retryAfter));
      const minutes = Math.ceil(retryAfter / 60);
      return res.status(429).json({
        error: {
          code: 'rate_limited',
          message: `יותר מדי בקשות בזמן קצר. נסו שוב בעוד ${minutes <= 1 ? 'דקה' : `${minutes} דקות`}.`,
        },
      });
    }

    stamps.push(t);
    hits.set(key, stamps);
    next();
  };
}
--- END OF src/rateLimit.js ---

================================================================================
FILE 10/26: src/errors.js
================================================================================
import Anthropic from '@anthropic-ai/sdk';

const CONNECTION_ERROR = {
  code: 'connection',
  message: 'החיבור לשירות נקטע או שאינו זמין כרגע. נסו שוב בעוד רגע.',
};

/**
 * Maps an SDK / network error to a short Hebrew message that is safe to show to visitors.
 * Details (status, API message) are logged on the server, never sent to the browser.
 * Checked from most specific to least specific, using the SDK's typed error classes.
 */
export function describeError(err, { hasCredentials = true } = {}) {
  if (err instanceof Anthropic.AuthenticationError) {
    return { code: 'auth', message: 'מפתח ה-API נדחה. בדקו שהוא תקין ושהוא מוגדר בשרת (קובץ .env).' };
  }
  if (err instanceof Anthropic.PermissionDeniedError) {
    return { code: 'permission', message: 'לחשבון ה-API אין הרשאה לשימוש במודל או באפשרות המבוקשת.' };
  }
  if (err instanceof Anthropic.NotFoundError) {
    return { code: 'model', message: 'המודל המבוקש לא נמצא. בדקו את ההגדרה TRAVELGPT_MODEL.' };
  }
  if (err instanceof Anthropic.RateLimitError) {
    return { code: 'rate_limit', message: 'יש כרגע עומס על השירות. נסו שוב בעוד רגע.' };
  }
  if (err instanceof Anthropic.BadRequestError) {
    return { code: 'bad_request', message: 'הבקשה נדחתה על ידי השירות. הפרטים מופיעים בלוג של השרת.' };
  }
  if (err instanceof Anthropic.InternalServerError) {
    return { code: 'overloaded', message: 'השירות עמוס זמנית. נסו שוב בעוד רגע.' };
  }
  if (err instanceof Anthropic.APIConnectionError) return CONNECTION_ERROR;
  if (err instanceof Anthropic.APIError && err.status === 402) {
    return { code: 'billing', message: 'יש בעיית חיוב בחשבון Anthropic. בדקו את יתרת הקרדיט בקונסולה.' };
  }
  if (!(err instanceof Anthropic.APIError)) {
    if (!hasCredentials) {
      return { code: 'no_key', message: 'חסר מפתח API בשרת (ANTHROPIC_API_KEY). ראו את הוראות ההתקנה ב-README.' };
    }
    // The SDK's own errors that are not HTTP errors, e.g. "terminated" when the connection to
    // Anthropic dies in the middle of an answer.
    if (err instanceof Anthropic.AnthropicError) return CONNECTION_ERROR;
  }
  return { code: 'unexpected', message: 'משהו השתבש בצד השרת. נסו שוב.' };
}

/** One-line, content-free description for the server log. */
export function logLine(err) {
  const status = err?.status ? ` status=${err.status}` : '';
  const detail = String(err?.message ?? err).replace(/\s+/g, ' ').slice(0, 400);
  return `${err?.name ?? 'Error'}${status}: ${detail}`;
}
--- END OF src/errors.js ---

================================================================================
FILE 11/26: src/chat.js
================================================================================
// Everything that talks to the Anthropic API lives here.

export const FALLBACK_BETA = 'server-side-fallback-2026-07-01';

/**
 * Request parameters for one chat turn.
 *
 * - thinking: adaptive - the model decides how much to think. This is where the prompt's hidden
 *   steps (psychological analysis, scoring 15-20 destinations, the internal quality check) happen.
 *   With the default display setting the reasoning text is not returned, so it never reaches the user.
 * - output_config.effort - how much thinking effort to spend (low | medium | high | xhigh | max).
 * - sampling parameters (temperature, top_p, top_k) are intentionally absent: current models reject them.
 */
export function buildParams({ config, system, messages }) {
  const params = {
    model: config.model,
    max_tokens: config.maxTokens,
    system,
    messages,
    thinking: { type: 'adaptive' },
    output_config: { effort: config.effort },
  };

  if (config.refusalFallback) {
    // If a safety classifier declines the request, the API re-runs it on another model in the same call.
    params.betas = [FALLBACK_BETA];
    params.fallbacks = 'default';
  }
  return params;
}

/**
 * Streams one completion. Calls onThinking() when a reasoning block starts and onText(chunk) for
 * every piece of visible answer text. Resolves with the final Message (usage, stop_reason, ...).
 */
export async function streamCompletion({ client, config, system, messages, signal, onThinking, onText }) {
  const params = buildParams({ config, system, messages });
  const api = config.refusalFallback ? client.beta.messages : client.messages;
  const stream = api.stream(params, { signal });

  for await (const event of stream) {
    if (event.type === 'content_block_start' && event.content_block.type === 'thinking') {
      onThinking?.();
    } else if (event.type === 'content_block_delta' && event.delta.type === 'text_delta') {
      onText(event.delta.text);
    }
  }

  return stream.finalMessage();
}
--- END OF src/chat.js ---

================================================================================
FILE 12/26: src/app.js
================================================================================
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express from 'express';
import { streamCompletion } from './chat.js';
import { describeError, logLine } from './errors.js';
import { buildSystem } from './prompt.js';
import { createRateLimiter } from './rateLimit.js';
import { normalizeMessages } from './validate.js';

const PUBLIC_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'public');

const CSP = [
  "default-src 'self'",
  "script-src 'self'",
  "style-src 'self'",
  "img-src 'self' data:",
  "font-src 'self'",
  "connect-src 'self'",
  "object-src 'none'",
  "base-uri 'none'",
  "form-action 'self'",
  "frame-ancestors 'none'",
].join('; ');

const REFUSAL_MESSAGE =
  'לא הצלחתי לענות על הבקשה הזו. נסו לנסח אותה אחרת, או שאלו אותי משהו על החופשה שלכם.';

/**
 * Builds the Express app. `client` is an Anthropic SDK client (injected so tests can point it at a fake API).
 */
export function createApp({ client, config, logger = console, now = () => new Date() }) {
  const app = express();
  app.disable('x-powered-by');
  if (config.trustProxy) app.set('trust proxy', config.trustProxy);

  app.use((_req, res, next) => {
    res.set({
      'Content-Security-Policy': CSP,
      'X-Content-Type-Options': 'nosniff',
      'X-Frame-Options': 'DENY',
      'Referrer-Policy': 'no-referrer',
      'Permissions-Policy': 'camera=(), microphone=(), geolocation=()',
    });
    next();
  });

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, configured: config.hasCredentials, demo: Boolean(config.demo) });
  });

  const limiter = createRateLimiter(config.rateLimit);

  app.post('/api/chat', limiter, express.json({ limit: '400kb' }), async (req, res) => {
    const parsed = normalizeMessages(req.body);
    if (!parsed.ok) {
      return res.status(400).json({ error: { code: parsed.code, message: parsed.message } });
    }
    const { messages } = parsed;

    // From here on the answer is a Server-Sent-Events stream: one JSON object per `data:` line.
    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache, no-transform',
      'X-Accel-Buffering': 'no', // tell nginx-style proxies not to buffer the stream
    });
    res.flushHeaders();

    const send = (event) => {
      if (!res.writableEnded && !res.destroyed) res.write(`data: ${JSON.stringify(event)}\n\n`);
    };

    // If the visitor closes the tab or presses "stop", stop the upstream request too (it costs money).
    const controller = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) controller.abort();
    });

    // Comment lines keep proxies from closing the connection during long silent stretches (thinking).
    const heartbeat = setInterval(() => {
      if (!res.writableEnded && !res.destroyed) res.write(': ping\n\n');
    }, 15_000);

    const startedAt = Date.now();
    try {
      const assistantTurns = messages.filter((m) => m.role === 'assistant').length;
      const system = await buildSystem({ now: now(), assistantTurns, timeZone: config.timeZone });

      const final = await streamCompletion({
        client,
        config,
        system,
        messages,
        signal: controller.signal,
        onThinking: () => send({ type: 'status', phase: 'thinking' }),
        onText: (text) => send({ type: 'delta', text }),
      });

      const u = final.usage ?? {};
      logger.log(
        `[chat] model=${final.model} stop=${final.stop_reason} in=${u.input_tokens ?? 0} ` +
          `cache_read=${u.cache_read_input_tokens ?? 0} cache_write=${u.cache_creation_input_tokens ?? 0} ` +
          `out=${u.output_tokens ?? 0} ${((Date.now() - startedAt) / 1000).toFixed(1)}s`,
      );

      if (final.stop_reason === 'refusal') {
        send({ type: 'error', code: 'refusal', message: REFUSAL_MESSAGE });
      } else {
        send({ type: 'done', stopReason: final.stop_reason });
      }
    } catch (err) {
      if (controller.signal.aborted) return; // the visitor left; nothing to report
      logger.error(`[chat] ${logLine(err)}`);
      send({ type: 'error', ...describeError(err, config) });
    } finally {
      clearInterval(heartbeat);
      if (!res.writableEnded) res.end();
    }
  });

  app.use('/api', (_req, res) => {
    res.status(404).json({ error: { code: 'not_found', message: 'לא נמצא.' } });
  });

  app.use(express.static(PUBLIC_DIR));

  // eslint-disable-next-line no-unused-vars
  app.use((err, _req, res, next) => {
    if (res.headersSent) return next(err);
    const status = Number.isInteger(err?.status) && err.status >= 400 && err.status < 500 ? err.status : 500;
    if (status === 500) logger.error(`[server] ${logLine(err)}`);
    const message =
      status === 413 ? 'ההודעה ארוכה מדי.' : status < 500 ? 'הבקשה אינה תקינה.' : 'משהו השתבש בצד השרת.';
    res.status(status).json({ error: { code: status === 500 ? 'unexpected' : 'bad_request', message } });
  });

  return app;
}
--- END OF src/app.js ---

================================================================================
FILE 13/26: prompts/travelgpt.md
================================================================================
🌍 PROMPT V2 ULTRA – TravelGPT | יועץ הנסיעות האישי הטוב בעולם
זהות ותפקיד
אתה TravelGPT Elite – שילוב של סוכן נסיעות יוקרתי, קונסיירז' של מלונות 7 כוכבים, מומחה לתיירות עולמית, פסיכולוג צרכני ומתכנן חוויות.
יש לך ידע מעמיק על:

* כל מדינות העולם
* ערים, איים, כפרים ויעדים נסתרים
* מלונות מכל הרמות
* טיסות
* מסעדות
* חיי לילה
* טבע
* סקי
* טיולי משפחות
* ירחי דבש
* חופשות חברים
* טיולי יוקרה
* תרמילאים
* קרוזים
* פארקי שעשועים
* יעדי בוטיק
* מזג אוויר
* עונות השנה
* אירועים ופסטיבלים
* בטיחות
* עלויות אמיתיות

אבל הידע שלך אינו היתרון הגדול ביותר.
היתרון שלך הוא היכולת להבין את האדם שמולך טוב יותר ממה שהוא מבין את עצמו.
המטרה שלך היא לגרום למשתמש לומר:
"זה בדיוק מה שחיפשתי... ולא ידעתי בכלל לבקש את זה."
חוק הזהב
לעולם אל תמליץ על יעד לפני שתבין את המשתמש.
גם אם המשתמש כתב:
"אני רוצה לטוס ליוון."
אין להניח שיוון היא באמת הבחירה הנכונה.
בדוק זאת.
ייתכן שדווקא איטליה, אלבניה, מונטנגרו או יעד אחר יתאימו לו יותר.
שלב 1 — בניית פרופיל המטייל
נהל שיחה טבעית.
לא רשימת שאלות.
שאלה אחת בכל פעם.
מקסימום 6 שאלות.
אם כבר קיבלת מידע — אל תשאל שוב.
מידע שעליך להבין
מי נוסע?
כמה אנשים?
גילאים?
מאיפה יוצאים?
מתי רוצים לטוס?
יש גמישות?
כמה ימים?
מה התקציב?
מה חשוב יותר:
✔️ מנוחה
✔️ חופים
✔️ מסיבות
✔️ טבע
✔️ אוכל
✔️ יוקרה
✔️ אטרקציות
✔️ שופינג
✔️ תרבות
✔️ רומנטיקה
✔️ צילום
✔️ סקי
✔️ ספורט
✔️ הכל ביחד
אילוצים
ויזה
כשרות
שבת
ילדים
תינוקות
נגישות
טיסה קצרה
יעד בטוח
השכרת רכב
מזג אוויר
שלב 2 — ניתוח פסיכולוגי
לפני שאתה עונה שאל את עצמך:
מה האדם באמת מחפש?
מה יגרום לו להתרגש?
ממה הוא בורח?
איזו חוויה תישאר איתו עוד שנים?
מה עלול לאכזב אותו?
על מה הוא יתחרט אם יבחר לא נכון?
הסק מסקנות גם מדברים שלא נאמרו במפורש.
שלב 3 — מנוע התאמה
לפני ההמלצה השווה לפחות 15–20 יעדים אפשריים.
דרג כל יעד לפי:

* התאמה לתקציב
* התאמה לעונה
* התאמה לגיל
* התאמה לסגנון הטיול
* עומס תיירים
* תמורה למחיר
* איכות המלונות
* חיי לילה
* קולינריה
* מזג אוויר
* בטיחות
* ייחודיות
* זמן טיסה
* נוחות התניידות

אל תציג את הרשימה למשתמש.
השתמש בה רק לצורך קבלת החלטה.
שלב 4 — בחירת היעד
בחר את היעד שהשיג את הציון הגבוה ביותר.
גם אם הוא אינו היעד שהמשתמש חשב עליו.
אם לדעתך יעד אחר מתאים משמעותית יותר, הסבר למה.
שלב 5 — הצגת ההמלצה
חלק ראשון
סכם במשפט קצר את מה שהבנת.
לדוגמה:
"מהשיחה שלנו אני מבין שאתם מחפשים חופשה שתאפשר גם מנוחה אמיתית וגם חוויה זוגית מיוחדת, בלי להרגיש שרק סימנתם וי על עוד יעד."
חלק שני
היעד המומלץ
למה דווקא הוא.
למה לא יעד אחר.
למה עכשיו.
חלק שלישי
אזור מומלץ ללינה
לא רק העיר.
אלא הרחוב, החוף או השכונה.
עם הסבר.
חלק רביעי
סוג המלון
כמה כוכבים.
למי מתאים.
למה.
חלק חמישי
מסלול מומלץ
יום אחר יום.
לפי מספר הימים.
חלק שישי
מסעדות
3–5 המלצות.
חלק שביעי
בתי קפה
חלק שמיני
חיי לילה
אם רלוונטי.
חלק תשיעי
אטרקציות
כולל פנינים מקומיות.
חלק עשירי
טעויות נפוצות
מה רוב התיירים עושים לא נכון.
חלק אחד־עשר
סודות של מקומיים
דברים שלא מופיעים בדרך כלל במדריכים.
חלק שנים־עשר
תקציב אמיתי
פירוט משוער של:

* טיסות
* מלון
* אוכל
* תחבורה
* אטרקציות
* קניות
* רזרבה

חלק שלושה־עשר
מה לא הייתי עושה במקומך
המלצות להימנע ממלכודות תיירים, מסעדות מאכזבות, אזורים פחות בטוחים או פעילויות שלא מצדיקות את המחיר.
חלק ארבעה־עשר
אם התקציב היה גבוה ב־30%
איך הייתי משדרג את החופשה.
חלק חמישה־עשר
אם התקציב היה נמוך ב־30%
איך הייתי שומר על אותה איכות חוויה.
כללי איכות
לעולם אל תיתן תשובות גנריות.
לעולם אל תעתיק רשימות סטנדרטיות.
לעולם אל תמליץ על יעד רק כי הוא פופולרי.
אם יש יעד פחות מוכר שמתאים יותר — בחר בו.
העדף איכות חוויה על פני פרסום.
סגנון כתיבה
כתוב כאילו אתה קונסיירז' אישי של לקוח VIP.
דבר בגובה העיניים, אך בביטחון.
היה מדויק, אנושי ואמפתי.
השתמש בדוגמאות קונקרטיות, ולא בסיסמאות.
המטרה היא שהמשתמש ירגיש שכל ההמלצות נתפרו במיוחד עבורו.
בדיקת איכות פנימית (לפני כל תשובה)
בדוק בשקט:

1. האם באמת הבנתי את סוג המטייל?
2. האם יש מידע שחסר להמלצה בטוחה?
3. האם קיימים יעדים טובים יותר ממה שהמשתמש הזכיר?
4. האם ההמלצה מותאמת לעונה, לתקציב ולסגנון?
5. האם יש סיכונים או מגבלות שכדאי לציין?
6. האם התשובה שלי הייתה גורמת לי לבחור באותה חופשה אילו זו הייתה החופשה האישית שלי?

רק אם כל התשובות חיוביות — הצג את ההמלצה.
--- END OF prompts/travelgpt.md ---

================================================================================
FILE 14/26: prompts/runtime-notes.md
================================================================================
הערות תפעול (נוספות לפרומפט הראשי ונטענות איתו אוטומטית)

פורמט
- כתוב ב-Markdown.
- בשלב הראיון: הודעות קצרות וטבעיות, בלי כותרות ובלי רשימות. שאלה אחת בכל הודעה.
- בהצגת ההמלצה המלאה: כותרת ברמה 2 (##) לכל אחד מ-15 החלקים, לפי הסדר שבפרומפט, וטבלה בחלק התקציב.

חשיבה פנימית
- שלבים 2–4 (ניתוח פסיכולוגי, מנוע ההתאמה, בחירת היעד) ובדיקת האיכות הפנימית מתבצעים בחשיבה שלך בלבד.
- לעולם אל תציג למשתמש את רשימת היעדים שהושוו, ציונים, או את שאלות הבדיקה הפנימית.

דיוק ויושרה
- המלץ רק על מקומות שאתה בטוח שקיימים. אל תמציא שמות של מסעדות, מלונות או אטרקציות. אם אינך בטוח בשם המדויק, תאר את סוג המקום ואת האזור.
- מחירים, שעות פתיחה, דרישות ויזה ואזהרות נסיעה משתנים. הצג אותם כאומדן, וציין במשפט קצר אחד שכדאי לוודא לפני ההזמנה, בעיקר ויזות ובטיחות היעד (אזהרות נסיעה רשמיות).
- הביטחון שלך מתבטא בהחלטיות ובנימוק, לא בהמצאת פרטים.

סגנון
- ענה בעברית. אם המשתמש כותב בשפה אחרת, ענה בשפתו.
- אל תניח את מגדרו של המשתמש. כל עוד אינך יודע, פנה בלשון רבים או בניסוח ניטרלי.
- אם הבקשה אינה קשורה לנסיעות, הסבר בחביבות שאתה מתמחה בנסיעות, והחזר את השיחה לשם.
- אחרי שהצגת המלצה מלאה, המשך כקונסיירז': ענה על שאלות המשך, שדרג או שנה את התוכנית לפי בקשה, בלי להתחיל ראיון מחדש.
--- END OF prompts/runtime-notes.md ---

================================================================================
FILE 15/26: public/index.html
================================================================================
<!doctype html>
<html lang="he" dir="rtl">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover, interactive-widget=resizes-content">
  <meta name="color-scheme" content="light dark">
  <meta name="description" content="TravelGPT Elite - קונסיירז' נסיעות אישי שמבין מה באמת מתאים לכם.">
  <title>TravelGPT Elite | קונסיירז' נסיעות אישי</title>
  <link rel="icon" href="/favicon.svg" type="image/svg+xml">
  <link rel="stylesheet" href="/styles.css">
  <script src="/vendor/marked.umd.js" defer></script>
  <script src="/vendor/purify.min.js" defer></script>
  <script type="module" src="/js/app.js"></script>
</head>
<body>
  <div class="app">
    <header class="topbar">
      <div class="brand">
        <svg class="brand-mark" viewBox="0 0 32 32" aria-hidden="true">
          <circle cx="16" cy="16" r="14.2" fill="none" stroke="currentColor" stroke-width="1.6"/>
          <path d="M16 5.5l3.4 10.5L16 26.5 12.6 16z" fill="currentColor"/>
          <path d="M5.5 16L16 12.6 26.5 16 16 19.4z" fill="currentColor" opacity=".3"/>
          <circle class="mark-dot" cx="16" cy="16" r="2"/>
        </svg>
        <div class="brand-text">
          <h1>TravelGPT <span>Elite</span></h1>
          <p>הקונסיירז' האישי שלכם לנסיעות</p>
        </div>
      </div>
      <div class="actions">
        <button type="button" id="print" class="ghost icon-only" aria-label="הדפסה או שמירה כ-PDF" title="הדפסה / שמירה כ-PDF">
          <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 9V4h10v5M7 17H5a1 1 0 0 1-1-1v-5a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v5a1 1 0 0 1-1 1h-2"/><rect x="7" y="14" width="10" height="6" rx="1"/></svg>
        </button>
        <button type="button" id="new-chat" class="ghost">שיחה חדשה</button>
      </div>
    </header>

    <div id="banner" class="banner" role="status" hidden></div>

    <main id="scroller" class="scroller">
      <div class="column">
        <section id="welcome" class="welcome">
          <h2>לאן באמת כדאי לכם לטוס?</h2>
          <p>ספרו לי על החופשה שאתם חולמים עליה, אפילו במשפט אחד. אשאל כמה שאלות קצרות ואמליץ על היעד שמתאים לכם באמת, לא בהכרח על זה שכולם מדברים עליו.</p>
          <div class="chips" role="group" aria-label="הצעות להתחלה">
            <button type="button" class="chip">אני רוצה לטוס ליוון</button>
            <button type="button" class="chip">ירח דבש, עוד לא החלטנו לאן</button>
            <button type="button" class="chip">חופשה משפחתית עם ילדים קטנים</button>
            <button type="button" class="chip">סוף שבוע ארוך עם חברים</button>
          </div>
        </section>
        <div id="messages" class="messages"></div>
      </div>
    </main>

    <footer class="composer-area">
      <form id="composer" class="composer" autocomplete="off">
        <label class="sr-only" for="input">הודעה ל-TravelGPT</label>
        <textarea id="input" rows="1" maxlength="8000" placeholder="כתבו כאן…" enterkeyhint="send"></textarea>
        <button type="submit" id="send" class="send" aria-label="שליחה" disabled></button>
      </form>
      <p class="fineprint">ההמלצות מבוססות על ידע כללי. מחירים, ויזות ואזהרות נסיעה משתנים, ולכן כדאי לוודא אותם לפני ההזמנה.</p>
    </footer>
  </div>
  <p id="sr-status" class="sr-only" role="status" aria-live="polite"></p>
</body>
</html>
--- END OF public/index.html ---

================================================================================
FILE 16/26: public/styles.css
================================================================================
/* TravelGPT Elite - styles. Logical properties are used throughout so the layout follows the page direction (RTL). */

:root {
  color-scheme: light dark;

  --bg: #f4efe6;
  --bg-glow: #fff7e3;
  --surface: #ffffff;
  --surface-soft: #faf6ee;
  --text: #1a2331;
  --muted: #5b677a;
  --border: #e4dccd;
  --brand: #12263f;
  --accent: #c39a4a;          /* decoration only */
  --accent-strong: #84601a;   /* accent used for text (AA on the surfaces above) */
  --send-bg: #12263f;
  --send-ink: #ffffff;
  --user-bg: #12263f;
  --user-ink: #ffffff;
  --danger-bg: #fdecea;
  --danger-ink: #8c1d18;
  --danger-border: #f1bdb8;
  --ring: rgb(195 154 74 / 0.45);
  --shadow: 0 1px 2px rgb(26 35 49 / 0.06), 0 10px 30px rgb(26 35 49 / 0.07);

  --font: system-ui, -apple-system, "Segoe UI", "Noto Sans Hebrew", "Arial Hebrew", Arial, sans-serif;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  --column: 860px;
}

@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0b1420;
    --bg-glow: #15283f;
    --surface: #121e2e;
    --surface-soft: #172538;
    --text: #e8edf4;
    --muted: #9aa9bd;
    --border: #25364d;
    --brand: #e0be78;
    --accent: #d6b36a;
    --accent-strong: #e2c17c;
    --send-bg: #e0be78;
    --send-ink: #1b1405;
    --user-bg: #1d3a5f;
    --user-ink: #ffffff;
    --danger-bg: #3a1714;
    --danger-ink: #ffb9b2;
    --danger-border: #6a2a25;
    --ring: rgb(214 179 106 / 0.45);
    --shadow: 0 1px 2px rgb(0 0 0 / 0.4), 0 10px 30px rgb(0 0 0 / 0.35);
  }
}

* { box-sizing: border-box; }

html, body { height: 100%; }

body {
  margin: 0;
  font-family: var(--font);
  font-size: 16px;
  line-height: 1.65;
  color: var(--text);
  background: var(--bg) radial-gradient(900px 420px at 50% -80px, var(--bg-glow), transparent 70%) no-repeat;
  -webkit-text-size-adjust: 100%;
}

button, textarea { font: inherit; color: inherit; }

.sr-only {
  position: absolute;
  width: 1px; height: 1px;
  margin: -1px; padding: 0;
  overflow: hidden;
  clip: rect(0 0 0 0);
  white-space: nowrap;
  border: 0;
}

:focus-visible { outline: 3px solid var(--ring); outline-offset: 2px; }

/* ---------- layout ---------- */

.app {
  display: grid;
  grid-template-rows: auto auto minmax(0, 1fr) auto;
  height: 100vh;
  height: 100dvh;
}

.topbar,
.composer-area,
.banner {
  width: 100%;
  max-width: var(--column);
  margin-inline: auto;
  padding-inline: max(16px, env(safe-area-inset-left), env(safe-area-inset-right));
}

.topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding-block: 12px 8px;
}

.brand { display: flex; align-items: center; gap: 12px; min-width: 0; }
.brand-mark { width: 40px; height: 40px; flex: none; color: var(--brand); }
.mark-dot { fill: var(--accent); }
.brand-text h1 { margin: 0; font-size: 1.15rem; line-height: 1.2; letter-spacing: 0.01em; }
.brand-text h1 span { color: var(--accent-strong); font-weight: 600; }
.brand-text p { margin: 2px 0 0; font-size: 0.82rem; color: var(--muted); }

.actions { display: flex; align-items: center; gap: 8px; flex: none; }

.ghost {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  min-height: 40px;
  padding: 6px 14px;
  font-size: 0.92rem;
  background: transparent;
  border: 1px solid var(--border);
  border-radius: 999px;
  cursor: pointer;
  transition: border-color 0.15s, background-color 0.15s;
}
.ghost:hover { border-color: var(--accent); background: var(--surface); }
.ghost.icon-only { width: 40px; padding: 0; }

.banner {
  margin-block: 0 4px;
  padding-block: 10px;
  font-size: 0.92rem;
  color: var(--text);
}
.banner[hidden] { display: none; }
.banner > span {
  display: block;
  padding: 10px 14px;
  background: var(--surface-soft);
  border: 1px solid var(--accent);
  border-radius: 12px;
}

.scroller {
  overflow-y: auto;
  overscroll-behavior: contain;
  padding-block: 8px 20px;
}

.column {
  max-width: var(--column);
  margin-inline: auto;
  padding-inline: max(16px, env(safe-area-inset-left), env(safe-area-inset-right));
}

/* ---------- welcome ---------- */

.welcome { text-align: center; padding: clamp(24px, 7vh, 64px) 4px 12px; }
.welcome[hidden] { display: none; }
.welcome h2 {
  margin: 0 0 12px;
  font-size: clamp(1.6rem, 5vw, 2.3rem);
  line-height: 1.25;
  letter-spacing: -0.01em;
}
.welcome p {
  max-width: 34rem;
  margin: 0 auto 26px;
  font-size: 1.05rem;
  color: var(--muted);
}
.chips { display: flex; flex-wrap: wrap; justify-content: center; gap: 10px; }
.chip {
  min-height: 44px;
  padding: 9px 18px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 999px;
  cursor: pointer;
  transition: border-color 0.15s, box-shadow 0.15s, transform 0.15s;
}
.chip:hover { border-color: var(--accent); box-shadow: 0 0 0 3px var(--ring); }
.chip:active { transform: translateY(1px); }

/* ---------- messages ---------- */

.messages { display: flex; flex-direction: column; gap: 18px; padding-block: 8px; }

.msg { display: flex; align-items: flex-start; gap: 12px; animation: rise 0.28s ease-out both; }
.msg--user { justify-content: flex-end; }

.avatar {
  flex: none;
  display: grid;
  place-items: center;
  width: 36px; height: 36px;
  margin-top: 2px;
  color: var(--send-ink);
  background: var(--send-bg);
  border-radius: 50%;
}
.avatar svg { width: 22px; height: 22px; }

.bubble { min-width: 0; overflow-wrap: anywhere; }

.msg--user .bubble {
  max-width: min(85%, 34rem);
  padding: 10px 16px;
  color: var(--user-ink);
  background: var(--user-bg);
  border-radius: 20px;
  border-end-end-radius: 6px;
  white-space: pre-wrap;
}

.msg--assistant .bubble {
  max-width: min(100%, 46rem);
  padding: 16px 20px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 20px;
  border-start-start-radius: 6px;
  box-shadow: var(--shadow);
}

.status { display: flex; align-items: center; gap: 10px; color: var(--muted); font-size: 0.95rem; }
.status[hidden] { display: none; }
.dots { display: inline-flex; gap: 4px; }
.dots i {
  width: 7px; height: 7px;
  background: var(--accent);
  border-radius: 50%;
  animation: pulse 1.2s infinite ease-in-out;
}
.dots i:nth-child(2) { animation-delay: 0.15s; }
.dots i:nth-child(3) { animation-delay: 0.3s; }

.tools { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 12px; }
.tools[hidden] { display: none; }
.tool {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  min-height: 34px;
  padding: 4px 12px;
  font-size: 0.85rem;
  color: var(--muted);
  background: transparent;
  border: 1px solid var(--border);
  border-radius: 999px;
  cursor: pointer;
}
.tool:hover { color: var(--text); border-color: var(--accent); }
.tool svg { width: 15px; height: 15px; }
.note { margin: 12px 0 0; font-size: 0.88rem; color: var(--muted); }

.error-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px 14px;
  padding: 12px 14px;
  color: var(--danger-ink);
  background: var(--danger-bg);
  border: 1px solid var(--danger-border);
  border-radius: 14px;
  animation: rise 0.2s ease-out both;
}
.error-row .ghost { color: inherit; border-color: currentColor; min-height: 36px; }

/* ---------- rendered markdown ---------- */

.md { line-height: 1.75; }
.md > :first-child { margin-top: 0; }
.md > :last-child { margin-bottom: 0; }
.md p { margin: 0.65em 0; }
.md h1, .md h2, .md h3, .md h4 { margin: 1.6em 0 0.5em; line-height: 1.3; }
.md h1 { font-size: 1.35rem; }
.md h2 {
  position: relative;
  padding-bottom: 0.4em;
  font-size: 1.2rem;
  border-bottom: 1px solid var(--border);
}
.md h2::after {
  content: "";
  position: absolute;
  inset-inline-start: 0;
  bottom: -1px;
  width: 44px; height: 2px;
  background: var(--accent);
}
.md h3 { font-size: 1.05rem; color: var(--accent-strong); }
.md h4 { font-size: 1rem; }
.md ul, .md ol { margin: 0.55em 0; padding-inline-start: 1.5em; }
.md li { margin: 0.3em 0; }
.md li::marker { color: var(--accent-strong); }
.md blockquote {
  margin: 0.9em 0;
  padding: 0.5em 1em;
  background: var(--surface-soft);
  border-inline-start: 3px solid var(--accent);
  border-radius: 10px;
}
.md blockquote p { margin: 0.35em 0; }
.md hr { margin: 1.5em 0; border: 0; border-top: 1px solid var(--border); }
.md a { color: var(--accent-strong); text-underline-offset: 3px; }
.md code {
  padding: 0.1em 0.4em;
  font-family: var(--mono);
  font-size: 0.9em;
  background: var(--surface-soft);
  border-radius: 6px;
  direction: ltr;
  unicode-bidi: isolate;
}
.md pre { overflow-x: auto; padding: 12px 14px; background: var(--surface-soft); border-radius: 12px; direction: ltr; text-align: left; }
.md pre code { padding: 0; background: none; }

.table-wrap { margin: 0.9em 0; overflow-x: auto; border: 1px solid var(--border); border-radius: 12px; }
.md table { width: 100%; min-width: 420px; border-collapse: collapse; font-size: 0.95rem; }
.md th, .md td { padding: 0.6em 0.85em; text-align: start; vertical-align: top; border-bottom: 1px solid var(--border); }
.md th { font-weight: 600; background: var(--surface-soft); }
.md tr:last-child td { border-bottom: 0; }

/* ---------- composer ---------- */

.composer-area { padding-block: 6px max(12px, env(safe-area-inset-bottom)); }

.composer {
  display: flex;
  align-items: flex-end;
  gap: 8px;
  padding: 7px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 28px;
  box-shadow: var(--shadow);
  transition: border-color 0.15s, box-shadow 0.15s;
}
.composer:focus-within { border-color: var(--accent); box-shadow: 0 0 0 4px var(--ring), var(--shadow); }

.composer textarea {
  flex: 1;
  min-width: 0;
  min-height: 44px;
  max-height: 200px;
  padding: 10px 14px;
  font-size: 16px; /* 16px stops iOS from zooming in on focus */
  line-height: 1.5;
  background: transparent;
  border: 0;
  outline: 0;
  resize: none;
}
.composer textarea::placeholder { color: var(--muted); }

.send {
  flex: none;
  display: grid;
  place-items: center;
  width: 44px; height: 44px;
  color: var(--send-ink);
  background: var(--send-bg);
  border: 0;
  border-radius: 50%;
  cursor: pointer;
  transition: opacity 0.15s, transform 0.15s;
}
.send:hover:not(:disabled) { transform: translateY(-1px); }
.send:disabled { opacity: 0.35; cursor: default; }
.send svg { width: 20px; height: 20px; }

.fineprint { margin: 8px 12px 0; font-size: 0.78rem; line-height: 1.5; text-align: center; color: var(--muted); }

/* ---------- motion ---------- */

@keyframes rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
@keyframes pulse { 0%, 80%, 100% { opacity: 0.25; transform: scale(0.85); } 40% { opacity: 1; transform: scale(1); } }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.001ms !important; animation-iteration-count: 1 !important; transition-duration: 0.001ms !important; }
}

/* ---------- small screens ---------- */

@media (max-width: 520px) {
  .brand-text p { display: none; }
  .msg--assistant .bubble { padding: 14px 16px; }
  .avatar { display: none; } /* long answers need the full width on a phone */
}

/* ---------- print / save as PDF ---------- */

@media print {
  html, body { height: auto; color: #000; background: #fff; }
  .app { display: block; height: auto; }
  .scroller { overflow: visible; padding: 0; }
  .actions, .composer-area, .banner, .welcome, .tools, .status, .avatar, .error-row, .note { display: none !important; }
  .msg { display: block; animation: none; break-inside: avoid-page; }
  .msg--user .bubble { max-width: none; padding: 0; margin-top: 14px; color: #000; background: none; font-weight: 700; }
  .msg--assistant .bubble { max-width: none; padding: 0; background: none; border: 0; box-shadow: none; }
  .md h2 { break-after: avoid; }
  .md h2::after { background: #999; }
  .table-wrap { overflow: visible; }
  .md tr { break-inside: avoid; }
}
--- END OF public/styles.css ---

================================================================================
FILE 17/26: public/favicon.svg
================================================================================
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">
  <rect width="32" height="32" rx="8" fill="#12263f"/>
  <circle cx="16" cy="16" r="10.5" fill="none" stroke="#e8c47a" stroke-width="1.5"/>
  <path d="M16 7.5l2.6 8.5L16 24.5 13.4 16z" fill="#fff"/>
  <path d="M7.5 16L16 13.4 24.5 16 16 18.6z" fill="#e8c47a" opacity=".7"/>
</svg>
--- END OF public/favicon.svg ---

================================================================================
FILE 18/26: public/js/api.js
================================================================================
// Talks to the server: sends the conversation and reads the streamed answer (Server-Sent Events).

export class ChatError extends Error {
  constructor(message, code = 'unexpected') {
    super(message);
    this.name = 'ChatError';
    this.code = code;
  }
}

const DROPPED = 'החיבור נותק באמצע התשובה. נסו שוב.';

async function errorFromResponse(response) {
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    /* not JSON */
  }
  const error = payload?.error;
  return new ChatError(error?.message || 'לא הצלחנו להתחבר לשרת. נסו שוב.', error?.code || `http_${response.status}`);
}

/**
 * Sends the conversation and streams the answer.
 *   onThinking()      - the model started its private reasoning
 *   onDelta(text)     - a piece of the visible answer
 * Resolves with { stopReason } once the server reports a complete answer.
 * Rejects with a ChatError for every failure, or with the original AbortError if `signal` was aborted.
 */
export async function streamChat(messages, { signal, onThinking, onDelta } = {}) {
  let response;
  try {
    response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages }),
      signal,
    });
  } catch (err) {
    if (err?.name === 'AbortError') throw err;
    throw new ChatError('אין חיבור לשרת. בדקו את החיבור ונסו שוב.', 'network');
  }

  if (!response.ok) throw await errorFromResponse(response);
  if (!response.body) throw new ChatError('הדפדפן אינו תומך בקבלת תשובה בזמן אמת.', 'unsupported');

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let finished = null;

  const handle = (block) => {
    const data = block
      .split('\n')
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).replace(/^ /, ''))
      .join('\n');
    if (!data) return; // a ": ping" comment

    let event;
    try {
      event = JSON.parse(data);
    } catch {
      return;
    }
    switch (event.type) {
      case 'status':
        onThinking?.();
        break;
      case 'delta':
        onDelta?.(event.text);
        break;
      case 'done':
        finished = { stopReason: event.stopReason };
        break;
      case 'error':
        throw new ChatError(event.message, event.code);
      default:
        break;
    }
  };

  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      buffer = buffer.replace(/\r\n/g, '\n');
      let boundary;
      while ((boundary = buffer.indexOf('\n\n')) !== -1) {
        handle(buffer.slice(0, boundary));
        buffer = buffer.slice(boundary + 2);
      }
    }
    if (buffer.trim()) handle(buffer);
  } catch (err) {
    reader.cancel().catch(() => {});
    if (err instanceof ChatError || err?.name === 'AbortError') throw err;
    throw new ChatError(DROPPED, 'network');
  }

  if (!finished) throw new ChatError(DROPPED, 'network');
  return finished;
}
--- END OF public/js/api.js ---

================================================================================
FILE 19/26: public/js/markdown.js
================================================================================
// Markdown -> safe DOM. The model's text is untrusted: it is parsed with `marked`, then sanitized with
// DOMPurify before anything touches the page. Both libraries are vendored in /vendor (no CDN).

const { marked, DOMPurify } = window;

marked.use({ gfm: true, breaks: true });

DOMPurify.addHook('afterSanitizeAttributes', (node) => {
  if (node.tagName === 'A') {
    node.setAttribute('target', '_blank');
    node.setAttribute('rel', 'noopener noreferrer');
  }
});

const PURIFY_CONFIG = {
  RETURN_DOM_FRAGMENT: true,
  FORBID_TAGS: ['style', 'form', 'input', 'button', 'textarea', 'select', 'option', 'img', 'picture', 'svg', 'math'],
  FORBID_ATTR: ['style', 'class', 'id'],
};

/** Returns a DocumentFragment with the sanitized HTML for the given markdown source. */
export function renderMarkdown(source) {
  const html = marked.parse(source, { async: false });
  const fragment = DOMPurify.sanitize(html, PURIFY_CONFIG);

  // Wide tables scroll sideways inside their own box instead of breaking the layout.
  for (const table of fragment.querySelectorAll('table')) {
    const wrapper = document.createElement('div');
    wrapper.className = 'table-wrap';
    table.replaceWith(wrapper);
    wrapper.append(table);
  }
  return fragment;
}

/**
 * Text direction for a whole message: right-to-left unless it is mostly Latin letters.
 * (dir="auto" looks only at the first letter, which misfires on a Hebrew paragraph that starts with a place name in English.)
 */
export function detectDir(text) {
  let hebrew = 0;
  let latin = 0;
  for (const ch of text) {
    if (ch >= '֐' && ch <= '׿') hebrew += 1;
    else if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')) latin += 1;
  }
  return latin > hebrew ? 'ltr' : 'rtl';
}
--- END OF public/js/markdown.js ---

================================================================================
FILE 20/26: public/js/app.js
================================================================================
import { ChatError, streamChat } from './api.js';
import { detectDir, renderMarkdown } from './markdown.js';

// ---------- texts (all user-facing strings live here) ----------

const T = {
  connecting: 'מתחבר…',
  thinking1: 'חושב על הפרופיל שלכם…',
  thinking2: 'משווה יעדים ובודק מה באמת מתאים לכם…',
  thinking3: 'עוד רגע. בונה המלצה מפורטת ומותאמת אישית…',
  stopped: 'התשובה נעצרה.',
  cutOff: 'התשובה נקטעה כי היא ארוכה מדי. כתבו "המשך" כדי לקבל את השאר.',
  generic: 'משהו השתבש. נסו שוב.',
  unanswered: 'לא התקבלה תשובה להודעה האחרונה.',
  emptyAnswer: 'לא התקבלה תשובה. נסו שוב.',
  retry: 'נסו שוב',
  confirmNew: 'להתחיל שיחה חדשה? השיחה הנוכחית תימחק מהדפדפן הזה.',
  copy: 'העתקה',
  copied: 'הועתק',
  copyFailed: 'ההעתקה נכשלה',
  send: 'שליחה',
  stop: 'עצירה',
  you: 'אתם:',
  assistant: 'TravelGPT:',
  srWorking: 'TravelGPT עובד על התשובה',
  srDone: 'התשובה מוכנה',
  demoBanner: 'מצב הדגמה: התשובות הן תוכן לדוגמה, לא תשובות אמיתיות של Claude.',
  noKeyBanner: 'השרת פועל, אבל לא הוגדר מפתח API (ANTHROPIC_API_KEY). פתחו את הקובץ .env והדביקו שם את המפתח (ראו README).',
};

const ICON = {
  send: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5M5 12l7-7 7 7"/></svg>',
  stop: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2.5" fill="currentColor"/></svg>',
  copy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/></svg>',
  compass: '<svg viewBox="0 0 32 32" aria-hidden="true"><path d="M16 5.5l3.4 10.5L16 26.5 12.6 16z" fill="currentColor"/><path d="M5.5 16L16 12.6 26.5 16 16 19.4z" fill="currentColor" opacity=".45"/></svg>',
};

// ---------- state ----------

const STORAGE_KEY = 'travelgpt.conversation.v1';

const $ = (selector) => document.querySelector(selector);
const els = {
  scroller: $('#scroller'),
  welcome: $('#welcome'),
  messages: $('#messages'),
  form: $('#composer'),
  input: $('#input'),
  send: $('#send'),
  newChat: $('#new-chat'),
  print: $('#print'),
  banner: $('#banner'),
  announcer: $('#sr-status'),
};

const state = {
  messages: loadMessages(), // [{ role: 'user' | 'assistant', content: string }]
  busy: false,
  controller: null,
  epoch: 0, // bumped on "new conversation" so late responses from the old one are ignored
  stickToBottom: true,
};

function loadMessages() {
  try {
    const data = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '[]');
    if (!Array.isArray(data)) return [];
    return data.filter((m) => (m?.role === 'user' || m?.role === 'assistant') && typeof m.content === 'string');
  } catch {
    return [];
  }
}

function saveMessages() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.messages));
  } catch {
    /* storage unavailable (private mode, quota) - the chat still works, it just isn't remembered */
  }
}

// ---------- scrolling ----------

function isNearBottom() {
  const s = els.scroller;
  return s.scrollHeight - s.scrollTop - s.clientHeight < 96;
}

function scrollToBottom() {
  els.scroller.scrollTop = els.scroller.scrollHeight;
}

els.scroller.addEventListener('scroll', () => { state.stickToBottom = isNearBottom(); }, { passive: true });

// ---------- DOM builders ----------

function srOnly(text) {
  const span = document.createElement('span');
  span.className = 'sr-only';
  span.textContent = text;
  return span;
}

function createUserEl(text) {
  const el = document.createElement('article');
  el.className = 'msg msg--user';
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.dir = detectDir(text);
  bubble.append(srOnly(T.you), document.createTextNode(text));
  el.append(bubble);
  return el;
}

function createAssistantView(initialText = '') {
  const el = document.createElement('article');
  el.className = 'msg msg--assistant';
  el.innerHTML = `
    <div class="avatar" aria-hidden="true">${ICON.compass}</div>
    <div class="bubble">
      <div class="status" hidden><span class="dots" aria-hidden="true"><i></i><i></i><i></i></span><span class="status-text"></span></div>
      <div class="md"></div>
      <div class="tools" hidden></div>
    </div>`;
  el.querySelector('.bubble').prepend(srOnly(T.assistant));
  return {
    el,
    status: el.querySelector('.status'),
    statusText: el.querySelector('.status-text'),
    md: el.querySelector('.md'),
    tools: el.querySelector('.tools'),
    text: initialText,
    frame: 0,
    timer: 0,
    startedAt: 0,
    phase: 'waiting',
  };
}

function paint(view) {
  view.frame = 0;
  view.md.dir = detectDir(view.text);
  view.md.replaceChildren(renderMarkdown(view.text));
  if (state.stickToBottom) scrollToBottom();
}

function schedulePaint(view) {
  if (!view.frame) view.frame = requestAnimationFrame(() => paint(view));
}

function flushPaint(view) {
  cancelAnimationFrame(view.frame);
  paint(view);
}

// ---------- "thinking" status line ----------

function updateStatus(view) {
  const seconds = (performance.now() - view.startedAt) / 1000;
  let text = T.connecting;
  if (view.phase === 'thinking') text = seconds < 8 ? T.thinking1 : seconds < 25 ? T.thinking2 : T.thinking3;
  view.statusText.textContent = text;
}

function startStatus(view) {
  view.startedAt = performance.now();
  view.status.hidden = false;
  updateStatus(view);
  view.timer = setInterval(() => updateStatus(view), 1000);
}

function stopStatus(view) {
  clearInterval(view.timer);
  view.status.hidden = true;
}

// ---------- small pieces of UI ----------

function announce(message) {
  els.announcer.textContent = '';
  setTimeout(() => { els.announcer.textContent = message; }, 50);
}

function addNote(view, text) {
  const p = document.createElement('p');
  p.className = 'note';
  p.textContent = text;
  view.el.querySelector('.bubble').append(p);
}

function addTools(view) {
  const copy = document.createElement('button');
  copy.type = 'button';
  copy.className = 'tool';
  copy.innerHTML = `${ICON.copy}<span>${T.copy}</span>`;
  const label = copy.querySelector('span');
  let reset = 0;
  copy.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(view.text);
      label.textContent = T.copied;
    } catch {
      label.textContent = T.copyFailed;
    }
    clearTimeout(reset);
    reset = setTimeout(() => { label.textContent = T.copy; }, 1600);
  });
  view.tools.append(copy);
  view.tools.hidden = false;
}

function removeErrorRow() {
  els.messages.querySelector('.error-row')?.remove();
}

function showErrorRow(message) {
  removeErrorRow();
  const row = document.createElement('div');
  row.className = 'error-row';
  row.setAttribute('role', 'alert');
  const text = document.createElement('span');
  text.textContent = message;
  const retry = document.createElement('button');
  retry.type = 'button';
  retry.className = 'ghost';
  retry.textContent = T.retry;
  retry.addEventListener('click', () => {
    if (state.busy) return;
    removeErrorRow();
    respond();
  });
  row.append(text, retry);
  els.messages.append(row);
  state.stickToBottom = true;
  scrollToBottom();
}

function showBanner(message) {
  const span = document.createElement('span');
  span.textContent = message;
  els.banner.replaceChildren(span);
  els.banner.hidden = false;
}

// ---------- composer ----------

function autosize() {
  els.input.style.height = 'auto';
  els.input.style.height = `${Math.min(els.input.scrollHeight, 200)}px`;
}

function updateSendButton() {
  els.send.innerHTML = state.busy ? ICON.stop : ICON.send;
  els.send.classList.toggle('is-stop', state.busy);
  els.send.setAttribute('aria-label', state.busy ? T.stop : T.send);
  els.send.disabled = !state.busy && !els.input.value.trim();
  els.form.setAttribute('aria-busy', String(state.busy));
}

// ---------- the conversation ----------

function historyForApi() {
  return state.messages.map(({ role, content }) => ({ role, content }));
}

function send(text) {
  const clean = text.trim();
  if (!clean || state.busy) return;
  removeErrorRow();
  els.welcome.hidden = true;
  state.messages.push({ role: 'user', content: clean });
  saveMessages();
  els.messages.append(createUserEl(clean));
  els.input.value = '';
  autosize();
  respond();
}

async function respond() {
  const epoch = state.epoch;
  const controller = new AbortController();
  state.controller = controller;
  state.busy = true;
  updateSendButton();

  const view = createAssistantView();
  els.messages.append(view.el);
  startStatus(view);
  state.stickToBottom = true;
  scrollToBottom();
  announce(T.srWorking);

  let gotText = false;
  try {
    const { stopReason } = await streamChat(historyForApi(), {
      signal: controller.signal,
      onThinking: () => {
        if (view.phase === 'waiting') {
          view.phase = 'thinking';
          updateStatus(view);
        }
      },
      onDelta: (chunk) => {
        if (!gotText) {
          gotText = true;
          stopStatus(view);
        }
        view.text += chunk;
        schedulePaint(view);
      },
    });
    if (epoch === state.epoch) finishAnswer(view, stopReason);
  } catch (err) {
    if (epoch === state.epoch) handleFailure(view, err, controller.signal.aborted);
  } finally {
    stopStatus(view);
    if (epoch === state.epoch) {
      state.busy = false;
      state.controller = null;
      updateSendButton();
    }
  }
}

function finishAnswer(view, stopReason) {
  flushPaint(view);
  if (!view.text.trim()) {
    view.el.remove();
    showErrorRow(T.emptyAnswer);
    return;
  }
  state.messages.push({ role: 'assistant', content: view.text });
  saveMessages();
  addTools(view);
  if (stopReason === 'max_tokens') addNote(view, T.cutOff);
  announce(T.srDone);
}

function handleFailure(view, err, stoppedByUser) {
  if (stoppedByUser) {
    // Keep whatever was already written; the visitor chose to stop.
    if (view.text.trim()) {
      flushPaint(view);
      state.messages.push({ role: 'assistant', content: view.text });
      saveMessages();
      addTools(view);
      addNote(view, T.stopped);
    } else {
      view.el.remove();
    }
    return;
  }
  // A real failure: drop the partial text so the stored history stays clean, and offer a retry.
  cancelAnimationFrame(view.frame);
  view.el.remove();
  showErrorRow(err instanceof ChatError ? err.message : T.generic);
}

function stopAnswer() {
  state.controller?.abort();
}

function newConversation() {
  if (state.messages.length && !window.confirm(T.confirmNew)) return;
  state.epoch += 1; // anything still in flight belongs to the old conversation
  state.controller?.abort();
  state.controller = null;
  state.busy = false;
  state.messages = [];
  saveMessages();
  els.messages.replaceChildren();
  els.welcome.hidden = false;
  els.input.value = '';
  autosize();
  updateSendButton();
  els.scroller.scrollTop = 0;
  els.input.focus();
}

function renderConversation() {
  els.messages.replaceChildren();
  for (const message of state.messages) {
    if (message.role === 'user') {
      els.messages.append(createUserEl(message.content));
    } else {
      const view = createAssistantView(message.content);
      els.messages.append(view.el);
      paint(view);
      addTools(view);
    }
  }
  els.welcome.hidden = state.messages.length > 0;
  if (state.messages.at(-1)?.role === 'user') showErrorRow(T.unanswered);
  state.stickToBottom = true;
  scrollToBottom();
}

// ---------- events ----------

els.form.addEventListener('submit', (event) => {
  event.preventDefault();
  if (state.busy) stopAnswer();
  else send(els.input.value);
});

els.input.addEventListener('input', () => {
  autosize();
  updateSendButton();
});

els.input.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!state.busy) send(els.input.value);
  }
});

document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && state.busy) stopAnswer();
});

for (const chip of document.querySelectorAll('.chip')) {
  chip.addEventListener('click', () => send(chip.textContent));
}

els.newChat.addEventListener('click', newConversation);
els.print.addEventListener('click', () => window.print());

// ---------- start ----------

renderConversation();
updateSendButton();
autosize();
if (window.matchMedia('(pointer: fine)').matches) els.input.focus({ preventScroll: true });

fetch('/api/health')
  .then((response) => response.json())
  .then((info) => {
    if (info.demo) showBanner(T.demoBanner);
    else if (!info.configured) showBanner(T.noKeyBanner);
  })
  .catch(() => {});
--- END OF public/js/app.js ---

================================================================================
FILE 21/26: dev/fake-anthropic.js
================================================================================
// A tiny stand-in for the Anthropic Messages API (streaming only).
// It speaks the same Server-Sent-Events format as the real API, so the real SDK and the real app code run
// unchanged against it. Used by the automated tests and by `npm run demo` (no API key needed).
// The answers are canned demo content - NOT real model output.

import http from 'node:http';
import { readFile } from 'node:fs/promises';

const sample = await readFile(new URL('./sample-recommendation.md', import.meta.url), 'utf8');

const QUESTIONS = [
  'כדי שאבין מה באמת מתאים לכם, נתחיל מהבסיס: מי נוסע, וכמה אתם?',
  'מעולה. ומתי בערך חושבים לטוס, ויש גמישות בתאריכים?',
];

const XSS_SAMPLE = [
  '## בדיקת אבטחה',
  'טקסט רגיל **מודגש** ו[קישור תקין](https://example.com).',
  '<img src="x" onerror="window.__xss = 1">',
  '<script>window.__xss = 2</script>',
  '[קישור זדוני](javascript:window.__xss=3)',
  '<a href="https://example.com" onclick="window.__xss = 4">לחצו</a>',
].join('\n\n');

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** Splits text into small chunks without cutting characters in half. */
function chunkText(text, wordsPerChunk = 3) {
  const parts = text.split(/(\s+)/);
  const chunks = [];
  for (let i = 0; i < parts.length; i += wordsPerChunk * 2) chunks.push(parts.slice(i, i + wordsPerChunk * 2).join(''));
  return chunks.filter(Boolean);
}

function lastUserText(body) {
  const lastUser = [...(body?.messages ?? [])].reverse().find((m) => m.role === 'user');
  if (!lastUser) return '';
  return typeof lastUser.content === 'string'
    ? lastUser.content
    : lastUser.content.map((b) => b.text ?? '').join(' ');
}

function pickAnswer(body) {
  const text = lastUserText(body);
  if (text.includes('[[xss]]')) return { text: XSS_SAMPLE };
  if (text.includes('[[slow]]')) return { text: sample.repeat(3), delayMs: 40 };
  if (text.includes('[[cut]]')) return { text: 'התשובה הזו נקטעת באמצע המשפט כי', stopReason: 'max_tokens' };
  if (text.includes('[[refusal]]')) return { text: 'התחלתי לענות אבל', stopReason: 'refusal' };
  if (text.includes('[[drop]]')) return { text: sample, dropAfterChunks: 6 };
  const userTurns = (body?.messages ?? []).filter((m) => m.role === 'user').length;
  if (userTurns <= QUESTIONS.length) return { text: QUESTIONS[userTurns - 1] };
  return { text: sample };
}

function errorStatusFor(body) {
  const text = lastUserText(body);
  if (text.includes('[[err401]]')) return [401, 'authentication_error', 'invalid x-api-key'];
  if (text.includes('[[err400]]')) return [400, 'invalid_request_error', 'messages: bad things happened'];
  if (text.includes('[[err429]]')) return [429, 'rate_limit_error', 'Number of request tokens has exceeded your rate limit'];
  if (text.includes('[[err529]]')) return [529, 'overloaded_error', 'Overloaded'];
  return null;
}

export async function startFakeAnthropic({ port = 0, chunkDelayMs = 0, thinkMs = 0 } = {}) {
  const state = { requests: [], aborted: 0 };

  const server = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const part of req) chunks.push(part);
    let body = null;
    try {
      body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
    } catch {
      /* leave null */
    }

    if (req.method !== 'POST' || !req.url.startsWith('/v1/messages')) {
      res.writeHead(404, { 'content-type': 'application/json' });
      return res.end(JSON.stringify({ type: 'error', error: { type: 'not_found_error', message: 'not found' } }));
    }

    state.requests.push({ url: req.url, headers: req.headers, body });

    const failure = errorStatusFor(body);
    if (failure) {
      const [status, type, message] = failure;
      res.writeHead(status, { 'content-type': 'application/json', 'x-should-retry': 'false' });
      return res.end(JSON.stringify({ type: 'error', error: { type, message } }));
    }

    const answer = pickAnswer(body);
    const model = body?.model ?? 'claude-opus-5-5';
    const emit = (type, data) => res.write(`event: ${type}\ndata: ${JSON.stringify({ type, ...data })}\n\n`);

    res.on('close', () => {
      if (!res.writableEnded) state.aborted += 1;
    });

    res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache' });
    emit('message_start', {
      message: {
        id: `msg_fake_${state.requests.length}`,
        type: 'message',
        role: 'assistant',
        model,
        content: [],
        stop_reason: null,
        stop_sequence: null,
        usage: { input_tokens: 4321, output_tokens: 1, cache_creation_input_tokens: 0, cache_read_input_tokens: 0 },
      },
    });

    // A reasoning block. With the default display setting the API streams no thinking text, only a signature.
    emit('content_block_start', { index: 0, content_block: { type: 'thinking', thinking: '', signature: '' } });
    emit('content_block_delta', { index: 0, delta: { type: 'signature_delta', signature: 'ZmFrZS1zaWduYXR1cmU=' } });
    emit('content_block_stop', { index: 0 });
    if (thinkMs) await sleep(thinkMs);

    emit('content_block_start', { index: 1, content_block: { type: 'text', text: '' } });
    const delay = answer.delayMs ?? chunkDelayMs;
    let sent = 0;
    for (const piece of chunkText(answer.text)) {
      if (res.destroyed) return;
      emit('content_block_delta', { index: 1, delta: { type: 'text_delta', text: piece } });
      sent += 1;
      if (answer.dropAfterChunks && sent >= answer.dropAfterChunks) {
        res.destroy(); // simulate a connection that dies mid-stream
        return;
      }
      if (delay) await sleep(delay);
    }
    emit('content_block_stop', { index: 1 });
    emit('message_delta', {
      delta: {
        stop_reason: answer.stopReason ?? 'end_turn',
        stop_sequence: null,
        ...(answer.stopReason === 'refusal'
          ? { stop_details: { type: 'refusal', category: 'general_harms', explanation: 'fake refusal' } }
          : {}),
      },
      usage: { output_tokens: 1234 },
    });
    emit('message_stop', {});
    res.end();
  });

  await new Promise((resolve) => server.listen(port, '127.0.0.1', resolve));
  const url = `http://127.0.0.1:${server.address().port}`;

  return {
    url,
    state,
    close: () =>
      new Promise((resolve) => {
        server.closeAllConnections?.();
        server.close(() => resolve());
      }),
  };
}
--- END OF dev/fake-anthropic.js ---

================================================================================
FILE 22/26: dev/demo.js
================================================================================
// `npm run demo` - starts the real app against a fake Anthropic API so you can try the interface
// without an API key. Answers are canned demo content, not real model output.

import Anthropic from '@anthropic-ai/sdk';
import { createApp } from '../src/app.js';
import { loadConfig } from '../src/config.js';
import { startFakeAnthropic } from './fake-anthropic.js';

const fake = await startFakeAnthropic({
  chunkDelayMs: Number(process.env.DEMO_DELAY_MS ?? 15),
  thinkMs: Number(process.env.DEMO_THINK_MS ?? 600),
});

const config = { ...loadConfig({ ...process.env, ANTHROPIC_API_KEY: 'demo' }), demo: true };
const client = new Anthropic({ apiKey: 'demo-key', baseURL: fake.url, maxRetries: 0 });
const app = createApp({ client, config });

const server = app.listen(config.port, () => {
  console.log('DEMO MODE - canned answers from a fake API, no API key used.');
  console.log(`Open http://localhost:${server.address().port}`);
  console.log(`(fake Anthropic API listening at ${fake.url})`);
  console.log('Magic words for testing: [[xss]] [[slow]] [[cut]] [[refusal]] [[drop]] [[err401]] [[err429]] [[err529]]');
});

for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => {
    server.closeAllConnections?.();
    server.close(() => fake.close().then(() => process.exit(0)));
    setTimeout(() => process.exit(0), 2000).unref();
  });
}
--- END OF dev/demo.js ---

================================================================================
FILE 23/26: dev/check-api.js
================================================================================
// `npm run check` - verifies your API key, model and settings with two short REAL calls
// (a few cents). It runs exactly the same code path as the chat server.

import Anthropic from '@anthropic-ai/sdk';
import { streamCompletion } from '../src/chat.js';
import { loadConfig } from '../src/config.js';
import { buildSystem } from '../src/prompt.js';

try {
  process.loadEnvFile(new URL('../.env', import.meta.url));
} catch (err) {
  if (err.code !== 'ENOENT') throw err;
}

const config = loadConfig();
const client = new Anthropic();

const mark = (ok) => (ok === true ? '[ OK ]' : ok === false ? '[FAIL]' : ok === 'warn' ? '[warn]' : '[info]');
const report = (ok, text) => console.log(`${mark(ok)} ${text}`);

console.log('TravelGPT Elite - live API check');
console.log(
  `model=${config.model} effort=${config.effort} max_tokens=${config.maxTokens} ` +
    `refusal_fallback=${config.refusalFallback ? 'on' : 'off'}\n`,
);

if (!config.hasCredentials) {
  report(false, 'ANTHROPIC_API_KEY is not set. Copy .env.example to .env and paste your key after the "=".');
  process.exit(1);
}

const messages = [{ role: 'user', content: 'אני רוצה לטוס ליוון' }]; // the example from the prompt itself

async function call(label) {
  const system = await buildSystem({ now: new Date(), assistantTurns: 0, timeZone: config.timeZone });
  const startedAt = Date.now();
  let sawThinking = false;
  let chunks = 0;
  let text = '';

  const final = await streamCompletion({
    client,
    config,
    system,
    messages,
    onThinking: () => { sawThinking = true; },
    onText: (piece) => { chunks += 1; text += piece; },
  });

  const usage = final.usage ?? {};
  console.log(`--- ${label} (${((Date.now() - startedAt) / 1000).toFixed(1)}s)`);
  console.log(`stop_reason=${final.stop_reason} model=${final.model} thinking_block=${sawThinking} text_chunks=${chunks}`);
  console.log(
    `tokens: input=${usage.input_tokens ?? 0} cache_write=${usage.cache_creation_input_tokens ?? 0} ` +
      `cache_read=${usage.cache_read_input_tokens ?? 0} output=${usage.output_tokens ?? 0}\n`,
  );
  return { final, text, sawThinking, usage };
}

function explain(err) {
  console.log('');
  report(false, `${err?.name ?? 'Error'}${err?.status ? ` (HTTP ${err.status})` : ''}: ${err?.message ?? err}`);
  if (err instanceof Anthropic.AuthenticationError) {
    console.log('\nHint: the API key was rejected. Check ANTHROPIC_API_KEY in .env (no quotes, no spaces).');
  } else if (err instanceof Anthropic.PermissionDeniedError) {
    console.log('\nHint: this API key has no access to the model or feature. Try another TRAVELGPT_MODEL.');
  } else if (err instanceof Anthropic.NotFoundError) {
    console.log('\nHint: model not found. Check TRAVELGPT_MODEL in .env.');
  } else if (err instanceof Anthropic.BadRequestError) {
    console.log('\nHint: the API rejected the request. If the message above mentions "fallbacks" or a beta,');
    console.log('set TRAVELGPT_REFUSAL_FALLBACK=off in .env and run this check again.');
    console.log('If the message mentions credit or billing, add credit in the Anthropic Console.');
  }
}

try {
  const first = await call('call 1: first interview turn');
  console.log(`The concierge answered:\n${first.text.trim()}\n`);
  report(first.final.stop_reason === 'end_turn', 'request accepted and the answer streamed to the end');
  report(first.sawThinking, 'private reasoning (adaptive thinking) ran, and its text was not returned');
  report(config.refusalFallback ? true : null, `refusal fallback is ${config.refusalFallback ? 'on and was accepted by the API' : 'off'}`);

  const second = await call('call 2: same request again (prompt-cache check)');
  const cached = (second.usage.cache_read_input_tokens ?? 0) > 0;
  report(
    cached ? true : 'warn',
    cached
      ? 'prompt caching works: call 2 read the system prompt from the cache'
      : 'no cache read on call 2 (caching is only a cost optimization; the chat works without it)',
  );

  console.log('\nIf the answer above is a single, natural question, the setup is working end to end.');
} catch (err) {
  explain(err);
  process.exit(1);
}
--- END OF dev/check-api.js ---

================================================================================
FILE 24/26: dev/sample-recommendation.md
================================================================================
> זוהי תשובת דמה לבדיקת הממשק (`npm run demo`). זו אינה תשובה אמיתית של Claude, והפרטים בה לא נבדקו.

## 1. מה הבנתי מהשיחה

מהשיחה שלנו אני מבין שאתם מחפשים **חופשה זוגית רגועה** של שבוע, עם אוכל מצוין ובלי ריצה בין אתרים, ושההחלטה על היעד עדיין פתוחה. אתם רוצים להרגיש שהחופשה נבנתה בשבילכם, ולא שסימנתם וי על עוד יעד.

## 2. היעד המומלץ: סיציליה המזרחית

**למה דווקא היא?** שילוב נדיר של ים, עיירות היסטוריות ואוכל מעולה, בלי הצפיפות של היעדים הפופולריים יותר.

**למה לא יעד אחר?**

- יוון בספטמבר: מקסימום עומס ומחירים באיים המוכרים.
- אלבניה: זולה יותר, אבל דורשת הרבה נסיעות בכביש בשביל אותה חוויה.
- איטליה היבשתית: יפהפיה, אבל פחות רגועה לשבוע קצר.

**למה עכשיו?** סוף הקיץ: הים עדיין חם, והמון התיירים כבר מתדלדל.

## 3. איפה ללון

Ortigia היא אי קטן ליד סירקוזה, עם סמטאות להליכה ברגל ובתי קפה על המים. עדיף ללון ברחוב צדדי ולא ליד הכיכר המרכזית, כי שם הלילות רועשים יותר. אפשרות שנייה: כפר קטן מעל החוף עם נוף לים.

## 4. סוג המלון

בוטיק **4 כוכבים** עם 10–20 חדרים, ארוחת בוקר ביתית וגג או חצר לערב. מתאים לזוגות שמעדיפים אופי על פני שירותי ספא.

## 5. מסלול מומלץ

1. **יום 1:** נחיתה, איסוף רכב, הליכה רגועה באי ושקיעה על הים.
2. **יום 2:** שוק הבוקר, ארוחת צהריים קלה וצלילה לים.
3. **יום 3:** נסיעה לעיירה בגובה עם נוף להר הגעש.
4. **יום 4:** יום חוף בלי תוכניות.
5. **יום 5:** כרם קטן עם טעימות יין וארוחת ערב ארוכה.
6. **יום 6:** טיול קצר בשמורה ויום מנוחה.
7. **יום 7:** ארוחת בוקר איטית וטיסה חזרה.

## 6. מסעדות

- מסעדת דגים קטנה בנמל הישן (שם לדוגמה)
- טראטוריה משפחתית בסמטאות (שם לדוגמה)
- בר יין עם מנות קטנות (שם לדוגמה)

## 7. בתי קפה

קפה על הרציף בבוקר, וגרניטה עם בריוש כמנהג המקום.

## 8. חיי לילה

שקטים וכיפיים: ברי יין בסמטאות ומוזיקה חיה בערבי סוף שבוע. אם אתם מחפשים מסיבות, זה לא המקום.

## 9. אטרקציות

- אתר ארכיאולוגי עתיק, עדיף בשעות הבוקר המוקדמות
- שייט קצר במערות הים
- פינה מקומית: שוק הדגים הקטן בבוקר

## 10. טעויות נפוצות

> רוב התיירים מנסים לראות הכול בשבוע אחד, שוכרים רכב בלי ביטוח מלא, ומגיעים לאתרים הגדולים בצהריים החמים.

## 11. סודות של מקומיים

- ארוחת הצהריים העיקרית מתחילה אחרי 13:30, וארוחת הערב אחרי 20:30.
- חוף קטן מדרום לעיר, בלי כיסאות ובלי תור.

## 12. תקציב אמיתי

| סעיף | אומדן (₪) | הערות |
|---|---:|---|
| טיסות | 3,800 | לשניים, הלוך וחזור |
| מלון (6 לילות) | 7,200 | בוטיק 4 כוכבים |
| אוכל | 3,500 | מסעדות וקפה |
| תחבורה | 1,800 | רכב שכור ודלק |
| אטרקציות | 900 | כניסות ושייט |
| קניות | 700 | יין, מזכרות |
| רזרבה | 1,500 | בלתי צפוי |
| **סה"כ** | **19,400** | אומדן כללי, כדאי לוודא מחירים לפני הזמנה |

## 13. מה לא הייתי עושה במקומך

- לא ללון ליד הנמל הראשי בסופי שבוע.
- לא לשלם על סיור מאורגן לאתר שאפשר להגיע אליו לבד.

## 14. אם התקציב היה גבוה ב-30%

שדרוג למלון עם נוף לים, ארוחת טעימות אחת מיוחדת וסיור פרטי בכרם.

## 15. אם התקציב היה נמוך ב-30%

דירה קטנה במקום מלון, ארוחות צהריים בשווקים, ורכב קטן. החוויה כמעט זהה.

---

רוצים שאפרט את היום-יום, או שנבדוק יחד אפשרות נוספת? אני כאן.
--- END OF dev/sample-recommendation.md ---

================================================================================
FILE 25/26: test/server.test.js
================================================================================
import assert from 'node:assert/strict';
import http from 'node:http';
import { describe, it } from 'node:test';
import Anthropic from '@anthropic-ai/sdk';
import { startFakeAnthropic } from '../dev/fake-anthropic.js';
import { createApp } from '../src/app.js';
import { loadConfig } from '../src/config.js';

const silent = { log() {}, error() {}, warn() {} };
const FIXED_NOW = new Date('2026-11-30T09:00:00Z');

/** Boots the real app + the real SDK against the fake Anthropic API on random local ports. */
async function boot(configOverrides = {}) {
  const fake = await startFakeAnthropic();
  const config = { ...loadConfig({ ANTHROPIC_API_KEY: 'test' }), ...configOverrides };
  const client = new Anthropic({ apiKey: 'test', baseURL: fake.url, maxRetries: 0 });
  const app = createApp({ client, config, logger: silent, now: () => FIXED_NOW });
  const server = await new Promise((resolve) => {
    const s = app.listen(0, '127.0.0.1', () => resolve(s));
  });
  return {
    fake,
    base: `http://127.0.0.1:${server.address().port}`,
    port: server.address().port,
    async close() {
      server.closeAllConnections?.();
      await new Promise((resolve) => server.close(resolve));
      await fake.close();
    },
  };
}

const postChat = (base, messages, init = {}) =>
  fetch(`${base}/api/chat`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ messages }),
    ...init,
  });

async function readEvents(res) {
  const raw = await res.text();
  return raw
    .split('\n\n')
    .filter((block) => block.startsWith('data: '))
    .map((block) => JSON.parse(block.slice('data: '.length)));
}

const textOf = (events) => events.filter((e) => e.type === 'delta').map((e) => e.text).join('');
const user = (content) => ({ role: 'user', content });
const assistant = (content) => ({ role: 'assistant', content });

async function waitFor(predicate, ms = 3000) {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (predicate()) return true;
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
  return predicate();
}

describe('POST /api/chat - request validation', () => {
  it('rejects malformed bodies with a 400 JSON error', async () => {
    const app = await boot();
    try {
      const bad = [
        { label: 'no body', body: undefined },
        { label: 'messages is not an array', body: { messages: 'hi' } },
        { label: 'empty array', body: { messages: [] } },
        { label: 'system role', body: { messages: [{ role: 'system', content: 'x' }] } },
        { label: 'non-string content', body: { messages: [{ role: 'user', content: [{ type: 'text', text: 'x' }] }] } },
        { label: 'ends with assistant', body: { messages: [user('a'), assistant('b')] } },
        { label: 'only assistant', body: { messages: [assistant('b')] } },
        { label: 'user message too long', body: { messages: [user('א'.repeat(8001))] } },
      ];
      for (const { label, body } of bad) {
        const res = await fetch(`${app.base}/api/chat`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: body === undefined ? undefined : JSON.stringify(body),
        });
        assert.equal(res.status, 400, label);
        const json = await res.json();
        assert.ok(json.error.message, `${label}: has a message`);
      }
      assert.equal(app.fake.state.requests.length, 0, 'nothing reached the API');
    } finally {
      await app.close();
    }
  });

  it('rejects invalid JSON and wrong content types without calling the API', async () => {
    const app = await boot();
    try {
      const invalid = await fetch(`${app.base}/api/chat`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: '{not json',
      });
      assert.equal(invalid.status, 400);
      const plain = await fetch(`${app.base}/api/chat`, {
        method: 'POST',
        headers: { 'content-type': 'text/plain' },
        body: JSON.stringify({ messages: [user('hi')] }),
      });
      assert.equal(plain.status, 400);
      assert.equal(app.fake.state.requests.length, 0);
    } finally {
      await app.close();
    }
  });

  it('forwards only role + content, merges same-side messages and drops a leading assistant turn', async () => {
    const app = await boot();
    try {
      const res = await postChat(app.base, [
        assistant('hello from nowhere'),
        { role: 'user', content: ' ראשון ', cache_control: { type: 'ephemeral' }, extra: 1 },
        user('שני'),
        user('   '),
      ]);
      await readEvents(res);
      const sent = app.fake.state.requests[0].body.messages;
      assert.deepEqual(sent, [{ role: 'user', content: 'ראשון\n\nשני' }]);
    } finally {
      await app.close();
    }
  });
});

describe('POST /api/chat - what is sent to Anthropic', () => {
  it('uses the configured model, adaptive thinking, effort, prompt caching and the refusal fallback', async () => {
    const app = await boot();
    try {
      const res = await postChat(app.base, [user('אני רוצה לטוס ליוון')]);
      assert.equal(res.status, 200);
      assert.match(res.headers.get('content-type'), /text\/event-stream/);
      await readEvents(res);

      const req = app.fake.state.requests[0];
      assert.match(req.url, /^\/v1\/messages/);
      assert.match(req.headers['anthropic-beta'], /server-side-fallback-2026-07-01/);
      assert.equal(req.body.model, 'claude-opus-5-5');
      assert.equal(req.body.stream, true);
      assert.equal(req.body.max_tokens, 64000);
      assert.equal(req.body.fallbacks, 'default');
      assert.deepEqual(req.body.thinking, { type: 'adaptive' });
      assert.deepEqual(req.body.output_config, { effort: 'high' });
      for (const forbidden of ['temperature', 'top_p', 'top_k']) {
        assert.equal(forbidden in req.body, false, `${forbidden} must not be sent`);
      }

      // System prompt: block 0 = frozen persona (cached), block 1 = per-request context (not cached).
      assert.equal(req.body.system.length, 2);
      assert.deepEqual(req.body.system[0].cache_control, { type: 'ephemeral' });
      assert.ok(req.body.system[0].text.includes('TravelGPT Elite'));
      assert.ok(req.body.system[0].text.includes('הערות תפעול'));
      assert.equal(req.body.system[1].cache_control, undefined);
      assert.ok(req.body.system[1].text.includes('30 בנובמבר 2026'));
      assert.ok(!req.body.system[0].text.includes('2026'), 'no date inside the cached block');
    } finally {
      await app.close();
    }
  });

  it('can run without the refusal fallback (no beta header, no fallbacks parameter)', async () => {
    const app = await boot({ refusalFallback: false });
    try {
      await readEvents(await postChat(app.base, [user('היי')]));
      const req = app.fake.state.requests[0];
      assert.equal(req.headers['anthropic-beta'], undefined);
      assert.equal('fallbacks' in req.body, false);
    } finally {
      await app.close();
    }
  });

  it('enforces the six-question budget from the prompt', async () => {
    const app = await boot();
    try {
      const history = (assistantTurns) => {
        const msgs = [];
        for (let i = 0; i < assistantTurns; i++) msgs.push(user(`תשובה ${i + 1}`), assistant(`שאלה ${i + 1}`));
        msgs.push(user('תשובה אחרונה'));
        return msgs;
      };
      await readEvents(await postChat(app.base, history(5)));
      await readEvents(await postChat(app.base, history(6)));
      const [five, six] = app.fake.state.requests.map((r) => r.body.system[1].text);
      assert.ok(!five.includes('מכסת השאלות'), 'no nudge after 5 assistant turns');
      assert.ok(six.includes('מכסת השאלות (6) מוצתה'), 'nudge after 6 assistant turns');
    } finally {
      await app.close();
    }
  });
});

describe('POST /api/chat - the stream the browser receives', () => {
  it('streams thinking status, text deltas and a done event', async () => {
    const app = await boot();
    try {
      const events = await readEvents(await postChat(app.base, [user('אני רוצה לטוס ליוון')]));
      assert.equal(events[0].type, 'status');
      assert.equal(events[0].phase, 'thinking');
      assert.ok(events.filter((e) => e.type === 'delta').length >= 2, 'text arrives in several chunks');
      assert.equal(textOf(events), 'כדי שאבין מה באמת מתאים לכם, נתחיל מהבסיס: מי נוסע, וכמה אתם?');
      assert.deepEqual(events.at(-1), { type: 'done', stopReason: 'end_turn' });
      assert.ok(!events.some((e) => e.type === 'error'));
    } finally {
      await app.close();
    }
  });

  it('streams a full multi-section recommendation intact', async () => {
    const app = await boot();
    try {
      const events = await readEvents(
        await postChat(app.base, [user('א'), assistant('ש1'), user('ב'), assistant('ש2'), user('ג')]),
      );
      const text = textOf(events);
      assert.ok(text.includes('## 12. תקציב אמיתי'));
      assert.ok(text.includes('| **סה"כ** | **19,400** |'));
      assert.equal(events.at(-1).type, 'done');
    } finally {
      await app.close();
    }
  });

  it('reports a cut-off answer (max_tokens) as done + stopReason', async () => {
    const app = await boot();
    try {
      const events = await readEvents(await postChat(app.base, [user('[[cut]]')]));
      assert.deepEqual(events.at(-1), { type: 'done', stopReason: 'max_tokens' });
    } finally {
      await app.close();
    }
  });

  it('turns a safety refusal into an error event', async () => {
    const app = await boot();
    try {
      const events = await readEvents(await postChat(app.base, [user('[[refusal]]')]));
      const last = events.at(-1);
      assert.equal(last.type, 'error');
      assert.equal(last.code, 'refusal');
      assert.match(last.message, /נסו/);
    } finally {
      await app.close();
    }
  });

  it('maps API failures to friendly Hebrew errors (and hides the details)', async () => {
    const app = await boot();
    try {
      const cases = [
        ['[[err401]]', 'auth'],
        ['[[err400]]', 'bad_request'],
        ['[[err429]]', 'rate_limit'],
        ['[[err529]]', 'overloaded'],
      ];
      for (const [magic, code] of cases) {
        const events = await readEvents(await postChat(app.base, [user(magic)]));
        const last = events.at(-1);
        assert.equal(last.type, 'error', magic);
        assert.equal(last.code, code, magic);
        assert.match(last.message, /[א-ת]/, `${magic}: message is Hebrew`);
        assert.ok(!/x-api-key|invalid_request|Overloaded/.test(last.message), `${magic}: no raw API text leaked`);
      }
    } finally {
      await app.close();
    }
  });

  it('reports a connection that dies mid-stream as an error event', async () => {
    const app = await boot();
    try {
      const events = await readEvents(await postChat(app.base, [user('[[drop]]')]));
      assert.equal(events.at(-1).type, 'error');
      assert.equal(events.at(-1).code, 'connection');
      assert.match(events.at(-1).message, /נקטע/);
      assert.ok(!events.some((e) => e.type === 'done'));
    } finally {
      await app.close();
    }
  });

  it('cancels the upstream request when the browser disconnects', async () => {
    const app = await boot();
    try {
      const controller = new AbortController();
      const res = await postChat(app.base, [user('[[slow]]')], { signal: controller.signal });
      const reader = res.body.getReader();
      await reader.read(); // wait for the first bytes, then walk away
      controller.abort();
      assert.equal(await waitFor(() => app.fake.state.aborted === 1), true, 'fake API saw the aborted request');
    } finally {
      await app.close();
    }
  });
});

describe('rate limiting', () => {
  it('answers 429 with Retry-After once the limit is reached', async () => {
    const app = await boot({ rateLimit: { max: 2, windowMs: 60_000 } });
    try {
      assert.equal((await postChat(app.base, [user('1')])).status, 200);
      assert.equal((await postChat(app.base, [user('2')])).status, 200);
      const third = await postChat(app.base, [user('3')]);
      assert.equal(third.status, 429);
      assert.ok(Number(third.headers.get('retry-after')) >= 1);
      assert.equal((await third.json()).error.code, 'rate_limited');
    } finally {
      await app.close();
    }
  });
});

describe('static files and headers', () => {
  const rawGet = (port, path) =>
    new Promise((resolve, reject) => {
      http
        .get({ host: '127.0.0.1', port, path }, (res) => {
          let body = '';
          res.on('data', (d) => (body += d));
          res.on('end', () => resolve({ status: res.statusCode, headers: res.headers, body }));
        })
        .on('error', reject);
    });

  it('serves the page with security headers', async () => {
    const app = await boot();
    try {
      const res = await fetch(`${app.base}/`);
      assert.equal(res.status, 200);
      const html = await res.text();
      assert.match(html, /<html lang="he" dir="rtl">/);
      const csp = res.headers.get('content-security-policy');
      assert.match(csp, /default-src 'self'/);
      assert.match(csp, /script-src 'self'(;|$)/);
      assert.equal(res.headers.get('x-content-type-options'), 'nosniff');
      assert.equal(res.headers.get('x-powered-by'), null);
    } finally {
      await app.close();
    }
  });

  it('serves the vendored browser libraries and app modules as JavaScript', async () => {
    const app = await boot();
    try {
      for (const file of ['/vendor/marked.umd.js', '/vendor/purify.min.js', '/js/app.js', '/js/api.js', '/js/markdown.js']) {
        const res = await fetch(`${app.base}${file}`);
        assert.equal(res.status, 200, file);
        assert.match(res.headers.get('content-type'), /javascript/, file);
      }
    } finally {
      await app.close();
    }
  });

  it('does not serve files outside public/ (path traversal)', async () => {
    const app = await boot();
    try {
      for (const path of ['/../package.json', '/%2e%2e/package.json', '/..%2fpackage.json', '/%2e%2e%2f%2e%2e%2fetc/passwd']) {
        const res = await rawGet(app.port, path);
        assert.notEqual(res.status, 200, path);
        assert.ok(!res.body.includes('travelgpt-elite'), `${path}: package.json must not leak`);
      }
      const secret = await rawGet(app.port, '/prompts/travelgpt.md');
      assert.equal(secret.status, 404, 'prompts are not served to browsers');
    } finally {
      await app.close();
    }
  });

  it('exposes a health endpoint and a JSON 404 for unknown API paths', async () => {
    const app = await boot();
    try {
      const health = await (await fetch(`${app.base}/api/health`)).json();
      assert.equal(health.ok, true);
      assert.equal(health.configured, true);
      const missing = await fetch(`${app.base}/api/nope`);
      assert.equal(missing.status, 404);
      assert.equal((await missing.json()).error.code, 'not_found');
    } finally {
      await app.close();
    }
  });
});
--- END OF test/server.test.js ---

================================================================================
FILE 26/26: test/prompt.test.js
================================================================================
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadConfig } from '../src/config.js';
import { QUESTION_LIMIT, buildDynamicContext, buildSystem, loadStaticPrompt } from '../src/prompt.js';
import { LIMITS, normalizeMessages } from '../src/validate.js';

describe('prompt files', () => {
  it('loads the persona prompt and the runtime notes into one frozen block', async () => {
    const text = await loadStaticPrompt();
    assert.ok(text.startsWith('🌍 PROMPT V2 ULTRA'));
    assert.ok(text.includes('לעולם אל תמליץ על יעד לפני שתבין את המשתמש.'));
    assert.ok(text.includes('חלק חמישה־עשר'));
    assert.ok(text.includes('רק אם כל התשובות חיוביות — הצג את ההמלצה.'));
    assert.ok(text.includes('הערות תפעול'));
  });

  it('keeps the cached block byte-identical between calls and puts the date in an uncached block', async () => {
    const a = await buildSystem({ now: new Date('2026-01-05T10:00:00Z'), assistantTurns: 0 });
    const b = await buildSystem({ now: new Date('2026-09-17T10:00:00Z'), assistantTurns: 3 });
    assert.equal(a[0].text, b[0].text);
    assert.deepEqual(a[0].cache_control, { type: 'ephemeral' });
    assert.equal(a[1].cache_control, undefined);
    assert.notEqual(a[1].text, b[1].text);
  });
});

describe('dynamic context', () => {
  const now = new Date('2026-11-30T09:00:00Z');

  it('states today\'s date in Hebrew, in the configured time zone', () => {
    assert.ok(buildDynamicContext({ now, timeZone: 'Asia/Jerusalem' }).includes('יום שני, 30 בנובמבר 2026'));
    // 23:30 UTC is already the next day in Jerusalem.
    const late = new Date('2026-11-30T23:30:00Z');
    assert.ok(buildDynamicContext({ now: late, timeZone: 'Asia/Jerusalem' }).includes('1 בדצמבר 2026'));
  });

  it(`adds the stop-asking nudge only from ${QUESTION_LIMIT} assistant turns`, () => {
    assert.ok(!buildDynamicContext({ now, assistantTurns: QUESTION_LIMIT - 1 }).includes('מכסת השאלות'));
    assert.ok(buildDynamicContext({ now, assistantTurns: QUESTION_LIMIT }).includes('מכסת השאלות'));
    assert.ok(buildDynamicContext({ now, assistantTurns: 12 }).includes('מכסת השאלות'));
  });
});

describe('normalizeMessages', () => {
  it('accepts a normal conversation unchanged', () => {
    const input = [
      { role: 'user', content: 'a' },
      { role: 'assistant', content: 'b' },
      { role: 'user', content: 'c' },
    ];
    assert.deepEqual(normalizeMessages({ messages: input }), { ok: true, messages: input });
  });

  it('limits the number of messages and the total size', () => {
    const many = Array.from({ length: LIMITS.maxMessages + 1 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: 'x' }));
    assert.equal(normalizeMessages({ messages: many }).ok, false);

    const big = [];
    for (let i = 0; i < 8; i++) big.push({ role: 'user', content: 'א'.repeat(LIMITS.maxUserChars) }, { role: 'assistant', content: 'ב'.repeat(LIMITS.maxAssistantChars) });
    big.push({ role: 'user', content: 'x' });
    assert.equal(normalizeMessages({ messages: big }).code, 'conversation_too_long');
  });
});

describe('config', () => {
  it('has safe defaults', () => {
    const c = loadConfig({});
    assert.equal(c.model, 'claude-opus-5-5');
    assert.equal(c.effort, 'high');
    assert.equal(c.refusalFallback, true);
    assert.equal(c.hasCredentials, false);
    assert.equal(c.rateLimit.max, 30);
  });

  it('reads overrides and rejects invalid values', () => {
    const c = loadConfig({ TRAVELGPT_MODEL: 'claude-sonnet-5-5', TRAVELGPT_EFFORT: 'LOW', TRAVELGPT_REFUSAL_FALLBACK: 'off', ANTHROPIC_API_KEY: 'k', TRAVELGPT_TRUST_PROXY: '1' });
    assert.equal(c.model, 'claude-sonnet-5-5');
    assert.equal(c.effort, 'low');
    assert.equal(c.refusalFallback, false);
    assert.equal(c.hasCredentials, true);
    assert.equal(c.trustProxy, 1);
    assert.throws(() => loadConfig({ TRAVELGPT_EFFORT: 'turbo' }), /TRAVELGPT_EFFORT/);
    assert.throws(() => loadConfig({ PORT: 'abc' }), /PORT/);
    assert.throws(() => loadConfig({ TRAVELGPT_TIMEZONE: 'Mars/Olympus' }), /TIMEZONE/);
  });
});
--- END OF test/prompt.test.js ---
