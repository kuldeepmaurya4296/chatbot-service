/**
 * Pure TypeScript helpers for XSS-safe syntax highlighting and mathematical
 * expression formatting in SafeMarkdown. Zero external runtime dependencies
 * so both Vite/tsc and Node `--test` execute them cleanly.
 */

export type CodeTokenType =
  | "keyword"
  | "string"
  | "comment"
  | "type"
  | "plain";

export interface CodeToken {
  type: CodeTokenType;
  value: string;
}

const HASH_COMMENT_LANGS = new Set([
  "py",
  "python",
  "sh",
  "bash",
  "zsh",
  "shell",
  "yaml",
  "yml",
  "toml",
  "rb",
  "ruby",
  "r",
]);

const SLASH_COMMENT_LANGS = new Set([
  "js",
  "javascript",
  "jsx",
  "ts",
  "typescript",
  "tsx",
  "java",
  "go",
  "rust",
  "rs",
  "c",
  "cpp",
  "cs",
  "css",
  "scss",
  "json",
  "jsonc",
]);

const SQL_LANGS = new Set(["sql", "postgres", "postgresql", "mysql", "sqlite"]);

const COMMON_KEYWORDS = new Set([
  "async",
  "await",
  "break",
  "case",
  "catch",
  "class",
  "const",
  "continue",
  "def",
  "default",
  "elif",
  "else",
  "except",
  "export",
  "extends",
  "false",
  "False",
  "finally",
  "for",
  "from",
  "function",
  "if",
  "implements",
  "import",
  "in",
  "interface",
  "is",
  "lambda",
  "let",
  "new",
  "None",
  "not",
  "null",
  "or",
  "pass",
  "raise",
  "return",
  "self",
  "switch",
  "throw",
  "true",
  "True",
  "try",
  "type",
  "typeof",
  "undefined",
  "var",
  "while",
  "with",
  "yield",
  "and",
  "as",
]);

const SQL_KEYWORDS = new Set([
  "ADD",
  "ALL",
  "ALTER",
  "AND",
  "AS",
  "ASC",
  "BETWEEN",
  "BY",
  "CASE",
  "CREATE",
  "DELETE",
  "DESC",
  "DISTINCT",
  "DROP",
  "ELSE",
  "END",
  "EXISTS",
  "FROM",
  "GROUP",
  "HAVING",
  "IN",
  "INDEX",
  "INNER",
  "INSERT",
  "INTO",
  "IS",
  "JOIN",
  "LEFT",
  "LIKE",
  "LIMIT",
  "NOT",
  "NULL",
  "OFFSET",
  "ON",
  "OR",
  "ORDER",
  "OUTER",
  "PRIMARY",
  "RIGHT",
  "SELECT",
  "SET",
  "TABLE",
  "THEN",
  "UNION",
  "UPDATE",
  "VALUES",
  "WHEN",
  "WHERE",
  "WITH",
]);

const BUILTIN_TYPES = new Set([
  "any",
  "Array",
  "bigint",
  "bool",
  "boolean",
  "dict",
  "float",
  "int",
  "list",
  "never",
  "number",
  "object",
  "Promise",
  "React",
  "Record",
  "set",
  "str",
  "string",
  "tuple",
  "unknown",
  "void",
  "BOOLEAN",
  "INT",
  "INTEGER",
  "JSONB",
  "TEXT",
  "TIMESTAMP",
  "VARCHAR",
]);

/**
 * Extracts normalized lowercase language identifier from a fenced code className
 * such as "language-typescript" or "chat-code-token language-python".
 */
export function normalizeCodeLanguage(className?: string): string {
  if (!className) return "";
  const match = className.match(/language-([A-Za-z0-9_+-]+)/i);
  return match ? match[1].toLowerCase() : "";
}

function pushToken(tokens: CodeToken[], type: CodeTokenType, value: string): void {
  if (!value) return;
  const last = tokens[tokens.length - 1];
  if (last && last.type === "plain" && type === "plain") {
    last.value += value;
  } else {
    tokens.push({ type, value });
  }
}

/**
 * Lightweight, deterministic single-line lexical tokenizer for code blocks.
 * Always operates on plain text strings (never HTML strings) so React escapes output safely.
 */
export function tokenizeCodeLine(line: string, language?: string): CodeToken[] {
  if (!line) return [];
  const lang = (language || "").toLowerCase();
  const isSql = SQL_LANGS.has(lang);
  const allowHashComment = HASH_COMMENT_LANGS.has(lang) || (!lang && line.trimStart().startsWith("# "));
  const allowSlashComment = SLASH_COMMENT_LANGS.has(lang) || !lang;

  const tokens: CodeToken[] = [];
  let i = 0;

  while (i < line.length) {
    const ch = line[i];

    // Comments to end of line
    if (allowSlashComment && ch === "/" && line[i + 1] === "/") {
      pushToken(tokens, "comment", line.slice(i));
      break;
    }
    if (allowHashComment && ch === "#") {
      pushToken(tokens, "comment", line.slice(i));
      break;
    }
    if (isSql && ch === "-" && line[i + 1] === "-") {
      pushToken(tokens, "comment", line.slice(i));
      break;
    }

    // Inline block comments /* ... */
    if (allowSlashComment && ch === "/" && line[i + 1] === "*") {
      const endIdx = line.indexOf("*/", i + 2);
      const sliceEnd = endIdx === -1 ? line.length : endIdx + 2;
      pushToken(tokens, "comment", line.slice(i, sliceEnd));
      i = sliceEnd;
      continue;
    }

    // Quoted strings: "...", '...', `...`
    if (ch === '"' || ch === "'" || ch === "`") {
      const quote = ch;
      let j = i + 1;
      while (j < line.length) {
        if (line[j] === "\\" && j + 1 < line.length) {
          j += 2;
          continue;
        }
        if (line[j] === quote) {
          j += 1;
          break;
        }
        j += 1;
      }
      pushToken(tokens, "string", line.slice(i, j));
      i = j;
      continue;
    }

    // Numeric literals (keep plain text so inline literal text matches stay intact)
    if (/[0-9]/.test(ch) && (i === 0 || !/[A-Za-z0-9_$]/.test(line[i - 1]))) {
      const rest = line.slice(i);
      const numMatch = rest.match(/^(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?)\b/);
      if (numMatch) {
        pushToken(tokens, "plain", numMatch[0]);
        i += numMatch[0].length;
        continue;
      }
    }

    // Identifiers, keywords, and types
    if (/[A-Za-z_$]/.test(ch)) {
      const rest = line.slice(i);
      const idMatch = rest.match(/^[A-Za-z_$][A-Za-z0-9_$]*/);
      if (idMatch) {
        const word = idMatch[0];
        if (
          COMMON_KEYWORDS.has(word) ||
          (isSql && SQL_KEYWORDS.has(word.toUpperCase())) ||
          (!lang && SQL_KEYWORDS.has(word))
        ) {
          pushToken(tokens, "keyword", word);
        } else if (BUILTIN_TYPES.has(word) || /^[A-Z][a-zA-Z0-9]*$/.test(word)) {
          pushToken(tokens, "type", word);
        } else {
          pushToken(tokens, "plain", word);
        }
        i += word.length;
        continue;
      }
    }

    pushToken(tokens, "plain", ch);
    i += 1;
  }

  return tokens;
}

const SUPERSCRIPT_MAP: Record<string, string> = {
  "0": "⁰",
  "1": "¹",
  "2": "²",
  "3": "³",
  "4": "⁴",
  "5": "⁵",
  "6": "⁶",
  "7": "⁷",
  "8": "⁸",
  "9": "⁹",
  "+": "⁺",
  "-": "⁻",
  "=": "⁼",
  "(": "⁽",
  ")": "⁾",
  n: "ⁿ",
  i: "ⁱ",
};

const SUBSCRIPT_MAP: Record<string, string> = {
  "0": "₀",
  "1": "₁",
  "2": "₂",
  "3": "₃",
  "4": "₄",
  "5": "₅",
  "6": "₆",
  "7": "₇",
  "8": "₈",
  "9": "₉",
  "+": "₊",
  "-": "₋",
  "=": "₌",
  "(": "₍",
  ")": "₎",
  a: "ₐ",
  e: "ₑ",
  i: "ᵢ",
  k: "ₖ",
  n: "ₙ",
  o: "ₒ",
  x: "ₓ",
};

const LATEX_SYMBOLS: Array<[RegExp, string]> = [
  [/\\approx\b/g, "≈"],
  [/\\neq\b|\\ne\b/g, "≠"],
  [/\\leq\b|\\le\b/g, "≤"],
  [/\\geq\b|\\ge\b/g, "≥"],
  [/\\times\b/g, "×"],
  [/\\cdot\b/g, "·"],
  [/\\div\b/g, "÷"],
  [/\\pm\b/g, "±"],
  [/\\mp\b/g, "∓"],
  [/\\rightarrow\b|\\to\b/g, "→"],
  [/\\leftarrow\b/g, "←"],
  [/\\Rightarrow\b/g, "⇒"],
  [/\\Leftrightarrow\b/g, "⇔"],
  [/\\infty\b/g, "∞"],
  [/\\sum\b/g, "∑"],
  [/\\prod\b/g, "∏"],
  [/\\partial\b/g, "∂"],
  [/\\forall\b/g, "∀"],
  [/\\exists\b/g, "∃"],
  [/\\notin\b/g, "∉"],
  [/\\in\b/g, "∈"],
  [/\\subseteq\b/g, "⊆"],
  [/\\subset\b/g, "⊂"],
  [/\\cup\b/g, "∪"],
  [/\\cap\b/g, "∩"],
  [/\\alpha\b/g, "α"],
  [/\\beta\b/g, "β"],
  [/\\gamma\b/g, "γ"],
  [/\\Delta\b/g, "Δ"],
  [/\\delta\b/g, "δ"],
  [/\\theta\b/g, "θ"],
  [/\\lambda\b/g, "λ"],
  [/\\mu\b/g, "μ"],
  [/\\pi\b/g, "π"],
  [/\\sigma\b/g, "σ"],
  [/\\Sigma\b/g, "∑"],
  [/\\%/g, "%"],
];

function extractBracedGroup(input: string, openBraceIdx: number): [string, number] | null {
  if (input[openBraceIdx] !== "{") return null;
  let depth = 0;
  for (let i = openBraceIdx; i < input.length; i++) {
    if (input[i] === "{") depth += 1;
    else if (input[i] === "}") {
      depth -= 1;
      if (depth === 0) {
        return [input.slice(openBraceIdx + 1, i), i + 1];
      }
    }
  }
  return null;
}

function replaceLatexCommandWithTwoArgs(
  input: string,
  command: string,
  formatter: (arg1: string, arg2: string) => string
): string {
  let out = "";
  let idx = 0;
  while (idx < input.length) {
    const found = input.indexOf(command, idx);
    if (found === -1) {
      out += input.slice(idx);
      break;
    }
    out += input.slice(idx, found);
    let cursor = found + command.length;
    while (cursor < input.length && /\s/.test(input[cursor])) cursor++;
    const first = extractBracedGroup(input, cursor);
    if (!first) {
      out += command;
      idx = found + command.length;
      continue;
    }
    cursor = first[1];
    while (cursor < input.length && /\s/.test(input[cursor])) cursor++;
    const second = extractBracedGroup(input, cursor);
    if (!second) {
      out += command + `{${first[0]}}`;
      idx = first[1];
      continue;
    }
    out += formatter(first[0], second[0]);
    idx = second[1];
  }
  return out;
}

function replaceLatexCommandWithOneArg(
  input: string,
  command: string,
  formatter: (arg: string) => string
): string {
  let out = "";
  let idx = 0;
  while (idx < input.length) {
    const found = input.indexOf(command, idx);
    if (found === -1) {
      out += input.slice(idx);
      break;
    }
    out += input.slice(idx, found);
    let cursor = found + command.length;
    while (cursor < input.length && /\s/.test(input[cursor])) cursor++;
    const group = extractBracedGroup(input, cursor);
    if (!group) {
      out += command;
      idx = found + command.length;
      continue;
    }
    out += formatter(group[0]);
    idx = group[1];
  }
  return out;
}

function mapScriptChars(raw: string, map: Record<string, string>): string | null {
  let mapped = "";
  for (const ch of raw) {
    if (!(ch in map)) return null;
    mapped += map[ch];
  }
  return mapped;
}

/**
 * Converts common LaTeX mathematical expressions into crisp Unicode typography.
 */
export function formatLatexToUnicode(latex: string): string {
  let text = latex.trim();
  if (!text) return "";

  // Unwrap \text{}, \mathrm{}, \mathbf{}
  for (const wrapper of ["\\text", "\\mathrm", "\\mathbf", "\\mathit"]) {
    text = replaceLatexCommandWithOneArg(text, wrapper, (inner) => inner);
  }

  // Handle nested fractions iteratively (up to 3 levels deep)
  for (let pass = 0; pass < 3; pass++) {
    const prev = text;
    text = replaceLatexCommandWithTwoArgs(text, "\\frac", (num, den) => {
      const cleanNum = num.trim();
      const cleanDen = den.trim();
      const wrapNum = /^[A-Za-z0-9.]+$/.test(cleanNum) ? cleanNum : `(${cleanNum})`;
      const wrapDen = /^[A-Za-z0-9.]+$/.test(cleanDen) ? cleanDen : `(${cleanDen})`;
      return `${wrapNum} / ${wrapDen}`;
    });
    if (text === prev) break;
  }

  // Handle \sqrt{x}
  text = replaceLatexCommandWithOneArg(text, "\\sqrt", (inner) => {
    const trimmed = inner.trim();
    return /^[A-Za-z0-9.]+$/.test(trimmed) ? `√${trimmed}` : `√(${trimmed})`;
  });

  // Replace standard LaTeX math symbols
  for (const [pattern, symbol] of LATEX_SYMBOLS) {
    text = text.replace(pattern, symbol);
  }

  // Superscripts ^{...} and ^x
  text = text.replace(/\^\{([^{}]+)\}|\^([A-Za-z0-9])/g, (_m, braced?: string, single?: string) => {
    const raw = (braced ?? single ?? "").trim();
    const superMapped = mapScriptChars(raw, SUPERSCRIPT_MAP);
    return superMapped ?? `^(${raw})`;
  });

  // Subscripts _{...} and _x
  text = text.replace(/_\{([^{}]+)\}|_([A-Za-z0-9])/g, (_m, braced?: string, single?: string) => {
    const raw = (braced ?? single ?? "").trim();
    const subMapped = mapScriptChars(raw, SUBSCRIPT_MAP);
    return subMapped ?? `_(${raw})`;
  });

  // Clean remaining spacing helpers like \, \; \quad \left \right
  text = text
    .replace(/\\(?:left|right)\b/g, "")
    .replace(/\\(?:quad|qquad|,|;|:|!)/g, " ")
    .replace(/\\([{}()])/g, "$1")
    .replace(/[ \t]{2,}/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();

  return text;
}

const MATH_INDICATOR_RE = /\\|[=^_<>+*/]|×|÷|≈|≠|≤|≥/;

function isLikelyInlineMath(expr: string): boolean {
  if (!expr || expr.includes("\n") || expr.includes("$")) return false;
  if (/^\s|\s$/.test(expr)) return false;
  // Reject plain currency quantities like "100", "1,250.50", "50 USD"
  if (/^\d+(?:[,.]\d+)*(?:\s+[A-Za-z%]+)?$/.test(expr)) return false;
  if (MATH_INDICATOR_RE.test(expr)) return true;
  // Single symbol or algebraic term like x, y, n, pi, a + b
  if (/^[A-Za-z](?:\([A-Za-z0-9,\s]+\))?$/.test(expr)) return true;
  return false;
}

function transformInlineAndBracketMath(segment: string): string {
  // 1. Display math blocks: $$...$$ and \[...\]
  let out = segment.replace(/\$\$([\s\S]+?)\$\$/g, (_m, body: string) => {
    const formatted = formatLatexToUnicode(body);
    return formatted ? `\n\n\`\`\`math-display\n${formatted}\n\`\`\`\n\n` : _m;
  });

  out = out.replace(/\\\[([\s\S]+?)\\\]/g, (_m, body: string) => {
    const formatted = formatLatexToUnicode(body);
    return formatted ? `\n\n\`\`\`math-display\n${formatted}\n\`\`\`\n\n` : _m;
  });

  // 2. Explicit inline math \(...\)
  out = out.replace(/\\\((.+?)\\\)/g, (_m, body: string) => {
    const formatted = formatLatexToUnicode(body).replace(/`/g, "'");
    return formatted ? `\`math-inline:${formatted}\`` : _m;
  });

  // 3. Single-dollar inline math $...$ preserving currency prose ($100, $10 and $20, $10-$20)
  out = out.replace(/(?<![\\\w$])\$(?!\$)([^$\n]+?)(?<![\\\s])\$/g, (full, body: string, offset: number, src: string) => {
    const afterIdx = offset + full.length;
    const nextChar = src[afterIdx] ?? "";
    if (/\d/.test(nextChar)) {
      // Preceded currency before another figure e.g. "$10-$20"
      return full;
    }
    if (!isLikelyInlineMath(body)) {
      return full;
    }
    const formatted = formatLatexToUnicode(body).replace(/`/g, "'");
    return formatted ? `\`math-inline:${formatted}\`` : full;
  });

  return out;
}

/**
 * Safely transforms LaTeX math expressions outside fenced code blocks and inline code spans
 * into structured markers rendered cleanly by SafeMarkdown without external math runtimes.
 */
export function preprocessMathExpressions(markdown: string): string {
  if (!markdown || (!markdown.includes("$") && !markdown.includes("\\(") && !markdown.includes("\\["))) {
    return markdown;
  }

  // Split by fenced code blocks (```...``` or ~~~...~~~) and inline code spans (`...`)
  // so code blocks and inline code stay 100% untouched.
  const codeProtectedRe = /(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`)/g;
  const parts = markdown.split(codeProtectedRe);

  return parts
    .map((part, idx) => {
      // Odd indices matched codeProtectedRe
      if (idx % 2 === 1) return part;
      return transformInlineAndBracketMath(part);
    })
    .join("");
}

/**
 * Strips raw HTML <br> tags, internal [DOC-k] / (`DOC-k`) citation clutter, and
 * redundant trailing Sources: footers when structured Verified Sources pills are shown.
 */
export function cleanDisplayMarkdown(markdown: string, hideTrailingSourcesLine = false): string {
  if (!markdown) return markdown;

  // Protect fenced code blocks from display cleanup
  const codeBlockRe = /(```[\s\S]*?```|~~~[\s\S]*?~~~)/g;
  const segments = markdown.split(codeBlockRe);

  const docTokPattern = "(?:(?:source|sources|ref|see|per|via)\\s*:\\s*|(?:see|per|via|from)\\s+)?[`*\\[\\s]*DOC\\s*-?\\s*\\d+[`*\\s\\]]*";
  const sepPattern = "(?:[,;/&–—-]|\\band\\b|\\baur\\b|\\bto\\b|\\bse\\b)?";
  const parenDocRe = new RegExp(`\\(\\s*(?:${docTokPattern}${sepPattern}\\s*)+\\)`, "gi");
  const bracketDocRe = new RegExp(`\\[\\s*(?:${docTokPattern}${sepPattern}\\s*)+\\]`, "gi");
  const mongoTagPattern = "[`*\\s]*mongo:[a-z0-9_]+[`*\\s]*";
  const parenMongoRe = new RegExp(`\\(\\s*(?:(?:sources?\\s*:\\s*)?${mongoTagPattern}(?:[,;/]|\\band\\b|\\baur\\b)?\\s*)+\\)`, "gi");
  const bracketMongoRe = new RegExp(`\\[\\s*(?:(?:sources?\\s*:\\s*)?${mongoTagPattern}(?:[,;/]|\\band\\b|\\baur\\b)?\\s*)+\\]`, "gi");

  const cleanedSegments = segments.map((seg, idx) => {
    if (idx % 2 === 1) return seg;

    // 1. Strip inline DOC-k and parenthetical (mongo:collection) citations outside Sources: footer lines
    let out = seg.replace(parenDocRe, "");
    out = out.replace(bracketDocRe, "");
    out = out.replace(/[`*]*\bDOC\s*-\s*\d+\b[`*]*/gi, "");
    out = out
      .split("\n")
      .map((ln) =>
        /^\s*(?:\*{1,2}\s*)?(?:Verified\s+)?Sources?\b/i.test(ln)
          ? ln
          : ln.replace(parenMongoRe, "").replace(bracketMongoRe, "")
      )
      .join("\n");
    out = out.replace(/\(\s*[,;/&–—\-\s]*\)/g, "");

    // 2. Clean raw <br> / <br/> / &lt;br&gt; tags in tables vs prose
    const lines = out.split("\n").map((line) => {
      const normalized = line.replace(/&lt;br(?:\s+[^&]*)?\s*\/?&gt;/gi, "<br>");
      if (!normalized.includes("|")) {
        return normalized.replace(/<br(?:\s+[^>]*)?\s*\/?>/gi, "\n");
      }
      // Trim <br> sitting right next to pipe borders before converting internal breaks into bullets
      let tbl = normalized.replace(/\|\s*(?:<br(?:\s+[^>]*)?\s*\/?>\s*)+/gi, "| ");
      tbl = tbl.replace(/(?:\s*<br(?:\s+[^>]*)?\s*\/?>)+\s*\|/gi, " |");
      tbl = tbl.replace(/(?:\s*<br(?:\s+[^>]*)?\s*\/?>\s*)+[•\-]\s*/gi, " • ");
      tbl = tbl.replace(/(?:\s*<br(?:\s+[^>]*)?\s*\/?>\s*)+\(/gi, " (");
      tbl = tbl.replace(/(?:\s*<br(?:\s+[^>]*)?\s*\/?>\s*)+/gi, " • ");
      return tbl.replace(/(?:•\s*){2,}/g, "• ");
    });
    out = lines.join("\n");

    // 3. Remove empty/punctuation-only Sources lines left after DOC-k removal, and trim trailing commas
    out = out.replace(
      /^(?:\*{1,2}\s*)?(?:Verified\s+)?Sources?(?:\s*\*{1,2})?\s*:\s*[,;/&–—\-\s]*$/gim,
      ""
    );
    out = out.replace(
      /^((?:\*{1,2}\s*)?(?:Verified\s+)?Sources?(?:\s*\*{1,2})?\s*:\s*[^\n]*?)[,;\s]+$/gim,
      "$1"
    );

    // 4. Tidy double spaces & spaces before punctuation
    out = out.replace(/(\S)[ ]{2,}/g, "$1 ");
    out = out.replace(/[ ]+([,.:;!?])/g, "$1");
    out = out.replace(/[ ]+\|/g, " |");
    out = out.replace(/\n{3,}/g, "\n\n");
    return out;
  });

  let result = cleanedSegments.join("");

  // 5. Remove redundant trailing Sources: ... footer line when structured pills are rendered below
  if (hideTrailingSourcesLine) {
    result = result.replace(
      /(?:\n+---+\s*)?\n+(?:\*{1,2}\s*)?(?:Verified\s+)?Sources?(?:\s*\*{1,2})?\s*:\s*[^\n]*\s*$/i,
      ""
    );
  }

  return result.trimEnd();
}
