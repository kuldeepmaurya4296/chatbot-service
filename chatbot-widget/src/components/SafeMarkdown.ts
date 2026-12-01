/**
 * Secure Markdown renderer supporting GFM tables, disabling images, raw HTML, and non-HTTPS links.
 */
import React from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Components } from "react-markdown";
import {
  normalizeCodeLanguage,
  preprocessMathExpressions,
  tokenizeCodeLine,
} from "./markdownHelpers.ts";

export interface SafeMarkdownProps {
  content: string;
}

function extractPlainText(node: React.ReactNode): string {
  if (typeof node === "string" || typeof node === "number") {
    return String(node);
  }
  if (Array.isArray(node)) {
    return node.map(extractPlainText).join("");
  }
  if (React.isValidElement<{ children?: React.ReactNode }>(node)) {
    return extractPlainText(node.props?.children);
  }
  return "";
}

function renderHighlightedLines(rawCode: string, language: string): React.ReactNode[] {
  const lines = rawCode.split("\n");
  const nodes: React.ReactNode[] = [];
  lines.forEach((line, lineIdx) => {
    const tokens = tokenizeCodeLine(line, language);
    tokens.forEach((tok, tokIdx) => {
      if (tok.type === "plain") {
        nodes.push(tok.value);
      } else {
        nodes.push(
          React.createElement(
            "span",
            { key: `${lineIdx}-${tokIdx}`, className: `tok-${tok.type}` },
            tok.value
          )
        );
      }
    });
    if (lineIdx < lines.length - 1) {
      nodes.push("\n");
    }
  });
  return nodes;
}

const CodeBlockWithCopy: React.FC<{ rawCode: string; language: string }> = ({
  rawCode,
  language,
}) => {
  const [copied, setCopied] = React.useState(false);

  const handleCopy = () => {
    if (typeof navigator === "undefined" || !navigator.clipboard?.writeText) return;
    navigator.clipboard.writeText(rawCode).then(
      () => {
        setCopied(true);
        setTimeout(() => setCopied(false), 1800);
      },
      () => {}
    );
  };

  return React.createElement(
    "div",
    { className: "chat-code-block-wrapper" },
    React.createElement(
      "div",
      { className: "chat-code-header" },
      React.createElement("span", { className: "chat-code-lang" }, language || "code"),
      React.createElement(
        "button",
        {
          type: "button",
          className: "chat-code-copy-btn",
          onClick: handleCopy,
          "aria-label": copied ? "Copied code" : "Copy code",
        },
        copied ? "Copied" : "Copy"
      )
    ),
    React.createElement(
      "pre",
      { className: "chat-code-pre" },
      React.createElement(
        "code",
        {
          className: language
            ? `chat-code-token language-${language}`
            : "chat-code-token",
        },
        ...renderHighlightedLines(rawCode, language)
      )
    )
  );
};

export const safeComponents: Components = {
  a: ({ href, children }) => {
    // Only permit secure HTTPS hyperlinks; downgrade all others (javascript, data, http) to text
    if (href && /^https:\/\//i.test(href)) {
      return React.createElement(
        "a",
        { href, target: "_blank", rel: "noopener noreferrer nofollow" },
        children
      );
    }
    return React.createElement("span", null, children);
  },
  table: ({ children }) => {
    return React.createElement(
      "div",
      { className: "chat-table-wrapper" },
      React.createElement("table", { className: "chat-table" }, children)
    );
  },
  pre: ({ children }) => {
    const childClass = React.isValidElement<{ className?: string }>(children)
      ? children.props?.className
      : undefined;
    const language = normalizeCodeLanguage(childClass);
    const rawText = extractPlainText(children).replace(/\n$/, "");

    if (language === "math-display") {
      return React.createElement(
        "div",
        { className: "chat-math-block", role: "math" },
        rawText
      );
    }

    return React.createElement(CodeBlockWithCopy, {
      rawCode: rawText,
      language,
    });
  },
  code: ({ className, children }) => {
    if (!className && typeof children === "string" && children.startsWith("math-inline:")) {
      return React.createElement(
        "code",
        { className: "chat-math-inline", role: "math" },
        children.slice("math-inline:".length)
      );
    }
    return React.createElement(
      "code",
      { className: className ? `chat-code-token ${className}` : "chat-inline-code" },
      children
    );
  },
  blockquote: ({ children }) => {
    return React.createElement(
      "blockquote",
      { className: "chat-blockquote" },
      children
    );
  },
  ul: ({ children }) => {
    return React.createElement("ul", { className: "chat-list-ul" }, children);
  },
  ol: ({ children }) => {
    return React.createElement("ol", { className: "chat-list-ol" }, children);
  },
};

export const SafeMarkdown: React.FC<SafeMarkdownProps> = React.memo(({ content }) => {
  const preparedContent = React.useMemo(
    () => preprocessMathExpressions(content),
    [content]
  );
  return React.createElement(
    ReactMarkdown,
    {
      remarkPlugins: [remarkGfm],
      disallowedElements: ["img"],
      components: safeComponents,
    },
    preparedContent
  );
});
SafeMarkdown.displayName = "SafeMarkdown";
