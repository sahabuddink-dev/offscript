import React from "react";

/**
 * Parses inline text for bold (**text**), inline code (`code`), and citations ([1], [2], [1, 2]).
 */
function renderInlineWithCitations(text, onSelectCitation) {
  // Regex to split on source markers: [S1], [S2, S3], etc. (ignores plain [80, 75, 90])
  const citationRegex = /\[S(\d+(?:\s*,\s*S?\d+)*)\]/g;
  const parts = [];
  let lastIndex = 0;
  let match;

  while ((match = citationRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push({
        type: "text",
        value: text.substring(lastIndex, match.index),
      });
    }

    const indices = match[1].split(",").map((s) => parseInt(s.trim().replace(/^S/i, ""), 10));
    parts.push({
      type: "citations",
      indices,
    });

    lastIndex = citationRegex.lastIndex;
  }

  if (lastIndex < text.length) {
    parts.push({
      type: "text",
      value: text.substring(lastIndex),
    });
  }

  return parts.map((part, pIdx) => {
    if (part.type === "citations") {
      return (
        <span key={`cite-group-${pIdx}`} className="citation-group">
          {part.indices.map((idx) => (
            <button
              key={`cite-pill-${idx}`}
              type="button"
              className="citation-pill"
              onClick={() => onSelectCitation && onSelectCitation(idx)}
              title={`View Source Evidence [S${idx}]`}
            >
              [S{idx}]
            </button>
          ))}
        </span>
      );
    }

    // Format bold and code in regular text
    return formatInlineFormatting(part.value, pIdx);
  });
}

function formatInlineFormatting(text, keyPrefix) {
  // Split on bold **bold** and `code`
  const tokens = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return (
    <span key={keyPrefix}>
      {tokens.map((token, idx) => {
        if (token.startsWith("**") && token.endsWith("**")) {
          return <strong key={idx}>{token.slice(2, -2)}</strong>;
        }
        if (token.startsWith("`") && token.endsWith("`")) {
          return (
            <code key={idx} className="inline-code">
              {token.slice(1, -1)}
            </code>
          );
        }
        return token;
      })}
    </span>
  );
}

/**
 * Render Markdown content including headings, lists, tables, code blocks, and citations.
 */
export default function MarkdownContent({ content, onSelectCitation }) {
  if (!content) return null;

  // Check if content indicates insufficient evidence or refusal
  const isInsufficient =
    /insufficient\s+(evidence|information)/i.test(content) ||
    /i\s+do\s+not\s+have\s+sufficient\s+evidence/i.test(content) ||
    /none\s+of\s+the\s+(provided|retrieved)\s+documents/i.test(content);

  const lines = content.split("\n");
  const elements = [];
  let inCodeBlock = false;
  let codeBlockLang = "";
  let codeBlockLines = [];
  let inTable = false;
  let tableHeader = [];
  let tableRows = [];

  const flushCodeBlock = () => {
    if (inCodeBlock) {
      elements.push(
        <pre key={`code-${elements.length}`} className="chat-code-block">
          <code>{codeBlockLines.join("\n")}</code>
        </pre>,
      );
      inCodeBlock = false;
      codeBlockLines = [];
    }
  };

  const flushTable = () => {
    if (inTable) {
      elements.push(
        <div key={`table-${elements.length}`} className="chat-table-wrapper">
          <table className="chat-table">
            {tableHeader.length > 0 && (
              <thead>
                <tr>
                  {tableHeader.map((h, i) => (
                    <th key={i}>{renderInlineWithCitations(h.trim(), onSelectCitation)}</th>
                  ))}
                </tr>
              </thead>
            )}
            <tbody>
              {tableRows.map((row, rIdx) => (
                <tr key={rIdx}>
                  {row.map((cell, cIdx) => (
                    <td key={cIdx}>{renderInlineWithCitations(cell.trim(), onSelectCitation)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      inTable = false;
      tableHeader = [];
      tableRows = [];
    }
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];

    // Code block open/close
    if (line.trim().startsWith("```")) {
      if (inCodeBlock) {
        flushCodeBlock();
      } else {
        flushTable();
        inCodeBlock = true;
        codeBlockLang = line.trim().slice(3);
        codeBlockLines = [];
      }
      continue;
    }

    if (inCodeBlock) {
      codeBlockLines.push(line);
      continue;
    }

    // Table detection: line starts and ends with |
    const trimmed = line.trim();
    if (trimmed.startsWith("|") && trimmed.endsWith("|")) {
      // Check if divider row | --- | --- |
      if (/^\|(\s*[-:]+\s*\|)+$/.test(trimmed)) {
        continue; // divider row
      }

      const cells = trimmed
        .slice(1, -1)
        .split("|")
        .map((c) => c.trim());

      if (!inTable) {
        inTable = true;
        tableHeader = cells;
        tableRows = [];
      } else {
        tableRows.push(cells);
      }
      continue;
    } else if (inTable) {
      flushTable();
    }

    // Headings
    if (line.startsWith("### ")) {
      elements.push(
        <h4 key={`h4-${i}`} className="chat-heading-3">
          {renderInlineWithCitations(line.slice(4), onSelectCitation)}
        </h4>,
      );
      continue;
    }
    if (line.startsWith("## ")) {
      elements.push(
        <h3 key={`h3-${i}`} className="chat-heading-2">
          {renderInlineWithCitations(line.slice(3), onSelectCitation)}
        </h3>,
      );
      continue;
    }
    if (line.startsWith("# ")) {
      elements.push(
        <h2 key={`h2-${i}`} className="chat-heading-1">
          {renderInlineWithCitations(line.slice(2), onSelectCitation)}
        </h2>,
      );
      continue;
    }

    // Blockquote
    if (line.startsWith("> ")) {
      elements.push(
        <blockquote key={`quote-${i}`} className="chat-quote">
          {renderInlineWithCitations(line.slice(2), onSelectCitation)}
        </blockquote>,
      );
      continue;
    }

    // Bullet list
    if (line.trim().startsWith("• ") || line.trim().startsWith("- ") || line.trim().startsWith("* ")) {
      const bulletText = line.trim().replace(/^([•\-*]\s+)/, "");
      elements.push(
        <li key={`li-${i}`} className="chat-list-item">
          {renderInlineWithCitations(bulletText, onSelectCitation)}
        </li>,
      );
      continue;
    }

    // Numbered list
    const numMatch = line.trim().match(/^(\d+)\.\s+(.*)/);
    if (numMatch) {
      elements.push(
        <div key={`num-${i}`} className="chat-num-item">
          <span className="num-prefix">{numMatch[1]}.</span>
          <span>{renderInlineWithCitations(numMatch[2], onSelectCitation)}</span>
        </div>,
      );
      continue;
    }

    // Empty lines
    if (!line.trim()) {
      continue;
    }

    // Standard paragraph
    elements.push(
      <p key={`p-${i}`} className="chat-paragraph">
        {renderInlineWithCitations(line, onSelectCitation)}
      </p>,
    );
  }

  flushCodeBlock();
  flushTable();

  return (
    <div className="markdown-render-body">
      {isInsufficient && (
        <div className="insufficient-evidence-banner" role="status">
          <span className="insufficient-icon">⚠️</span>
          <div>
            <strong>Grounded Enterprise Notice:</strong>
            <p>
              The assistant found insufficient authoritative evidence in the accessible knowledge
              base to answer this query safely without hallucinating.
            </p>
          </div>
        </div>
      )}
      {elements}
    </div>
  );
}
