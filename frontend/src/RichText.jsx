import katex from "katex";

function renderMathHtml(expr, displayMode) {
  try {
    return katex.renderToString(expr.trim(), {
      displayMode,
      throwOnError: false,
      strict: false,
    });
  } catch {
    return expr;
  }
}

function renderInlineMarkdown(text, keyPrefix) {
  // Handle **bold** and `code` cleanly
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={`${keyPrefix}-b-${idx}`}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return <code key={`${keyPrefix}-c-${idx}`}>{part.slice(1, -1)}</code>;
    }
    // Strip stray unmatched ** if an LLM output still has one
    return <span key={`${keyPrefix}-t-${idx}`}>{part.replace(/\*\*/g, "")}</span>;
  });
}

function renderLineWithMath(line, lineIdx) {
  const trimmed = line.trim();

  // Promote standalone single-$ formula lines (e.g., $\text{CP} = \frac{...}{...}$) to display math
  if (/^\$(?!\$)([^$\n]+)\$$/.test(trimmed)) {
    const expr = trimmed.slice(1, -1);
    return (
      <div
        key={`m-${lineIdx}`}
        className="formula-block"
        dangerouslySetInnerHTML={{ __html: renderMathHtml(expr, true) }}
      />
    );
  }

  // Markdown headings like ### Title
  const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
  if (headingMatch) {
    return (
      <h4 key={`h-${lineIdx}`} className="rich-heading">
        {renderInlineMarkdown(headingMatch[2], `h-${lineIdx}`)}
      </h4>
    );
  }

  // Split inline $...$ segments
  const segments = line.split(/(\$\$[^$]+\$\$|\$(?!\$)[^$\n]+\$)/g);
  return (
    <div key={`l-${lineIdx}`} className="rich-line">
      {segments.map((seg, segIdx) => {
        if (seg.startsWith("$$") && seg.endsWith("$$") && seg.length > 4) {
          return (
            <span
              key={`dm-${lineIdx}-${segIdx}`}
              className="formula-block"
              dangerouslySetInnerHTML={{ __html: renderMathHtml(seg.slice(2, -2), true) }}
            />
          );
        }
        if (seg.startsWith("$") && seg.endsWith("$") && seg.length > 2) {
          return (
            <span
              key={`im-${lineIdx}-${segIdx}`}
              className="formula-inline"
              dangerouslySetInnerHTML={{ __html: renderMathHtml(seg.slice(1, -1), false) }}
            />
          );
        }
        return renderInlineMarkdown(seg, `txt-${lineIdx}-${segIdx}`);
      })}
    </div>
  );
}

export default function RichText({ text }) {
  if (!text) return null;

  // Handle multi-line $$...$$ display math blocks first
  const blocks = String(text).split(/(\$\$[\s\S]+?\$\$)/g);
  return (
    <div className="rich-text">
      {blocks.map((block, bIdx) => {
        if (block.startsWith("$$") && block.endsWith("$$") && block.length > 4) {
          return (
            <div
              key={`blk-${bIdx}`}
              className="formula-block"
              dangerouslySetInnerHTML={{ __html: renderMathHtml(block.slice(2, -2), true) }}
            />
          );
        }
        return block.split("\n").map((line, lIdx) => {
          if (!line.trim()) {
            return <div key={`sp-${bIdx}-${lIdx}`} className="rich-spacer" />;
          }
          return renderLineWithMath(line, `${bIdx}-${lIdx}`);
        });
      })}
    </div>
  );
}
