import React from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

/**
 * Walk React children and turn inline citation markers like [1] or [2]
 * into styled pill spans, safely without dangerouslySetInnerHTML.
 */
function renderWithCitations(children) {
  return React.Children.map(children, (child) => {
    if (typeof child !== "string") {
      return child;
    }

    // Split text on [number] while keeping the delimiter in the resulting array
    const parts = child.split(/(\[\d+\])/g);
    return parts.map((part, index) => {
      if (/^\[\d+\]$/.test(part)) {
        return (
          <span key={index} className="citation-chip">
            {part}
          </span>
        );
      }
      return part;
    });
  });
}

/**
 * Render an assistant answer as GitHub-flavored Markdown with styled [n] citation pills.
 */
function MarkdownAnswer({ content }) {
  return (
    <ReactMarkdown
      // remarkGfm enables tables, task lists, and strikethrough Markdown
      remarkPlugins={[remarkGfm]}
      components={{
        p: ({ children }) => <p>{renderWithCitations(children)}</p>,
        li: ({ children }) => <li>{renderWithCitations(children)}</li>,
        strong: ({ children }) => <strong>{renderWithCitations(children)}</strong>,
        em: ({ children }) => <em>{renderWithCitations(children)}</em>,
        td: ({ children }) => <td>{renderWithCitations(children)}</td>,
      }}
    >
      {content}
    </ReactMarkdown>
  );
}

export default MarkdownAnswer;
